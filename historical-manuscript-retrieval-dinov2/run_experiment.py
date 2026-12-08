"""RASAM manuscript retrieval pilot. Run: python run_experiment.py
Requires: pip install numpy pandas pillow requests opencv-python scikit-learn torch transformers matplotlib
Input: rasam_balanced_180_metadata.csv (from the seeded sampling step).
Outputs: per-query and summary CSV, figure, and experiment configuration.
"""
from pathlib import Path
from io import BytesIO
import json, random, time
import numpy as np
import pandas as pd
import cv2, requests, torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel
from sklearn.preprocessing import normalize
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
ROOT = Path('rasam_retrieval_output'); IMG = ROOT/'images'; OUT = ROOT/'results'
IMG.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
metadata = Path('rasam_balanced_180_metadata.csv')
if not metadata.exists():
    # Reconstruct reproducible selection from RASAM metadata when local sample is absent.
    url='https://raw.githubusercontent.com/calfa-co/rasam-dataset/main/list-images.tsv'
    full = pd.read_csv(url, sep='\t')
    metadata_df=(full.groupby('Manuscript',group_keys=False)
                 .sample(n=10,random_state=SEED)
                 .sort_values(['Manuscript','FileName']).reset_index(drop=True))
    metadata_df.to_csv(metadata,index=False)
else:
    metadata_df=pd.read_csv(metadata)
assert len(metadata_df)==180 and metadata_df['Manuscript'].nunique()==18

# Download and verify cached images. Re-run safely after interruptions.
session=requests.Session(); rows=[]
for i,r in metadata_df.iterrows():
    p=IMG/str(r['Manuscript'])/(str(r['FileName'])+'.jpg'); p.parent.mkdir(exist_ok=True)
    good=False
    if p.exists():
        try:
            with Image.open(p) as im: im.verify()
            good=True
        except Exception: p.unlink(missing_ok=True)
    if not good:
        url=f"https://bina.bulac.fr/iiif/2/{r['IIIF image ID']}/full/600,/0/default.jpg"
        for retry in range(3):
            try:
                res=session.get(url,timeout=45); res.raise_for_status()
                with Image.open(BytesIO(res.content)) as im: im.convert('RGB').save(p,quality=90)
                good=True; break
            except Exception as e:
                if retry==2: raise RuntimeError(f'Failed image {p}: {e}') from e
                time.sleep(2**retry)
    rows.append({'manuscript':str(r['Manuscript']),'filename':str(r['FileName']),'path':str(p)})
    if (i+1)%30==0: print('Images ready:',i+1,'/180')
images=pd.DataFrame(rows); images.to_csv(OUT/'image_manifest.csv',index=False)

# Classical 8x8x8 RGB histogram with L1 then L2 normalization.
def histogram(path):
    im=cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2RGB)
    h=cv2.calcHist([im],[0,1,2],None,[8,8,8],[0,256,0,256,0,256]).ravel()
    return h/(h.sum()+1e-10)
features={'Color Histogram':normalize(np.stack([histogram(p) for p in images.path]))}

# Heuristic writing-region bounding box based on smoothed ink-density profiles.
# This is not a validated text detector and can retain marginalia or omit text.
def writing_region(rgb):
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY); height,width=gray.shape
    mx,my=int(width*.05),int(height*.05)
    inner=gray[my:height-my,mx:width-mx]
    binary=cv2.adaptiveThreshold(inner,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,31,12)
    smooth=lambda a:np.convolve(a,np.ones(15)/15,mode='same')
    rd=smooth(np.mean(binary>0,axis=1)); cd=smooth(np.mean(binary>0,axis=0))
    rr=np.flatnonzero(rd>max(np.percentile(rd,65)*.45,.015))
    cc=np.flatnonzero(cd>max(np.percentile(cd,65)*.45,.015))
    if not len(rr) or not len(cc): return rgb
    return rgb[my+rr.min():my+rr.max()+1,mx+cc.min():mx+cc.max()+1]

def transform(path,mode):
    rgb=np.asarray(Image.open(path).convert('RGB'))
    if mode=='grayscale':
        rgb=cv2.cvtColor(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),cv2.COLOR_GRAY2RGB)
    elif mode=='center_crop':
        h,w=rgb.shape[:2]; rgb=rgb[int(.2*h):int(.8*h),int(.2*w):int(.8*w)]
    elif mode=='text_region': rgb=writing_region(rgb)
    return Image.fromarray(rgb)

model_name='facebook/dinov2-small'; device='cuda' if torch.cuda.is_available() else 'cpu'
print('Device:',device)
processor=AutoImageProcessor.from_pretrained(model_name)
model=AutoModel.from_pretrained(model_name).to(device).eval()
for mode,label in [('rgb','DINOv2 RGB'),('grayscale','DINOv2 Grayscale'),
                   ('center_crop','DINOv2 Center Crop'),('text_region','DINOv2 Text Region')]:
    embeddings=[]
    for i,p in enumerate(images.path):
        inputs=processor(images=transform(p,mode),return_tensors='pt')
        inputs={k:v.to(device) for k,v in inputs.items()}
        with torch.inference_mode(): out=model(**inputs)
        embeddings.append(out.last_hidden_state[:,0,:].cpu().numpy().ravel())
    features[label]=normalize(np.stack(embeddings))
    print('Completed:',label)

# Every image is a query; self-match excluded. MRR uses first relevant rank.
labels=images.manuscript.to_numpy(); all_queries=[]; summary=[]
for name,emb in features.items():
    sim=cosine_similarity(emb)
    for i in range(len(labels)):
        ranking=np.argsort(sim[i])[::-1]; ranking=ranking[ranking!=i]
        relevant=(labels[ranking]==labels[i]); first=np.flatnonzero(relevant)[0]+1
        all_queries.append({'method':name,'query_index':i,'manuscript':labels[i],
                            'filename':images.filename.iloc[i],
                            'precision_at_5':float(relevant[:5].mean()),'reciprocal_rank':1/first})
query_df=pd.DataFrame(all_queries)
for name,g in query_df.groupby('method',sort=False):
    summary.append({'Method':name,'Mean Precision@5':g.precision_at_5.mean(),'MRR':g.reciprocal_rank.mean()})
summary_df=pd.DataFrame(summary)
summary_df.to_csv(OUT/'method_comparison.csv',index=False)
query_df.to_csv(OUT/'per_query_results.csv',index=False)
(OUT/'experiment_config.json').write_text(json.dumps({'dataset':'RASAM','seed':SEED,
 'images':180,'manuscripts':18,'images_per_manuscript':10,'model':model_name,
 'metric':['Precision@5','MRR'],'self_match_excluded':True,
 'limitations':['pilot sample','adjacent pages possible','preprocessing explored on smaller pilot',
                'heuristic text region detection','no writer identity ground truth']},indent=2))
ax=summary_df.plot.bar(x='Method',y='Mean Precision@5',legend=False,figsize=(10,5))
ax.set_ylim(0,1); ax.set_ylabel('Mean Precision@5'); plt.xticks(rotation=20,ha='right'); plt.tight_layout()
plt.savefig(OUT/'method_comparison.png',dpi=180); plt.close()
print(summary_df.to_string(index=False)); print('Saved to',OUT.resolve())
