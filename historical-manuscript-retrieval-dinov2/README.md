# Self-Supervised Visual Representations for Historical Manuscript Retrieval

A reproducible pilot study comparing pretrained **DINOv2** (Vision Transformer) embeddings with a classical **colour histogram** baseline for *same-manuscript page retrieval* on the [RASAM dataset](https://github.com/calfa-co/rasam-dataset) of historical Arabic-script manuscripts.

**Short report:** [report/Manuscript_Retrieval_Pilot_Report.pdf](report/Manuscript_Retrieval_Pilot_Report.pdf)

## Research question

How do pretrained self-supervised visual features compare with simple colour features for retrieving pages from the same historical manuscript, and how sensitive are these features to image preprocessing?

## Data

- RASAM metadata: 547 images across 18 manuscript identifiers.
- Balanced pilot sample: 10 pages per manuscript, **180 images**, fixed random seed 42.
- Images downloaded from the BULAC IIIF server at 600 px width.

![Example manuscript pages](figures/manuscript_examples.png)

## Methods

| Component | Choice |
|---|---|
| Classical baseline | 8×8×8 RGB colour histogram (512 features), L1 then L2 normalised |
| Neural features | `facebook/dinov2-small`, CLS embedding (384 features), no fine-tuning, L2 normalised |
| Preprocessing variants (DINOv2) | original RGB, grayscale, fixed centre crop (20 % per side), heuristic text-region crop |
| Retrieval | cosine similarity; every image is a query against the other 179; self-match excluded |
| Metrics | Mean Precision@5, Mean Reciprocal Rank (MRR) |

## Results (180-image run)

| Method | Mean Precision@5 | MRR |
|---|---:|---:|
| Colour histogram | 0.6067 | 0.8512 |
| **DINOv2 RGB** | **0.8033** | **0.9563** |
| DINOv2 grayscale | 0.7522 | 0.9527 |
| DINOv2 centre crop | 0.7789 | 0.9293 |
| DINOv2 text region | 0.7133 | 0.8970 |

![Method comparison](figures/method_comparison.png)

DINOv2 on the original RGB images gave the best retrieval. All three preprocessing variants performed worse than the original RGB input.

## Limitations

This is a preliminary pilot, not a peer-reviewed study:
- One sample of 180 images, no held-out collection of unseen manuscripts and no confidence intervals.
- Preprocessing choices were explored on a smaller 30-image pilot.
- Pages from the same manuscript may be adjacent or visually similar; similarity may reflect layout, paper colour, digitisation conditions or decoration as well as handwriting.
- The text-region crop is a heuristic and was not validated on all pages.
- Results do **not** show writer identification or handwriting-style recognition.

## How to run

Google Colab (a GPU runtime is faster; CPU works but is slow):

```bash
pip install -r requirements.txt
python run_experiment.py
```

If `rasam_balanced_180_metadata.csv` is not present, the script rebuilds the same seeded sample from the RASAM metadata. It downloads and caches the images, extracts features, evaluates every image as a query, and writes results to `rasam_retrieval_output/results/`:
`method_comparison.csv`, `per_query_results.csv`, `experiment_config.json` and `method_comparison.png`.

## Next steps

Evaluate all 547 images; audit adjacent-page and near-duplicate effects; inspect retrieval failures; test background normalisation; estimate uncertainty with manuscript-level resampling; separate manuscript retrieval from writer/style recognition where annotations allow.

## Data source and credits

RASAM dataset by Calfa ([github.com/calfa-co/rasam-dataset](https://github.com/calfa-co/rasam-dataset)); manuscript images served by BULAC via IIIF. Please check the dataset's and BULAC's terms before reusing images.
