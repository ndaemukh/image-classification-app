# Image Classification App

## Problem

Classify waste images into cardboard, glass, metal, paper, plastic, and trash classes with a split-aware local model that also explains its mistakes.

## Data

The primary path uses the curated TrashNet subset bootstrapped into:

```text
data/raw/waste/
  train/<class_name>/*.jpg
  validation/<class_name>/*.jpg
  test/<class_name>/*.jpg
```

Run `python scripts/bootstrap_open_data.py --overwrite` from the repo root to populate the folders with fixed `48/12/12` per-class splits. If the dataset is absent, the project falls back to generated image-stat samples.

## Run

```powershell
pip install -r requirements.txt
$env:PYTHONPATH="src"
python -m image_classification.cli all
python app.py
```

## Results

- Current curated TrashNet run: `accuracy = 0.569`, `f1_macro = 0.571`, `balanced_accuracy = 0.569`.
- Optional transfer backend on this machine: `accuracy = 0.625`, `f1_macro = 0.626`, `backend = torchvision_resnet18_embeddings`, which clears the promotion threshold over the local-first run.
- Uses the provided `train/validation/test` split for model selection and final evaluation instead of a random split.
- Uses image-space training augmentation plus handcrafted visual features, then compares extra-trees, calibrated linear SVC, random forest, and histogram gradient boosting by validation `f1_macro`.
- Produces confusion matrix, per-class metrics, support deltas, top confusion pairs, nearest-exemplar diagnostics, feature importance, and a misclassification review gallery.

## Limitations

- The current local-first path materially improved the prior honest baseline, but the best optional ceiling on this machine now comes from the separate transfer backend.
- Set `IMAGE_CLASSIFICATION_USE_TENSORFLOW=1` to enable the optional transfer-learning path. When TensorFlow cannot initialize on the current CPU, the project now falls back automatically to a torchvision embedding backend and still writes separate optional artifacts.
- The default portfolio evidence remains the lightweight handcrafted-feature path. Optional transfer artifacts are stored separately and are only promoted if they beat the local-first result by at least `+0.05 f1_macro`.

## Demo Asset

![Image Classification App demo asset](data/research/demo-card.svg)
