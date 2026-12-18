# Weather Image Recognition: classical methods vs. ResNet18 fine-tuning

Code for the final project of BIL/YAP 470 Machine Learning (TOBB ETÜ, Fall 2026).
Author: Elif Sema Küçük (231101056).

## What is here

| File | Content |
|---|---|
| `weather_classification.ipynb` | The whole project in one notebook: data, embeddings, the split, every method, figures, clustering and the final test evaluation |
| `results.zip` | Outputs of the run used in the report (tables as CSV, figures, split indices, `summary.json`) |

## Data

Kaggle *Weather Image Recognition* (`jehanbhathena/weather-dataset`, CC0), 6862 photographs in 11 classes
(dew, fogsmog, frost, glaze, hail, lightning, rain, rainbow, rime, sandstorm, snow).
The notebook downloads it with `kagglehub`; no images are stored in this repository.

## How to reproduce

1. Open the notebook in Google Colab and choose `Runtime > Change runtime type > T4 GPU`.
2. `Runtime > Run all` (about 15 minutes). All outputs are written to `results/`.

Every random step uses `SEED = 470`. The split is stratified 70/10/20 (4803/686/1373) and its indices are saved in
`results/split_indices.json`. Model and hyperparameter choices use the validation split only; the test split is
scored once, in the last section. Fine-tuning on a GPU can differ in the third decimal between runs or GPU types.

## Where each result in the report comes from

| Report | Notebook section |
|---|---|
| Hyperparameter searches | 3 (classical), 5 (MLP) |
| Comparison table (validation) | 4-7 |
| Per-class F1, confusion matrix | 7 |
| Clustering | 8 |
| Test results | 9 |
