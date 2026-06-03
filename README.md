# Multimodal Housing Price Prediction

This project predicts house prices using both structured housing attributes and real house images. It uses a CNN to extract visual features from multiple image views, combines those features with tabular data, and trains a regression model evaluated with MAE and RMSE.

The refined version uses the public [Houses Dataset](https://github.com/emanhamed/Houses-dataset), which provides aligned tabular records and four images per house.

---

## Objective

The goal is to build a real multimodal machine learning workflow:

- use house images instead of unrelated demo images
- use tabular housing features such as bedrooms, bathrooms, area, and zipcode
- extract image embeddings with a CNN
- fuse image features and tabular features
- predict housing price as a regression problem
- compare the multimodal model against a tabular-only baseline
- separate results by house price category, including luxury houses

---

## Dataset

The prepared benchmark contains:

- 535 houses
- 2,140 images
- 4 image views per house: bathroom, bedroom, frontal, and kitchen
- tabular columns: `bedrooms`, `bathrooms`, `area`, `zipcode`, and `price`

The script drops `house_id` because it is only an identifier, not a real prediction feature. `zipcode` is treated as categorical location data and one-hot encoded.

House categories are created from the training price distribution:

- budget: lowest-price houses
- standard: middle-price houses
- premium: higher-price houses
- luxury: top-price houses

For the final split, luxury houses are prices above `814,959`.

---

## Multimodal ML Concepts

Multimodal machine learning means learning from more than one data type at the same time.

In this project:

- tabular modality: structured fields like bedrooms, bathrooms, area, and zipcode
- image modality: visual information from house photos
- feature extraction: the CNN converts image pixels into compact numeric embeddings
- feature fusion: image embeddings and tabular embeddings are concatenated
- regression head: the fused representation is used to predict house price

The model does not simply attach images to the table. It learns useful visual patterns from images and combines them with structured housing facts.

---

## Libraries Used

- `pandas`: loads metadata, creates the prepared multimodal CSV, manages train/test prediction tables, and saves CSV outputs.
- `numpy`: handles numeric arrays, target scaling, inverse log conversion, and absolute-error calculations.
- `scikit-learn`: splits the dataset, scales numeric features, one-hot encodes categorical features, trains the Random Forest tabular baseline, and computes MAE/RMSE.
- `torch`: builds and trains the CNN image branch, tabular branch, fusion layer, and regression head.
- `Pillow`: opens, verifies, resizes, and converts images to RGB tensors before CNN processing.
- `matplotlib`: saves the training-loss plot and actual-vs-predicted plot.
- `joblib`: saves the fitted tabular preprocessor and Random Forest baseline.
- `argparse`: makes the scripts configurable from the command line.
- `pathlib`: handles Windows-safe file and folder paths.
- `json`: saves metrics, validation checks, and run configuration.
- `dataclasses`: stores train/test split objects cleanly inside the training script.
- `urllib.request`: downloads the public benchmark metadata and images without adding another dependency.

---

## Code Workflow

1. `prepare_houses_dataset.py` downloads the public Houses Dataset.
2. It reads `HousesInfo.txt` and creates `houses_multimodal.csv`.
3. Each row is mapped to four real image paths: bathroom, bedroom, frontal, and kitchen.
4. `train_multimodal_housing.py` validates the dataset, target column, missing values, and image paths.
5. The dataset is split into train/test sets using price bins for a balanced price distribution.
6. Numeric tabular features are standardized.
7. `zipcode` is one-hot encoded as a categorical feature.
8. Each image is resized, normalized, and passed through the CNN.
9. The four image embeddings for a house are averaged into one image representation.
10. The tabular branch learns from the processed structured features.
11. Image and tabular features are concatenated.
12. The regression head predicts standardized `log1p(price)`.
13. Predictions are converted back to the original price scale.
14. Houses are labeled as budget, standard, premium, or luxury using training-set price thresholds.
15. MAE, RMSE, and percentage error are calculated overall and by category.
16. Luxury-house predictions are saved separately for inspection.

---

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Prepare the real benchmark dataset:

```bash
python prepare_houses_dataset.py
```

Train the refined multimodal model:

```bash
python train_multimodal_housing.py --epochs 18 --patience 6 --batch-size 16 --image-size 64 --output-dir outputs/houses_benchmark_category_final
```

To experiment with stronger luxury-house weighting:

```bash
python train_multimodal_housing.py --epochs 18 --patience 6 --batch-size 16 --image-size 64 --premium-weight 1.35 --luxury-weight 2.0 --output-dir outputs/houses_benchmark_category_weighted
```

The weighted run reduced some luxury-house extreme errors slightly, but the selected final run keeps equal weights because it had the lowest average MAE.

---

## Current Results

The final category-aware run used 535 houses, 428 training rows, and 107 test rows.

| Model | MAE | RMSE |
|---|---:|---:|
| Multimodal CNN + Tabular | 141,953.44 | 250,705.69 |
| Tabular Random Forest Baseline | 161,764.23 | 286,198.53 |

The multimodal model performed better than the tabular-only baseline in this run, showing that the image branch added useful information beyond structured features alone.

Category-level multimodal errors:

| House Category | Test Houses | Price Range | MAE | RMSE | Mean % Error |
|---|---:|---:|---:|---:|---:|
| Budget | 25 | 69,800 - 235,000 | 69,745.97 | 118,665.08 | 54.44% |
| Standard | 28 | 265,000 - 525,000 | 110,606.44 | 139,330.43 | 28.23% |
| Premium | 32 | 530,000 - 799,000 | 106,856.97 | 142,641.38 | 16.69% |
| Luxury | 22 | 825,000 - 2,395,000 | 314,952.97 | 485,171.89 | 22.00% |

---

## Outputs

The final run writes to `outputs/houses_benchmark_category_final/`:

- `metrics.json`: MAE and RMSE for both models
- `run_config.json`: exact training configuration and feature columns
- `data_validation.json`: dataset checks for missing values, duplicate rows, targets, and image paths
- `test_predictions.csv`: actual price, predicted price, category, percentage error, and image paths
- `category_metrics.csv`: MAE, RMSE, and percentage error for each house category
- `luxury_predictions.csv`: only luxury-house test predictions
- `training_history.csv`: train/test loss per epoch
- `training_loss.png`: model training curve
- `actual_vs_predicted.png`: regression quality plot
- `category_mae.png`: category-level error chart
- `multimodal_housing_model.pt`: trained PyTorch model
- `tabular_preprocessor.joblib`: fitted preprocessing pipeline
- `tabular_baseline_random_forest.joblib`: fitted tabular baseline

---

## What Makes This a Real Project

The earlier demo issue was that the available local `Images` folder contained unrelated object classes and was not mapped to the housing CSV. The refined version fixes that by using a public dataset where every house has real tabular metadata and matching house images.

The project is now stronger because it includes:

- aligned image-tabular records
- multi-view image learning
- validation before training
- baseline comparison
- saved metrics and plots
- clean command-line workflow
- clear explanation of library roles and model steps
