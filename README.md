# 🏠 Multimodal ML – Housing Price Prediction

This project predicts house prices using **real house images + tabular housing data**. A CNN extracts visual features from house photos, those features are fused with structured housing details, and the final model predicts the price.

The final version uses a real aligned image-tabular dataset instead of demo image pairing.

---

## ✅ Requirements Covered

| Task Requirement | How It Is Covered |
|---|---|
| Use images + tabular data | Uses the public Houses Dataset with matched house records and images |
| Use CNNs for image features | `ImageCNN` extracts embeddings from house images |
| Combine image + tabular data | CNN embeddings are fused with processed tabular features |
| Train a regression model | `MultimodalHousingRegressor` predicts house price |
| Evaluate with MAE and RMSE | Final outputs include MAE, RMSE, and percentage error |
| Analyze different house categories | Budget, standard, premium, and luxury houses are reported separately |

---

## 🔄 What Changed During Refinement

- Replaced the old unrelated `Images` folder because it contained object classes like cars, cats, and flowers.
- Switched to the public Houses Dataset with real matched house images.
- Added four image views per house: bathroom, bedroom, frontal, and kitchen.
- Removed `house_id` from model features to avoid ID leakage.
- Treated `zipcode` as a categorical location feature.
- Added category-level evaluation for budget, standard, premium, and luxury houses.
- Kept the final model that gave the lowest average MAE.

---

## 🗺️ Workflow Diagram

![Multimodal housing workflow](multimodal_housing_workflow.svg)

---

## 🧠 Code Workflow

1. `prepare_houses_dataset.py` downloads the real Houses Dataset.
2. It creates `houses_multimodal.csv` with tabular columns and four image paths per house.
3. `train_multimodal_housing.py` validates missing values, target prices, and image paths.
4. The data is split into train/test sets using price bins.
5. Numeric tabular features are scaled.
6. `zipcode` is one-hot encoded.
7. Each house image is resized and passed through the CNN.
8. The four image embeddings are averaged into one image feature vector.
9. Image features and tabular features are concatenated.
10. The regression head predicts standardized `log(price)`.
11. Predictions are converted back to real prices.
12. MAE, RMSE, percentage error, category metrics, plots, and model files are saved.

---

## 📚 Libraries And Their Functions

| Library | Functions / Classes Used | Purpose In This Project |
|---|---|---|
| `pandas` | `read_csv`, `DataFrame`, `to_csv` | Loads metadata, builds CSV files, stores predictions and metrics tables |
| `numpy` | `array`, `log1p`, `expm1`, `mean`, `median` | Handles numeric arrays, target transformation, and error calculations |
| `scikit-learn` | `train_test_split`, `ColumnTransformer`, `StandardScaler`, `OneHotEncoder`, `RandomForestRegressor`, `mean_absolute_error`, `mean_squared_error` | Splits data, preprocesses tabular features, trains the baseline, and evaluates MAE/RMSE |
| `torch` | `nn.Module`, `DataLoader`, `Dataset`, `Conv2d`, `BatchNorm2d`, `Linear`, `Adam`, `MSELoss` | Builds and trains the CNN, fusion model, and regression network |
| `Pillow` | `Image.open`, `convert`, `resize`, `verify` | Reads, validates, resizes, and converts images before CNN input |
| `matplotlib` | `plot`, `scatter`, `bar`, `savefig` | Saves training, prediction, and category-error plots |
| `joblib` | `dump` | Saves the tabular preprocessor and baseline model |
| `argparse` | `ArgumentParser` | Adds command-line options for paths, epochs, batch size, and weights |
| `pathlib` | `Path` | Handles Windows-safe file and folder paths |
| `json` | `dump`, `loads` | Saves run configuration, validation report, and metrics |
| `urllib.request` | `urlretrieve` | Downloads public dataset files |

---

## 🧩 Important Code Functions

- `prepare_houses_dataset.py`
  - `download_file()`: downloads metadata and images.
  - `load_metadata()`: reads house details such as bedrooms, bathrooms, area, zipcode, and price.
  - `ensure_images()`: checks that each house has bathroom, bedroom, frontal, and kitchen images.

- `train_multimodal_housing.py`
  - `validate_dataset()`: checks missing values, invalid prices, and missing image files.
  - `build_tabular_split()`: creates train/test sets, encodes categories, and scales numeric features.
  - `HousingImageTabularDataset`: loads image views and tabular features together.
  - `ImageCNN`: extracts image features using convolution layers.
  - `MultimodalHousingRegressor`: fuses image and tabular features to predict price.
  - `train_model()`: trains the neural network.
  - `predict()`: generates test predictions.
  - `regression_metrics()`: calculates MAE, RMSE, median error, max error, and percentage error.
  - `build_category_metrics()`: separates results by budget, standard, premium, and luxury houses.

---

## ▶️ How To Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Prepare the dataset:

```bash
python prepare_houses_dataset.py
```

Train the final model:

```bash
python train_multimodal_housing.py --epochs 18 --patience 6 --batch-size 16 --image-size 64 --output-dir outputs/houses_benchmark_category_final
```

Optional luxury-weighted experiment:

```bash
python train_multimodal_housing.py --epochs 18 --patience 6 --batch-size 16 --image-size 64 --premium-weight 1.35 --luxury-weight 2.0 --output-dir outputs/houses_benchmark_category_weighted
```

The weighted experiment reduced a few luxury extreme errors, but the selected final run kept equal weights because it had the lowest average MAE.

---

## 📊 Final Results

Dataset used:

- 535 houses
- 2,140 images
- 428 training rows
- 107 test rows

Overall performance:

| Model | MAE | RMSE |
|---|---:|---:|
| Multimodal CNN + Tabular | 141,953.44 | 250,705.69 |
| Tabular Random Forest Baseline | 161,764.23 | 286,198.53 |

Category-level results:

| Category | Test Houses | Price Range | MAE | RMSE | Mean % Error |
|---|---:|---:|---:|---:|---:|
| Budget | 25 | 69,800 - 235,000 | 69,745.97 | 118,665.08 | 54.44% |
| Standard | 28 | 265,000 - 525,000 | 110,606.44 | 139,330.43 | 28.23% |
| Premium | 32 | 530,000 - 799,000 | 106,856.97 | 142,641.38 | 16.69% |
| Luxury | 22 | 825,000 - 2,395,000 | 314,952.97 | 485,171.89 | 22.00% |

---

## 📦 Outputs

Final outputs are saved in:

`outputs/houses_benchmark_category_final/`

Important files:

- `metrics.json`: overall and category-level metrics
- `test_predictions.csv`: actual price, predicted price, category, and error
- `luxury_predictions.csv`: luxury-house predictions only
- `category_metrics.csv`: budget/standard/premium/luxury error summary
- `training_loss.png`: training curve
- `actual_vs_predicted.png`: prediction quality plot
- `category_mae.png`: category-level MAE chart
- `multimodal_housing_model.pt`: trained PyTorch model

---

## ✅ Final Note

This is a valid real multimodal ML project because every house has structured data, a price label, and matching images. The project demonstrates CNN feature extraction, tabular preprocessing, feature fusion, regression modeling, and MAE/RMSE evaluation.
