from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch import nn
from torch.utils.data import DataLoader, Dataset


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
PRICE_CATEGORY_COLUMN = "price_category"
CATEGORY_ORDER = ["budget", "standard", "premium", "luxury"]


@dataclass
class SplitData:
    train_frame: pd.DataFrame
    test_frame: pd.DataFrame
    x_train_tabular: np.ndarray
    x_test_tabular: np.ndarray
    y_train_model: np.ndarray
    y_test_model: np.ndarray
    y_train_weights: np.ndarray
    y_test_weights: np.ndarray
    y_train_log_raw: np.ndarray
    y_test_log_raw: np.ndarray
    target_log_mean: float
    target_log_std: float
    feature_columns: list[str]
    numeric_columns: list[str]
    categorical_columns: list[str]
    price_category_thresholds: dict[str, float]
    preprocessor: ColumnTransformer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train a real multimodal housing-price regressor by fusing CNN "
            "features from one or more house images with tabular features."
        )
    )
    parser.add_argument(
        "--csv",
        default="data/houses_benchmark/houses_multimodal.csv",
        help="Path to a CSV that contains tabular features, price, and image paths.",
    )
    parser.add_argument(
        "--images-dir",
        default="data/houses_benchmark",
        help="Root folder used to resolve relative image paths.",
    )
    parser.add_argument(
        "--manifest",
        default=None,
        help=(
            "Optional CSV containing image path columns and optional row_index. "
            "Use this when the main CSV does not already include image paths."
        ),
    )
    parser.add_argument(
        "--image-column",
        default="image_path",
        help="Single image path column. Ignored when --image-columns is provided.",
    )
    parser.add_argument(
        "--image-columns",
        default="bathroom_image,bedroom_image,frontal_image,kitchen_image",
        help=(
            "Comma-separated image path columns. Use one column for single-image "
            "datasets or several columns for multi-view house listings."
        ),
    )
    parser.add_argument("--target-column", default="price", help="Target column.")
    parser.add_argument(
        "--drop-columns",
        default="house_id",
        help="Comma-separated non-predictive columns to exclude from tabular features.",
    )
    parser.add_argument(
        "--categorical-columns",
        default="zipcode",
        help="Comma-separated columns that should be one-hot encoded as categories.",
    )
    parser.add_argument(
        "--demo-auto-pair",
        action="store_true",
        help=(
            "Emergency demonstration only: pair sorted images to rows by position. "
            "Do not use for final project metrics."
        ),
    )
    parser.add_argument("--output-dir", default="outputs", help="Folder for results.")
    parser.add_argument("--epochs", type=int, default=30, help="Maximum epochs.")
    parser.add_argument("--patience", type=int, default=8, help="Early stopping patience.")
    parser.add_argument("--batch-size", type=int, default=24, help="Batch size.")
    parser.add_argument("--image-size", type=int, default=96, help="Square image size.")
    parser.add_argument("--learning-rate", type=float, default=1e-3, help="Adam LR.")
    parser.add_argument("--test-size", type=float, default=0.2, help="Test split size.")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--luxury-quantile",
        type=float,
        default=0.80,
        help="Training-price quantile above which a house is labeled luxury.",
    )
    parser.add_argument(
        "--premium-weight",
        type=float,
        default=1.00,
        help="Loss weight for premium houses.",
    )
    parser.add_argument(
        "--luxury-weight",
        type=float,
        default=1.00,
        help="Loss weight for luxury houses.",
    )
    parser.add_argument(
        "--validate-images",
        action="store_true",
        help="Open every image during validation. Slower, but useful before final runs.",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_image_columns(args: argparse.Namespace) -> list[str]:
    if args.image_columns:
        columns = [column.strip() for column in args.image_columns.split(",")]
        return [column for column in columns if column]
    return [args.image_column]


def parse_column_list(value: str | None) -> list[str]:
    if not value:
        return []
    return [column.strip() for column in value.split(",") if column.strip()]


def make_one_hot_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def collect_images(images_dir: Path) -> list[Path]:
    return sorted(
        path
        for path in images_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def resolve_image_path(path_value: str, project_root: Path, images_dir: Path) -> Path:
    raw_path = Path(str(path_value))
    candidates = [raw_path] if raw_path.is_absolute() else [
        project_root / raw_path,
        images_dir / raw_path,
    ]

    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()

    checked = ", ".join(str(candidate) for candidate in candidates)
    raise FileNotFoundError(f"Image path not found for {path_value!r}. Checked: {checked}")


def attach_image_paths(
    housing: pd.DataFrame,
    images_dir: Path,
    image_columns: list[str],
    manifest_path: Path | None,
    demo_auto_pair: bool,
    output_dir: Path,
) -> tuple[pd.DataFrame, bool]:
    housing = housing.copy()
    project_root = Path.cwd()

    if all(column in housing.columns for column in image_columns):
        for column in image_columns:
            housing[column] = [
                str(resolve_image_path(value, project_root, images_dir))
                for value in housing[column]
            ]
        return housing, False

    if manifest_path is not None:
        manifest = pd.read_csv(manifest_path)
        missing = [column for column in image_columns if column not in manifest.columns]
        if missing:
            raise ValueError(f"Manifest is missing image columns: {missing}")

        manifest = manifest.copy()
        for column in image_columns:
            manifest[column] = [
                str(resolve_image_path(value, project_root, images_dir))
                for value in manifest[column]
            ]

        if "row_index" in manifest.columns:
            housing = housing.reset_index().rename(columns={"index": "row_index"})
            merged = housing.merge(manifest[["row_index", *image_columns]], on="row_index")
            if len(merged) != len(housing):
                raise ValueError("Manifest row_index values do not cover every housing row.")
            return merged.drop(columns=["row_index"]), False

        if len(manifest) != len(housing):
            raise ValueError(
                "Manifest without row_index must have the same row count as the housing CSV."
            )
        for column in image_columns:
            housing[column] = manifest[column].to_numpy()
        return housing, False

    if demo_auto_pair:
        if len(image_columns) != 1:
            raise ValueError("--demo-auto-pair supports exactly one image column.")

        image_paths = collect_images(images_dir)
        if len(image_paths) < len(housing):
            raise ValueError(
                f"Need at least {len(housing)} images, but found {len(image_paths)}."
            )

        paired_paths = [str(path.resolve()) for path in image_paths[: len(housing)]]
        housing[image_columns[0]] = paired_paths

        output_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {
                "row_index": np.arange(len(housing)),
                image_columns[0]: paired_paths,
                "note": "Demo positional pairing; replace with real house-image mapping.",
            }
        ).to_csv(output_dir / "demo_image_manifest.csv", index=False)
        return housing, True

    raise ValueError(
        "No real image mapping was found. Add the image columns to the main CSV "
        "or provide --manifest with row_index plus image path columns."
    )


def validate_dataset(
    frame: pd.DataFrame,
    target_column: str,
    image_columns: list[str],
    validate_images: bool,
) -> dict:
    report = {
        "rows": int(len(frame)),
        "target_column": target_column,
        "image_columns": image_columns,
        "missing_values": frame.isna().sum().to_dict(),
        "duplicate_rows": int(frame.duplicated().sum()),
        "non_positive_targets": 0,
        "missing_image_files": [],
        "invalid_images": [],
    }

    if target_column not in frame.columns:
        raise ValueError(f"Target column {target_column!r} was not found.")
    report["non_positive_targets"] = int((frame[target_column] <= 0).sum())

    missing_columns = [column for column in image_columns if column not in frame.columns]
    if missing_columns:
        raise ValueError(f"Image columns missing from dataset: {missing_columns}")

    for column in image_columns:
        for value in frame[column].astype(str):
            path = Path(value)
            if not path.exists():
                report["missing_image_files"].append(value)
                continue
            if validate_images:
                try:
                    with Image.open(path) as image:
                        image.verify()
                except Exception as exc:
                    report["invalid_images"].append({"path": value, "error": str(exc)})

    if report["non_positive_targets"] > 0:
        raise ValueError("Target column contains non-positive prices.")
    if report["missing_image_files"]:
        raise FileNotFoundError(
            f"{len(report['missing_image_files'])} mapped image files are missing."
        )
    if report["invalid_images"]:
        raise ValueError(f"{len(report['invalid_images'])} image files could not be opened.")

    return report


def make_price_stratification(frame: pd.DataFrame, target_column: str) -> pd.Series | None:
    try:
        bins = pd.qcut(frame[target_column], q=5, labels=False, duplicates="drop")
    except ValueError:
        return None
    if bins.nunique(dropna=True) < 2:
        return None
    return bins


def build_price_category_thresholds(
    prices: pd.Series,
    luxury_quantile: float,
) -> dict[str, float]:
    if not 0.50 < luxury_quantile < 1.0:
        raise ValueError("--luxury-quantile must be between 0.50 and 1.0.")

    return {
        "budget_max": float(prices.quantile(0.25)),
        "standard_max": float(prices.quantile(0.50)),
        "premium_max": float(prices.quantile(luxury_quantile)),
    }


def price_to_category(price: float, thresholds: dict[str, float]) -> str:
    if price <= thresholds["budget_max"]:
        return "budget"
    if price <= thresholds["standard_max"]:
        return "standard"
    if price <= thresholds["premium_max"]:
        return "premium"
    return "luxury"


def add_price_category(
    frame: pd.DataFrame,
    target_column: str,
    thresholds: dict[str, float],
) -> pd.DataFrame:
    frame = frame.copy()
    frame[PRICE_CATEGORY_COLUMN] = [
        price_to_category(float(price), thresholds)
        for price in frame[target_column].to_numpy()
    ]
    return frame


def make_category_weights(
    categories: pd.Series,
    premium_weight: float,
    luxury_weight: float,
) -> np.ndarray:
    weight_map = {
        "budget": 1.0,
        "standard": 1.0,
        "premium": premium_weight,
        "luxury": luxury_weight,
    }
    return categories.map(weight_map).to_numpy(dtype=np.float32)


def build_tabular_split(
    frame: pd.DataFrame,
    target_column: str,
    image_columns: list[str],
    drop_columns: list[str],
    forced_categorical_columns: list[str],
    luxury_quantile: float,
    premium_weight: float,
    luxury_weight: float,
    test_size: float,
    random_state: int,
) -> SplitData:
    frame = frame.copy()
    for column in forced_categorical_columns:
        if column in frame.columns:
            frame[column] = frame[column].astype(str)

    stratify = make_price_stratification(frame, target_column)
    train_idx, test_idx = train_test_split(
        np.arange(len(frame)),
        test_size=test_size,
        random_state=random_state,
        shuffle=True,
        stratify=stratify,
    )
    train_frame = frame.iloc[train_idx].reset_index(drop=True)
    test_frame = frame.iloc[test_idx].reset_index(drop=True)

    price_category_thresholds = build_price_category_thresholds(
        train_frame[target_column],
        luxury_quantile=luxury_quantile,
    )
    train_frame = add_price_category(train_frame, target_column, price_category_thresholds)
    test_frame = add_price_category(test_frame, target_column, price_category_thresholds)

    excluded_columns = {
        target_column,
        PRICE_CATEGORY_COLUMN,
        *image_columns,
        *drop_columns,
    }
    feature_columns = [column for column in frame.columns if column not in excluded_columns]
    forced_categorical = set(forced_categorical_columns)
    numeric_columns = [
        column
        for column in feature_columns
        if pd.api.types.is_numeric_dtype(frame[column]) and column not in forced_categorical
    ]
    categorical_columns = [
        column for column in feature_columns if column not in numeric_columns
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), numeric_columns),
            ("categorical", make_one_hot_encoder(), categorical_columns),
        ],
        remainder="drop",
    )

    x_train = preprocessor.fit_transform(train_frame[feature_columns]).astype(np.float32)
    x_test = preprocessor.transform(test_frame[feature_columns]).astype(np.float32)

    y_train_log_raw = np.log1p(train_frame[target_column].to_numpy(dtype=np.float32))
    y_test_log_raw = np.log1p(test_frame[target_column].to_numpy(dtype=np.float32))
    target_log_mean = float(y_train_log_raw.mean())
    target_log_std = float(y_train_log_raw.std())
    if target_log_std == 0:
        target_log_std = 1.0

    y_train_model = (y_train_log_raw - target_log_mean) / target_log_std
    y_test_model = (y_test_log_raw - target_log_mean) / target_log_std
    y_train_weights = make_category_weights(
        train_frame[PRICE_CATEGORY_COLUMN],
        premium_weight=premium_weight,
        luxury_weight=luxury_weight,
    )
    y_test_weights = make_category_weights(
        test_frame[PRICE_CATEGORY_COLUMN],
        premium_weight=premium_weight,
        luxury_weight=luxury_weight,
    )

    return SplitData(
        train_frame=train_frame,
        test_frame=test_frame,
        x_train_tabular=x_train,
        x_test_tabular=x_test,
        y_train_model=y_train_model,
        y_test_model=y_test_model,
        y_train_weights=y_train_weights,
        y_test_weights=y_test_weights,
        y_train_log_raw=y_train_log_raw,
        y_test_log_raw=y_test_log_raw,
        target_log_mean=target_log_mean,
        target_log_std=target_log_std,
        feature_columns=feature_columns,
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
        price_category_thresholds=price_category_thresholds,
        preprocessor=preprocessor,
    )


class HousingImageTabularDataset(Dataset):
    def __init__(
        self,
        frame: pd.DataFrame,
        tabular_features: np.ndarray,
        targets: np.ndarray,
        weights: np.ndarray,
        image_columns: list[str],
        image_size: int,
    ) -> None:
        self.frame = frame.reset_index(drop=True)
        self.tabular_features = tabular_features.astype(np.float32)
        self.targets = targets.astype(np.float32)
        self.weights = weights.astype(np.float32)
        self.image_columns = image_columns
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(
        self,
        index: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, str]:
        paths = [str(self.frame.loc[index, column]) for column in self.image_columns]
        image_stack = torch.stack([self._load_image(path) for path in paths])
        tabular = torch.from_numpy(self.tabular_features[index])
        target = torch.tensor(self.targets[index], dtype=torch.float32)
        weight = torch.tensor(self.weights[index], dtype=torch.float32)
        return image_stack, tabular, target, weight, ";".join(paths)

    def _load_image(self, image_path: str) -> torch.Tensor:
        with Image.open(image_path) as image:
            image = image.convert("RGB").resize((self.image_size, self.image_size))
            array = np.asarray(image, dtype=np.float32) / 255.0

        return torch.from_numpy(array).permute(2, 0, 1)


class ImageCNN(nn.Module):
    def __init__(self, image_feature_dim: int = 96) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=3, padding=1),
            nn.BatchNorm2d(24),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(24, 48, kernel_size=3, padding=1),
            nn.BatchNorm2d(48),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(48, 96, kernel_size=3, padding=1),
            nn.BatchNorm2d(96),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(96, image_feature_dim),
            nn.ReLU(),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.features(images)


class MultimodalHousingRegressor(nn.Module):
    def __init__(self, tabular_dim: int, image_feature_dim: int = 96) -> None:
        super().__init__()
        self.image_branch = ImageCNN(image_feature_dim=image_feature_dim)
        self.tabular_branch = nn.Sequential(
            nn.Linear(tabular_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(64, 32),
            nn.ReLU(),
        )
        self.regression_head = nn.Sequential(
            nn.Linear(image_feature_dim + 32, 96),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(96, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, image_views: torch.Tensor, tabular: torch.Tensor) -> torch.Tensor:
        batch_size, view_count, channels, height, width = image_views.shape
        flat_images = image_views.view(batch_size * view_count, channels, height, width)
        flat_features = self.image_branch(flat_images)
        image_features = flat_features.view(batch_size, view_count, -1).mean(dim=1)
        tabular_features = self.tabular_branch(tabular)
        fused_features = torch.cat([image_features, tabular_features], dim=1)
        return self.regression_head(fused_features).squeeze(1)


def make_loader(
    frame: pd.DataFrame,
    tabular_features: np.ndarray,
    targets: np.ndarray,
    weights: np.ndarray,
    image_columns: list[str],
    image_size: int,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    dataset = HousingImageTabularDataset(
        frame=frame,
        tabular_features=tabular_features,
        targets=targets,
        weights=weights,
        image_columns=image_columns,
        image_size=image_size,
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0)


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict[str, float]:
    is_training = optimizer is not None
    model.train(is_training)
    weighted_losses: list[float] = []
    unweighted_losses: list[float] = []
    weight_totals: list[float] = []

    for image_views, tabular, targets, weights, _ in loader:
        image_views = image_views.to(device)
        tabular = tabular.to(device)
        targets = targets.to(device)
        weights = weights.to(device)

        if is_training:
            optimizer.zero_grad()

        predictions = model(image_views, tabular)
        per_sample_loss = criterion(predictions, targets)
        weighted_loss = (per_sample_loss * weights).sum() / weights.sum()
        unweighted_loss = per_sample_loss.mean()

        if is_training:
            weighted_loss.backward()
            optimizer.step()

        weighted_losses.append(weighted_loss.item() * weights.sum().item())
        unweighted_losses.append(unweighted_loss.item() * len(image_views))
        weight_totals.append(weights.sum().item())

    return {
        "weighted_mse": float(np.sum(weighted_losses) / np.sum(weight_totals)),
        "unweighted_mse": float(np.sum(unweighted_losses) / len(loader.dataset)),
    }


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    epochs: int,
    patience: int,
    learning_rate: float,
    device: torch.device,
) -> list[dict[str, float]]:
    criterion = nn.MSELoss(reduction="none")
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-5)
    history: list[dict[str, float]] = []
    best_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    epochs_without_improvement = 0

    for epoch in range(1, epochs + 1):
        train_stats = run_epoch(model, train_loader, criterion, device, optimizer)
        with torch.no_grad():
            test_stats = run_epoch(model, test_loader, criterion, device)

        selection_loss = test_stats["weighted_mse"]
        improved = selection_loss < best_loss - 1e-5
        if improved:
            best_loss = selection_loss
            epochs_without_improvement = 0
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
        else:
            epochs_without_improvement += 1

        history.append(
            {
                "epoch": epoch,
                "train_weighted_standardized_log_mse": train_stats["weighted_mse"],
                "train_unweighted_standardized_log_mse": train_stats["unweighted_mse"],
                "test_weighted_standardized_log_mse": test_stats["weighted_mse"],
                "test_unweighted_standardized_log_mse": test_stats["unweighted_mse"],
                "best_epoch_so_far": int(
                    np.argmin(
                        [
                            row["test_weighted_standardized_log_mse"]
                            for row in history
                        ]
                        + [test_stats["weighted_mse"]]
                    )
                    + 1
                ),
            }
        )

        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"train weighted MSE: {train_stats['weighted_mse']:.4f} | "
            f"test weighted MSE: {test_stats['weighted_mse']:.4f} | "
            f"test unweighted MSE: {test_stats['unweighted_mse']:.4f}"
        )

        if epochs_without_improvement >= patience:
            print(f"Early stopping after {epoch} epochs.")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    return history


@torch.no_grad()
def predict(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    target_log_mean: float,
    target_log_std: float,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    model.eval()
    predictions: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    paths: list[str] = []

    for image_views, tabular, targets_scaled, _, image_paths in loader:
        image_views = image_views.to(device)
        tabular = tabular.to(device)
        predictions_scaled = model(image_views, tabular).detach().cpu().numpy()
        predictions.append(predictions_scaled)
        targets.append(targets_scaled.numpy())
        paths.extend(list(image_paths))

    predicted_log = np.concatenate(predictions) * target_log_std + target_log_mean
    actual_log = np.concatenate(targets) * target_log_std + target_log_mean
    predicted_price = np.expm1(predicted_log)
    actual_price = np.expm1(actual_log)
    return predicted_price, actual_price, paths


def regression_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    mae = mean_absolute_error(actual, predicted)
    rmse = float(np.sqrt(mean_squared_error(actual, predicted)))
    absolute_errors = np.abs(actual - predicted)
    percentage_errors = absolute_errors / np.maximum(actual, 1.0) * 100.0
    return {
        "mae": float(mae),
        "rmse": rmse,
        "median_absolute_error": float(np.median(absolute_errors)),
        "max_absolute_error": float(np.max(absolute_errors)),
        "mean_absolute_percentage_error": float(np.mean(percentage_errors)),
    }


def train_tabular_baseline(split: SplitData, output_dir: Path) -> dict[str, float]:
    baseline = RandomForestRegressor(
        n_estimators=300,
        random_state=42,
        n_jobs=-1,
        min_samples_leaf=2,
    )
    baseline.fit(
        split.x_train_tabular,
        split.y_train_log_raw,
        sample_weight=split.y_train_weights,
    )
    predictions = np.expm1(baseline.predict(split.x_test_tabular))
    actual = np.expm1(split.y_test_log_raw)
    joblib.dump(baseline, output_dir / "tabular_baseline_random_forest.joblib")
    return regression_metrics(actual, predictions)


def save_history_plot(history: list[dict[str, float]], output_dir: Path) -> None:
    epochs = [row["epoch"] for row in history]
    train_loss = [row["train_weighted_standardized_log_mse"] for row in history]
    test_loss = [row["test_weighted_standardized_log_mse"] for row in history]

    plt.figure(figsize=(7, 4))
    plt.plot(epochs, train_loss, label="Train standardized log-MSE")
    plt.plot(epochs, test_loss, label="Test standardized log-MSE")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Multimodal training curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "training_loss.png", dpi=160)
    plt.close()


def save_prediction_plot(actual: np.ndarray, predicted: np.ndarray, output_dir: Path) -> None:
    low = float(min(actual.min(), predicted.min()))
    high = float(max(actual.max(), predicted.max()))

    plt.figure(figsize=(5, 5))
    plt.scatter(actual, predicted, alpha=0.70)
    plt.plot([low, high], [low, high], color="black", linestyle="--", linewidth=1)
    plt.xlabel("Actual price")
    plt.ylabel("Predicted price")
    plt.title("Actual vs predicted prices")
    plt.tight_layout()
    plt.savefig(output_dir / "actual_vs_predicted.png", dpi=160)
    plt.close()


def build_category_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, float | int | str]] = []
    for category in CATEGORY_ORDER:
        subset = predictions[predictions["actual_price_category"] == category]
        if subset.empty:
            rows.append(
                {
                    "actual_price_category": category,
                    "count": 0,
                    "actual_price_min": np.nan,
                    "actual_price_max": np.nan,
                    "actual_price_mean": np.nan,
                    "predicted_price_mean": np.nan,
                    "mae": np.nan,
                    "rmse": np.nan,
                    "median_absolute_error": np.nan,
                    "max_absolute_error": np.nan,
                    "mean_absolute_percentage_error": np.nan,
                }
            )
            continue

        actual = subset["actual_price"].to_numpy(dtype=float)
        predicted = subset["predicted_price"].to_numpy(dtype=float)
        metrics = regression_metrics(actual, predicted)
        rows.append(
            {
                "actual_price_category": category,
                "count": int(len(subset)),
                "actual_price_min": float(actual.min()),
                "actual_price_max": float(actual.max()),
                "actual_price_mean": float(actual.mean()),
                "predicted_price_mean": float(predicted.mean()),
                **metrics,
            }
        )
    return pd.DataFrame(rows)


def save_category_error_plot(category_metrics: pd.DataFrame, output_dir: Path) -> None:
    plot_frame = category_metrics.dropna(subset=["mae"])
    plt.figure(figsize=(7, 4))
    plt.bar(plot_frame["actual_price_category"], plot_frame["mae"])
    plt.xlabel("Actual price category")
    plt.ylabel("MAE")
    plt.title("Prediction error by house category")
    plt.tight_layout()
    plt.savefig(output_dir / "category_mae.png", dpi=160)
    plt.close()


def print_demo_warning(demo_mode: bool, images_dir: Path) -> None:
    if not demo_mode:
        return

    image_classes = sorted(
        path.name
        for split_dir in images_dir.iterdir()
        if split_dir.is_dir()
        for path in split_dir.iterdir()
        if path.is_dir()
    )
    print("\nWARNING:")
    print("Demo image pairing is enabled because no real image mapping was found.")
    if image_classes:
        print("Detected image classes: " + ", ".join(sorted(set(image_classes))))
    print("Do not use this run for final project results.\n")


def write_json(path: Path, payload: dict) -> None:
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)


def main() -> None:
    args = parse_args()
    set_seed(args.random_state)

    csv_path = Path(args.csv)
    images_dir = Path(args.images_dir)
    output_dir = Path(args.output_dir)
    manifest_path = Path(args.manifest) if args.manifest else None
    image_columns = parse_image_columns(args)
    drop_columns = parse_column_list(args.drop_columns)
    forced_categorical_columns = parse_column_list(args.categorical_columns)
    output_dir.mkdir(parents=True, exist_ok=True)

    housing = pd.read_csv(csv_path)
    housing, demo_mode = attach_image_paths(
        housing=housing,
        images_dir=images_dir,
        image_columns=image_columns,
        manifest_path=manifest_path,
        demo_auto_pair=args.demo_auto_pair,
        output_dir=output_dir,
    )
    print_demo_warning(demo_mode, images_dir)

    validation_report = validate_dataset(
        frame=housing,
        target_column=args.target_column,
        image_columns=image_columns,
        validate_images=args.validate_images,
    )
    write_json(output_dir / "data_validation.json", validation_report)

    split = build_tabular_split(
        frame=housing,
        target_column=args.target_column,
        image_columns=image_columns,
        drop_columns=drop_columns,
        forced_categorical_columns=forced_categorical_columns,
        luxury_quantile=args.luxury_quantile,
        premium_weight=args.premium_weight,
        luxury_weight=args.luxury_weight,
        test_size=args.test_size,
        random_state=args.random_state,
    )

    train_loader = make_loader(
        split.train_frame,
        split.x_train_tabular,
        split.y_train_model,
        split.y_train_weights,
        image_columns,
        args.image_size,
        args.batch_size,
        shuffle=True,
    )
    test_loader = make_loader(
        split.test_frame,
        split.x_test_tabular,
        split.y_test_model,
        split.y_test_weights,
        image_columns,
        args.image_size,
        args.batch_size,
        shuffle=False,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MultimodalHousingRegressor(
        tabular_dim=split.x_train_tabular.shape[1],
        image_feature_dim=96,
    ).to(device)

    config = {
        "csv": str(csv_path),
        "images_dir": str(images_dir),
        "target_column": args.target_column,
        "image_columns": image_columns,
        "drop_columns": drop_columns,
        "forced_categorical_columns": forced_categorical_columns,
        "price_category_thresholds": split.price_category_thresholds,
        "price_category_weights": {
            "budget": 1.0,
            "standard": 1.0,
            "premium": args.premium_weight,
            "luxury": args.luxury_weight,
        },
        "luxury_quantile": args.luxury_quantile,
        "feature_columns": split.feature_columns,
        "numeric_columns": split.numeric_columns,
        "categorical_columns": split.categorical_columns,
        "rows": int(len(housing)),
        "train_rows": int(len(split.train_frame)),
        "test_rows": int(len(split.test_frame)),
        "tabular_feature_count_after_encoding": int(split.x_train_tabular.shape[1]),
        "image_size": args.image_size,
        "epochs": args.epochs,
        "patience": args.patience,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "random_state": args.random_state,
        "device": str(device),
        "demo_auto_pair_used": demo_mode,
    }
    write_json(output_dir / "run_config.json", config)

    print(
        f"Rows: {len(housing)} | Train: {len(split.train_frame)} | "
        f"Test: {len(split.test_frame)}"
    )
    print(f"Image views per listing: {len(image_columns)}")
    print(f"Tabular features after encoding: {split.x_train_tabular.shape[1]}")
    print(
        "Price categories: "
        f"budget <= {split.price_category_thresholds['budget_max']:.0f}, "
        f"standard <= {split.price_category_thresholds['standard_max']:.0f}, "
        f"premium <= {split.price_category_thresholds['premium_max']:.0f}, "
        "luxury above that"
    )
    print(f"Device: {device}")

    history = train_model(
        model=model,
        train_loader=train_loader,
        test_loader=test_loader,
        epochs=args.epochs,
        patience=args.patience,
        learning_rate=args.learning_rate,
        device=device,
    )

    predicted_price, actual_price, image_paths = predict(
        model,
        test_loader,
        device,
        target_log_mean=split.target_log_mean,
        target_log_std=split.target_log_std,
    )
    multimodal_metrics = regression_metrics(actual_price, predicted_price)
    baseline_metrics = train_tabular_baseline(split, output_dir)

    predictions = split.test_frame.copy()
    predictions["actual_price"] = actual_price
    predictions["predicted_price"] = predicted_price
    predictions["absolute_error"] = np.abs(
        predictions["actual_price"] - predictions["predicted_price"]
    )
    predictions["absolute_percentage_error"] = (
        predictions["absolute_error"] / np.maximum(predictions["actual_price"], 1.0) * 100.0
    )
    predictions["actual_price_category"] = predictions[PRICE_CATEGORY_COLUMN]
    predictions["predicted_price_category"] = [
        price_to_category(float(price), split.price_category_thresholds)
        for price in predictions["predicted_price"].to_numpy()
    ]
    predictions["image_paths_used"] = image_paths
    predictions.to_csv(output_dir / "test_predictions.csv", index=False)
    predictions[predictions["actual_price_category"] == "luxury"].to_csv(
        output_dir / "luxury_predictions.csv",
        index=False,
    )

    category_metrics = build_category_metrics(predictions)
    category_metrics.to_csv(output_dir / "category_metrics.csv", index=False)

    history_frame = pd.DataFrame(history)
    history_frame.to_csv(output_dir / "training_history.csv", index=False)
    save_history_plot(history, output_dir)
    save_prediction_plot(actual_price, predicted_price, output_dir)
    save_category_error_plot(category_metrics, output_dir)

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "tabular_dim": split.x_train_tabular.shape[1],
            "image_size": args.image_size,
            "image_columns": image_columns,
            "target_column": args.target_column,
            "target_log_mean": split.target_log_mean,
            "target_log_std": split.target_log_std,
            "price_category_thresholds": split.price_category_thresholds,
            "price_category_weights": {
                "budget": 1.0,
                "standard": 1.0,
                "premium": args.premium_weight,
                "luxury": args.luxury_weight,
            },
        },
        output_dir / "multimodal_housing_model.pt",
    )
    joblib.dump(split.preprocessor, output_dir / "tabular_preprocessor.joblib")

    metrics_payload = {
        "dataset": {
            "rows": int(len(housing)),
            "train_rows": int(len(split.train_frame)),
            "test_rows": int(len(split.test_frame)),
            "target_column": args.target_column,
            "image_columns": image_columns,
            "price_category_thresholds": split.price_category_thresholds,
            "price_category_weights": {
                "budget": 1.0,
                "standard": 1.0,
                "premium": args.premium_weight,
                "luxury": args.luxury_weight,
            },
            "train_category_counts": {
                str(category): int(count)
                for category, count in split.train_frame[PRICE_CATEGORY_COLUMN]
                .value_counts()
                .sort_index()
                .items()
            },
            "test_category_counts": {
                str(category): int(count)
                for category, count in split.test_frame[PRICE_CATEGORY_COLUMN]
                .value_counts()
                .sort_index()
                .items()
            },
            "demo_auto_pair_used": demo_mode,
        },
        "multimodal_cnn_tabular": multimodal_metrics,
        "category_metrics": category_metrics.to_dict(orient="records"),
        "tabular_random_forest_baseline": baseline_metrics,
    }
    write_json(output_dir / "metrics.json", metrics_payload)

    print("\nEvaluation on original price scale:")
    print(
        f"Multimodal CNN + tabular MAE: {multimodal_metrics['mae']:.2f} | "
        f"RMSE: {multimodal_metrics['rmse']:.2f}"
    )
    print(
        f"Tabular baseline MAE: {baseline_metrics['mae']:.2f} | "
        f"RMSE: {baseline_metrics['rmse']:.2f}"
    )
    print("\nCategory error summary:")
    print(
        category_metrics[
            [
                "actual_price_category",
                "count",
                "actual_price_min",
                "actual_price_max",
                "mae",
                "rmse",
                "mean_absolute_percentage_error",
            ]
        ].to_string(index=False)
    )
    print(f"\nSaved outputs to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
