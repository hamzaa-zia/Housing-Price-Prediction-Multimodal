from __future__ import annotations

import argparse
import csv
import urllib.request
from pathlib import Path

import pandas as pd


BASE_RAW_URL = (
    "https://raw.githubusercontent.com/emanhamed/Houses-dataset/master/"
    "Houses%20Dataset"
)
IMAGE_TYPES = ["bathroom", "bedroom", "frontal", "kitchen"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Download and prepare the public Houses Dataset as an aligned "
            "image + tabular housing-price CSV."
        )
    )
    parser.add_argument(
        "--output-dir",
        default="data/houses_benchmark",
        help="Folder where metadata, images, and prepared CSV will be stored.",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Optional limit for quick experimentation. Omit for the full dataset.",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Build the prepared CSV from already downloaded files.",
    )
    return parser.parse_args()


def download_file(url: str, output_path: Path, quiet: bool = False) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() and output_path.stat().st_size > 0:
        return
    if not quiet:
        print(f"Downloading {output_path.name}")
    urllib.request.urlretrieve(url, output_path)


def download_metadata(output_dir: Path) -> Path:
    metadata_path = output_dir / "HousesInfo.txt"
    download_file(f"{BASE_RAW_URL}/HousesInfo.txt", metadata_path)
    return metadata_path


def load_metadata(metadata_path: Path, max_rows: int | None) -> pd.DataFrame:
    rows: list[dict] = []
    with metadata_path.open("r", encoding="utf-8") as file:
        reader = csv.reader(file, delimiter=" ")
        for house_id, values in enumerate(reader, start=1):
            values = [value for value in values if value]
            if len(values) != 5:
                continue
            bedrooms, bathrooms, area, zipcode, price = values
            rows.append(
                {
                    "house_id": house_id,
                    "bedrooms": int(bedrooms),
                    "bathrooms": float(bathrooms),
                    "area": int(area),
                    "zipcode": str(zipcode),
                    "price": int(price),
                }
            )
            if max_rows is not None and len(rows) >= max_rows:
                break
    return pd.DataFrame(rows)


def image_url(house_id: int, image_type: str) -> str:
    return f"{BASE_RAW_URL}/{house_id}_{image_type}.jpg"


def image_path(output_dir: Path, house_id: int, image_type: str) -> Path:
    return output_dir / "images" / f"{house_id}_{image_type}.jpg"


def ensure_images(frame: pd.DataFrame, output_dir: Path, skip_download: bool) -> pd.DataFrame:
    frame = frame.copy()
    total_images = len(frame) * len(IMAGE_TYPES)
    image_count = 0
    for image_type in IMAGE_TYPES:
        column = f"{image_type}_image"
        paths: list[str] = []
        for house_id in frame["house_id"]:
            image_count += 1
            path = image_path(output_dir, int(house_id), image_type)
            if not skip_download:
                download_file(image_url(int(house_id), image_type), path, quiet=True)
                if image_count == 1 or image_count % 50 == 0 or image_count == total_images:
                    print(f"Downloaded/checked {image_count}/{total_images} images")
            if not path.exists():
                raise FileNotFoundError(f"Missing image: {path}")
            paths.append(str(path.resolve()))
        frame[column] = paths
    return frame


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata_path = download_metadata(output_dir)
    frame = load_metadata(metadata_path, args.max_rows)
    frame = ensure_images(frame, output_dir, args.skip_download)

    prepared_path = output_dir / "houses_multimodal.csv"
    frame.to_csv(prepared_path, index=False)
    print(f"Prepared rows: {len(frame)}")
    print(f"Saved: {prepared_path.resolve()}")


if __name__ == "__main__":
    main()
