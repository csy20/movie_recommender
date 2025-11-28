"""Download and normalize the MovieLens \"latest small\" dataset."""
from __future__ import annotations

import argparse
import re
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Tuple

import pandas as pd

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PACKAGE_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "movielens"
MOVIELENS_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
ZIP_PATH = RAW_DIR / "ml-latest-small.zip"
EXTRACT_DIR = RAW_DIR / "ml-latest-small"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download and prepare the MovieLens latest-small dataset."
    )
    parser.add_argument(
        "--url",
        default=MOVIELENS_URL,
        help="URL for the MovieLens zip archive",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-download even if the archive already exists",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    zip_path = download_dataset(args.url, force=args.force)
    extract_dataset(zip_path)
    movies, ratings = load_raw_frames()
    movies_out, ratings_out = normalize_frames(movies, ratings)
    write_outputs(movies_out, ratings_out)

    print(
        f"Prepared MovieLens dataset -> {PROCESSED_DIR}\n"
        f"Movies: {len(movies_out):,} | Ratings: {len(ratings_out):,} "
        f"| Users: {ratings_out['userId'].nunique():,}"
    )


def download_dataset(url: str, force: bool = False) -> Path:
    if ZIP_PATH.exists() and not force:
        print(f"Using cached archive at {ZIP_PATH}")
        return ZIP_PATH

    print(f"Downloading MovieLens data from {url} ...")
    urllib.request.urlretrieve(url, ZIP_PATH)
    print(f"Saved archive to {ZIP_PATH}")
    return ZIP_PATH


def extract_dataset(zip_path: Path) -> None:
    if EXTRACT_DIR.exists():
        return
    print(f"Extracting to {EXTRACT_DIR} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(RAW_DIR)


def load_raw_frames() -> Tuple[pd.DataFrame, pd.DataFrame]:
    movies_path = EXTRACT_DIR / "movies.csv"
    ratings_path = EXTRACT_DIR / "ratings.csv"
    if not movies_path.exists() or not ratings_path.exists():
        raise FileNotFoundError(
            "MovieLens files not found. Did the archive extract correctly?"
        )

    movies = pd.read_csv(movies_path)
    ratings = pd.read_csv(ratings_path)
    return movies, ratings


def normalize_frames(
    movies: pd.DataFrame, ratings: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Match the repo's expected schema and add a parsed release year."""
    title_pattern = re.compile(r"^(?P<title>.*)\s+\((?P<year>\d{4})\)$")

    def split_title_year(title: str) -> Tuple[str, int]:
        match = title_pattern.match(title)
        if match:
            return match.group("title"), int(match.group("year"))
        return title, 0

    titles, years = zip(*(split_title_year(t) for t in movies["title"]))
    movies_out = pd.DataFrame(
        {
            "movieId": movies["movieId"].astype(int),
            "title": titles,
            "genres": movies["genres"],
            "year": years,
        }
    )

    ratings_out = ratings[["userId", "movieId", "rating"]].copy()
    ratings_out["userId"] = ratings_out["userId"].astype(int)
    ratings_out["movieId"] = ratings_out["movieId"].astype(int)
    ratings_out["rating"] = ratings_out["rating"].astype(float)
    return movies_out, ratings_out


def write_outputs(movies: pd.DataFrame, ratings: pd.DataFrame) -> None:
    movies.to_csv(PROCESSED_DIR / "movies.csv", index=False)
    ratings.to_csv(PROCESSED_DIR / "ratings.csv", index=False)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        print(f"Failed to prepare MovieLens data: {exc}", file=sys.stderr)
        sys.exit(1)
