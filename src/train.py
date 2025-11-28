"""Train the recommender model on the bundled sample dataset."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from src.data_loader import load_datasets
from src.recommender import SVDRecommender


def detect_data_dir() -> Path:
    movielens_dir = PACKAGE_ROOT / "data" / "movielens"
    return movielens_dir if movielens_dir.exists() else PACKAGE_ROOT / "data"


def detect_model_path(data_dir: Path) -> Path:
    if "movielens" in data_dir.parts:
        return PACKAGE_ROOT / "models" / "recommender_movielens.pkl"
    return PACKAGE_ROOT / "models" / "recommender.pkl"


def detect_components(data_dir: Path) -> int:
    return 40 if "movielens" in data_dir.parts else 20


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the movie recommender model.")
    default_data_dir = detect_data_dir()
    default_model_path = detect_model_path(default_data_dir)
    default_components = detect_components(default_data_dir)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=default_data_dir,
        help="Directory containing movies.csv and ratings.csv",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=default_model_path,
        help="Path where the trained model will be saved",
    )
    parser.add_argument(
        "--components",
        type=int,
        default=default_components,
        help="Number of latent factors for TruncatedSVD",
    )
    args = parser.parse_args()
    if args.model_path == default_model_path and args.data_dir != default_data_dir:
        args.model_path = detect_model_path(args.data_dir)
    if args.components == default_components and args.data_dir != default_data_dir:
        args.components = detect_components(args.data_dir)
    return args


def main() -> None:
    args = parse_args()
    movies, ratings = load_datasets(args.data_dir)

    model = SVDRecommender(n_components=args.components)
    model.fit(ratings)
    saved_path = model.save(args.model_path)

    print(
        f"Trained model with {model.num_users} users, {model.num_movies} movies, "
        f"{len(ratings)} ratings -> saved to {saved_path}"
    )


if __name__ == "__main__":
    main()
