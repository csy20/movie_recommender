"""Command-line entry point for interacting with the recommender."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from src.data_loader import load_datasets
from src.recommender import SVDRecommender


def detect_data_dir() -> Path:
    """Prefer the prepared MovieLens data if available."""
    movielens_dir = PACKAGE_ROOT / "data" / "movielens"
    return movielens_dir if movielens_dir.exists() else PACKAGE_ROOT / "data"


def detect_model_path(data_dir: Path) -> Path:
    """Match model path to the dataset so artifacts do not clash."""
    if "movielens" in data_dir.parts:
        return PACKAGE_ROOT / "models" / "recommender_movielens.pkl"
    return PACKAGE_ROOT / "models" / "recommender.pkl"


def detect_components(data_dir: Path) -> int:
    """Use more latent factors for the larger MovieLens dataset."""
    return 40 if "movielens" in data_dir.parts else 20


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Get movie recommendations from the trained model."
    )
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
        help="Path to a trained recommender (will be created if missing)",
    )
    parser.add_argument(
        "--components",
        type=int,
        default=default_components,
        help="Latent dimensions to use when training a new model",
    )
    parser.add_argument(
        "--retrain",
        action="store_true",
        help="Ignore any saved model and train a new one from data",
    )
    parser.add_argument(
        "--user-id",
        type=int,
        help="Existing userId from the dataset to recommend for",
    )
    parser.add_argument(
        "--liked",
        nargs="+",
        help="One or more movie titles you like (used for cold-start recommendations)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="How many recommendations to return",
    )
    parser.add_argument(
        "--include-seen",
        action="store_true",
        help="Allow movies the user has already rated to appear in the results",
    )
    args = parser.parse_args()
    # If the user overrides the data dir but leaves other flags untouched,
    # pick sensible defaults that align with that dataset.
    if args.model_path == default_model_path and args.data_dir != default_data_dir:
        args.model_path = detect_model_path(args.data_dir)
    if args.components == default_components and args.data_dir != default_data_dir:
        args.components = detect_components(args.data_dir)
    return args


def main() -> None:
    args = parse_args()
    movies, ratings = load_datasets(args.data_dir)

    model = get_or_train_model(
        model_path=args.model_path,
        ratings=ratings,
        components=args.components,
        retrain=args.retrain,
    )

    if args.user_id is None and not args.liked:
        print("Provide --user-id or --liked to get recommendations.")
        return

    try:
        if args.user_id is not None:
            recs = model.recommend_for_user(
                user_id=args.user_id,
                movies=movies,
                top_n=args.top_k,
                filter_seen=not args.include_seen,
            )
            print_header(f"Top picks for user {args.user_id}")
            print_recommendations(recs)
        if args.liked:
            recs, missing = model.recommend_from_titles(
                liked_titles=args.liked, movies=movies, top_n=args.top_k
            )
            title_list = ", ".join(args.liked)
            print_header(f"Because you liked: {title_list}")
            if missing:
                print(f"(Could not find: {', '.join(missing)})")
            print_recommendations(recs)
    except Exception as exc:  # noqa: BLE001
        print(f"Error generating recommendations: {exc}")
        sys.exit(1)


def get_or_train_model(
    model_path: Path,
    ratings: pd.DataFrame,
    components: int,
    retrain: bool,
) -> SVDRecommender:
    model_file = Path(model_path)
    if model_file.exists() and not retrain:
        try:
            return SVDRecommender.load(model_file)
        except Exception:  # noqa: BLE001
            print("Saved model could not be loaded. Training a new one...")

    model = SVDRecommender(n_components=components)
    model.fit(ratings)
    saved_path = model.save(model_file)
    print(f"Trained and saved model to {saved_path}")
    return model


def print_header(title: str) -> None:
    print("\n" + "=" * len(title))
    print(title)
    print("=" * len(title))


def print_recommendations(recs: pd.DataFrame) -> None:
    if recs.empty:
        print("No recommendations available.")
        return

    for row in recs.itertuples():
        print(
            f"{row.title} ({row.year}) — score {row.score:.2f} — genres: {row.genres}"
        )


if __name__ == "__main__":
    main()
