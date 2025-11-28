"""Offline evaluation helpers for the recommender."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from src.data_loader import load_datasets
from src.recommender import SVDRecommender


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the recommender with RMSE and precision/recall@k."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PACKAGE_ROOT / "data",
        help="Directory with movies.csv and ratings.csv",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of ratings to reserve for testing",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Top-K cutoff for precision/recall",
    )
    parser.add_argument(
        "--components",
        type=int,
        default=20,
        help="Number of latent factors for SVD",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    movies, ratings = load_datasets(args.data_dir)

    train, test = train_test_split(ratings, test_size=args.test_size, random_state=42)
    model = SVDRecommender(n_components=args.components)
    model.fit(train)

    rmse = compute_rmse(model, test)
    precision, recall = compute_precision_recall_at_k(
        model, movies, train, test, k=args.top_k
    )

    print(
        f"RMSE: {rmse:.4f} | Precision@{args.top_k}: {precision:.4f} | "
        f"Recall@{args.top_k}: {recall:.4f}"
    )


def compute_rmse(model: SVDRecommender, test_ratings: pd.DataFrame) -> float:
    """Root mean squared error on explicit ratings."""
    preds = []
    truths = []
    for row in test_ratings.itertuples():
        try:
            user_idx = model.user_index[row.userId]
            movie_idx = model.movie_index[row.movieId]
        except KeyError:
            # Skip unseen users/items
            continue
        preds.append(model.score_matrix[user_idx, movie_idx])
        truths.append(row.rating)

    if not preds:
        return float("nan")
    preds = np.array(preds)
    truths = np.array(truths)
    return float(np.sqrt(np.mean((preds - truths) ** 2)))


def compute_precision_recall_at_k(
    model: SVDRecommender,
    movies: pd.DataFrame,
    train: pd.DataFrame,
    test: pd.DataFrame,
    k: int = 10,
    threshold: float = 4.0,
) -> Tuple[float, float]:
    """Compute precision and recall at K using held-out interactions."""
    user_test = test.groupby("userId")
    user_train_items = train.groupby("userId")["movieId"].apply(set).to_dict()

    precisions = []
    recalls = []
    for user_id, test_rows in user_test:
        if user_id not in model.user_index:
            continue
        relevant = set(test_rows.loc[test_rows["rating"] >= threshold, "movieId"])
        if not relevant:
            continue

        recs = model.recommend_for_user(
            user_id=user_id, movies=movies, top_n=k, filter_seen=True
        )
        recommended = set(recs["movieId"].tolist())

        # Ensure we don't accidentally include training items in relevance
        recommended -= user_train_items.get(user_id, set())

        hits = recommended & relevant
        precisions.append(len(hits) / max(len(recommended), 1))
        recalls.append(len(hits) / len(relevant))

    if not precisions:
        return float("nan"), float("nan")
    return float(np.mean(precisions)), float(np.mean(recalls))


if __name__ == "__main__":
    main()
