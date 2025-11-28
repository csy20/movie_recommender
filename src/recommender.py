"""Lightweight SVD-based recommender for the sample movie dataset."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Set, Tuple
import re

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
import joblib


@dataclass
class SVDRecommender:
    """Simple collaborative filtering model with a fallback for cold-start users.

    The model uses TruncatedSVD to learn latent factors on a user-item rating
    matrix and exposes helpers to recommend for an existing user ID or for a
    list of liked titles (cold-start).
    """

    n_components: int = 20
    random_state: int = 42
    min_score: float = 1.0
    max_score: float = 5.0

    # Learned attributes (populated after fitting)
    svd: TruncatedSVD | None = field(init=False, default=None)
    user_ids: List[int] = field(init=False, default_factory=list)
    movie_ids: List[int] = field(init=False, default_factory=list)
    user_index: Dict[int, int] = field(init=False, default_factory=dict)
    movie_index: Dict[int, int] = field(init=False, default_factory=dict)
    user_factors: np.ndarray | None = field(init=False, default=None)
    item_factors: np.ndarray | None = field(init=False, default=None)
    score_matrix: np.ndarray | None = field(init=False, default=None)
    global_mean: float = field(init=False, default=0.0)
    user_bias_vector: np.ndarray | None = field(init=False, default=None)
    movie_bias_vector: np.ndarray | None = field(init=False, default=None)
    user_history: Dict[int, Set[int]] = field(init=False, default_factory=dict)

    def fit(self, ratings: pd.DataFrame) -> "SVDRecommender":
        """Fit the recommender on a ratings dataframe with userId, movieId, rating."""
        rating_matrix = ratings.pivot_table(
            index="userId", columns="movieId", values="rating"
        )
        dense = rating_matrix.fillna(0.0)

        self.user_ids = dense.index.astype(int).tolist()
        self.movie_ids = dense.columns.astype(int).tolist()
        self.user_index = {uid: idx for idx, uid in enumerate(self.user_ids)}
        self.movie_index = {mid: idx for idx, mid in enumerate(self.movie_ids)}
        self.user_history = (
            ratings.groupby("userId")["movieId"].apply(set).to_dict()
        )

        n_users, n_movies = dense.shape
        n_components = min(self.n_components, max(2, min(n_users, n_movies) - 1))
        if n_components < 1:
            raise ValueError("Not enough data to fit the recommender.")

        self.global_mean = float(ratings["rating"].mean())
        user_bias = rating_matrix.mean(axis=1) - self.global_mean
        movie_bias = rating_matrix.mean(axis=0) - self.global_mean
        self.user_bias_vector = user_bias.reindex(self.user_ids).fillna(0.0).to_numpy()
        self.movie_bias_vector = (
            movie_bias.reindex(self.movie_ids).fillna(0.0).to_numpy()
        )

        self.svd = TruncatedSVD(
            n_components=n_components, random_state=self.random_state
        )
        self.user_factors = self.svd.fit_transform(dense)
        self.item_factors = self.svd.components_.T

        baseline = (
            self.global_mean
            + self.user_bias_vector[:, None]
            + self.movie_bias_vector[None, :]
        )
        reconstructed = self.user_factors.dot(self.item_factors.T)
        self.score_matrix = np.clip(baseline + reconstructed, self.min_score, self.max_score)
        return self

    @property
    def is_fitted(self) -> bool:
        return self.score_matrix is not None and self.item_factors is not None

    @property
    def num_users(self) -> int:
        return len(self.user_ids)

    @property
    def num_movies(self) -> int:
        return len(self.movie_ids)

    def recommend_for_user(
        self,
        user_id: int,
        movies: pd.DataFrame,
        top_n: int = 5,
        filter_seen: bool = True,
    ) -> pd.DataFrame:
        """Recommend movies for an existing user in the training data."""
        self._check_fitted()
        if user_id not in self.user_index:
            raise ValueError(f"User {user_id} not found in training data.")

        user_idx = self.user_index[user_id]
        scores = self.score_matrix[user_idx]
        exclude = self.user_history.get(user_id, set()) if filter_seen else set()
        return self._rank_items(scores, movies, exclude, top_n)

    def recommend_from_titles(
        self,
        liked_titles: Sequence[str],
        movies: pd.DataFrame,
        top_n: int = 5,
    ) -> Tuple[pd.DataFrame, List[str]]:
        """Recommend for a cold-start user based on liked titles."""
        self._check_fitted()
        resolved_ids, missing = self._resolve_titles(liked_titles, movies)
        if not resolved_ids:
            raise ValueError(
                "None of the provided titles were found in the catalog. "
                f"Missing: {', '.join(missing)}"
            )

        item_vectors = []
        for movie_id in resolved_ids:
            idx = self.movie_index.get(movie_id)
            if idx is None:
                continue
            item_vectors.append(self.item_factors[idx])

        if not item_vectors:
            raise ValueError("No liked titles matched trainable movie IDs.")

        user_vector = np.vstack(item_vectors).mean(axis=0)
        item_norms = np.linalg.norm(self.item_factors, axis=1)
        user_norm = float(np.linalg.norm(user_vector))
        similarities = (self.item_factors @ user_vector) / np.clip(
            item_norms * user_norm, 1e-9, None
        )
        similarity_scores = self._scale_similarity(similarities)
        baseline = np.clip(
            self.global_mean + self.movie_bias_vector, self.min_score, self.max_score
        )
        scores = 0.7 * similarity_scores + 0.3 * baseline
        return (
            self._rank_items(scores, movies, exclude=set(resolved_ids), top_n=top_n),
            missing,
        )

    def similar_movies(
        self, movie_id: int, movies: pd.DataFrame, top_n: int = 5
    ) -> pd.DataFrame:
        """Return items with the highest cosine similarity to a given movie."""
        self._check_fitted()
        idx = self.movie_index.get(movie_id)
        if idx is None:
            raise ValueError(f"Movie {movie_id} not found in training data.")

        target_vec = self.item_factors[idx]
        norms = np.linalg.norm(self.item_factors, axis=1) * np.linalg.norm(target_vec)
        similarities = (self.item_factors @ target_vec) / np.clip(norms, 1e-9, None)

        # Avoid recommending the same movie
        similarities[idx] = -np.inf
        return self._rank_items(similarities, movies, exclude={movie_id}, top_n=top_n)

    def save(self, path: Path | str) -> Path:
        """Persist the fitted recommender to disk."""
        self._check_fitted()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path

    @classmethod
    def load(cls, path: Path | str) -> "SVDRecommender":
        """Load a previously persisted recommender."""
        model = joblib.load(Path(path))
        if not isinstance(model, cls):
            raise TypeError(f"Expected {cls.__name__} object, got {type(model)}")
        return model

    def _rank_items(
        self,
        scores: np.ndarray,
        movies: pd.DataFrame,
        exclude: Iterable[int],
        top_n: int,
    ) -> pd.DataFrame:
        """Rank items by score and join metadata."""
        exclude_set = set(exclude)
        ranking = np.argsort(scores)[::-1]

        rows = []
        for idx in ranking:
            movie_id = self.movie_ids[idx]
            if movie_id in exclude_set:
                continue
            movie_row = movies.loc[movies["movieId"] == movie_id].head(1)
            if movie_row.empty:
                continue
            rows.append(
                {
                    "movieId": movie_id,
                    "title": movie_row.iloc[0]["title"],
                    "genres": movie_row.iloc[0]["genres"],
                    "year": int(movie_row.iloc[0]["year"]),
                    "score": float(scores[idx]),
                }
            )
            if len(rows) >= top_n:
                break

        return pd.DataFrame(rows)

    def _resolve_titles(
        self, liked_titles: Sequence[str], movies: pd.DataFrame
    ) -> Tuple[List[int], List[str]]:
        """Resolve user-entered titles to movie IDs using tolerant matching."""
        lowered = movies.assign(_title_lower=movies["title"].str.lower())
        tokenized = lowered["_title_lower"].apply(self._tokenize_title)
        resolved: List[int] = []
        missing: List[str] = []

        for raw in liked_titles:
            query = raw.strip().lower()
            if not query:
                continue
            matches = lowered[lowered["_title_lower"].str.contains(query, regex=False)]
            if matches.empty:
                query_tokens = self._tokenize_title(query)
                token_matches = tokenized[
                    tokenized.apply(lambda tokens: query_tokens.issubset(tokens))
                ]
                if not token_matches.empty:
                    idx = token_matches.index[0]
                    matches = lowered.loc[[idx]]
            if matches.empty:
                missing.append(raw)
                continue
            resolved.append(int(matches.iloc[0]["movieId"]))

        return resolved, missing

    def _tokenize_title(self, title: str) -> Set[str]:
        return set(re.findall(r"[a-z0-9]+", title.lower()))

    def _scale_similarity(self, similarities: np.ndarray) -> np.ndarray:
        """Scale similarity scores to the configured rating range."""
        min_sim = float(np.min(similarities))
        max_sim = float(np.max(similarities))
        if max_sim - min_sim < 1e-9:
            midpoint = (self.max_score + self.min_score) / 2.0
            return np.full_like(similarities, midpoint, dtype=float)
        normalized = (similarities - min_sim) / (max_sim - min_sim)
        return self.min_score + normalized * (self.max_score - self.min_score)

    def _check_fitted(self) -> None:
        if not self.is_fitted:
            raise RuntimeError("Model has not been fitted yet.")
