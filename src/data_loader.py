"""Helpers for loading local movie and rating data."""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import pandas as pd

MOVIE_COLUMNS = {"movieId", "title", "genres", "year"}
RATING_COLUMNS = {"userId", "movieId", "rating"}


def load_movies(data_dir: Path | str) -> pd.DataFrame:
    """Load movies metadata CSV and ensure required columns are present."""
    path = Path(data_dir) / "movies.csv"
    movies = pd.read_csv(path)
    _assert_columns(movies, MOVIE_COLUMNS, "movies")
    return movies


def load_ratings(data_dir: Path | str) -> pd.DataFrame:
    """Load user ratings CSV and ensure required columns are present."""
    path = Path(data_dir) / "ratings.csv"
    ratings = pd.read_csv(path)
    _assert_columns(ratings, RATING_COLUMNS, "ratings")
    return ratings


def load_datasets(data_dir: Path | str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load both movies and ratings from a data directory."""
    movies = load_movies(data_dir)
    ratings = load_ratings(data_dir)
    return movies, ratings


def _assert_columns(df: pd.DataFrame, required: set[str], label: str) -> None:
    missing = required.difference(df.columns)
    if missing:
        cols = ", ".join(sorted(missing))
        raise ValueError(f"{label} dataset is missing columns: {cols}")
