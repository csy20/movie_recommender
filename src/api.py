"""FastAPI service exposing the recommender."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import List

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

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


DATA_DIR = Path(os.getenv("DATA_DIR", detect_data_dir()))
MODEL_PATH = Path(os.getenv("MODEL_PATH", detect_model_path(DATA_DIR)))
COMPONENTS = int(os.getenv("MODEL_COMPONENTS", detect_components(DATA_DIR)))

movies, ratings = load_datasets(DATA_DIR)
model = None


class UserRequest(BaseModel):
    user_id: int = Field(..., description="Existing userId from the ratings dataset")
    top_k: int = Field(5, gt=0, le=50, description="Number of recommendations to return")
    include_seen: bool = Field(
        False, description="Whether to include movies the user has already rated"
    )


class LikedRequest(BaseModel):
    liked: List[str] = Field(
        ..., min_items=1, description="One or more movie titles the user likes"
    )
    top_k: int = Field(5, gt=0, le=50, description="Number of recommendations to return")


def get_model() -> SVDRecommender:
    global model
    if model is not None:
        return model
    try:
        model = SVDRecommender.load(MODEL_PATH)
    except Exception:
        model = SVDRecommender(n_components=COMPONENTS)
        model.fit(ratings)
        model.save(MODEL_PATH)
    return model


app = FastAPI(
    title="Movie Recommender API",
    version="1.0.0",
    description="API wrapper around the SVD-based movie recommender.",
)


@app.get("/health")
async def health() -> dict:
    m = get_model()
    return {
        "status": "ok",
        "data_dir": str(DATA_DIR),
        "model_path": str(MODEL_PATH),
        "users": m.num_users,
        "movies": m.num_movies,
    }


@app.post("/recommend/user")
async def recommend_user(req: UserRequest) -> dict:
    m = get_model()
    try:
        recs = m.recommend_for_user(
            user_id=req.user_id,
            movies=movies,
            top_n=req.top_k,
            filter_seen=not req.include_seen,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"recommendations": to_payload(recs)}


@app.post("/recommend/liked")
async def recommend_from_titles(req: LikedRequest) -> dict:
    m = get_model()
    try:
        recs, missing = m.recommend_from_titles(
            liked_titles=req.liked, movies=movies, top_n=req.top_k
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"recommendations": to_payload(recs), "missing": missing}


@app.get("/similar/{movie_id}")
async def similar(movie_id: int, top_k: int = Query(5, gt=0, le=50)) -> dict:
    m = get_model()
    try:
        recs = m.similar_movies(movie_id=movie_id, movies=movies, top_n=top_k)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"recommendations": to_payload(recs)}


def to_payload(df):
    """Convert recommendation DataFrame to plain dicts for JSON responses."""
    return [
        {
            "movieId": int(row.movieId),
            "title": row.title,
            "genres": row.genres,
            "year": int(row.year),
            "score": round(float(row.score), 3),
        }
        for row in df.itertuples()
    ]


if __name__ == "__main__":
    # Convenience for debugging: uvicorn src.api:app --reload
    import uvicorn

    uvicorn.run("src.api:app", host="0.0.0.0", port=8000, reload=True)
