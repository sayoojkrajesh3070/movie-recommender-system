"""Content-based movie recommendations using cosine similarity."""
from pathlib import Path

import pandas as pd
import scipy.sparse as sp
from sklearn.metrics.pairwise import cosine_similarity


class Recommender:
    def __init__(self, movies: pd.DataFrame, vectors):
        if len(movies) != vectors.shape[0]:
            raise ValueError("movies and vectors must have the same number of rows")
        self.movies = movies.reset_index(drop=True)
        self.vectors = vectors

    @classmethod
    def load(cls, model_dir="model"):
        model_dir = Path(model_dir)
        movies = pd.read_pickle(model_dir / "movies.pkl")
        vectors = sp.load_npz(model_dir / "vectors.npz").tocsr()
        return cls(movies, vectors)

    @property
    def titles(self):
        return self.movies["title"].tolist()

    def recommend(self, title, n=5):
        """Return a DataFrame of the n movies most similar to `title`."""
        matches = self.movies.index[self.movies["title"] == title]
        if len(matches) == 0:
            raise KeyError(f"Movie not found: {title}")
        idx = matches[0]
        # Similarity of one movie against all others, computed on demand
        scores = cosine_similarity(self.vectors[idx], self.vectors).ravel()
        order = scores.argsort()[::-1]
        order = [i for i in order if i != idx][:n]
        result = self.movies.iloc[order].copy()
        result["score"] = scores[order]
        return result.reset_index(drop=True)
