"""Content-based movie recommendations using cosine similarity."""
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.metrics.pairwise import cosine_similarity

REQUIRED_COLUMNS = {"movie_id", "title", "year", "rating", "votes", "genres"}


class Recommender:
    def __init__(self, movies: pd.DataFrame, vectors):
        missing = REQUIRED_COLUMNS - set(movies.columns)
        if missing:
            raise ValueError(
                f"Model files are outdated (missing: {', '.join(sorted(missing))}). "
                "Run `python build_model.py` again."
            )
        if len(movies) != vectors.shape[0]:
            raise ValueError("movies and vectors must have the same number of rows")
        self.movies = movies.reset_index(drop=True)
        self.vectors = vectors
        self._genre_sets = [frozenset(g) for g in self.movies["genres"]]
        self._quality = self._weighted_rating() / 10

    @classmethod
    def load(cls, model_dir="model"):
        model_dir = Path(model_dir)
        movies = pd.read_pickle(model_dir / "movies.pkl")
        vectors = sp.load_npz(model_dir / "vectors.npz").tocsr()
        return cls(movies, vectors)

    # ---- helpers -----------------------------------------------------
    @property
    def titles(self):
        return self.movies["title"].tolist()

    @property
    def genres(self):
        return sorted({g for gs in self._genre_sets for g in gs})

    @property
    def year_bounds(self):
        years = self.movies.loc[self.movies["year"] > 0, "year"]
        return (int(years.min()), int(years.max())) if len(years) else (0, 0)

    def _weighted_rating(self):
        """IMDb-style weighted rating: pulls ratings with few votes towards the mean."""
        votes = self.movies["votes"].to_numpy(dtype=float)
        rating = self.movies["rating"].to_numpy(dtype=float)
        rated = votes > 0
        if not rated.any():
            return np.zeros(len(self.movies))
        m = np.percentile(votes[rated], 80)
        c = rating[rated].mean()
        return (votes / (votes + m)) * rating + (m / (votes + m)) * c

    # ---- filtering ---------------------------------------------------
    def _filter_mask(self, genres=None, year_range=None, min_rating=0.0, match_all_genres=False):
        keep = np.ones(len(self.movies), dtype=bool)
        if genres:
            wanted = set(genres)
            if match_all_genres:
                keep &= np.array([wanted <= gs for gs in self._genre_sets])
            else:
                keep &= np.array([bool(gs & wanted) for gs in self._genre_sets])
        if year_range:
            keep &= self.movies["year"].between(year_range[0], year_range[1]).to_numpy()
        if min_rating:
            keep &= (self.movies["rating"] >= min_rating).to_numpy()
        return keep

    # ---- recommendations ---------------------------------------------
    def recommend(self, title, n=5, genres=None, year_range=None, min_rating=0.0,
                  quality_weight=0.0, match_all_genres=False):
        """Return up to n movies similar to `title`.

        genres            keep movies with any of these genres (all of them if match_all_genres)
        year_range        (first_year, last_year) filter
        min_rating        minimum TMDB rating (0 to 10)
        quality_weight    0 = rank by similarity only, 1 = rank by rating only
        The `score` column is always the cosine similarity.
        """
        matches = self.movies.index[self.movies["title"] == title]
        if len(matches) == 0:
            raise KeyError(f"Movie not found: {title}")
        idx = matches[0]

        similarity = cosine_similarity(self.vectors[idx], self.vectors).ravel()
        ranking = (1 - quality_weight) * similarity + quality_weight * self._quality

        keep = self._filter_mask(genres, year_range, min_rating, match_all_genres)
        keep[idx] = False

        ranking = np.where(keep, ranking, -np.inf)
        order = [i for i in np.argsort(ranking)[::-1][:n] if np.isfinite(ranking[i])]
        result = self.movies.iloc[order].copy()
        result["score"] = similarity[order]
        return result.reset_index(drop=True)

    def discover(self, n=10, genres=None, year_range=None, min_rating=0.0,
                 sort_by="rating", match_all_genres=False, min_votes=1):
        """Best movies that match the filters, without picking a movie first.

        sort_by "rating" uses the weighted rating (so a few votes cannot rank high);
        sort_by "popularity" uses TMDB popularity (or vote count if it is missing).
        """
        keep = self._filter_mask(genres, year_range, min_rating, match_all_genres)
        keep &= (self.movies["votes"] >= min_votes).to_numpy()
        if sort_by == "popularity":
            column = "popularity" if "popularity" in self.movies.columns else "votes"
            key = self.movies[column].to_numpy(dtype=float)
        else:
            key = self._quality
        key = np.where(keep, key, -np.inf)
        order = [i for i in np.argsort(key)[::-1][:n] if np.isfinite(key[i])]
        return self.movies.iloc[order].reset_index(drop=True)
