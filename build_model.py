"""Build the recommender model files from the TMDB 5000 dataset.

Usage:
    python build_model.py

Reads:  data/tmdb_5000_movies.csv and data/tmdb_5000_credits.csv
Writes: model/movies.pkl   (movie details: title, year, rating, genres, ...)
        model/vectors.npz  (sparse bag-of-words matrix, one row per movie)
"""
import ast
from pathlib import Path

import pandas as pd
import scipy.sparse as sp
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import CountVectorizer

DATA_DIR = Path("data")
MODEL_DIR = Path("model")


def parse_names(text, limit=None):
    """Turn a JSON-like string such as '[{"name": "Action"}]' into ['Action']."""
    try:
        items = ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return []
    names = [item["name"] for item in items if "name" in item]
    return names[:limit] if limit else names


def parse_director(text):
    try:
        items = ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return []
    return [item["name"] for item in items if item.get("job") == "Director"][:1]


def squash(words):
    """'Sam Worthington' -> 'SamWorthington' so a name counts as one token."""
    return [w.replace(" ", "") for w in words]


def load_and_merge():
    movies = pd.read_csv(DATA_DIR / "tmdb_5000_movies.csv")
    credits = pd.read_csv(DATA_DIR / "tmdb_5000_credits.csv")
    if "movie_id" not in credits.columns:
        credits = credits.rename(columns={"id": "movie_id"})
    df = movies.merge(credits[["movie_id", "title", "cast", "crew"]], on="title")
    df = df[
        ["movie_id", "title", "overview", "genres", "keywords", "cast", "crew",
         "release_date", "vote_average", "vote_count", "popularity"]
    ]
    df = df.dropna(subset=["overview"]).drop_duplicates(subset="movie_id")
    return df.reset_index(drop=True)


def build_tags(df):
    stemmer = PorterStemmer()
    tags = (
        df["overview"].str.split()
        + df["genres"].apply(parse_names).apply(squash)
        + df["keywords"].apply(parse_names).apply(squash)
        + df["cast"].apply(lambda t: parse_names(t, limit=3)).apply(squash)
        + df["crew"].apply(parse_director).apply(squash)
    )
    return tags.apply(lambda words: " ".join(stemmer.stem(w.lower()) for w in words))


def build_metadata(df):
    """Movie details used for filters, ranking and the Insights tab."""
    return pd.DataFrame(
        {
            "movie_id": df["movie_id"],
            "title": df["title"],
            "year": pd.to_datetime(df["release_date"], errors="coerce").dt.year.fillna(0).astype(int),
            "rating": df["vote_average"].fillna(0).astype(float),
            "votes": df["vote_count"].fillna(0).astype(int),
            "popularity": df["popularity"].fillna(0).astype(float),
            "genres": df["genres"].apply(parse_names),
            "keywords": df["keywords"].apply(parse_names),
            "director": df["crew"].apply(parse_director).apply(lambda x: x[0] if x else ""),
        }
    )


def main():
    df = load_and_merge()
    tags = build_tags(df)

    vectorizer = CountVectorizer(max_features=5000, stop_words="english")
    vectors = vectorizer.fit_transform(tags).astype("float32")

    MODEL_DIR.mkdir(exist_ok=True)
    build_metadata(df).to_pickle(MODEL_DIR / "movies.pkl")
    sp.save_npz(MODEL_DIR / "vectors.npz", vectors)
    print(f"Saved model for {len(df)} movies, matrix shape {vectors.shape}")


if __name__ == "__main__":
    main()
