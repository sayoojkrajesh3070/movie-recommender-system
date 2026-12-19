"""Summary tables for the Insights tab (pure pandas, easy to test)."""
import numpy as np
import pandas as pd


def summary(movies):
    rated = movies[movies["votes"] > 0]
    years = movies.loc[movies["year"] > 0, "year"]
    genre_counts_all = movies["genres"].explode().dropna().value_counts()
    return {
        "movies": len(movies),
        "first_year": int(years.min()) if len(years) else 0,
        "last_year": int(years.max()) if len(years) else 0,
        "avg_rating": float(rated["rating"].mean()) if len(rated) else 0.0,
        "top_genre": genre_counts_all.index[0] if len(genre_counts_all) else "-",
    }


def genre_counts(movies, top=15):
    return movies["genres"].explode().dropna().value_counts().head(top)


def movies_per_decade(movies):
    known = movies[movies["year"] > 0]
    decades = (known["year"] // 10 * 10).astype(str) + "s"
    return decades.value_counts().sort_index()


def rating_distribution(movies, min_votes=50):
    rated = movies[(movies["votes"] >= min_votes) & (movies["rating"] > 0)]
    bins = np.floor(rated["rating"] * 2) / 2
    counts = bins.value_counts().sort_index()
    counts.index = [f"{x:.1f}" for x in counts.index]
    return counts


def avg_rating_by_genre(movies, min_votes=50, min_movies=20):
    rated = movies[movies["votes"] >= min_votes][["genres", "rating"]].explode("genres").dropna()
    stats = rated.groupby("genres")["rating"].agg(["mean", "count"])
    stats = stats[stats["count"] >= min_movies]
    return stats["mean"].round(2).sort_values(ascending=False)


def top_keywords(movies, top=15):
    return movies["keywords"].explode().dropna().value_counts().head(top)
