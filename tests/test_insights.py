import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import insights  # noqa: E402


def sample():
    return pd.DataFrame(
        {
            "year": [1995, 1999, 2005, 0],
            "rating": [7.0, 6.0, 8.0, 5.0],
            "votes": [100, 60, 10, 0],
            "genres": [["Action", "Drama"], ["Drama"], ["Action"], []],
            "keywords": [["war"], ["war", "love"], ["love"], []],
        }
    )


def test_genre_counts():
    counts = insights.genre_counts(sample())
    assert counts["Drama"] == 2 and counts["Action"] == 2


def test_decades_ignore_unknown_year():
    decades = insights.movies_per_decade(sample())
    assert decades["1990s"] == 2 and decades["2000s"] == 1 and len(decades) == 2


def test_rating_distribution_uses_min_votes():
    assert insights.rating_distribution(sample(), min_votes=50).sum() == 2


def test_avg_rating_by_genre():
    result = insights.avg_rating_by_genre(sample(), min_votes=50, min_movies=1)
    assert result["Drama"] == 6.5


def test_top_keywords():
    assert insights.top_keywords(sample()).iloc[0] == 2


def test_summary():
    s = insights.summary(sample())
    assert s["movies"] == 4 and s["first_year"] == 1995 and s["top_genre"] in {"Action", "Drama"}
