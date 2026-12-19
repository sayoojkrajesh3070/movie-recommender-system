import sys
from pathlib import Path

import pandas as pd
import pytest
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from recommender import Recommender  # noqa: E402


@pytest.fixture
def rec():
    movies = pd.DataFrame(
        {
            "movie_id": [1, 2, 3, 4],
            "title": ["A", "B", "C", "D"],
            "year": [2000, 2001, 1999, 2010],
            "rating": [8.0, 7.5, 5.0, 9.0],
            "votes": [1000, 1000, 1000, 2000],
            "genres": [["Action"], ["Action", "Drama"], ["Drama"], ["Comedy"]],
        }
    )
    # A is closest to B, then C; D is unrelated
    vectors = sp.csr_matrix(
        [[1, 1, 0, 0], [1, 1, 1, 0], [1, 0, 1, 0], [0, 0, 0, 1]], dtype="float32"
    )
    return Recommender(movies, vectors)


def test_most_similar_first(rec):
    assert rec.recommend("A", n=3).iloc[0]["title"] == "B"


def test_excludes_itself(rec):
    assert "A" not in rec.recommend("A", n=3)["title"].tolist()


def test_unknown_title(rec):
    with pytest.raises(KeyError):
        rec.recommend("Z")


def test_genre_filter(rec):
    assert set(rec.recommend("A", n=3, genres=["Drama"])["title"]) == {"B", "C"}


def test_year_filter(rec):
    assert rec.recommend("A", n=3, year_range=(2005, 2020))["title"].tolist() == ["D"]


def test_min_rating_filter(rec):
    assert set(rec.recommend("A", n=3, min_rating=7)["title"]) == {"B", "D"}


def test_quality_weight_prefers_high_rating(rec):
    assert rec.recommend("A", n=3, quality_weight=1.0).iloc[0]["title"] == "D"


def test_similarity_score_stays_cosine(rec):
    result = rec.recommend("A", n=3, quality_weight=1.0)
    assert result.loc[result["title"] == "D", "score"].iloc[0] == 0


def test_no_match_returns_empty(rec):
    assert rec.recommend("A", n=3, genres=["Horror"]).empty


def test_outdated_model_raises():
    movies = pd.DataFrame({"movie_id": [1], "title": ["A"]})
    with pytest.raises(ValueError):
        Recommender(movies, sp.csr_matrix([[1.0]]))


def test_match_all_genres(rec):
    assert rec.recommend("C", n=3, genres=["Action", "Drama"], match_all_genres=True)["title"].tolist() == ["B"]


def test_discover_sorts_by_weighted_rating(rec):
    assert rec.discover(n=4)["title"].tolist()[0] == "D"


def test_discover_filters(rec):
    assert set(rec.discover(n=4, genres=["Drama"])["title"]) == {"B", "C"}
    assert rec.discover(n=4, year_range=(2005, 2020))["title"].tolist() == ["D"]


def test_discover_match_all_genres(rec):
    assert rec.discover(n=4, genres=["Action", "Drama"], match_all_genres=True)["title"].tolist() == ["B"]


def test_discover_popularity_uses_column(rec):
    rec.movies["popularity"] = [1.0, 50.0, 2.0, 3.0]
    assert rec.discover(n=1, sort_by="popularity")["title"].tolist() == ["B"]


def test_discover_skips_unrated(rec):
    rec.movies.loc[3, "votes"] = 0
    assert "D" not in rec.discover(n=4)["title"].tolist()


def test_discover_no_match_is_empty(rec):
    assert rec.discover(genres=["Horror"]).empty
