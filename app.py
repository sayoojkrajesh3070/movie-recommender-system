import html
import os
from pathlib import Path

import requests
import streamlit as st

from recommender import Recommender

st.set_page_config(page_title="CineMatch", page_icon="🎬", layout="wide")

IMG_BASE = "https://image.tmdb.org/t/p/w500"
st.markdown(
    f"<style>{(Path(__file__).parent / 'style.css').read_text(encoding='utf-8')}</style>",
    unsafe_allow_html=True,
)


def get_api_key():
    """Read the TMDB key from Streamlit secrets or an environment variable."""
    try:
        return st.secrets["TMDB_API_KEY"]
    except Exception:
        return os.environ.get("TMDB_API_KEY", "")


@st.cache_data(show_spinner=False, ttl=3600)
def fetch_details(movie_id):
    """Poster, year, rating, genres and overview from TMDB (empty values if unavailable)."""
    empty = {"poster": None, "year": "", "rating": None, "overview": "", "genres": []}
    api_key = get_api_key()
    if not api_key:
        return empty
    try:
        response = requests.get(
            f"https://api.themoviedb.org/3/movie/{movie_id}",
            params={"api_key": api_key, "language": "en-US"},
            timeout=5,
        )
        response.raise_for_status()
        data = response.json()
    except (requests.RequestException, ValueError):
        return empty
    poster = data.get("poster_path")
    return {
        "poster": f"{IMG_BASE}{poster}" if poster else None,
        "year": (data.get("release_date") or "")[:4],
        "rating": data.get("vote_average") or None,
        "overview": data.get("overview") or "",
        "genres": [g["name"] for g in data.get("genres", [])][:3],
    }


@st.cache_resource
def load_recommender():
    return Recommender.load("model")


def shorten(text, limit=150):
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + "..."


def meta_line(d):
    bits = []
    if d["year"]:
        bits.append(d["year"])
    if d["rating"]:
        bits.append(f"★ {d['rating']:.1f}")
    return " · ".join(bits)


def featured_card(title, d):
    name = html.escape(title)
    art = f'<img src="{d["poster"]}" alt="{name}">' if d["poster"] else f'<div class="noposter">{name}</div>'
    tags = "".join(f"<span>{html.escape(g)}</span>" for g in d["genres"])
    return (
        '<div class="feat">' + art + '<div class="info"><div class="label">Your pick</div>'
        f'<div class="name">{name}</div><div class="meta">{meta_line(d)}</div>'
        f'<div class="tags">{tags}</div></div></div>'
    )


def result_card(rank, movie, d):
    name = html.escape(movie.title)
    url = f"https://www.themoviedb.org/movie/{int(movie.movie_id)}"
    art = f'<img src="{d["poster"]}" alt="{name}" loading="lazy">' if d["poster"] else f'<div class="noposter">{name}</div>'
    sim = int(round(float(movie.score) * 100))
    overview = html.escape(shorten(d["overview"])) or "No description available."
    return (
        f'<a class="mcard" href="{url}" target="_blank" rel="noopener">{art}'
        f'<span class="rank">#{rank}</span><div class="ov">{overview}</div>'
        f'<div class="info"><div class="title">{name}</div><div class="meta">{meta_line(d)}</div>'
        f'<div class="sim">Similarity {sim}%</div><div class="bar"><i style="width:{min(sim, 100)}%"></i></div></div></a>'
    )


try:
    recommender = load_recommender()
except FileNotFoundError:
    st.error("Model files not found. Run `python build_model.py` first (see README).")
    st.stop()

titles = recommender.titles
default_index = titles.index("The Dark Knight Rises") if "The Dark Knight Rises" in titles else 0

st.markdown(
    '<div class="topbar"><div class="logo">CINE<span>MATCH</span></div>'
    '<div class="pill">Content-based filtering</div></div>',
    unsafe_allow_html=True,
)

left, right = st.columns([1.25, 1], gap="large")

with left:
    st.markdown(
        '<h1 class="hero-title">Discover, Watch and Love Your Next Movie</h1>'
        '<p class="hero-sub">Pick a film you enjoyed and we find five similar ones, '
        "matched by plot, genre, keywords, cast and director.</p>",
        unsafe_allow_html=True,
    )
    selected = st.selectbox("Select a movie", titles, index=default_index, label_visibility="collapsed")
    clicked = st.button("Recommend")
    n_movies, n_features = recommender.vectors.shape
    st.markdown(
        f'<div class="stats"><div><b>{n_movies:,}</b><span>Movies</span></div>'
        f'<div><b>{n_features:,}</b><span>Features</span></div>'
        '<div><b>5</b><span>Matches</span></div></div>',
        unsafe_allow_html=True,
    )

with right:
    picked_id = int(recommender.movies.loc[recommender.movies["title"] == selected, "movie_id"].iloc[0])
    st.markdown(featured_card(selected, fetch_details(picked_id)), unsafe_allow_html=True)

if clicked:
    st.session_state["recommended_for"] = selected

source = st.session_state.get("recommended_for")
if source in titles:
    results = recommender.recommend(source, n=5)
    st.markdown(
        f'<h2 class="section-title">Because you liked <span>{html.escape(source)}</span></h2>',
        unsafe_allow_html=True,
    )
    cards = [
        result_card(rank, movie, fetch_details(int(movie.movie_id)))
        for rank, (_, movie) in enumerate(results.iterrows(), start=1)
    ]
    st.markdown(f'<div class="grid">{"".join(cards)}</div>', unsafe_allow_html=True)

st.markdown(
    '<div class="footer">This product uses the TMDB API but is not endorsed or certified by TMDB.</div>',
    unsafe_allow_html=True,
)
