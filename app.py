import html
import os
from pathlib import Path

import requests
import streamlit as st

import insights
from recommender import Recommender

st.set_page_config(page_title="CineMatch", page_icon="🎬", layout="wide")

IMG_BASE = "https://image.tmdb.org/t/p/w500"
ACCENT = "#6d4aff"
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


poster_issues = set()  # reasons why posters could not be loaded in this run


@st.cache_data(show_spinner=False, ttl=3600)
def _fetch_details(movie_id, api_key):
    """Call TMDB. Errors are raised on purpose so a failure is never cached."""
    response = requests.get(
        f"https://api.themoviedb.org/3/movie/{movie_id}",
        params={"api_key": api_key, "language": "en-US"},
        timeout=8,
    )
    response.raise_for_status()
    data = response.json()
    poster = data.get("poster_path")
    return {
        "poster": f"{IMG_BASE}{poster}" if poster else None,
        "overview": data.get("overview") or "",
        "genres": [g["name"] for g in data.get("genres", [])][:3],
    }


def fetch_details(movie_id):
    """Poster, genres and overview from TMDB (empty values if unavailable)."""
    empty = {"poster": None, "overview": "", "genres": []}
    api_key = get_api_key()
    if not api_key:
        poster_issues.add("missing_key")
        return empty
    try:
        return _fetch_details(movie_id, api_key)
    except requests.HTTPError as error:
        status = error.response.status_code if error.response is not None else 0
        poster_issues.add("bad_key" if status in (401, 403) else f"http_{status}")
    except (requests.ConnectionError, requests.Timeout):
        poster_issues.add("unreachable")
    except (requests.RequestException, ValueError):
        poster_issues.add("other")
    return empty


POSTER_MESSAGES = {
    "missing_key": "No TMDB API key was found, so posters are hidden. Add `TMDB_API_KEY` to "
                   "`.streamlit/secrets.toml` (on your computer) or to the app's Secrets (on Streamlit Cloud).",
    "bad_key": "TMDB rejected the API key. Check that you copied the **API Key** (the shorter one), "
               "not the Read Access Token, and that it is inside quotes.",
    "unreachable": "Could not reach TMDB (api.themoviedb.org). A network, VPN, DNS or firewall setting may be "
                   "blocking it. Try another network, a VPN or a different DNS such as 1.1.1.1.",
    "other": "TMDB returned an unexpected response, so some posters are hidden. Try again in a moment.",
}


def show_poster_issues():
    for issue in sorted(poster_issues):
        message = POSTER_MESSAGES.get(issue, f"TMDB returned an error ({issue.replace('http_', '')}), so posters are hidden.")
        st.warning(message, icon="🖼️")


@st.cache_resource
def load_recommender():
    return Recommender.load("model")


def shorten(text, limit=150):
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + "..."


def meta_line(year, rating):
    bits = []
    if year:
        bits.append(str(int(year)))
    if rating:
        bits.append(f"★ {rating:.1f}")
    return " · ".join(bits)


def featured_card(movie, d):
    name = html.escape(movie.title)
    art = f'<img src="{d["poster"]}" alt="{name}">' if d["poster"] else f'<div class="noposter">{name}</div>'
    genres = d["genres"] or list(movie.genres)[:3]
    tags = "".join(f"<span>{html.escape(g)}</span>" for g in genres)
    return (
        '<div class="feat">' + art + '<div class="info"><div class="label">Your pick</div>'
        f'<div class="name">{name}</div><div class="meta">{meta_line(movie.year, movie.rating)}</div>'
        f'<div class="tags">{tags}</div></div></div>'
    )


def result_card(rank, movie, d, mode="similar"):
    name = html.escape(movie.title)
    url = f"https://www.themoviedb.org/movie/{int(movie.movie_id)}"
    art = f'<img src="{d["poster"]}" alt="{name}" loading="lazy">' if d["poster"] else f'<div class="noposter">{name}</div>'
    if mode == "similar":
        pct = int(round(float(movie.score) * 100))
        detail = f"Similarity {pct}%"
    else:
        pct = int(round(float(movie.rating) * 10))
        detail = f"{int(movie.votes):,} votes"
    overview = html.escape(shorten(d["overview"])) or "No description available."
    return (
        f'<a class="mcard" href="{url}" target="_blank" rel="noopener">{art}'
        f'<span class="rank">#{rank}</span><div class="ov">{overview}</div>'
        f'<div class="info"><div class="title">{name}</div>'
        f'<div class="meta">{meta_line(movie.year, movie.rating)}</div>'
        f'<div class="sim">{detail}</div><div class="bar"><i style="width:{min(pct, 100)}%"></i></div></div></a>'
    )


def bar_chart(series, y_label):
    frame = series.rename_axis("label").reset_index(name="value")
    st.bar_chart(frame, x="label", y="value", y_label=y_label, x_label="", color=ACCENT, sort=False)


# ---------------------------------------------------------------- load model
try:
    recommender = load_recommender()
except FileNotFoundError:
    st.error("Model files not found. Run `python build_model.py` first (see README).")
    st.stop()
except ValueError as error:
    st.error(str(error))
    st.stop()

movies = recommender.movies
titles = recommender.titles
year_min, year_max = recommender.year_bounds

st.markdown(
    '<div class="topbar"><div class="logo">CINE<span>MATCH</span></div>'
    '<div class="pill">Content-based filtering</div></div>',
    unsafe_allow_html=True,
)

tab_recommend, tab_insights = st.tabs(["Recommend", "Insights"])

# ------------------------------------------------------------ recommend tab
NO_MOVIE = "No movie selected"

with tab_recommend:
    left, right = st.columns([1.25, 1], gap="large")

    with left:
        st.markdown(
            '<h1 class="hero-title">Discover, Watch and Love Your Next Movie</h1>'
            '<p class="hero-sub">Pick a film you enjoyed to find similar ones, or leave the movie empty '
            "and use the filters to discover great movies by genre, year and rating.</p>",
            unsafe_allow_html=True,
        )
        choice = st.selectbox("Select a movie", [NO_MOVIE] + titles, index=0, label_visibility="collapsed")
        selected = None if choice == NO_MOVIE else choice

        with st.expander("Filters and ranking", expanded=selected is None):
            col1, col2 = st.columns(2)
            genres = col1.multiselect("Genres", recommender.genres, placeholder="Any genre")
            min_rating = col2.slider("Minimum rating", 0.0, 9.0, 0.0, 0.5)
            if year_min < year_max:
                year_range = st.slider("Release year", year_min, year_max, (year_min, year_max))
            else:
                year_range = (year_min, year_max)
            match_all = st.checkbox("Movie must have all selected genres", value=False) if len(genres) > 1 else False
            col3, col4 = st.columns(2)
            n_recs = col3.slider("Number of results", 3, 10, 5 if selected else 10)
            if selected is None:
                sort_label = col4.selectbox("Sort by", ["Highest rated", "Most popular"])
                quality = 0
            else:
                sort_label = "Highest rated"
                quality = col4.slider(
                    "Prefer higher-rated movies", 0, 100, 20, format="%d%%",
                    help="0% ranks by similarity only. Higher values also reward well-rated movies.",
                )

        clicked = st.button("Recommend" if selected else "Discover")
        st.markdown(
            f'<div class="stats"><div><b>{len(movies):,}</b><span>Movies</span></div>'
            f'<div><b>{recommender.vectors.shape[1]:,}</b><span>Features</span></div>'
            f'<div><b>{len(recommender.genres)}</b><span>Genres</span></div></div>',
            unsafe_allow_html=True,
        )

    with right:
        if selected is None:
            st.markdown(
                '<div class="discover-panel"><div class="label">No movie selected</div>'
                '<div class="name">Discover by filters</div>'
                '<p>Choose genres, a year range and a minimum rating, then press Discover '
                "to see the best matching movies. No similarity is calculated until you pick a movie.</p></div>",
                unsafe_allow_html=True,
            )
        else:
            picked = movies.loc[movies["title"] == selected].iloc[0]
            st.markdown(featured_card(picked, fetch_details(int(picked.movie_id))), unsafe_allow_html=True)

    if clicked:
        st.session_state["query"] = {
            "title": selected,
            "n": n_recs,
            "genres": genres or None,
            "year_range": year_range if year_range != (year_min, year_max) else None,
            "min_rating": min_rating,
            "quality_weight": quality / 100,
            "sort_by": "popularity" if sort_label == "Most popular" else "rating",
            "match_all_genres": bool(match_all),
        }

    query = st.session_state.get("query")
    if query and (query["title"] is None or query["title"] in titles):
        has_movie = query["title"] is not None
        has_filters = bool(query["genres"] or query["year_range"] or query["min_rating"])
        shared = dict(
            n=query["n"], genres=query["genres"], year_range=query["year_range"],
            min_rating=query["min_rating"], match_all_genres=query["match_all_genres"],
        )
        if has_movie:
            results = recommender.recommend(query["title"], quality_weight=query["quality_weight"], **shared)
            heading = f'Because you liked <span>{html.escape(query["title"])}</span>'
        else:
            results = recommender.discover(sort_by=query["sort_by"], **shared)
            heading = 'Top picks for <span>your filters</span>' if has_filters else 'Top <span>rated movies</span>'
        st.markdown(f'<h2 class="section-title">{heading}</h2>', unsafe_allow_html=True)

        active = []
        if query["genres"]:
            joiner = " + " if query["match_all_genres"] else ", "
            active.append("genres: " + joiner.join(query["genres"]))
        if query["year_range"]:
            active.append(f"{query['year_range'][0]} to {query['year_range'][1]}")
        if query["min_rating"]:
            active.append(f"rating {query['min_rating']:.1f}+")
        if not has_movie:
            active.append("sorted by " + ("popularity" if query["sort_by"] == "popularity" else "weighted rating"))
        if active:
            st.markdown(
                f'<div class="active-filters">{html.escape(" · ".join(active))}</div>', unsafe_allow_html=True
            )
        if results.empty:
            st.info("No movies match these filters. Try widening them.")
        else:
            mode = "similar" if has_movie else "discover"
            cards = [
                result_card(rank, movie, fetch_details(int(movie.movie_id)), mode)
                for rank, (_, movie) in enumerate(results.iterrows(), start=1)
            ]
            st.markdown(f'<div class="grid">{"".join(cards)}</div>', unsafe_allow_html=True)

    show_poster_issues()

# ------------------------------------------------------------- insights tab
with tab_insights:
    st.markdown('<h2 class="section-title">What is in the dataset?</h2>', unsafe_allow_html=True)
    info = insights.summary(movies)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Movies", f"{info['movies']:,}")
    m2.metric("Years covered", f"{info['first_year']} to {info['last_year']}")
    m3.metric("Average rating", f"{info['avg_rating']:.2f}")
    m4.metric("Most common genre", info["top_genre"])

    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="chart-title">Movies per genre</div>', unsafe_allow_html=True)
        bar_chart(insights.genre_counts(movies), "Movies")
    with c2:
        st.markdown('<div class="chart-title">Movies per decade</div>', unsafe_allow_html=True)
        bar_chart(insights.movies_per_decade(movies), "Movies")

    c3, c4 = st.columns(2)
    with c3:
        st.markdown('<div class="chart-title">Rating distribution (50+ votes)</div>', unsafe_allow_html=True)
        bar_chart(insights.rating_distribution(movies), "Movies")
    with c4:
        st.markdown('<div class="chart-title">Average rating by genre (50+ votes)</div>', unsafe_allow_html=True)
        bar_chart(insights.avg_rating_by_genre(movies), "Average rating")

    st.markdown('<div class="chart-title">Most common keywords</div>', unsafe_allow_html=True)
    bar_chart(insights.top_keywords(movies, top=20), "Movies")
    st.caption("Data: TMDB 5000 Movie Dataset. It covers films up to about 2017.")

st.markdown(
    '<div class="footer">This product uses the TMDB API but is not endorsed or certified by TMDB.</div>',
    unsafe_allow_html=True,
)
