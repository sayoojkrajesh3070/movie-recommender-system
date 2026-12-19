# CineMatch: Movie Recommender System

A content-based movie recommender built with Python and Streamlit. Pick a movie you like and get similar ones as poster cards, or leave the movie empty and discover the best films by genre, year and rating. A second tab explores the dataset with charts.

**Live demo:** [cinematch-sayooj.streamlit.app](https://cinematch-sayooj.streamlit.app/)

![CineMatch app](screenshots/app.png)

## Screenshots

### Recommendations
![Recommendations](screenshots/results.png)

### Filters
![Filters and ranking](screenshots/filters.png)

### Discover without a movie
![Discover by filters](screenshots/discover.png)

### Insights
![Insights](screenshots/insights.png)
![Insights charts](screenshots/insights-charts.png)

## Features
- Content-based recommendations for 4,800 movies from the TMDB 5000 dataset
- **Two ways to use it:** pick a movie to get similar ones, or leave the dropdown on *No movie selected* and the filters choose the best-matching movies (no similarity is calculated)
- **Filters:** genre (any or all selected), release year range, minimum rating, and 3 to 10 results
- **Rating-aware ranking:** a slider that rewards well-rated movies in the similar mode, and a sort option (highest rated or most popular) in the discover mode
- Poster cards with year, rating, a similarity score or vote count, and a plot summary on hover; each card links to TMDB
- **Insights tab:** movies per genre and decade, rating distribution, average rating by genre and common keywords
- **EDA notebook** (`notebooks/eda.ipynb`) covering data quality, genres, ratings, budget and revenue
- Unit tests for the recommender and the insight calculations
- Works without an API key (posters and plot summaries are then hidden)

## How it works
1. **Data:** TMDB 5000 Movie Dataset (movies and credits files).
2. **Tags:** for each movie, the overview, genres, keywords, top 3 cast members and the director are combined into one text "tag", lower-cased and stemmed.
3. **Vectors:** the tags are converted into a bag-of-words matrix with `CountVectorizer` (5,000 features, English stop words removed).
4. **Similarity:** cosine similarity between the selected movie and all other movies. It is calculated on demand from a sparse matrix, so the repository does not need a large pre-computed similarity file.
5. **Ranking (similar mode):** movies are ranked by `(1 - w) x similarity + w x quality`, where `w` is the "Prefer higher-rated movies" slider. Quality is an IMDb-style weighted rating, which pulls ratings with few votes towards the average so a movie with a handful of votes cannot rank high. Filters are applied before ranking. The percentage on each card is always the cosine similarity.
6. **No movie selected:** the same filters are applied, then the movies are sorted by the weighted rating (or TMDB popularity), so no starting movie is needed and the heading does not claim a movie was liked.

## Project structure
```
├── app.py                  Streamlit web app (Recommend and Insights tabs)
├── style.css               Custom styling for the interface
├── recommender.py          Similarity, filters, ranking and discover mode
├── insights.py             Summary tables for the Insights tab
├── build_model.py          Builds the model files from the dataset
├── notebooks/eda.ipynb     Exploratory data analysis
├── tests/                  Unit tests (pytest)
├── model/                  Generated model files (movies.pkl, vectors.npz)
├── data/                   Dataset CSV files go here (not uploaded)
├── screenshots/            Images used in this README
├── requirements.txt        Packages needed to run the app
├── requirements-dev.txt    Extra packages for tests and the notebook
└── .streamlit/
    ├── config.toml         Theme settings
    └── secrets.toml.example
```

## Run it locally
1. Create and activate a virtual environment (optional but recommended):
   ```
   python -m venv venv
   venv\Scripts\activate
   ```
   On Mac or Linux, use `source venv/bin/activate`.
2. Install the requirements:
   ```
   pip install -r requirements.txt
   ```
3. Download the **TMDB 5000 Movie Dataset** from Kaggle and place `tmdb_5000_movies.csv` and `tmdb_5000_credits.csv` in the `data/` folder.
4. Build the model files:
   ```
   python build_model.py
   ```
5. Get a free API key from [themoviedb.org](https://www.themoviedb.org/settings/api). Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and add your key:
   ```
   TMDB_API_KEY = "your-api-key"
   ```
   The file is git-ignored, so the key is never uploaded.
6. Start the app:
   ```
   streamlit run app.py
   ```

## Run the tests and the notebook
```
pip install -r requirements-dev.txt
pytest
jupyter notebook notebooks/eda.ipynb
```

## Limitations
- The TMDB 5000 dataset only goes up to about 2017, so newer films are not available.
- Recommendations use movie content only (plot, genres, keywords, cast, director). They do not use user ratings or viewing history.
- Movies from the same franchise tend to rank first because they share many keywords and names.
- Posters and plot summaries need a TMDB API key.

## Tools used
Python, Pandas, NumPy, Scikit-Learn, SciPy, NLTK, Streamlit, Matplotlib, HTML/CSS, TMDB API

## Credits
Dataset: TMDB 5000 Movie Dataset (Kaggle). This product uses the TMDB API but is not endorsed or certified by TMDB.
