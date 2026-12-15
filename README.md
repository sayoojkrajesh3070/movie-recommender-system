# CineMatch: Movie Recommender System

A content-based movie recommender built with Python and Streamlit. Pick a movie you like and get five similar ones, shown as poster cards with year, rating, plot summary and a similarity score.

**Live demo:** [cinematch-sayooj.streamlit.app](https://cinematch-sayooj.streamlit.app/)

![CineMatch app](screenshots/app.png)

![Recommendations](screenshots/results.png)

## Features
- Content-based recommendations for 4,800 movies from the TMDB 5000 dataset
- Poster cards with release year, rating, genres and a short plot (hover over a card to read it)
- Similarity score for each recommendation
- Clicking a card opens the movie page on TMDB
- Custom dark interface built with Streamlit and CSS
- Works without an API key (posters and details are then hidden)

## How it works
1. **Data:** TMDB 5000 Movie Dataset (movies and credits files).
2. **Tags:** for each movie, the overview, genres, keywords, top 3 cast members and the director are combined into one text "tag", lower-cased and stemmed.
3. **Vectors:** the tags are converted into a bag-of-words matrix with `CountVectorizer` (5,000 features, English stop words removed).
4. **Similarity:** cosine similarity between the selected movie and all other movies; the five highest scores are recommended. Similarity is calculated on demand from a sparse matrix, so the repository does not need a large pre-computed similarity file.

The percentage shown on each card is the cosine similarity score, a relative measure of how close two movies are in the text features.

## Project structure
```
├── app.py                  Streamlit web app
├── style.css               Custom styling for the interface
├── recommender.py          Recommendation logic (cosine similarity)
├── build_model.py          Builds the model files from the dataset
├── tests/                  Unit tests (pytest)
├── model/                  Generated model files (movies.pkl, vectors.npz)
├── data/                   Dataset CSV files go here (not uploaded)
├── screenshots/            Images used in this README
├── requirements.txt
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

## Run the tests
```
pip install pytest
pytest
```

## Limitations
- The TMDB 5000 dataset only goes up to about 2017, so newer films are not available.
- Recommendations use movie content only (plot, genres, keywords, cast, director). They do not use user ratings or viewing history.
- Movies from the same franchise tend to rank first because they share many keywords and names.
- Posters, ratings and plot summaries need a TMDB API key.

## Tools used
Python, Pandas, Scikit-Learn, SciPy, NLTK, Streamlit, HTML/CSS, TMDB API

## Credits
Dataset: TMDB 5000 Movie Dataset (Kaggle). This product uses the TMDB API but is not endorsed or certified by TMDB.
