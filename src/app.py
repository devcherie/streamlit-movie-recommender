import re
from difflib import get_close_matches

import joblib
import pandas as pd
import streamlit as st
from scipy.sparse import hstack
from sklearn.neighbors import NearestNeighbors

st.set_page_config(
    page_title="Content-Based Movie Recommendation",
    layout="wide",
)


def remove_year_from_title(title: str) -> str:
    return re.sub(r"\s*\(\d{4}\)\s*$", "", str(title)).strip()


def to_norm(s: str) -> str:
    return re.sub(r"\s+", " ", str(s).lower()).strip()


@st.cache_resource(show_spinner=True)
def load_data_and_model():
    movies = pd.read_csv("movies.csv")
    ratings = pd.read_csv("ratings.csv")

    df = pd.merge(movies, ratings, on="movieId")
    df = df.drop(columns=["timestamp", "userId", "rating"], errors="ignore")
    df = df.drop_duplicates(subset=["movieId"]).reset_index(drop=True)

    df["title_clean"] = df["title"].apply(remove_year_from_title)
    df["genres_tokens"] = df["genres"].fillna("").apply(
        lambda x: " ".join(str(x).split("|"))
    )
    df["title_norm"] = df["title_clean"].apply(to_norm)

    tfidf_title = joblib.load("tfidf_title.pkl")
    tfidf_genre = joblib.load("tfidf_genre.pkl")
    nn = joblib.load("nn_model.pkl")
    idx_map = pd.read_csv("titles_index.csv")

    idx_map = idx_map.drop_duplicates(subset=["movieId"]).sort_values(
        "training_index"
    )
    df = pd.merge(
        idx_map[["movieId", "training_index"]], df, on="movieId", how="inner"
    )
    df = df.sort_values("training_index").reset_index(drop=True)

    x_title = tfidf_title.transform(df["title_clean"])
    x_genre = tfidf_genre.transform(df["genres_tokens"])
    x_features = hstack([x_title, x_genre])

    norm_to_index = {
        row["title_norm"]: int(idx)
        for idx, row in df.iterrows()
        if row["title_norm"]
    }
    return df, x_features, nn, norm_to_index


def recommend_movies(
    movie_title: str,
    df: pd.DataFrame,
    x_features,
    nn: NearestNeighbors,
    norm_to_index: dict,
    num_recommendations: int = 5,
):
    query_norm = to_norm(movie_title)
    if not query_norm:
        return [], "Silakan masukkan judul film terlebih dahulu."

    if query_norm not in norm_to_index:
        candidates = list(norm_to_index.keys())
        suggestions = get_close_matches(query_norm, candidates, n=5, cutoff=0.6)
        if suggestions:
            readable = ", ".join(
                df.loc[norm_to_index[s], "title_clean"] for s in suggestions
            )
            return [], f"Film tidak ditemukan. Mungkin maksud Anda: {readable}"
        return [], "Film tidak ditemukan dalam dataset."

    query_idx = norm_to_index[query_norm]
    k = min(num_recommendations + 15, x_features.shape[0])
    distances, indices = nn.kneighbors(x_features[query_idx], n_neighbors=k)

    query_title_clean = df.loc[query_idx, "title_clean"]
    seen_idx = {query_idx}
    seen_titles = {to_norm(query_title_clean)}
    recs = []

    for dist, idx in zip(distances[0], indices[0]):
        idx = int(idx)
        cand_title = df.loc[idx, "title_clean"]
        cand_norm = to_norm(cand_title)
        if idx in seen_idx or cand_norm in seen_titles:
            continue
        similarity = max(0.0, 1.0 - float(dist))
        recs.append((cand_title, round(similarity, 3)))
        seen_idx.add(idx)
        seen_titles.add(cand_norm)
        if len(recs) >= num_recommendations:
            break

    if not recs:
        return [], "Tidak ada rekomendasi yang ditemukan."
    return recs, ""


df, x_features, nn, norm_to_index = load_data_and_model()

st.title("Content-Based Movie Recommendation")
st.subheader(f"Daftar Film Tersedia ({len(df)})")

with st.expander("Lihat semua judul"):
    st.caption(
        "Daftar ini hanya untuk referensi — ketik judul di kotak pencarian di bawah."
    )
    st.dataframe(
        pd.DataFrame({"Title": sorted(df["title_clean"].dropna().unique())}),
        use_container_width=True,
        hide_index=True,
    )

movie_input = st.text_input("Judul Film:")
num_recommendations = st.number_input(
    "Jumlah rekomendasi:",
    min_value=1,
    max_value=20,
    value=5,
    step=1,
)

if movie_input:
    recs, msg = recommend_movies(
        movie_input,
        df,
        x_features,
        nn,
        norm_to_index,
        int(num_recommendations),
    )
    if msg and "Film tidak ditemukan" in msg:
        st.warning(msg)
    elif recs:
        st.subheader(
            f"Rekomendasi untuk '{remove_year_from_title(movie_input)}'"
        )
        for rank, (title, sim) in enumerate(recs, start=1):
            st.write(f"{rank}. {title} — Similarity: {sim:.3f}")
    elif msg:
        st.info(msg)