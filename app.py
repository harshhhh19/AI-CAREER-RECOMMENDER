import os
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATASET_PATH = "career_dataset.csv"


@st.cache_data
def load_dataset(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        st.error("career_dataset.csv nahi mili. Same folder mein dataset rakhein.")
        st.stop()
    return pd.read_csv(path)


def recommend_careers(df: pd.DataFrame, user_query: str, top_n: int = 3) -> pd.DataFrame:
    corpus = (
        df["role"].fillna("")
        + " "
        + df["skills"].fillna("")
        + " "
        + df["interests"].fillna("")
    )
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(corpus)
    query_vec = vectorizer.transform([user_query])

    scores = cosine_similarity(query_vec, tfidf_matrix).flatten()
    result = df.copy()
    result["match_score"] = (scores * 100).round(1)
    return result.sort_values(by="match_score", ascending=False).head(top_n)


st.set_page_config(page_title="AI Career Recommendation System", layout="centered")
st.title("AI-Based Career Recommendation System")
st.write("Apni skills, interests aur education daalein — system best matching roles suggest karega.")

df = load_dataset(DATASET_PATH)

skills = st.text_input("Skills", "python, sql, machine learning, pandas")
interests = st.text_input("Interests", "data analysis, ai models, automation")
education = st.selectbox("Current Education", ["12th / ITI", "Diploma", "Bachelor's", "Master's"])
top_n = st.slider("Kitne recommendations chahiye?", min_value=1, max_value=5, value=3)

if st.button("Recommend Careers"):
    query = f"{skills} {interests} {education}".strip()
    recs = recommend_careers(df, query, top_n=top_n)
    st.subheader("Top Recommended Roles")
    for _, row in recs.iterrows():
        st.markdown(f"### {row['role']} — {row['match_score']}% match")
        st.write(row["summary"])
        st.caption(
            f"Salary: {row['avg_salary_lpa']} | Education: {row['min_education']} | Skills: {row['skills']}"
        )

with st.expander("Dataset Preview"):
    st.dataframe(df, use_container_width=True)
