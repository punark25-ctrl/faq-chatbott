import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

faq_data = {
    "Question": [
        "What is Python?",
        "What is AI?",
        "What is Machine Learning?",
        "What is Streamlit?",
        "What is GitHub?"
    ],
    "Answer": [
        "Python is a popular programming language.",
        "AI stands for Artificial Intelligence.",
        "Machine Learning is a branch of AI that learns from data.",
        "Streamlit is a framework for building web apps in Python.",
        "GitHub is a platform for hosting and managing code."
    ]
}

df = pd.DataFrame(faq_data)

st.set_page_config(
    page_title="FAQ Chatbot",
    page_icon="🤖"
)

st.title("🤖 FAQ Chatbot")
st.write("Ask a question from the FAQ database")

question = st.text_input("Ask a Question")

if question:
    vectorizer = TfidfVectorizer()

    vectors = vectorizer.fit_transform(
        df["Question"].tolist() + [question]
    )

    similarity = cosine_similarity(
        vectors[-1],
        vectors[:-1]
    )

    index = similarity.argmax()

    st.subheader("Answer")
    st.success(df["Answer"][index])