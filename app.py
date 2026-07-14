import streamlit as st
import joblib
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

nltk.download("stopwords")

model = joblib.load("model/fake_news_model.pkl")
vectorizer = joblib.load("model/vectorizer.pkl")

stemmer = PorterStemmer()
stop_words = set(stopwords.words("english"))

def clean_text(text):
    text = re.sub("[^a-zA-Z]", " ", str(text))
    text = text.lower()
    words = text.split()

    words = [
        stemmer.stem(word)
        for word in words
        if word not in stop_words
    ]

    return " ".join(words)

st.set_page_config(
    page_title="Fake News Detection",
    page_icon="📰",
    layout="centered"
)

st.title("📰 Fake News Detection using NLP & Machine Learning")

st.markdown("""
This application predicts whether a news article is **Fake** or **Real**
using **Natural Language Processing (NLP)** and **Machine Learning**.
""")

news = st.text_area("📝 Enter News Article")

if st.button("🔍 Predict"):

    if news.strip() == "":
        st.warning("Please enter a news article.")
    else:

        cleaned = clean_text(news)
        vector = vectorizer.transform([cleaned])
        prediction = model.predict(vector)

        st.divider()

        if prediction[0] == 0:
            st.error("❌ Prediction: Fake News")
        else:
            st.success("✅ Prediction: Real News")

st.divider()

st.write("### Project Information")

st.write("""
- **Algorithm:** Logistic Regression
- **NLP Techniques:** Stopword Removal, Stemming
- **Vectorization:** TF-IDF
- **Language:** Python
- **Framework:** Streamlit
""")