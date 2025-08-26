import streamlit as st
import pickle
import re
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import nltk

# Download stopwords once
nltk.download('stopwords')

# Load the saved model and TF-IDF vectorizer
with open("fake_news_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("tfidf_vectorizer.pkl", "rb") as f:
    tfidf = pickle.load(f)

stop_words = set(stopwords.words("english"))
stemmer = PorterStemmer()

def clean_text(text):
    text = text.lower()
    text = re.sub(r'\W', ' ', text)  # Remove punctuation and special chars
    text = re.sub(r'\s+', ' ', text)  # Remove extra spaces
    words = text.split()
    words = [stemmer.stem(word) for word in words if word not in stop_words]
    return " ".join(words)

def predict_news(news_text):
    cleaned = clean_text(news_text)
    vector = tfidf.transform([cleaned])
    prediction = model.predict(vector)
    return "Real News" if prediction[0] == 1 else "Fake News"

# Streamlit app UI
st.title("Fake News Detection Web App")

user_input = st.text_area("Enter news article text:")

if st.button("Predict"):
    if user_input.strip() == "":
        st.write("Please enter some news text to classify.")
    else:
        result = predict_news(user_input)
        st.write("Prediction:", result)
