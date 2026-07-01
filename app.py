import re
from pathlib import Path

import joblib
import streamlit as st

MODEL_DIR = Path(__file__).resolve().parent / "models"
CATEGORY_MODEL_PATH = MODEL_DIR / "category_model.pkl"
PRIORITY_MODEL_PATH = MODEL_DIR / "priority_model.pkl"

STOP_WORDS = set()

try:
    from nltk.corpus import stopwords
    import nltk

    nltk.download("stopwords", quiet=True)
    STOP_WORDS = set(stopwords.words("english"))
except Exception:
    STOP_WORDS = set()


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if STOP_WORDS:
        words = [word for word in text.split() if word and word not in STOP_WORDS]
        return " ".join(words)
    return text


def load_models():
    category_model = joblib.load(CATEGORY_MODEL_PATH)
    priority_model = joblib.load(PRIORITY_MODEL_PATH)
    return category_model, priority_model


category_model, priority_model = load_models()

st.set_page_config(page_title="Support Ticket Classifier", page_icon="📩", layout="centered")

st.title("Support Ticket Classification & Prioritization")
st.write(
    "Enter a ticket subject and description below to predict the ticket category and urgency priority."
)

with st.form(key="ticket_form"):
    subject = st.text_input("Ticket Subject", value="")
    description = st.text_area("Ticket Description", value="", height=200)
    submitted = st.form_submit_button("Predict")

if submitted:
    if not description.strip() and not subject.strip():
        st.warning("Please enter ticket text in the subject or description field.")
    else:
        raw_text = f"{subject} {description}".strip()
        cleaned = clean_text(raw_text)
        category = category_model.predict([cleaned])[0]
        priority = priority_model.predict([cleaned])[0]

        st.markdown("### Prediction Results")
        st.write(f"**Predicted Category:** {category}")
        st.write(f"**Predicted Priority:** {priority}")

        if hasattr(category_model, "predict_proba"):
            proba = category_model.predict_proba([cleaned])[0]
            top_idx = proba.argmax()
            st.write(f"**Confidence:** {proba[top_idx]:.2f}")

st.markdown("---")
st.subheader("How it works")
st.write(
    "The app uses TF-IDF text features and logistic regression models to classify support tickets into categories and map priority levels to High / Medium / Low."
)
st.write(
    "It loads pre-trained models from the `models/` folder, cleans the incoming ticket text, and returns business-ready predictions for support teams."
)

st.subheader("Usage")
st.write(
    "1. Train the models with `python train_ticket_models.py`\n"
    "2. Run the app with `streamlit run app.py`\n"
    "3. Enter ticket text and get category + priority predictions instantly."
)
