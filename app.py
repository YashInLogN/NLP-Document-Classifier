import streamlit as st
from src.training.predict import load_model_and_checkpoint, predict_category
import re

st.set_page_config(
    page_title="BBC News Classifier",
    page_icon="📰",
    layout="centered",
)

@st.cache_resource
def get_model():
    return load_model_and_checkpoint()

st.title("BBC News Category Classifier")

st.write(
    "Paste a news article to classify it as business, entertainment, "
    "politics, sport, or tech."
)

st.caption(
    "This model predicts a topic based on its BBC training data. "
    "Its confidence score is not a guarantee that the prediction is correct."
)

article_text = st.text_area(
    "News Article",
    placeholder="Paste the text here...",
    height=250
)

if st.button("Classify Text", type="primary"):
    if not article_text.strip():
        st.warning("Paste some article text first.")

    else:
        model, checkpoint = get_model()

        result = predict_category(article_text, model, checkpoint)

        st.subheader(f"Predicted category: {result["predicted_label"].title()}")
        st.metric("Model confidence: ", f"{result["confidence"]:.1f}")

        st.write("Scores by category")
        st.bar_chart(result["scores"])

    




