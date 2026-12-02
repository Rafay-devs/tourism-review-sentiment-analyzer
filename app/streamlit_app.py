"""Customer Happiness Dashboard - Streamlit app for the Tourism Review Sentiment Analyzer."""
import json
import sys
import time
from pathlib import Path

# let the app find the src/ folder (one level above app/)
sys.path.append(str(Path(__file__).resolve().parent.parent))

import joblib
import pandas as pd
import streamlit as st

from src.config import CV_RESULTS_CSV, FIGURES_DIR, FINAL_METRICS_JSON, LABELS, MODEL_PATH, RESULTS_DIR
from src.preprocess import clean_text

st.set_page_config(page_title="Customer Happiness Dashboard", page_icon="🏨", layout="wide")


@st.cache_resource
def load_model():
    """Load the saved model only once (cached)."""
    return joblib.load(MODEL_PATH)


def predict_one(pipeline, review):
    """Clean one review, predict its label, and return label, confidences, time."""
    start = time.perf_counter()
    cleaned = clean_text(review)
    label = pipeline.predict([cleaned])[0]
    probs = pipeline.predict_proba([cleaned])[0]
    seconds = time.perf_counter() - start
    confidences = dict(zip(pipeline.classes_, probs))
    return label, confidences, seconds


def show_label(label):
    """Show the label in a colored box."""
    if label == "Positive":
        st.success(f"**{label}** 😊")
    elif label == "Neutral":
        st.warning(f"**{label}** 😐")
    else:
        st.error(f"**{label}** 😠 - this review needs attention")


saved = load_model()
pipeline = saved["pipeline"]

st.title("🏨 Customer Happiness Dashboard")
st.write(
    "This tool reads hotel reviews and sorts each one into **Positive**, **Neutral** or "
    f"**Negative**. Model: **{saved['model_name']}** trained on TripAdvisor hotel reviews."
)

tab_one, tab_many, tab_results = st.tabs(["✍️ Check a review", "📂 Upload reviews", "📊 Model results"])

# ---------------- Tab 1: single review ----------------
with tab_one:
    example = "The location was great but the AC did not work and nobody came to fix it."
    review = st.text_area("Write or paste a hotel review (English):", value=example, height=150)

    if st.button("Analyze review", type="primary"):
        if review.strip() == "":
            st.info("Please write a review first.")
        else:
            label, confidences, seconds = predict_one(pipeline, review)
            show_label(label)
            st.write("**Confidence for each label:**")
            st.bar_chart(pd.Series(confidences).reindex(LABELS))
            st.caption(f"Time taken: {seconds * 1000:.1f} ms")

# ---------------- Tab 2: CSV upload ----------------
with tab_many:
    st.write("Upload a CSV file that has a column named **Review**.")
    file = st.file_uploader("Choose a CSV file", type="csv")

    if file is not None:
        df = pd.read_csv(file)
        df.columns = [c.strip().lower() for c in df.columns]

        if "review" not in df.columns:
            st.error("The file must have a column named 'Review'.")
        else:
            df = df.dropna(subset=["review"])
            df["predicted_label"] = pipeline.predict(df["review"].apply(clean_text))
            counts = df["predicted_label"].value_counts().reindex(LABELS, fill_value=0)

            col1, col2, col3 = st.columns(3)
            col1.metric("😠 Negative", counts["Negative"])
            col2.metric("😐 Neutral", counts["Neutral"])
            col3.metric("😊 Positive", counts["Positive"])
            st.bar_chart(counts)

            st.subheader("Negative reviews (read these first)")
            st.dataframe(df[df["predicted_label"] == "Negative"][["review"]], use_container_width=True)

            st.download_button(
                "Download all results as CSV",
                df.to_csv(index=False).encode("utf-8"),
                file_name="review_predictions.csv",
            )

# ---------------- Tab 3: model results ----------------
with tab_results:
    if FINAL_METRICS_JSON.exists():
        metrics = json.loads(FINAL_METRICS_JSON.read_text())
        st.subheader("Scores on the locked test data")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Macro F1", metrics["test_macro_f1"])
        c2.metric("Accuracy", metrics["test_accuracy"])
        c3.metric("Baseline macro F1", metrics["baseline_macro_f1"])
        c4.metric("Time per review", f"{metrics['ms_per_review']} ms")

        st.write("**Pass rules:**")
        for rule, passed in metrics["pass_rules"].items():
            st.write(("✅ " if passed else "❌ ") + rule)

    if CV_RESULTS_CSV.exists():
        st.subheader("Model comparison (5-fold cross-validation on dev data)")
        st.dataframe(pd.read_csv(CV_RESULTS_CSV), use_container_width=True)

    st.subheader("Charts")
    left, right = st.columns(2)
    charts = [
        ("confusion_matrix.png", "Confusion matrix"),
        ("label_counts.png", "Reviews in each label"),
        ("wordcloud_positive.png", "Positive words"),
        ("wordcloud_negative.png", "Negative words"),
        ("wordcloud_neutral.png", "Neutral words"),
        ("review_length.png", "Review length"),
    ]
    for i, (file_name, caption) in enumerate(charts):
        path = FIGURES_DIR / file_name
        if path.exists():
            (left if i % 2 == 0 else right).image(str(path), caption=caption)

    top_words_path = RESULTS_DIR / "top_words.csv"
    if top_words_path.exists():
        st.subheader("Words that push a review to each label")
        top_words = pd.read_csv(top_words_path)
        cols = st.columns(3)
        for col, label in zip(cols, LABELS):
            col.write(f"**{label}**")
            col.dataframe(top_words[top_words["label"] == label][["word", "weight"]],
                          hide_index=True, use_container_width=True)