"""Load raw reviews, clean the text, create labels, and make the dev/test split."""
import re

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    CLEAN_CSV, CLEANING_LOG_CSV, DEV_CSV, RAW_CSV, SEED, TEST_CSV, TEST_SIZE,
)

# The dataset already has most stop words removed, so this list is small.
# Negations (not, no, never ...) are NOT in it on purpose: they flip the sentiment.
STOP_WORDS = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "at", "for", "with",
    "as", "by", "from", "is", "are", "was", "were", "be", "been", "am", "it",
    "its", "this", "that", "these", "those", "i", "we", "you", "he", "she",
    "they", "me", "my", "our", "your", "their", "us", "them", "do", "does",
    "did", "have", "has", "had", "will", "would", "could", "should", "can",
}


def clean_text(text):
    """Lowercase, expand n't to 'not', drop punctuation/numbers/stop words."""
    text = str(text).lower().replace("’", "'")
    text = re.sub(r"\bcan't\b", "can not", text)
    text = re.sub(r"\bwon't\b", "will not", text)
    text = re.sub(r"n't\b", " not", text)
    text = re.sub(r"[^a-z\s]", " ", text)  # removes punctuation and numbers
    words = [w for w in text.split() if w not in STOP_WORDS and len(w) > 1]
    return " ".join(words)


def rating_to_label(rating):
    """1-2 stars = Negative, 3 stars = Neutral, 4-5 stars = Positive."""
    if rating <= 2:
        return "Negative"
    if rating == 3:
        return "Neutral"
    return "Positive"


def prepare_data():
    """Run the full preparation and save cleaned, dev and test CSV files."""
    df = pd.read_csv(RAW_CSV)
    df.columns = [c.strip().lower() for c in df.columns]
    log = [("Raw rows loaded", len(df))]

    df = df.dropna(subset=["review", "rating"])
    df = df[df["review"].astype(str).str.strip() != ""]
    log.append(("After removing empty reviews", len(df)))

    df = df.drop_duplicates(subset="review")
    log.append(("After removing duplicate reviews", len(df)))

    df["rating"] = df["rating"].astype(int)
    df["clean_review"] = df["review"].apply(clean_text)
    df = df[df["clean_review"].str.strip() != ""]
    log.append(("After text cleaning (empty results dropped)", len(df)))

    df["label"] = df["rating"].apply(rating_to_label)
    df = df.reset_index(drop=True)

    dev, test = train_test_split(
        df, test_size=TEST_SIZE, stratify=df["label"], random_state=SEED
    )

    df.to_csv(CLEAN_CSV, index=False)
    dev.to_csv(DEV_CSV, index=False)
    test.to_csv(TEST_CSV, index=False)
    pd.DataFrame(log, columns=["step", "rows"]).to_csv(CLEANING_LOG_CSV, index=False)

    print("\n--- Cleaning log ---")
    for step, rows in log:
        print(f"{step:<50} {rows}")
    print(f"\nDev rows: {len(dev)}   Test rows: {len(test)}")
    print("\nDev label share (%):\n", (dev["label"].value_counts(normalize=True) * 100).round(1))
    print("\nTest label share (%):\n", (test["label"].value_counts(normalize=True) * 100).round(1))
    print("\nExample before/after:")
    print("RAW  :", df["review"].iloc[0][:150])
    print("CLEAN:", df["clean_review"].iloc[0][:150])


def load_clean():
    return pd.read_csv(CLEAN_CSV)


def load_dev():
    return pd.read_csv(DEV_CSV)


def load_test():
    return pd.read_csv(TEST_CSV)


if __name__ == "__main__":
    prepare_data()