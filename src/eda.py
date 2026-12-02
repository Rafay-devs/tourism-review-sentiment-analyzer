"""EDA (Exploratory Data Analysis) on the development data only.
The locked test data is NOT used here, so we do not 'peek' at it."""
import matplotlib.pyplot as plt
from wordcloud import WordCloud

from src.config import FIGURES_DIR, LABELS
from src.preprocess import load_dev

COLORS = ["#d9534f", "#f0ad4e", "#5cb85c"]  # red, orange, green

# These words appear in almost every review (good or bad),
# so we hide them from the word clouds to see the real reasons.
COMMON_WORDS = {"hotel", "room", "rooms", "stay", "stayed", "staying", "night", "nights"}


def plot_label_counts(df):
    """Chart 1: how many reviews are in each label (shows class imbalance)."""
    counts = df["label"].value_counts().reindex(LABELS)
    print("Reviews per label:\n", counts, "\n")

    plt.figure(figsize=(6, 4))
    plt.bar(counts.index, counts.values, color=COLORS)
    for i, value in enumerate(counts.values):
        plt.text(i, value, str(value), ha="center", va="bottom")
    plt.title("Number of reviews in each label (dev data)")
    plt.ylabel("Number of reviews")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "label_counts.png", dpi=120)
    plt.close()


def plot_review_length(df):
    """Chart 2: histogram of review length in words."""
    df["word_count"] = df["clean_review"].str.split().str.len()
    print("Median words per review, by label:\n", df.groupby("label")["word_count"].median(), "\n")

    plt.figure(figsize=(6, 4))
    plt.hist(df["word_count"], bins=50, range=(0, 500), color="steelblue")
    plt.title("Review length (words, after cleaning)")
    plt.xlabel("Words in review")
    plt.ylabel("Number of reviews")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "review_length.png", dpi=120)
    plt.close()


def make_word_cloud(df, label):
    """Chart 3: word cloud of the most common words for one label."""
    all_text = " ".join(df[df["label"] == label]["clean_review"])
    cloud = WordCloud(
        width=800, height=400, background_color="white",
        stopwords=COMMON_WORDS, max_words=100, random_state=42,
    ).generate(all_text)

    plt.figure(figsize=(8, 4))
    plt.imshow(cloud)
    plt.axis("off")
    plt.title(f"Most common words in {label} reviews")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"wordcloud_{label.lower()}.png", dpi=120)
    plt.close()


def main():
    df = load_dev()
    plot_label_counts(df)
    plot_review_length(df)
    for label in LABELS:
        make_word_cloud(df, label)
    print("All charts saved in:", FIGURES_DIR)


if __name__ == "__main__":
    main()