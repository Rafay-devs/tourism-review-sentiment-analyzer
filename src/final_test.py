"""Test the selected model ONCE on the locked test data.
Nothing is changed after this step."""
import json
import time

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, classification_report,
    confusion_matrix, f1_score,
)

from src.config import (
    FIGURES_DIR, FINAL_METRICS_JSON, LABELS, MODEL_PATH, RESULTS_DIR, TARGET_MACRO_F1,
)
from src.preprocess import clean_text, load_dev, load_test
from src.train_compare import get_models, make_pipeline

TOP_WORDS_CSV = RESULTS_DIR / "top_words.csv"


def save_confusion_matrix(y_true, y_pred):
    """Table that shows which labels the model mixes up."""
    matrix = confusion_matrix(y_true, y_pred, labels=LABELS)
    ConfusionMatrixDisplay(matrix, display_labels=LABELS).plot(cmap="Blues")
    plt.title("Confusion matrix (locked test data)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "confusion_matrix.png", dpi=120)
    plt.close()


def measure_speed(pipeline, raw_reviews):
    """Average time to clean + classify ONE review (100 reviews, one by one)."""
    start = time.perf_counter()
    for review in raw_reviews[:100]:
        pipeline.predict([clean_text(review)])
    return (time.perf_counter() - start) / 100


def check_repeatable(model_name, dev, test):
    """Train the same model twice with seed 42; predictions must be identical."""
    preds = []
    for _ in range(2):
        pipe = make_pipeline(get_models()[model_name])
        pipe.fit(dev["clean_review"], dev["label"])
        preds.append(pipe.predict(test["clean_review"]))
    return bool((preds[0] == preds[1]).all())


def save_top_words(pipeline, n=15):
    """Words that push a review towards each label (Logistic Regression only)."""
    model = pipeline.named_steps["model"]
    if not hasattr(model, "coef_"):
        return
    words = pipeline.named_steps["tfidf"].get_feature_names_out()
    rows = []
    for i, label in enumerate(model.classes_):
        top = model.coef_[i].argsort()[::-1][:n]
        for idx in top:
            rows.append({"label": label, "word": words[idx], "weight": round(model.coef_[i][idx], 3)})
    pd.DataFrame(rows).to_csv(TOP_WORDS_CSV, index=False)


def main():
    saved = joblib.load(MODEL_PATH)
    model_name, pipeline = saved["model_name"], saved["pipeline"]
    dev, test = load_dev(), load_test()
    X_test, y_test = test["clean_review"], test["label"]

    # 1. selected model on locked test data
    y_pred = pipeline.predict(X_test)
    macro_f1 = f1_score(y_test, y_pred, average="macro")
    accuracy = accuracy_score(y_test, y_pred)

    # 2. baseline on the same test data
    baseline = DummyClassifier(strategy="most_frequent").fit(dev["clean_review"], dev["label"])
    baseline_f1 = f1_score(y_test, baseline.predict(X_test), average="macro")

    # 3. speed and 4. repeatability
    seconds_per_review = measure_speed(pipeline, test["review"].tolist())
    repeatable = check_repeatable(model_name, dev, test)

    save_confusion_matrix(y_test, y_pred)
    save_top_words(pipeline)

    print(f"Model: {model_name}\n")
    print(classification_report(y_test, y_pred, labels=LABELS, digits=3))

    checks = {
        "1. Beats baseline": macro_f1 > baseline_f1,
        f"2. Macro F1 >= {TARGET_MACRO_F1}": macro_f1 >= TARGET_MACRO_F1,
        "3. Under 1 second per review": seconds_per_review < 1,
        "4. Same result every time": repeatable,
    }
    print("--- Pass rules ---")
    print(f"Test macro F1: {macro_f1:.4f}   Baseline macro F1: {baseline_f1:.4f}")
    print(f"Test accuracy: {accuracy:.4f}")
    print(f"Time per review: {seconds_per_review * 1000:.2f} ms")
    for rule, passed in checks.items():
        print(f"{rule:<32} {'PASS' if passed else 'FAIL'}")

    metrics = {
        "model": model_name,
        "test_macro_f1": round(macro_f1, 4),
        "test_accuracy": round(accuracy, 4),
        "baseline_macro_f1": round(baseline_f1, 4),
        "ms_per_review": round(seconds_per_review * 1000, 2),
        "repeatable": repeatable,
        "per_class": classification_report(y_test, y_pred, labels=LABELS, output_dict=True),
        "pass_rules": {rule: bool(passed) for rule, passed in checks.items()},
    }
    FINAL_METRICS_JSON.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("\nSaved:", FINAL_METRICS_JSON)


if __name__ == "__main__":
    main()