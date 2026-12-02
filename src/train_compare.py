"""Compare a baseline and 3 models with 5-fold cross-validation on dev data only.
Then pick the best model, write selection_record.md, and save the model."""
from datetime import date

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.config import (
    CV_FOLDS, CV_RESULTS_CSV, MAX_FEATURES, MODEL_PATH, SEED,
    SELECTION_RECORD, TARGET_MACRO_F1,
)
from src.preprocess import load_dev


def make_pipeline(model):
    """TF-IDF + model in one pipeline.
    Inside cross-validation, TF-IDF is learned only from the training folds (no leakage).
    ngram_range=(1, 2) keeps single words AND word pairs like 'not clean'."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(max_features=MAX_FEATURES, ngram_range=(1, 2))),
        ("model", model),
    ])


def get_models():
    """All candidates. Naive Bayes has no class_weight option, so it uses the data as is."""
    return {
        "Baseline (majority class)": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=SEED),
        "Multinomial Naive Bayes": MultinomialNB(),
        "Decision Tree (depth 10)": DecisionTreeClassifier(
            max_depth=10, class_weight="balanced", random_state=SEED),
        "Decision Tree (depth 30)": DecisionTreeClassifier(
            max_depth=30, class_weight="balanced", random_state=SEED),
        "Decision Tree (no limit)": DecisionTreeClassifier(
            max_depth=None, class_weight="balanced", random_state=SEED),
    }


def compare_models(X, y):
    """Run 5-fold stratified CV for every model and collect the scores."""
    folds = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    rows = []

    for name, model in get_models().items():
        print(f"Training: {name} ...")
        scores = cross_validate(
            make_pipeline(model), X, y, cv=folds,
            scoring=["f1_macro", "accuracy"], return_train_score=True, n_jobs=-1,
        )
        rows.append({
            "model": name,
            "cv_macro_f1": round(scores["test_f1_macro"].mean(), 4),
            "cv_macro_f1_std": round(scores["test_f1_macro"].std(), 4),
            "train_macro_f1": round(scores["train_f1_macro"].mean(), 4),
            "cv_accuracy": round(scores["test_accuracy"].mean(), 4),
            "fit_time_sec": round(scores["fit_time"].mean(), 2),
        })

    results = pd.DataFrame(rows).sort_values("cv_macro_f1", ascending=False)
    results.to_csv(CV_RESULTS_CSV, index=False)
    return results


def write_selection_record(results, best_name):
    """Save the model choice BEFORE looking at the locked test data."""
    best = results[results["model"] == best_name].iloc[0]
    baseline = results[results["model"].str.startswith("Baseline")].iloc[0]

    text = f"""# Model Selection Record

**Date:** {date.today()}
**Data used:** development set only, {CV_FOLDS}-fold stratified cross-validation (seed {SEED})
**Locked test set:** not used yet

## Cross-validation results

{results.to_markdown(index=False)}

## Decision

- **Selected model:** {best_name}
- CV macro F1: {best['cv_macro_f1']} (+/- {best['cv_macro_f1_std']})
- Baseline macro F1: {baseline['cv_macro_f1']}
- Beats baseline: {"Yes" if best['cv_macro_f1'] > baseline['cv_macro_f1'] else "No"}
- Target ({TARGET_MACRO_F1}) reached in CV: {"Yes" if best['cv_macro_f1'] >= TARGET_MACRO_F1 else "No"}

This choice is final. The selected model will be tested once on the locked test set,
and nothing will be changed after seeing the test results.
"""
    SELECTION_RECORD.write_text(text, encoding="utf-8")


def main():
    dev = load_dev()
    X, y = dev["clean_review"], dev["label"]

    results = compare_models(X, y)
    print("\n--- Cross-validation results (dev data) ---")
    print(results.to_string(index=False))

    # pick the best real model (the baseline is only for comparison)
    real_models = results[~results["model"].str.startswith("Baseline")]
    best_name = real_models.iloc[0]["model"]
    print(f"\nBest model: {best_name}")

    write_selection_record(results, best_name)

    # train the chosen model on ALL dev data and save it
    final_pipeline = make_pipeline(get_models()[best_name])
    final_pipeline.fit(X, y)
    joblib.dump({"model_name": best_name, "pipeline": final_pipeline}, MODEL_PATH)
    print("Saved model to:", MODEL_PATH)
    print("Saved selection record to:", SELECTION_RECORD)


if __name__ == "__main__":
    main()