# Model Selection Record

**Date:** 2026-12-02
**Data used:** development set only, 5-fold stratified cross-validation (seed 42)
**Locked test set:** not used yet

## Cross-validation results

| model                     |   cv_macro_f1 |   cv_macro_f1_std |   train_macro_f1 |   cv_accuracy |   fit_time_sec |
|:--------------------------|--------------:|------------------:|-----------------:|--------------:|---------------:|
| Logistic Regression       |        0.7061 |            0.0083 |           0.8638 |        0.8261 |           2.26 |
| Multinomial Naive Bayes   |        0.5476 |            0.0049 |           0.5711 |        0.8325 |           1.95 |
| Decision Tree (depth 30)  |        0.5223 |            0.0114 |           0.9344 |        0.6947 |           3.66 |
| Decision Tree (no limit)  |        0.519  |            0.0077 |           1      |        0.7051 |           3.97 |
| Decision Tree (depth 10)  |        0.4915 |            0.0101 |           0.6074 |        0.5891 |           2.67 |
| Baseline (majority class) |        0.2828 |            0      |           0.2828 |        0.7366 |           2.07 |

## Decision

- **Selected model:** Logistic Regression
- CV macro F1: 0.7061 (+/- 0.0083)
- Baseline macro F1: 0.2828
- Beats baseline: Yes
- Target (0.75) reached in CV: No

This choice is final. The selected model will be tested once on the locked test set,
and nothing will be changed after seeing the test results.
