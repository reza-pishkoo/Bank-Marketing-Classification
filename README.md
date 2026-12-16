# Predicting Term-Deposit Subscriptions — Bank Marketing Campaign

Final project for **MATH 550 (Statistical Consulting), University of Southern California, Fall 2026**.

A Portuguese bank phoned clients to sell a term deposit. Using the
[UCI Bank Marketing dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing)
(`bank-additional-full.csv`, 41,188 calls, 20 inputs), I built and validated classifiers that predict
**which clients will subscribe**, using only what is known *before* the call.

## Highlights

- **Imbalanced target:** only 11.3% of clients subscribe, so models are compared by **balanced accuracy**
  (plus AUC, FNR and FPR), with stratified splits and repeated stratified k-fold CV.
- **No leakage:** `duration` (length of the call) is dropped because it is only known after the call.
  It is used once as a benchmark (balanced accuracy 0.873 with it vs. 0.740 without).
- **Predictor ranking** with conditional entropy H(y | X) and the χ² statistic.
- **Models:** Logistic Regression, LinearSVC, Ridge classifier, Categorical Naive Bayes, and a
  Stacking ensemble — with and without **PCA**.
- **Preprocessing study:** one-hot vs. ordinal encoding, k-means binning of numeric features,
  SMOTE vs. class weights, regularization strength.
- **Feature selection:** greedy forward selection vs. entropy/χ² rankings, with the
  **one-standard-error rule** to pick the smallest good model.
- The test set (33%, 13,589 clients) is held out and used only once for the final validation.

## Results (held-out test set)

| Model | # predictors | Test bal. acc. | Test AUC | FNR | FPR |
|---|---|---|---|---|---|
| **Logistic regression** | 5 | **0.740** | 0.787 | 0.383 | 0.136 |
| LinearSVC | 6 | 0.740 | 0.787 | 0.385 | 0.135 |
| Ridge (no intercept) | 4 | 0.740 | 0.786 | 0.384 | 0.136 |
| Categorical NB | 13 | 0.739 | 0.787 | 0.411 | 0.111 |
| Stacking | 4 | 0.740 | 0.786 | 0.383 | 0.136 |
| Stacking + PCA | 8 PCs | 0.735 | 0.786 | 0.333 | 0.197 |

CV and test balanced accuracy agree within 0.002 for every model, so the selection did not overfit.

**Recommended model:** logistic regression with 5 predictors (`euribor3m`, `month`, `emp_var_rate`,
`poutcome`, `pdays`) and class weights — as accurate as the stacking ensemble and far simpler to explain.

**What it means for the bank:** calling the 19% of clients the model flags reaches **62% of all subscribers**;
36.5% of flagged clients subscribe, versus 11.3% when calling at random.

**What drives subscription:** the economic context at the time of the call (Euribor 3-month rate, employment
indicators, consumer confidence), the month, and the outcome of previous campaigns. The client's own
profile (job, education, loans) adds almost nothing.

<p align="center">
  <img src="docs/roc.png" width="45%"/>
  <img src="docs/ranking.png" width="53%"/>
</p>

<p align="center"><img src="docs/selection.png" width="100%"/></p>

## Repository structure

```
bank_functions.py   data loading, entropy/χ² rankings, data_preprocessing, predictive_algo, model_validation
final_analysis.py   runs every study of the report, stage by stage
data/               bank-additional-full.csv (UCI, CC BY 4.0)
figures/            figures produced by final_analysis.py
report/             LaTeX source of the full write-up (compile final_project.tex)
docs/               PNG previews for this README
```

## Reproducing

```bash
pip install -r requirements.txt

python final_analysis.py rank      # Task 1: predictor ranking + duration benchmark
python final_analysis.py prep      # Task 2: preprocessing study
python final_analysis.py reg       # regularization study
python final_analysis.py config    # stacking configuration
for m in lr svc ridge nb stack; do python final_analysis.py select $m; done   # feature selection
python final_analysis.py pca       # Task 4: stacking with PCA
python final_analysis.py final     # Task 5: final validation, ROC and confusion matrices
```

Intermediate results are cached in `results/`; figures are written to `figures/`.
Some stages run in parallel (`joblib`, up to 10 jobs) and take a while.

## Data

Moro, S., Cortez, P., & Rita, P. (2014). *A data-driven approach to predict the success of bank
telemarketing.* Decision Support Systems, 62, 22–31. Dataset from the UCI Machine Learning Repository
(CC BY 4.0).
