# Explainable News Popularity Prediction

Predicts whether a Mashable article will be **popular** (≥ 1,400 social-media shares) and explains each prediction with **LIME** and **SHAP**, deployed as a Streamlit web app.

- **Live app:** _link coming after deployment_
- **Dataset:** [Online News Popularity](https://archive.ics.uci.edu/dataset/332/online+news+popularity) (UCI, CC BY 4.0). 39,644 articles, 58 predictive attributes.

## Repository layout

| Path | Purpose |
|---|---|
| `common.py` | Paths, settings, data cleaning, fixed train/test split (shared by everything) |
| `eda.ipynb` | Exploratory data analysis |
| `train.py` | Model comparison, hyperparameter tuning, test evaluation, saves artifacts |
| `explainer_utils.py` | LIME/SHAP explanations, diagnostics, agreement metrics |
| `evaluate_explanations.py` | Explanation evaluation on test rows, case studies, seed stability |
| `app.py` | Streamlit app (loads saved artifacts, never retrains) |
| `data/` | Raw CSV, attribute descriptions, saved test-set row IDs |
| `experiments/` | Experiment records: CV results, test metrics, explanation evaluation |
| `artifacts/` | Saved model pipeline, explainer background sample, metadata |
| `report/` | Project report |

## Setup

Requires **Python 3.14**.

```bash
git clone https://github.com/MominaAli1/IML.git
cd IML
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install ipykernel            # only needed to run eda.ipynb
```

The dataset is included in `data/`. To download it again: <https://archive.ics.uci.edu/static/public/332/online+news+popularity.zip>, then place `OnlineNewsPopularity.csv` in `data/`.

## Reproduce the results

```bash
python train.py                  # writes experiments/ and artifacts/
python evaluate_explanations.py  # writes experiments/explanation_*.csv, seed_stability.csv
streamlit run app.py             # opens the app at http://localhost:8501
```

All randomness uses the seed in `common.py` (`SEED = 42`), and the test set is fixed by `data/test_ids.csv`.

## Data preparation (summary)

- Column names stripped of leading spaces; `url` and `timedelta` dropped (not predictive).
- Removed 1,181 empty articles (`n_tokens_content == 0`) and 1 corrupted row (`n_unique_tokens > 1`).
- Target: `popular = shares ≥ 1400`.
- Weekday and channel one-hot flags merged into two categorical features (`weekday`, `channel`; articles with no channel → `other`); `is_weekend` dropped as redundant.
- `kw_*` values of −1 kept as "no keyword data".

## Leakage safeguards

- `clean()` uses only fixed, row-level rules (no statistics learned from the data), so it is safe to run before the split. The target threshold (1,400) is fixed from the dataset authors, not computed from our data.
- The test set is fixed once (stratified, seed 42) in `data/test_ids.csv` and is used only for final scoring and explanation evaluation.
- All preprocessing (scaling, encoding) lives inside the sklearn pipeline and is re-fit in every CV fold. Hyperparameters are tuned on the training set only.
- The explainer background sample and the app's input ranges come from the training set only.
- Checked: no duplicate articles, no train/test rows with identical features, and no single feature that nearly determines the target (best univariate AUC 0.62). The keyword-share features (`kw_*`) don't include the article's own shares (e.g. the most-shared article, 843,300 shares, has `kw_max_max` = 690,400). Matches between `self_reference_*` and an article's own shares occur at chance level.
- Known limitation: the `kw_*` and `self_reference_*` features use other articles' share counts as of the data-collection date (Jan 2015), which can include articles published later. This comes from how the dataset was built and is discussed in the report.
