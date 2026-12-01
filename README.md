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
