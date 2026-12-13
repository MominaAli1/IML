# Explainable News Popularity Prediction

Predicts whether a Mashable article will be **popular** (≥ 1,400 social-media shares) and explains each prediction with **LIME** and **SHAP**, deployed as a Streamlit web app.

- **Internal planning log:** [PLAN.md](PLAN.md) (project plan, decisions and task list; not needed to use the app).
- **Live app:** https://iml-news.streamlit.app/ (free hosting: if it's asleep, click "wake up" and wait about a minute)
- **Report:** [report/report.md](report/report.md)
- **Dataset:** [Online News Popularity](https://archive.ics.uci.edu/dataset/332/online+news+popularity) (UCI, CC BY 4.0). 39,644 articles, 58 predictive attributes.

## Repository layout

| Path | Purpose |
|---|---|
| `common.py` | Paths, settings, data cleaning, fixed train/test split, the 30 evaluation rows (shared by everything) |
| `eda.ipynb` | Exploratory data analysis |
| `train.py` | Model comparison, hyperparameter tuning, SHAP gate, saves the model, background sample, metadata and explainers (never looks at test labels) |
| `test_metrics.py` | Scores every tuned model once on the test set; bootstrap of the AUC gap to the baseline |
| `explainer_utils.py` | LIME/SHAP explanations, saving and loading the explainers, agreement metrics, the bar chart used by the app and the report |
| `evaluate_explanations.py` | Explanation evaluation on 30 test rows, case studies, seed stability |
| `investigate_cases.py` | Tests the reasons behind the case-study results (writes `experiments/case_investigation.json`) |
| `app.py` | Streamlit app (loads saved artifacts, never retrains) |
| `ui.py`, `.streamlit/config.toml` | Look of the app: styles, colours, font and the HTML for the answer, bars and tables |
| `tests/` | Automated tests (`pytest -q`): data split, SHAP additivity (including random forests), LIME/SHAP feature mapping, agreement math, model choice, case studies, bootstrap, artifact consistency, saved explainers equal rebuilt ones, app run and input validation |
| `requirements.in` | Top-level dependency pins; `requirements.txt` is the full lock compiled from it |
| `data/` | Raw CSV, attribute descriptions, saved test-set row IDs |
| `experiments/` | Experiment records: CV results, test metrics, explanation evaluation |
| `artifacts/` | Saved model pipeline, SHAP explainer, LIME setup, explainer background sample, metadata (`tuned_models/` is git-ignored: only a full `train.py` run creates it) |
| `figures/` | EDA charts, ROC curves, confusion matrix, case-study and seed-stability plots |
| `report/` | Project report |

## Setup

Requires **Python 3.14**.

```bash
git clone https://github.com/MominaAli1/IML.git
cd IML
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt   # app + tests + notebook (the deployed app only needs requirements.txt)
```

To change dependencies, edit `requirements.in`, then recompile the lock:
`uv pip compile requirements.in --python-version 3.14 --universal -o requirements.txt`

The dataset is included in `data/`. To download it again: <https://archive.ics.uci.edu/static/public/332/online+news+popularity.zip>, then place `OnlineNewsPopularity.csv` in `data/`.

## Reproduce the results

```bash
python train.py --quick          # first draft: LR + XGBoost, small search (~2 min) -> artifacts/, experiments/
python train.py                  # full run: 4 models, 5-fold CV (slow); also saves artifacts/tuned_models/
python test_metrics.py           # test-set scores of every tuned model (needs artifacts/tuned_models/)
python evaluate_explanations.py  # LIME/SHAP evaluation on 30 test rows, case studies, seed stability
python investigate_cases.py      # checks why LIME and SHAP disagree in the case studies
pytest -q                        # all tests should pass
streamlit run app.py             # opens the app at http://localhost:8501
```

Run order for the full results: `train.py`, then `test_metrics.py`, then `evaluate_explanations.py`, then `investigate_cases.py`.
`test_metrics.py` needs the git-ignored `artifacts/tuned_models/` that a full `train.py` run creates (it stops with a message if
the saved artifacts come from `--quick` or a model file is missing), and it refuses to run twice unless `--force` is given.

`eda.ipynb` reproduces the EDA figures (`figures/eda_*.png`) and tables (`experiments/eda_*`).

Options:
- `python train.py --n-iter 5` overrides the number of hyperparameter settings per model.
- `python train.py --quick` refuses to overwrite artifacts from a full run (metadata says `trained_with: "full"`); add `--force` to overwrite them anyway.
- `python evaluate_explanations.py --n-obs 50` is an optional larger check on 50 test rows (the 30 rows are the first 30 of them). Its files get an `_n50` suffix, so the main 30-row results and figures are not overwritten.

All randomness uses the seed in `common.py` (`SEED = 42`), and the test set is fixed by `data/test_ids.csv`.

## Deployment and MLOps notes

- The app loads saved artifacts only and never retrains: the model (`best_model.joblib`), the SHAP explainer (`shap_explainer.joblib`), LIME's saved state (`lime_setup.joblib`), the background sample and the metadata. `train.py` writes all of them.
- LIME's `LimeTabularExplainer` can't be pickled (its discretizer contains lambdas), so `lime_setup.joblib` holds the explainer's state instead (background data, category lists, feature order). The seeded LIME explainer is created from it on every request, so each explanation is reproducible and no random state is shared. The loaded files are cached with `st.cache_resource`.
- If an explainer file is missing or can't be loaded (for example after a library version change), the app rebuilds it from `artifacts/background_sample.csv` and logs a warning.
- Dependency versions are pinned in `requirements.txt`. Saved models are only guaranteed to load with the same scikit-learn / LightGBM / XGBoost / SHAP versions used to train them.
- `artifacts/` and `experiments/` are committed so Streamlit Community Cloud can load them. GitHub rejects files over 100 MB: if a large random forest wins and its files are too big, shrink its search space in `train.py` or deploy a boosted model.
- Streamlit Community Cloud: choose this repo, branch `main`, main file `app.py`, and under Advanced settings select Python 3.14 (or the closest available version, then re-pin `requirements.txt` to match).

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
