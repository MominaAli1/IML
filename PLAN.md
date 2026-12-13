# PLAN.md: Explainable News Popularity App

> **For humans and AI coding agents.** This file is the single source of truth for the project. Read it fully before changing code. Decisions in §4 are **settled**: they came out of a structured review backed by measurements. Don't reopen them without new measured evidence; if you have some, write it in §9 (Decision log) first.

---

## 00. Handoff: read this first if you're picking up the project
Phase 1 (a working first draft) and Phase 2 (T8–T11) are **done, merged into `main` and deployed**: the live app at https://iml-news.streamlit.app/ runs the tuned XGBoost model. The report is in progress (`report/`). What remains is **T12 and the rest of Phase 3 (T13–T17 in §6)**, being handed to the other team member. If you're that member's AI agent, start here.

**Setup (one time)**
1. Ask the repo owner to add your GitHub account as a collaborator (repo → Settings → Collaborators). Without that you can't push.
2. Install **Python 3.14**. The pinned packages in `requirements.txt` are locked for 3.14; another version may fail to install or to load the saved model.
3. Clone, create a venv, then `pip install -r requirements-dev.txt` (see §3 / README).
4. Check that everything works before changing anything: `pytest -q` should report **33 passed**, and `streamlit run app.py` should open the app locally.

**How the live app works**
- It runs on Streamlit Community Cloud, on the **repo owner's** Streamlit account, and **redeploys automatically from `main`** on every push.
- Anything pushed to `main` goes live, so work on a branch and merge only when `pytest -q` passes.
- If the live app breaks after a push, only the repo owner can see its logs or reboot it. Tell them.
- The live URL (https://iml-news.streamlit.app/) is in README.md.

**What to do next**
1. The full results already exist (§0): don't rerun `python train.py` or `test_metrics.py` (the test set is scored once). To check the code, run `pytest -q` and `python evaluate_explanations.py` (30 rows; it takes under a minute).
2. **T12**, the case analysis, using `experiments/case_studies.csv`, `seed_stability*` and `figures/case_*`. Then Phase 3 (T13–T17).
3. Keep **§0** and the checkboxes up to date as you finish tasks.
4. Add any change of approach to the **§9 decision log** before changing §4.

**Team requirements from the brief (don't skip)**
- **Both members must understand everything.** Keep the teach-backs and `report/viva-questions.md` (T16), even though one person is doing most of the remaining work.
- **The report needs individual contributions.** Keep a contributions log from now on. Phase 1 (T0–T7 and the readability work in T13) plus the planning were done by the member who handed over.
- **AI-tool declaration:** record which AI tools you use and for what, for report §4.
- **Attribution (team preference):** don't add AI co-author or "generated with" lines to commits, pull requests or files.

---

## 0. Current status
- **Done:**
  - dataset, cleaning code, fixed split, leakage checks, environment (Python 3.14)
  - **Phase 1, T0–T6:**
    - **T0 EDA:** notebook plus figures and tables
    - **T1** feature drops (43 features)
    - **T2** `train.py --quick`: LR CV AUC 0.708, XGBoost 0.738
    - **T3** pinned lock with `xgboost-cpu`
    - **T4** explainers: SHAP error about 1e-7, LIME R² 0.10–0.29
    - **T5** tests: 15 passing
    - **T6** working app, verified end to end in a browser
  - **T7:** deployed on Streamlit Cloud (add the URL to README.md)
  - **T13, pulled forward (readability):** plain-English labels and help for every input (`feature_labels.json`, checked against the dataset's `.names` file and the value ranges), grouped advanced inputs, intro + sidebar, "How to read this" under every result, results that stay on screen, a clearer summary. 17 tests passing.
  - **Phase 2, merged into `main`:**
    - **T8** full training (`python train.py`), selection rule D2: CV AUC LR 0.708, XGBoost 0.741, LightGBM 0.742, RandomForest 0.727. **XGBoost deployed**, chosen by the 1-SD simplicity rule (LightGBM is only 0.0007 better). All three black-box models pass the SHAP gate: XGBoost 2.6e-7, LightGBM 1.1e-4, RandomForest 5.4e-9 (after the RF correction in §9)
    - **T9** test set (7,693 rows), scored once: ROC-AUC LR 0.709, XGBoost 0.745, LightGBM 0.746, RandomForest 0.729. XGBoost: accuracy 0.682, F1 0.708. AUC gap XGBoost minus LR **+0.037** (95% bootstrap CI 0.030 to 0.044)
    - **T10** the tuned model is deployed: https://iml-news.streamlit.app/
    - **T11** `evaluate_explanations.py` on the 30 evaluation rows (the brief's number): LIME R² mean 0.206 (median 0.207, range 0.10–0.31); SHAP max |error| 1.5e-7; top-3 agreement mean 0.72; directional agreement 1.0 on the 29 rows where it is defined. Seed stability on row 29675: mean pairwise Jaccard 0.70, `channel` and `weekday` in the top 3 for all 5 seeds. The optional 50-row check (`--n-obs 50`, `_n50` files) gives mean R² 0.204 and top-3 agreement 0.70. See §9
    - the app and `evaluate_explanations.py` load the saved SHAP explainer and LIME setup from `artifacts/` (see §9)
    - 33 tests passing
- **Now:** **T12** (case analysis) and the report (`report/`). T13's remaining parts (screenshots for the report) can be taken from the live app.
- **Next after that:** Phase 3 (polish, report, submission), also in §6.
- **Task map:**
  - Phase 1: T0 EDA, T1 drops, T2 quick training, T3 dependencies, T4 explainers, T5 tests, T6 interface, T7 test deploy
  - Phase 2: T8 full tuning, T9 test metrics + trade-off, T10 swap model, T11 explanation evaluation, T12 case analysis
  - Phase 3: T13 app polish, T14 README, T15 report, T16 understanding checks, T17 final checks + submit

Update this section when a phase is finished.

---

## 1. The assignment in brief
University ML course project (team of 2). Full brief: *"Project 2: Building and Deploying an Explainable ML Application"*. Requirements:
1. **Model:** public tabular dataset (≥ 25k rows, > 15 useful features). EDA + cleaning. Interpretable baseline (logistic regression) vs ≥ 2 black-box models. Systematic CV hyperparameter tuning, held-out test metrics, **no data leakage**. Discuss accuracy vs interpretability.
2. **App** (free host, e.g. Streamlit Community Cloud). Takes ONE observation, **validates input**, and shows:
   - predicted class + class probabilities
   - LIME and SHAP local explanations (charts)
   - **LIME diagnostics:** weighted fidelity R², black-box prediction, surrogate prediction
   - **SHAP diagnostics:** baseline (expected value), reconstructed output, absolute reconstruction error, and the **scale** (probability / log-odds / raw)
   - **Agreement:** top-3 feature agreement = |top3(LIME) ∩ top3(SHAP)| / 3, plus directional agreement on the shared features. Both methods must explain the **same output** and use the **original input features**
   - plain-language interpretation for non-technical users, **including limitations**
3. **Evaluation:** 30 random test rows (the older brief also mentioned 50; 50 is only an optional extra check here). Mean/median of LIME fidelity, SHAP error, top-3 agreement, directional agreement. 3 case studies (high fidelity + agreement, low fidelity, strong disagreement). 5-seed LIME stability on one row.
4. **MLOps:** the app loads saved artifacts and **never retrains**. GitHub repo with code, experiment records, artifacts, pinned dependencies, README with reproduction steps.
5. **Report:** modeling workflow, explainability findings, app and deployment (with challenges), links, individual contributions, AI-tool declaration. **Both members must understand everything.**

---

## 2. Dataset and what already exists
- **Data:** UCI *Online News Popularity* (Mashable articles), `data/OnlineNewsPopularity.csv`, 39,644 rows × 61 columns.
- **Target:** `popular = shares >= 1400` (fixed threshold from the dataset authors; about 53% positive).
- **`common.py`: shared by everything; import from it, never copy its logic.**
  - `load_raw()`: reads the CSV and strips the leading spaces from column names.
  - `clean(df)`: row-level rules only (safe before the split):
    - removes 1,181 empty articles and 1 corrupted row → 38,462 rows
    - builds `popular`
    - merges 7 weekday flags → `weekday` and 6 channel flags → `channel` (no flag → `"other"`)
    - drops `url`, `timedelta`, `shares`, `is_weekend`
  - `load_clean()`, `get_split()` (train 30,769 / test 7,693, fixed by `data/test_ids.csv`), `split_xy()`, `feature_columns()`, `numeric_features()`.
  - Constants: `SEED=42`, `CATEGORICAL_FEATURES=["weekday","channel"]`, `N_EVAL_OBS=30`, `SHAP_GATE_OBS=50`, `N_LIME_SEEDS=5`, plus paths.
- **Stubs with fixed signatures:** `train.py`, `explainer_utils.py` (agreement functions already done), `evaluate_explanations.py`, `app.py`. **Keep these function names and arguments**; the two halves of the team code against them.

---

## 3. Setup (do this first)
Requires **Python 3.14**.
```bash
git clone https://github.com/MominaAli1/IML.git && cd IML
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install pytest ipykernel            # tests + notebook (dev only)
python -c "import common; print(common.load_clean().shape)"   # expect (38462, 47)
```
(After task T1 below the shape becomes `(38462, 44)`: 43 features + target.)

---

## 4. Settled technical decisions (with the evidence)
| # | Decision | Why (measured) |
|---|---|---|
| D1 | **Deployed model: XGBoost.** Compare LR (baseline), XGBoost, LightGBM, Random Forest. | In this environment (shap 0.54.1) SHAP's probability-scale explanation of **LightGBM is wrong by up to 0.054** (shap's own additivity check fails; depends on LightGBM settings). XGBoost is exact (~1e-7) and RF is ~3e-5. Untuned CV AUC: XGBoost 0.7402, LightGBM 0.7400, RF 0.729, LR 0.708, so XGBoost costs nothing. |
| D2 | **Model selection rule:** a model is *admissible* only if its SHAP probability reconstruction error is **< 1e-3** on all eval rows and its saved file is **< 100 MB**. Among admissible models, take the best mean 5-fold CV ROC-AUC, preferring the simpler one within 1 SD. | GitHub blocks files > 100 MB (a 300-tree RF measured 122.7 MB). The 0.05 SHAP error would look like a bug to a marker. |
| D3 | **Drop 3 redundant features** (→ 43 features): `n_non_stop_words` (constant), `rate_negative_words` (\|r\| = 0.997 with `rate_positive_words`), `n_non_stop_unique_tokens` (\|r\| = 0.884 with `n_unique_tokens`). Rule: "constant, or near-duplicate pair (\|r\| > 0.85) whose removal costs < 1 SD of CV AUC". | Measured AUC change: none (XGBoost 0.7402 → 0.7399). Near-duplicates split credit between features and blur the LIME/SHAP agreement. |
| D4 | **Both methods explain P(popular) on the probability scale.** | Required: "same model output". Say "probability of popular" everywhere. |
| D5 | **SHAP:** `shap.TreeExplainer(model_step, data=<exactly 100 preprocessed training rows>, model_output="probability", feature_perturbation="interventional")`. Sum the one-hot SHAP columns back into `weekday`/`channel`. | With > 100 background rows shap **silently subsamples to 100**, and the baseline came out wrong (0.5029 vs a true mean of 0.5382). |
| D6 | **LIME:** `LimeTabularExplainer` on the **original 43 features**, `weekday`/`channel` label-encoded (pass `categorical_features` + `categorical_names`), a predict wrapper decodes them back to strings and calls `pipeline.predict_proba`. `discretize_continuous=True`, `mode="classification"`, `explain_instance(..., labels=(1,), num_features=10, num_samples=5000)`, fixed `random_state`, 1000-row training background. Fidelity R² = `exp.score`, surrogate prediction = `exp.local_pred[0]`. Take features from `exp.as_map()[1]` (column indices), **never by parsing rule text** like `"x <= 3.2"`. | Measured: about 0.4 s per explanation; R² is typically 0.12–0.26 (low fidelity is normal for this data). |
| D7 | **In the app, create the seeded LIME explainer per request** (from the saved `LimeSetup`) with the fixed seed; cache only the loaded artifacts (`st.cache_resource`). | The constructor takes 0.03–0.23 s. A shared cached explainer has shared random state, which isn't thread-safe and isn't reproducible. |
| D8 | **Evaluation:** 30 random test rows (seed 42) is the main result everywhere. `--n-obs 50` is an optional larger check (`_n50` files). The SHAP admissibility gate in `train.py` keeps its own 50 rows (`SHAP_GATE_OBS`). | The updated brief asks for 30 random test rows. The old brief also mentioned 50 and the project first treated 50 as the main result; the 30 rows are the first 30 of those 50, so the values are identical. |
| D9 | **Dependencies:** top-level pins in `requirements.in`; full lock compiled with `uv pip compile requirements.in --python-version 3.14 --universal -o requirements.txt`. Use **`xgboost-cpu`**, not `xgboost`. | Unpinned transitive dependencies have broken apps on Streamlit Cloud (a Streamlit/Starlette clash). On Linux `xgboost` pulls a 207 MB GPU library; `xgboost-cpu` is 5.8 MB. Streamlit Cloud supports Python 3.14 (choose it in the deploy dialog). |
| D10 | **Leakage rules:** all preprocessing inside the sklearn `Pipeline`; tuning by CV on train only; the test set is used once for final scoring; background samples and app input ranges/defaults come **from the training set only**. | Required by the brief. |

---

## 5. Phase 1: First working draft (do this now)
**Goal:** run `streamlit run app.py`, enter or load an article, and see: prediction + probabilities, LIME chart + diagnostics, SHAP chart + diagnostics (scale stated), agreement, and a simple plain-language summary, using a **quick** XGBoost model (not tuned yet). Automated tests pass, and a test deploy on Streamlit Cloud works.

**Order and dependencies:** T0 → T1 → T2 → (T4) → T5 → T6 → T7. B can do T3 while A does T0–T2. T2's artifacts unblock everything after it.

> **Note:** Phase 1 is finished, so the tasks below describe what was built and why. They are kept as the record of the original plan; the code and §9 are the final word where they differ.

### T0: Exploratory data analysis (owner: A)
Work in `eda.ipynb` and load data **only** through `common.py`. Describing the raw data is fine on the full dataset, but any number that **informs a modeling decision** (correlations, target relationships, feature signal) must be computed on the **training split only** (`common.get_split()`), so no test information leaks into choices. Save every figure to `figures/` and every table to `experiments/`. The report reuses them.

| # | Check | Output files | Decision it supports |
|---|---|---|---|
| 1 | Overview: shape, dtypes, a short description per column (from `data/OnlineNewsPopularity.names`) | `experiments/eda_overview.csv` | Dataset meets ≥ 25k rows and > 15 features |
| 2 | Data quality: missing values, duplicate URLs, empty articles (`n_tokens_content == 0`, expect 1,181), corrupted row (`n_unique_tokens > 1`, expect 1), negative values per column | `experiments/eda_quality.csv` | The removals in `clean()` |
| 3 | Target: histogram of `shares` (log x-axis), median (= 1400), class balance after the threshold | `figures/eda_target.png` | Binary target at 1400 and roughly balanced classes |
| 4 | Distributions: skewness per numeric feature, histograms of the 8 most skewed (log scale), outlier counts (1.5 × IQR) | `experiments/eda_skew.csv`, `figures/eda_distributions.png` | No transforms for trees. LR gets scaling only (a log transform was measured and didn't help: CV AUC 0.7066 vs 0.7082) |
| 5 | The `kw_*` −1 values: count per column, popularity rate for rows with vs without −1 | `experiments/eda_kw_minus1.csv` | Keep −1 as an informative value |
| 6 | Correlations (train): heatmap, every pair with \|r\| > 0.85, constant or near-constant features (std ≈ 0) | `figures/eda_corr_heatmap.png`, `experiments/eda_high_corr.csv` | D3: the 3 feature drops |
| 7 | Categoricals (train): popularity rate by `channel` and by `weekday` | `figures/eda_by_channel.png`, `figures/eda_by_weekday.png` | Keep both as grouped categoricals. Material for the plain-language text |
| 8 | Feature signal (train): univariate ROC-AUC of every numeric feature vs `popular`, top-15 bar chart | `experiments/eda_univariate_auc.csv`, `figures/eda_univariate_auc.png` | Leakage check: no single feature should be near-perfect (expect max ≈ 0.62) |
| 9 | **Cleaning-decisions table:** one row per decision (what, why, evidence file) | `experiments/eda_cleaning_decisions.md` | Goes straight into report §1 |

- If the numbers contradict §4 (e.g. a drop isn't justified), stop and record it in §9 before T1.
- **Done when:** the notebook runs top to bottom after "Restart & Run All", all files above exist, and the decisions table is written. Clear outputs before committing.

### T1: Apply the feature drops (owner: A)
- In `common.py`, add `"n_non_stop_words"`, `"n_non_stop_unique_tokens"`, `"rate_negative_words"` to `DROP_COLS`, and replace the "likely redundant" comment with the D3 rule.
- **Done when:** `common.load_clean().shape == (38462, 44)`, and `data/test_ids.csv` is unchanged (rows are not affected).

### T2: `train.py` quick mode → artifacts (owner: A)
Implement the stubbed functions so `python train.py --quick` works. Keep `--n-iter`, and add `--quick`, which trains **LR + XGBoost only** with a tiny search (e.g. 2 iterations, 3-fold CV) for speed.
- **Preprocessing:** `ColumnTransformer` with `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` on `weekday`, `channel`. Numeric columns pass through for trees and get `StandardScaler` for LR. Inside a `Pipeline([("pre", ...), ("model", ...)])`.
- **XGBoost:** `XGBClassifier(objective="binary:logistic", eval_metric="logloss", random_state=42, n_jobs=-1)`. Starting point for quick mode: `n_estimators=300, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8`.
- **Outputs (exact names and formats; the app depends on them):**
  - `artifacts/best_model.joblib`: the whole fitted Pipeline (`joblib.dump`).
  - `artifacts/background_sample.csv`: **1000 random training rows** (seed 42) with **raw features** (strings for categoricals), no target. SHAP uses the **first 100 rows**, LIME all 1000.
  - `artifacts/metadata.json`:
    ```json
    {
      "model_name": "XGBoost",
      "trained_with": "quick | full",
      "target": "popular", "threshold_shares": 1400,
      "features": ["...43 names in training column order..."],
      "categorical": {"weekday": ["friday", "..."], "channel": ["bus", "..."]},
      "numeric": {"<name>": {"min": 0.0, "max": 1.0, "median": 0.5, "integer": true}},
      "defaults": {"<every feature>": "<train median, or train mode for categoricals>"},
      "cv_auc": {"LogisticRegression": 0.0, "XGBoost": 0.0},
      "test_metrics": {},
      "versions": {"python": "3.14.x", "sklearn": "...", "xgboost": "...", "shap": "..."}
    }
    ```
    `min`/`max`/`median` come from the **training set only**. Set `integer: true` when every training value is a whole number (counts such as `num_imgs`).
  - `experiments/cv_results.csv` (every setting tried), `experiments/model_comparison.csv` (best per model).
  - In quick mode, leave `test_metrics` empty. The test set is scored only in Phase 2 full runs.
- **Done when:** `python train.py --quick` finishes in a few minutes and writes all files above. The XGBoost CV AUC is about 0.74.

### T3: Dependencies lock (owner: B)
- Create `requirements.in` with the top-level packages: numpy, pandas, scikit-learn, **xgboost-cpu** (same version as the current xgboost, 3.4.1), lightgbm, shap, lime, matplotlib, joblib, streamlit, at the versions in the current `requirements.txt`.
- Run `pip install uv` if needed, then `uv pip compile requirements.in --python-version 3.14 --universal -o requirements.txt`.
- Locally `pip uninstall xgboost` then `pip install -r requirements.txt`, and confirm `artifacts/best_model.joblib` still loads and predicts.
- Add `requirements-dev.txt` containing `-r requirements.txt`, `pytest`, `ipykernel`.
- **Done when:** a fresh venv installs from `requirements.txt` and loads the model.

### T4: `explainer_utils.py` (owner: B)
Implement the stubs exactly as D4–D6 describe. The model passed in is the **fitted Pipeline**, and rows are **raw** one-row DataFrames with the 43 feature columns.
- `predict_popular(model, X)` → `model.predict_proba(X)[:, 1]`.
- `build_shap_explainer(model, background)` → TreeExplainer on `model["model"]` with `model["pre"].transform(background.head(100))`.
- `explain_shap(explainer, model, x)` → dict with `values` (**original feature → value**, one-hot summed back by matching `get_feature_names_out()` prefixes `weekday_` / `channel_`), `base_value`, `reconstructed`, `model_output`, `abs_error`, `scale = OUTPUT_SCALE`.
- `build_lime_explainer(background, feature_names, categorical_features)` → label-encodes the categoricals using the category lists (store the encoders/category lists on the returned object or return a small wrapper), with a fixed `random_state`.
- `explain_lime(explainer, model, x, seed, num_features=10)` → dict with `weights` (original feature → weight), `fidelity_r2`, `surrogate_pred`, `model_pred`.
- LIME's perturbed samples contain **integer codes** for `weekday`/`channel`. The predict wrapper must round them and map them back to the category **strings** before calling the Pipeline. The OneHotEncoder only knows the strings.
- Keep `top_k_agreement` and `directional_agreement` as they are. Change `top_k` to break ties deterministically: sort by `(-abs(weight), feature_name)`.
- Don't tune LIME's `kernel_width` or switch off discretization to inflate fidelity. Low R² is a finding to report, not something to hide.
- **Done when:** the tests in T5 pass.

### T5: Automated tests (owner: B writes, A reviews)
Create `tests/` and make `pytest` pass. Use the T2 artifacts.
- `tests/test_common.py`: 43 features; train/test don't overlap; the test IDs file is reproducible; no target column in the features.
- `tests/test_explainer_utils.py`, using the **first 10 of the evaluation rows** (`test.sample(50, random_state=42).head(10)`; the evaluation rows are the first 30 of that sample), so tests and evaluation use the same rows:
  - SHAP `abs_error < 1e-3`.
  - The SHAP and LIME feature keys are a subset of the 43 original names, and `weekday`/`channel` appear as single keys (no one-hot names).
  - LIME `model_pred` equals `predict_popular` for the row.
  - `0 <= fidelity_r2 <= 1`.
  - The same seed gives identical LIME weights.
  - Agreement: hand-made dicts give known answers (e.g. top-3 overlap 2/3, directional `None` when there is no overlap).
- `tests/test_app.py`: `streamlit.testing.v1.AppTest.from_file("app.py").run()` without exceptions. Loading the sample article and submitting shows the prediction and diagnostics. An out-of-range input shows a validation error and **no prediction**.
- **Done when:** `pytest -q` is green.

### T6: Basic interface `app.py` (owner: B)
Keep it simple: correctness over looks.
1. **Load once** (`@st.cache_resource`): the Pipeline, `background_sample.csv`, `metadata.json`, and the SHAP explainer.
2. **Input:**
   - `selectbox` for `weekday`/`channel` and `number_input` for the numeric features
   - for integer features (`integer: true` in metadata), use `step=1` and `format="%d"`
   - show about 10 understandable features up front (e.g. `n_tokens_title`, `n_tokens_content`, `num_hrefs`, `num_imgs`, `num_videos`, `num_keywords`, `global_sentiment_polarity`, `title_sentiment_polarity`, `weekday`, `channel`), with the rest inside an expander, pre-filled with defaults from metadata
   - **widget keys (needed by the T5 app tests):** each input widget's `key` is **exactly its feature name**
   - a `st.button("Load a random sample article", key="load_sample", on_click=...)` whose **callback** writes a random background row into `st.session_state[<feature>]`. It has to be a callback, because session state can't be changed after the widgets are drawn
   - a `st.button("Predict", key="predict")`. Don't use `st.form`; plain widgets are simpler to test
3. **Validation (`validate(inputs, metadata)`):** every feature present, numeric, within the training [min, max], whole number where `integer` is true, and category in the allowed list. Show all errors and **stop before predicting**.
4. **Prediction:** the class ("Popular" / "Not popular") and both class probabilities.
5. **LIME:** a horizontal bar chart of the top 10 weights, plus fidelity R², black-box probability and surrogate prediction.
6. **SHAP:** a horizontal bar chart of the top 10 contributions, plus baseline, reconstructed output, model output, |error|, and the text "Scale: probability of 'popular'".
7. **Agreement:** top-3 lists side by side, top-3 agreement (x/3), and directional agreement (or "not defined: no shared features").
8. **Plain-language summary (draft):** template text, e.g. "The model thinks this article is **likely popular (62%)**. The biggest factors pushing it up were …; pushing it down were …". Add a fixed limitations box:
   - these explanations are approximations
   - LIME is a local linear fit (low R² means less trustworthy)
   - SHAP depends on the background sample
   - correlation is not causation
   - the model is about 74% AUC, so it is often wrong
- **Done when:** the app runs locally and T5's app tests pass.

### T7: Test deploy (owner: B)
- Push to `main`. On share.streamlit.io: New app → repo `MominaAli1/IML`, branch `main`, file `app.py`, Advanced settings → **Python 3.14** → Deploy.
- If the Cloud log shows `libgomp.so.1: cannot open shared object file` (XGBoost and LightGBM need OpenMP on Linux), add a `packages.txt` file in the repo root containing the single line `libgomp1`, then redeploy.
- Record every problem and fix in `report/deploy-log.md` (this feeds the report's "deployment challenges" section).
- **Done when:** the public URL loads, predicts and shows both explanations. Put the URL in README.md.

### Phase 1 definition of done
- [ ] T0–T7 done, `pytest -q` green, and the app is live at a public URL.
- [ ] Both members have run the app locally and read each other's code. In the PR review comment, the reviewer writes one line on what the code does and why.

---

## 6. Phase 2 and Phase 3 (after the first draft works)

### Phase 2: Full results
**Order:** T8 → T9 → T10, with T11 starting as soon as T10 is done, then T12.

#### T8: Full training and model selection (owner: A)
Run `python train.py` (full mode, no `--quick`). All 4 models use `RandomizedSearchCV(scoring="roc_auc", cv=StratifiedKFold(5, shuffle=True, random_state=42), random_state=42, n_jobs=-1)` on the **training set only**, with preprocessing inside the Pipeline. Default `--n-iter` budgets per model:

| Model | Iterations | Search space (suggested) |
|---|---|---|
| Logistic regression (scaled numerics) | 20 | `C` log-uniform 1e-3 to 1e2, `penalty` l1/l2, `solver="saga"`, `max_iter=3000` |
| XGBoost | 30 | `n_estimators` 200–800, `max_depth` 3–8, `learning_rate` log-uniform 0.01–0.2, `subsample` 0.6–1, `colsample_bytree` 0.5–1, `min_child_weight` 1–10, `reg_lambda` log-uniform 0.1–10 |
| LightGBM | 20 | `n_estimators` 200–800, `num_leaves` 15–127, `learning_rate` 0.01–0.2, `min_child_samples` 10–100, `subsample` 0.6–1 with `subsample_freq=1`, `colsample_bytree` 0.5–1 |
| Random Forest | 10 | `n_estimators` 100–200, `max_depth` 6–15, `min_samples_leaf` 1–20, `max_features` sqrt/0.3/0.5, `max_samples` 0.5–1 |

- Record for every setting tried: the parameters, mean and SD of CV AUC, and fit time. Output: `experiments/cv_results.csv`.
- Best per model, plus its saved-file size in MB and its **SHAP additivity check** (max |error| on the 50 SHAP-gate rows, via `explainer_utils.explain_shap`). Output: `experiments/model_comparison.csv`.
- Apply the **D2 selection rule** and write the chosen model and the reason to `experiments/final_model.json`.
- Refit the chosen model on the full training set and save the T2 artifacts again (`best_model.joblib`, `background_sample.csv`, `metadata.json` with `trained_with: "full"`).
- Don't commit model files other than `best_model.joblib`. Keep the RF file out of git unless RF is chosen.
- **Done when:** all the files above exist, and the chosen model passes the additivity gate (< 1e-3).

#### T9: Test-set results and the accuracy vs interpretability trade-off (owner: A)
- Score **each** tuned model **once** on the test set: ROC-AUC, accuracy, F1, log-loss, plus the confusion matrix of the chosen model. Output: `experiments/test_metrics.json`.
- Figures: `figures/roc_curves.png` (all 4 models), `figures/confusion_matrix.png`.
- **Paired bootstrap** (1000 resamples of the test set, seed 42) of the AUC gap between the chosen model and LR, with a 95% CI. Output: `experiments/auc_gap_bootstrap.json`.
- LR's 10 largest standardized coefficients, to show what "built-in interpretability" looks like. Output: `experiments/lr_coefficients.csv`.
- Draft the trade-off paragraph for report §1. Untuned CV gave about +0.03 AUC for the black-box models, so argue whether that gain is worth the loss of interpretability, given that LIME/SHAP fidelity is limited.
- **Done when:** the files exist and the paragraph is drafted.

#### T10: Swap in the tuned model and redeploy (owner: A commits, B redeploys)
- A commits the full-mode artifacts. B pulls, runs `pytest -q`, and checks the app locally with the tuned model.
- Push. Streamlit Cloud redeploys from `main` automatically; confirm the public app shows the new model name.
- **Done when:** the tests are green and the live app runs on the tuned model.

#### T11: Explanation evaluation script (owner: B)
Implement `evaluate_explanations.py` (stub signatures). It loads only the artifacts and never retrains.
- **Rows:** the first `--n-obs` rows of `test.sample(50, random_state=42)`, with a default of 30 (see D8).
- **Per row, write one line to `experiments/explanation_eval.csv`:** `row_id`, true label, model probability, LIME R², LIME surrogate prediction, SHAP base value, SHAP reconstructed output, SHAP |error|, LIME top-3, SHAP top-3, top-3 agreement, directional agreement (empty if undefined), number of shared features.
- **Summary:** mean, median, min and max of LIME R², SHAP |error|, top-3 agreement and directional agreement (over defined rows, with n), in one column, `rows_<n>`. Output: `experiments/explanation_summary.csv`.
- **Additivity gate:** stop with an error if any SHAP |error| ≥ 1e-3.
- **Case studies:** `pick_case_studies` returns, with each rule written in the code:
  1. the highest LIME R² among rows with top-3 agreement ≥ 2/3, labelled "relatively highest fidelity" with its absolute R²
  2. the lowest LIME R²
  3. the lowest top-3 agreement (ties broken by lowest R²)

  Outputs: `experiments/case_studies.csv`, plus LIME and SHAP bar charts per case in `figures/case_<1|2|3>_<lime|shap>.png`.
- **Seed stability:** take the row with the **median** LIME R² and run LIME with seeds 0–4. Record each seed's top-3 set and weights, the features present in all 5 runs, and the mean pairwise Jaccard similarity of the top-3 sets. Outputs: `experiments/seed_stability.csv`, `figures/seed_stability.png`.
- **Done when:** `python evaluate_explanations.py` writes all the files above (it should take about a minute), and `--n-obs 50` also works (it writes `_n50` files).

#### T12: Case analysis (owner: both)
For each of the 3 cases, work out **why** it happened, with evidence:
- the article's feature values as training percentiles (is it unusual?)
- correlated features sharing credit
- how LIME's quartile bins treat its values
- low R², meaning the model isn't locally linear there
- whether SHAP's top features are ones LIME never sees as separable

Discuss seed stability too: which features are stable and why the unstable one flips. If a required case type isn't really observed (e.g. no row has high absolute fidelity), say so, quoting "where observed in your results".
- **Done when:** report §2 has a drafted subsection per case and one for seed stability.

**Phase 2 definition of done:**
- [ ] T8–T12 done.
- [ ] The live app runs the tuned model.
- [ ] All evaluation files are committed.
- [ ] Teach-back 1 is done (see T16).

### Phase 3: Polish, report, submission
#### T13: Final app polish (owner: B)
- Readable labels for every feature in the app and the plain-language text: a dict in `app.py` mapping each feature to plain English, e.g. `kw_avg_avg` → "average past shares of articles with the same keywords", `self_reference_min_shares` → "shares of the least-shared Mashable article it links to".
- Plain-language summary: likelihood in words plus a percentage, the top 3 factors up and down in plain English, and a sentence when LIME and SHAP disagree (with what that means).
- The limitations box stays. Add a short "How to read these charts" expander.
- Save 4–6 screenshots to `report/screenshots/` covering every requirement in §1.2.
- **Done when:** a non-technical person can read the summary without help, and `pytest -q` is green.

#### T14: README and repo final (owner: A)
- README:
  - live app link
  - a short results table (CV and test AUC per model, chosen model, explanation summary numbers)
  - reproduction steps checked against the real commands
  - a description of each file in `experiments/` and `artifacts/`
- Make sure `requirements.txt` matches the environment that produced the artifacts.
- **Done when:** someone following only the README can install, run `pytest`, retrain and launch the app.

#### T15: Report (owner: both; about 10–12 pages + appendix, PDF)
Write it in `report/` (Markdown or Word, exported to PDF). Every figure and table comes from `figures/` and `experiments/`.

| Section | Owner | Contents |
|---|---|---|
| §1 Modeling workflow | A | Problem and dataset, cleaning decisions table (T0), EDA figures, leakage safeguards (D10), experiments table, selection rule (D2) and why XGBoost was chosen over LightGBM (the 1-SD simplicity rule; LightGBM also passes the SHAP gate, so do not say it failed it), test metrics, trade-off with the bootstrap CI |
| §2 Explainability findings | both | LIME/SHAP implementation (D4–D6: scale, background, one-hot mapping), the summary table (30 rows, plus the optional 50-row check), directional-agreement caveat, 3 case studies, seed stability, limitations |
| §3 Application and deployment | B | Screenshots annotated with the §1.2 requirement each satisfies, architecture diagram (artifacts → app → Streamlit Cloud), MLOps practices (pinned lock, saved artifacts, no retraining, tests), challenges and fixes from `report/deploy-log.md` (e.g. LightGBM SHAP additivity, dependency pinning) |
| §4 Links and team notes | both | App and repo links, contributions table (who did what, from the contributions log), AI-tool declaration (which AI tools were used and for what) |

- **Done when:** every item in §8 can be pointed to in the report.

#### T16: Understanding checks (owner: both)
The brief says every member must understand everything.
- Keep `report/viva-questions.md` with at least 15 questions and short answers. Starters:
  - Why is the test set used only once?
  - Why both explain probabilities?
  - What does "interventional" mean in SHAP?
  - Why is LIME's R² low here?
  - Why was XGBoost chosen over LightGBM? (Answer: the 1-SD simplicity rule, not SHAP: tuned LightGBM passes the SHAP gate.)
  - How is the one-hot SHAP summed back?
  - What does directional agreement actually test?
  - What would leak if we scaled before splitting?
- **Teach-back 1** (end of Phase 2): A explains the explainers and the app, B explains training, CV and leakage, each answering the other's questions.
- **Teach-back 2** (before submitting): each person answers the viva questions about the other's half.
- Each person drafts at least one report paragraph about code they didn't write.
- **Done when:** both teach-backs are done and every viva question has an answer both of you can give.

#### T17: Final checks and submission (owner: both)
- [ ] Fresh clone in a new folder, following the README only: install, `pytest -q`, `python train.py --quick`, `streamlit run app.py`
- [ ] Open the public app in a private browser window (it may need waking up). Predict on a sample and check every diagnostic
- [ ] Every box in §8 ticked, with its location in the report
- [ ] Report exported to PDF with both links working
- [ ] Submit, then update §0 to "Submitted"

**If time runs short, cut in this order:**
1. App visuals
2. Extra figures
3. RF search size
4. LightGBM tuning

**Never cut:**
- any diagnostic in §1.2
- input validation
- the plain-language text
- the case studies or the seed check
- links, contributions, AI declaration

---

## 7. Working together
- **Ownership:**
  - **A:** `common.py` (changes need both to agree), `eda.ipynb`, `train.py`, `experiments/`, `artifacts/` (only A commits artifacts).
  - **B:** `explainer_utils.py`, `app.py`, `evaluate_explanations.py`, `tests/`, dependencies, deployment.
- **Git:** `main` is what gets deployed. Work on short branches (`a/<topic>`, `b/<topic>`) and merge with a pull request reviewed by the other person. `git pull` before starting. Never commit `.venv/`, `installations/` or keys. Clear notebook outputs before committing.
- **For AI agents working in this repo:**
  - Follow §4 exactly.
  - Keep the existing function signatures.
  - Run `pytest -q` before every push.
  - Don't commit secrets.
  - Don't change files owned by the other member without saying so in the PR.
  - Update §0 and the checkboxes when a task is done.
- **Contributions log:** keep notes on who did what (needed for the report).

---

## 8. Requirements checklist (tick when verified)
**Section 1: Data and models**
- [ ] ≥ 25k rows, > 15 useful features (38,462 × 43), stated in the report
- [ ] EDA + cleaning, each decision justified
- [ ] LR baseline + ≥ 2 black-box models
- [ ] Systematic CV tuning, choice justified by CV
- [ ] Held-out test metrics
- [ ] No-leakage argument
- [ ] Accuracy vs interpretability trade-off

**Section 2: App**
- [ ] Free host, public link
- [ ] One observation, validated
- [ ] Class + probabilities
- [ ] LIME and SHAP charts
- [ ] LIME: R², black-box prediction, surrogate prediction
- [ ] SHAP: baseline, reconstructed output, |error|, scale
- [ ] Top-3 agreement, directional agreement
- [ ] Same output explained, original features
- [ ] Plain language + limitations

**Section 3: Evaluation**
- [ ] 30 rows, mean and median
- [ ] 3 cases with reasons
- [ ] 5-seed stability

**Section 4: MLOps**
- [ ] App loads artifacts, never retrains
- [ ] Repo: code, experiment records, artifacts, pinned dependencies, README reproduction

**Section 5: Report**
- [ ] Modeling workflow, explainability findings, app and deployment with challenges
- [ ] Links, contributions, AI declaration

---

## 9. Decision log
| Decision | Evidence | Who / when |
|---|---|---|
| D1–D10 above | Multi-agent planning review with measurements (LightGBM SHAP additivity failure, XGBoost/RF exactness, CV AUCs, LIME timings, Streamlit Cloud Python 3.14 support, xgboost-cpu wheel sizes) | Planning review |
| Plan reviewed by an outside model (as a zero-context agent and as a skeptic). **Adopted:** explicit widget keys and a load-sample callback for testability; integer inputs with `step=1`; deterministic top-k tie-break; LIME wrapper must map integer codes back to strings; tests use the evaluation rows; `packages.txt`/`libgomp1` fallback. **Rejected, with evidence:** computing the SHAP base value from 1000 rows (breaks additivity; it must equal the mean over the 100-row background actually used); caching one LIME explainer (constructor measured at 0.09 s for 1000 rows, and shared random state isn't reproducible); tuning the LIME kernel width or turning off discretization to raise R² (manufactures results); downgrading Python (3.14 wheels already installed locally, and Streamlit Cloud runs 3.14). | Plan review |
| **LR regularisation via `l1_ratio` ∈ {0, 1}** instead of `penalty` l1/l2 (0 = L2, 1 = L1). | `penalty` is deprecated in scikit-learn 1.9 and removed in 1.10. | Phase 1, T2 |
| **Quick mode:** XGBoost fixed at `n_estimators=300, subsample=0.8, colsample_bytree=0.8`, sampling 2 of `max_depth` {4,5,6} × `learning_rate` {0.05, 0.1}. LR quick uses L2 only. | The plan gave starting values, not a quick search space. Quick CV AUC (3-fold): LR 0.7077, XGBoost 0.7381. | Phase 1, T2 |
| **"Simpler model" order for the D2 tie-break:** XGBoost, then LightGBM, then RandomForest (`SIMPLICITY_ORDER` in `train.py`). | The plan didn't define "simpler". This order also favours the model with verified exact SHAP. | Phase 1, T2 |
| **Three more correlated pairs found by EDA are kept:** `kw_max_min` / `kw_avg_min` (0.949), `kw_min_min` / `kw_max_max` (−0.856), `self_reference_max_shares` / `self_reference_avg_sharess` (0.850). | D3's rule needs both \|r\| > 0.85 **and** a measured CV-AUC cost < 1 SD. Only the 3 dropped features have the CV check. Revisit in Phase 2 if agreement results suggest credit-splitting. | Phase 1, T0 |
| **XGBoost was chosen by the 1-SD simplicity rule, not because anything else failed.** Tuned LightGBM has the best mean CV AUC (0.7420) and passes the SHAP gate (1.1e-4); XGBoost (0.7413) is within 1 SD (threshold 0.7388) and is simpler. The report must **not** say LightGBM was rejected because of SHAP (that was true only for the untuned LightGBM in D1). | `experiments/model_comparison.csv`, `experiments/final_model.json`. Test AUC agrees: XGBoost 0.7455, LightGBM 0.7456. | Phase 2, T8 |
| **Random Forest SHAP correction.** `explain_shap` flattened shap's output without checking its shape; for random forests it is (1, columns, 2), so the two classes interleaved and values landed on the wrong columns. Fixed: take class 1 (`[:, :, 1]`). The earlier "RF SHAP error 0.342, fails D2" was this bug, not a property of the model. Only RF's `shap_max_abs_error` (0.3419 → 5.4e-9) and the "not admissible" sentence in `final_model.json` changed. RF is now admissible (23.3 MB) but its CV AUC (0.727) is far below XGBoost's, so the choice is unchanged. | Refit RF on the full train split with the saved best parameters: the old code reproduced 0.3419073 on the 50 evaluation rows (same model), the fixed code gives 5.4e-9. `train.choose_model` on the corrected table still picks XGBoost. Regression test with a small RF in `tests/test_explainer_utils.py`. | Phase 2 review |
| **The SHAP gate uses 50 test rows' inputs, but no labels,** so it is not a performance leak. | The gate only checks that baseline + SHAP values equal the model's own output on those rows; no test label or metric enters the model choice. The test labels are used only in `test_metrics.py` and for reporting. | Phase 2 review |
| **30 evaluation rows are the main result; the SHAP gate keeps 50.** `N_EVAL_OBS = 30`; new `SHAP_GATE_OBS = 50` used by `train.py`. `evaluate_explanations.py` writes the 30-row results to the normal filenames and `--n-obs 50` writes `_n50` files. The summary has one column (`rows_<n>`) instead of `first_30` / `all_50`. D8 and §1.3 corrected: the brief asks for 30, not 50. | The updated brief asks for 30 random test rows. Checked: the 30-row `explanation_eval.csv` equals the first 30 rows of the old 50-row file, and the `_n50` summary equals the old `all_50` column. The gate's 50 rows and `model_comparison.csv` / `final_model.json` are unchanged, so their recorded results stay true. Case 1 = row 5528, case 2 = row 33459, case 3 = row 2501, seed row 29675 on 30 rows. | Brief update |
| **Saved explainer artifacts.** `train.py` also writes `artifacts/shap_explainer.joblib` (the `TreeExplainer`) and `artifacts/lime_setup.joblib` (the `LimeSetup`, compressed). The app and `evaluate_explanations.py` load them with `explainer_utils.load_explainers`; if a file is missing or can't be loaded (e.g. pickled on Windows, read on Linux) it is rebuilt from the background sample with a logged warning. `LimeTabularExplainer` can't be pickled, so `LimeSetup` is the saved LIME state and `explain_lime` still creates the seeded explainer per request (D7). | The brief says the app must load saved model and explainer artifacts. Created for the existing model without retraining; tests show loaded and rebuilt explainers give identical SHAP values, base value and LIME weights, and that the loader does not fall back. | Brief update |
| *(add new decisions here before changing §4)* | | |
