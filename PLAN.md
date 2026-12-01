# Project Plan: Explainable News Popularity App

**Deadline:** Thu Dec 11, 2026, 23:55. **Our target:** submit by **Dec 11, 12:00** (noon) and keep the evening as buffer.
**Team:** **A** = _name_ (data, EDA, models) · **B** = _name_ (explanations, app, deployment). Fill in the names.
Tick boxes as you go (edit this file and commit) so we both see progress.

---

## 1. Strategy in one paragraph
Build a **rough version of the whole pipeline first**:
- a quick, untuned model saved in the final file format
- LIME and SHAP working on it
- the app deployed online

That surfaces the risky problems early (deployment, explanation correctness). Then improve each part: full tuning, evaluation, polish, report. B builds against the placeholder model, which has the same file format as the final one, so the tuned model drops in without code changes.

## 2. Who owns what
| A | B | Both |
|---|---|---|
| `common.py` feature drops, `eda.ipynb`, `train.py` | `explainer_utils.py`, `app.py`, `evaluate_explanations.py` | Case-study analysis, seed-stability discussion |
| `experiments/`, `artifacts/` (only A commits these) | Streamlit Cloud deployment, `requirements.in` / lock | Report §2 (explainability), README |
| Report §1 (modeling workflow) | Report §3 (app & deployment), `report/deploy-log.md` | Report §4 (links, contributions, AI declaration) |

Changes to `common.py` need both people to agree, because everything imports it.

## 3. Technical decisions (settled; don't reopen without new evidence)
**Data**
- [ ] Drop 3 redundant features in `common.py` `DROP_COLS`, which leaves **43 features**. Rule: "constant, or a near-duplicate pair (|r| > 0.85) whose removal costs < 1 SD of CV AUC". Show the EDA evidence.
  - `n_non_stop_words`: constant
  - `rate_negative_words`: |r| = 0.997 with `rate_positive_words`
  - `n_non_stop_unique_tokens`: |r| = 0.884 with `n_unique_tokens`
- Keep `weekday` and `channel` as grouped categoricals everywhere.

**Models (`train.py`)**
- All tuning uses `StratifiedKFold(5, shuffle=True, random_state=42)` on the **train set only**, with preprocessing inside the Pipeline. Metric: **ROC-AUC**. Also log accuracy, F1, log-loss.
- Search budgets (`RandomizedSearchCV`):

  | Model | Iterations | Role / constraints |
  |---|---|---|
  | Logistic regression | 20 | Baseline. No log transform (it didn't help) |
  | **XGBoost** | 30 | Expected deployed model |
  | LightGBM | 20 | Comparison only |
  | Random Forest | 10 | **Depth ≤ 15, ≤ 200 trees.** A 300-tree RF measured 122.7 MB, over GitHub's limit. Don't commit the RF artifact unless it's deployed |

- **Model selection rule.** State it in the report before showing results:
  1. A model is *admissible* only if its SHAP probability-scale reconstruction error is **< 1e-3 on all 50 eval rows** and its file is < 100 MB.
  2. Among admissible models, take the best mean CV AUC, preferring the simpler model if within 1 SD.
- *Why not LightGBM:* in our environment (shap 0.54.1), LightGBM's probability-scale SHAP can be off by up to 0.054 depending on settings. XGBoost is exact (~1e-7), and the two have the same CV AUC (0.740). Put this in the report as a deployment challenge.
- Test set: scored **once**, after selection. Report LR vs the chosen model, plus a bootstrap confidence interval on the AUC gap for the trade-off discussion.

**Explanations (`explainer_utils.py`)**
- **Both methods explain P(popular) on the probability scale.** Say so in the app and the report.
- **SHAP**
  - `TreeExplainer(model, data=<exactly 100 transformed train rows>, model_output="probability", feature_perturbation="interventional")`. More than 100 rows get silently subsampled, which makes the baseline wrong.
  - Sum one-hot columns back to `weekday` and `channel`, using the names from `get_feature_names_out()`.
  - Report the baseline, reconstructed output = baseline + Σ SHAP, the model probability and |error|.
- **LIME**
  - Runs on the original 43 features, with `weekday` and `channel` label-encoded (`categorical_features` + `categorical_names`). A predict wrapper decodes them back to strings and calls `pipe.predict_proba`.
  - Settings: `discretize_continuous=True`, `labels=(1,)`, `num_samples=5000`, `num_features=10`, fixed `random_state`, 1000-row training background.
  - Fidelity R² = `exp.score`, surrogate prediction = `exp.local_pred`.
  - Read features from `as_map()`, never by parsing the rule text.
- **Agreement**
  - Top-3 = |top3(LIME) ∩ top3(SHAP)| / 3, ranked by absolute importance.
  - Directional = share of shared features with the same sign. Report its mean over rows where it is defined, with n, and say it is a weak test.
- **App:** build the LIME explainer **per request** with a fixed seed (about 0.2 s plus 0.4 s per explanation). Cache only the model and background data with `st.cache_resource`.

**Evaluation (`evaluate_explanations.py`)**
- 50 random test rows (seed 42). Report **two columns: first 30 (§3 of the brief) and all 50 (§5)**, with the mean and median of LIME R², SHAP |error|, top-3 agreement and directional agreement.
- Case studies:
  1. Highest observed LIME R² with top-3 agreement ≥ 2/3. Label it "relatively highest" and give the absolute value. Expect R² around 0.12–0.26, and quote "where observed" from the brief.
  2. Lowest R².
  3. Lowest top-3 agreement.
- Seed stability: one row, LIME seeds 0–4, compare the top-3 sets (pilot run: the third feature flips between seeds).

**Deployment and dependencies**
- Python **3.14** (Streamlit Cloud supports it; select it in the deploy dialog).
- Use `xgboost-cpu`, not `xgboost`. On Linux, `xgboost` pulls in a 207 MB GPU library.
- Keep top-level pins in `requirements.in`, and compile the full lock with:
  `uv pip compile requirements.in --python-version 3.14 --universal -o requirements.txt`

## 4. Day-by-day plan
### Mon Dec 1 (today)
- [x] Data, cleaning, fixed split, repo skeleton, leakage checks
- [x] This plan
- [ ] **B:** clone the repo, create a Python 3.14 venv, install requirements, run `python -c "import common; print(common.load_clean().shape)"`
- [ ] **B:** be added as a GitHub collaborator (A: Settings → Collaborators)

### Tue Dec 2: placeholder end to end
- [ ] **A:** EDA in `eda.ipynb`: target, skew/outliers, kw −1 values, correlations. Confirm and apply the 3 drops. **Feature list frozen tonight.**
- [ ] **A:** `train.py` runs end to end with `--n-iter 2`, producing a placeholder XGBoost `artifacts/best_model.joblib`, `background_sample.csv` and `metadata.json` (feature list, ranges and defaults from **train only**, category options)
- [ ] **B:** `requirements.in` + universal lock with `xgboost-cpu`. Verify the model still loads after switching to `xgboost-cpu`
- [ ] **B:** `explainer_utils.py` per §3, plus an additivity self-check (|error| < 1e-3)
- [ ] **B:** deployment spike: the bare app loads the pickle on Streamlit Cloud (Python 3.14). Start `report/deploy-log.md`
- [ ] **A or B:** report skeleton in `report/` (headings from §8) and `report/viva-questions.md`
- **Checkpoint:** the pickle loads on Cloud. If not, fix the lock tomorrow morning.

### Wed Dec 3: full slice live
- [ ] **B:** the app shows all 6 sections on the placeholder: input form, prediction and probabilities, LIME chart and diagnostics, SHAP chart and diagnostics with the scale stated, agreement, plain-language placeholder text. Redeploy
- [ ] **A:** launch the full tuning run (budgets in §3). Log everything to `experiments/cv_results.csv`
- **Checkpoint:** the app is live with all diagnostics. If deployment still fails, redeploy on Python 3.13 or Hugging Face Spaces on Dec 4.

### Thu Dec 4: tuning results
- [ ] **A:** tuning finished. `model_comparison.csv`, apply the selection rule, test metrics in `test_metrics.json`, ROC curves and confusion matrix in `figures/`
- [ ] **B:** input validation (ranges and types from `metadata.json`, clear error messages), a "load sample article" button, plain-language text generator with limitations
- [ ] **B:** `evaluate_explanations.py` working on the placeholder
- **Checkpoint:** tuning done. If not, cut `--n-iter` to 10 or use 3-fold CV.

### Fri Dec 5: swap in the tuned model
- [ ] **A:** commit the tuned artifacts. **B:** redeploy and check the app with the real model
- [ ] Additivity gate on the tuned model (< 1e-3). If it fails, use the next admissible model
- [ ] **A:** draft report §1 (data, cleaning, EDA, leakage, experiments, selection, test results, trade-off)
- [ ] **B:** dry-run the evaluation on the tuned model

### Sat Dec 6: evaluation
- [ ] **B:** final evaluation run (50 rows, plus the 30-row subset), seed stability. Outputs in `experiments/` and `figures/`
- [ ] **Both:** pick the 3 case studies and investigate why each happens
- [ ] **Teach-back 1 (30 min):** A explains the app and explainers; B explains training, CV and leakage

### Sun Dec 7: write explainability
- [ ] **Both:** report §2 (implementation recipe, results table, 3 cases, seed stability)
- [ ] **B:** app polish, screenshots, draft report §3 (interface, architecture, MLOps, challenges from `deploy-log.md`)
- [ ] **A:** README final: live link, results summary

### Mon Dec 8: full draft
- [ ] Full report draft, including §4: links, contributions table, AI-tool declaration
- [ ] Reproduce from a **fresh clone** following the README exactly
- [ ] Go through the requirements checklist (§7)
- **Checkpoint:** a complete draft exists. If not, cut app polish and extra figures.

### Tue Dec 9: code freeze (18:00)
- [ ] Last code fixes, final redeploy, `requirements.txt` frozen
- [ ] **Teach-back 2:** each person answers `viva-questions.md` on the other's half

### Wed Dec 10: polish
- [ ] Report proofread against the checklist, figures labelled, page count sensible
- [ ] Cold-start test: open the app link in a private browser window

### Thu Dec 11: submit
- [ ] Wake the app, check both links, export the report to PDF, **submit by 12:00**

## 5. If we fall behind: cut in this order
1. App visual polish
2. Extra figures
3. RF search size (10 → 5)
4. LightGBM tuning depth

**Never cut:**
- any diagnostic listed in the brief
- input validation
- the plain-language text
- the 3 case studies or the seed check
- the links, contributions and AI declaration

The minimum model set is LR + XGBoost + one more black box.

## 6. Working together
- **Git:** `main` is what gets deployed. Work on short branches (`a/<topic>`, `b/<topic>`) and merge via pull request. **The other person reviews every PR and writes one line on what it does and why.** `git pull` before starting each session.
- **Notebooks:** clear outputs before committing. Only A edits `eda.ipynb`.
- **Understanding (required by the brief):** two teach-backs (Dec 6, Dec 9), PR explain-backs, and each person drafts at least one report paragraph about code they didn't write.
- **Contributions:** keep a short log of who did what for the report. Commit under your own GitHub account.

## 7. Requirements checklist (from the brief)
**Section 1: Data and models**
- [ ] ≥ 25k rows, > 15 useful features, stated in the report (38,462 rows × 43 features)
- [ ] EDA and cleaning, each decision justified
- [ ] LR baseline + ≥ 2 black-box models
- [ ] Systematic CV tuning; final choice justified by CV results
- [ ] Held-out test metrics
- [ ] No-leakage argument (pipeline inside CV, test used once)
- [ ] Accuracy vs interpretability trade-off discussion

**Section 2: App**
- [ ] Deployed on a free host, public link works
- [ ] Single-observation input, **validated**
- [ ] Predicted class + class probabilities
- [ ] LIME and SHAP visualizations
- [ ] LIME: fidelity R², black-box prediction, surrogate prediction
- [ ] SHAP: baseline, reconstructed output, |error|, **scale stated**
- [ ] Top-3 agreement; directional agreement "where meaningful"
- [ ] Both methods explain the same output and use the original features
- [ ] Plain-language interpretation **plus limitations**

**Section 3: Explanation evaluation**
- [ ] 30 (and 50) random test rows: mean and median of all metrics
- [ ] 3 case studies with reasons (say so if one isn't observed)
- [ ] 5-seed LIME stability on one row

**Section 4: MLOps**
- [ ] App loads saved artifacts and never retrains
- [ ] Repo: code, experiment records, artifacts, pinned dependencies, README with reproduction steps

**Section 5: Report**
- [ ] Modeling workflow
- [ ] Explainability findings
- [ ] App and deployment, including challenges and fixes
- [ ] Both links, individual contributions, AI-tool declaration

## 8. Report outline (about 10–12 pages + appendix)
1. **Modeling workflow** (A): problem, dataset, cleaning and EDA, leakage safeguards, experiments table, selection rule, test performance, trade-off
2. **Explainability findings** (both): LIME/SHAP implementation (scale, background, mapping), 30/50 results table, 3 cases, seed stability, limitations
3. **Application and deployment** (B): annotated screenshots mapped to the brief's requirements, architecture, MLOps practices, challenges (e.g. LightGBM SHAP additivity, dependency pinning)
4. **Links and team notes:** app and repo links, contributions table, AI-tool declaration

---
*This plan came out of a structured multi-agent review (5 specialist roles, 2 debate rounds, plus measured experiments). Its main finding was the switch from LightGBM to XGBoost.*
