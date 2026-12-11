# Building and Deploying an Explainable ML Application: Predicting News Popularity with LIME and SHAP

**Course:** Introduction to Machine Learning, Project 2
**Team:** [NAME 1] ([STUDENT ID]), [NAME 2] ([STUDENT ID])
**Live app:** https://iml-news.streamlit.app/
**Repository:** https://github.com/MominaAli1/IML

## Summary

We predict whether a Mashable news article will reach at least 1,400 social-media shares, using the UCI Online News Popularity dataset (38,462 articles and 43 features after cleaning). An interpretable logistic-regression baseline (test ROC-AUC 0.7086) is compared with three tuned black-box models. The deployed XGBoost model reaches a test ROC-AUC of 0.7455, a gain of +0.037 (95% bootstrap CI 0.030 to 0.044). It was selected by cross-validation under a pre-registered rule that also requires exact SHAP explanations. A Streamlit app explains each prediction with LIME and SHAP, both on the probability of "popular", mapped back to the original features. Over 50 random test articles, SHAP reconstructs the model output to about 1e-7, LIME's local fidelity is low (mean R² 0.20), and the two methods agree on 0.70 of their top-3 features on average.

> **Note on the live app:** free Streamlit apps sleep when idle. If you see a "wake up" button, click it and allow about a minute.


## 1. Modeling workflow

### 1.1 Problem and dataset

We treat the task as binary classification: given an article's features, predict whether it becomes "popular", meaning at least 1,400 social-media shares. The threshold is the dataset's median and is the one the dataset authors used. We use the UCI "Online News Popularity" dataset (Fernandes, Vinagre, Cortez and Sernadela, 2015; CC BY 4.0). It holds 39,644 Mashable articles published over two years, in 61 columns: 58 predictive attributes, `url`, `timedelta` and `shares`.

Explanations matter here because an editor wants to know what makes an article spread (length, links, keywords, publishing day, section) before publishing it.

After cleaning, 38,462 rows and 43 input features remain (41 numeric, 2 categorical: `weekday` and `channel`). We split them 80/20, stratified, with seed 42, and store the test ids in `data/test_ids.csv`. This gives 30,769 training rows and 7,693 test rows, with 53.2% popular in both.

### 1.2 EDA and data cleaning

Raw shares are extremely skewed: the median is 1,400, the 99th percentile is 31,657 and the maximum is 843,300. This is why we use a binary target rather than regressing on shares.

![Distribution of shares and the 1,400-share threshold.](../figures/eda_target.png)

*Figure 1. Distribution of shares and the 1,400-share threshold.*
Every cleaning rule is row-level or based on a fixed definition, and nothing is learned from the data, so applying them before the split cannot leak. Each decision and its evidence is listed below and summarized in the table.

- **Column names.** We strip leading spaces from 60 of the 61 names.
- **Dropped identifiers.** `url` is an ID. `timedelta` is the number of days between publication and scraping, which is not known for a new article.
- **Invalid rows.** We remove 1,181 empty articles (`n_tokens_content` = 0) and 1 corrupted row (`n_unique_tokens` = 701, impossible for a rate).
- **Target.** `popular` = `shares` >= 1400.
- **Merged flags.** The 7 weekday flags become one `weekday` feature and the 6 channel flags become one `channel` feature. 4,410 training articles have no channel flag and become "other". We drop `is_weekend` because it duplicates `weekday` exactly.
- **The value -1 in `kw_*`.** We keep it, because it means "no keyword data" and carries signal: `kw_min_min` is -1 for 57% of rows, and for `kw_avg_min` the rows with -1 are much less popular (0.346 against 0.535).
- **Redundant features.** We drop three. `n_non_stop_words` is constant (std 4.1e-9), `rate_negative_words` has |r| = 0.997 with `rate_positive_words`, and `n_non_stop_unique_tokens` has |r| = 0.884 with `n_unique_tokens`. Our rule is to drop a feature that is constant, or one half of a near-duplicate pair (|r| > 0.85) whose removal costs less than 1 SD of CV AUC. The measured cost was none (XGBoost CV AUC 0.7402 to 0.7399). Three other pairs also exceed 0.85 and were kept without a measured CV check: `kw_max_min`/`kw_avg_min` (0.949), `kw_min_min`/`kw_max_max` (-0.856) and `self_reference_max`/`avg` (0.850).
- **Transforms.** None for trees. We scale (StandardScaler) only for logistic regression. 25 of 44 numeric features have |skew| > 1 (maximum 33.4), but a log transform did not help LR (CV AUC 0.7066 against 0.7082).

| Decision | Why | Evidence file |
|---|---|---|
| Strip column names | 60 of 61 CSV header names have a leading space, so `df['n_tokens_title']` would fail. | eda_quality.csv |
| Drop `url` and `timedelta` | `url` is an ID (39,644 unique values for 39,644 rows) with no predictive meaning. `timedelta` is the days between publication and scraping, so it is not known for a new article (its univariate AUC is 0.528, so keeping it would add a feature the app cannot supply). | eda_overview.csv |
| Remove empty articles | 1,181 rows have `n_tokens_content == 0`; text-based ratios are meaningless for them. | eda_quality.csv |
| Remove the corrupted row | 1 row has `n_unique_tokens > 1`, which is impossible for a rate (max is 701.0). | eda_quality.csv |
| Target: `popular = shares >= 1400` | Median shares is 1400; the threshold gives 53.2% positives in train (roughly balanced), and it is the threshold used by the dataset authors. | eda_target.png |
| Merge weekday and channel flags into `weekday` and `channel` ('other' = no channel flag) | Exactly one weekday flag is set in every row: True. 4,410 train articles have no channel flag, are labelled 'other' (popular rate 0.639). One readable column each keeps explanations at feature level. | eda_by_channel.png, eda_by_weekday.png |
| Drop `is_weekend` | It equals (saturday or sunday) in 100.00% of train rows, so `weekday` already contains it. | eda_by_weekday.png |
| Keep the `kw_*` -1 values | -1 appears only in kw_min_min, kw_avg_min, kw_min_avg (popular rate with -1: 0.525, 0.346, 0.500; overall 0.532). It is a real, frequent value (kw_min_min is -1 for 57% of rows) and for kw_avg_min it separates a much less popular group, so imputing it would destroy signal. Trees can split on it directly. | eda_kw_minus1.csv |
| No transforms for tree models; scaling only for logistic regression | 25 of 44 numeric features have \|skew\| > 1 (max 33.4 for kw_avg_min), but trees are invariant to monotone transforms, and a log transform did not help LR (CV AUC 0.7066 vs 0.7082). LR needs StandardScaler because features live on very different scales. | eda_skew.csv, eda_distributions.png |
| Drop `n_non_stop_words` (constant) | std 4.1e-09; after rounding to 6 decimals it takes 1 distinct value(s) (1.0 to 1.0), so it carries no information. | eda_near_constant.csv |
| Drop `rate_negative_words` (near-duplicate) | \|r\| = 0.997 with `rate_positive_words` (the two rates sum to within 0.01 of 1 in 100.0% of train rows). Removing it cost no CV AUC (XGBoost 0.7402 vs 0.7399, PLAN D3). | eda_high_corr.csv, eda_corr_heatmap.png |
| Drop `n_non_stop_unique_tokens` (near-duplicate) | \|r\| = 0.884 with `n_unique_tokens`. Removing it cost no CV AUC (PLAN D3). | eda_high_corr.csv, eda_corr_heatmap.png |

*Table 1. Cleaning decisions and their evidence (generated by eda.ipynb).*
The EDA also shows which signals to expect. Popularity varies strongly by channel, from world 0.379 and entertainment 0.406 up to social media 0.760 ("other" is 0.640). Weekend articles are more popular: Saturday 0.749 and Sunday 0.681, against 0.487 to 0.549 on Monday to Friday.

![Share of popular articles by channel (training set).](../figures/eda_by_channel.png)

*Figure 2. Share of popular articles by channel (training set).*
![Share of popular articles by publishing day (training set).](../figures/eda_by_weekday.png)

*Figure 3. Share of popular articles by publishing day (training set).*
The strongest single feature is `kw_avg_avg` with a univariate AUC of 0.620, and only 10 of 44 features exceed 0.55. No feature is near-perfect, so we see no sign of leakage in the inputs.

![Feature correlations (training set); the basis for dropping near-duplicates.](../figures/eda_corr_heatmap.png)

*Figure 4. Feature correlations (training set); the basis for dropping near-duplicates.*
### 1.3 Preventing data leakage

We took the following safeguards.

- All preprocessing (one-hot encoding, scaling) sits inside an sklearn Pipeline, so it is re-fit inside every CV fold.
- Hyperparameters are tuned by cross-validation on the training set only.
- The test set is scored once, after model selection, by `test_metrics.py`, which has a one-shot guard.
- The SHAP admissibility check used the inputs (not the labels) of 50 test rows. It measures numerical exactness, not performance, so it is not a performance leak.
- The explainer background sample and the app's valid input ranges come from training data only.

### 1.4 Model experiments and hyperparameter tuning

We compared four model families: Logistic Regression (LR), XGBoost, LightGBM and Random Forest (RF). Each was tuned with RandomizedSearchCV on the training set only, using StratifiedKFold (5 folds, shuffled, seed 42) and ROC-AUC as the score. The budgets were 20 settings for LR, 30 for XGBoost, 20 for LightGBM and 10 for RF, which is 80 in total. All of them are logged in `experiments/cv_results.csv`.

LightGBM and XGBoost lead in cross-validation and are within one standard deviation of each other. LR is clearly behind the three tree models.

| Model | Settings tried | CV ROC-AUC (mean ± SD) | SHAP error (max, 50 rows) | File size | Admissible |
|---|---|---|---|---|---|
| Logistic regression (baseline) | 20 | 0.7084 ± 0.0053 | n/a (baseline) | <0.1 MB | n/a |
| **XGBoost (chosen)** | 30 | 0.7413 ± 0.0033 | 2.6e-07 | 1.6 MB | yes |
| LightGBM | 20 | 0.7420 ± 0.0033 | 1.1e-04 | 3.3 MB | yes |
| Random forest | 10 | 0.7270 ± 0.0033 | 5.4e-09 | 23.3 MB | yes |

*Table 2. Cross-validation results (5-fold, training set only) and the admissibility gate.*
### 1.5 Model selection

We fixed the selection rule before seeing any test result. A model is admissible only if two conditions hold. Its SHAP probability-scale reconstruction error must be below 1e-3 on the 50 evaluation rows, and its saved file must be under 100 MB. Among admissible black-box models we take the best mean CV AUC, but we prefer the simpler model if it is within 1 SD of the best (order: XGBoost, LightGBM, RF).

All three tree models passed the gate: XGBoost with an error of 2.6e-7 (1.6 MB), LightGBM with 1.1e-4 (3.3 MB) and RF with 5.4e-9 (23.3 MB). The best CV AUC belongs to LightGBM at 0.7420, so the threshold is 0.7420 - 0.0033 = 0.7388. XGBoost (0.7413) is above it, and as the simplest model in the order it is chosen. Its parameters are n_estimators 675, max_depth 5, learning_rate 0.0239, subsample 0.69, colsample_bytree 0.72, min_child_weight 10 and reg_lambda 8.86. The best LR setting was C 0.373 with an L1 penalty.

LightGBM was not rejected because of SHAP. Early in the project, some LightGBM settings gave SHAP probability-scale explanations that were off by up to 0.054 in our environment, which is why XGBoost was the default. The tuned LightGBM passes the gate comfortably (1.1e-4). XGBoost won because of the simplicity rule we set in advance. LightGBM's test AUC ends up 0.0001 above XGBoost's. That is well within noise, and since the choice was made on CV before testing, we keep XGBoost.

### 1.6 Test-set performance

Each model was scored once on the 7,693 test rows at a threshold of 0.5.

| Model | ROC-AUC | Accuracy | F1 | Log-loss |
|---|---|---|---|---|
| Logistic regression (baseline) | 0.7086 | 0.6533 | 0.6802 | 0.6225 |
| **XGBoost (chosen)** | 0.7455 | 0.6817 | 0.7081 | 0.5925 |
| LightGBM | 0.7456 | 0.6823 | 0.7090 | 0.5921 |
| Random forest | 0.7286 | 0.6655 | 0.6997 | 0.6087 |

*Table 3. Held-out test performance (7,693 rows, threshold 0.5), each model scored once.*
XGBoost reaches a test ROC-AUC of 0.7455, accuracy 0.6817, F1 0.7081 and log-loss 0.5925. Its confusion matrix (rows are the true class, columns the predicted class, in the order not popular, popular) is [[2274, 1326], [1123, 2970]]. Test AUCs follow the CV ranking, with LR at 0.7086 and RF at 0.7286. The published baseline for this dataset (Fernandes et al., Random Forest) is about 0.73 AUC, so our results are comparable.

![ROC curves of the four tuned models on the test set.](../figures/roc_curves.png)

*Figure 5. ROC curves of the four tuned models on the test set.*
![Confusion matrix of the chosen XGBoost model on the test set.](../figures/confusion_matrix.png)

*Figure 6. Confusion matrix of the chosen XGBoost model on the test set.*
### 1.7 Accuracy vs interpretability trade-off

The gain of XGBoost over LR is +0.0369 test AUC, with a 95% CI of [0.0303, 0.0436] from a paired bootstrap (1,000 resamples, seed 42). The interval excludes 0, so the gap is statistically clear. In practical terms it is modest: accuracy rises from 0.6533 to 0.6817, and the model still misclassifies about a third of articles.

What do we lose by using a black box? LR offers global, exact coefficients. They show the same drivers the EDA suggested: `kw_avg_avg` (+0.95, odds x2.59), channel = social media (+0.90), weekday = Saturday (+0.84) and Sunday (+0.56), and channel = tech (+0.55). The largest negative coefficient is `kw_max_avg` (-0.53).

What do we gain? About 0.037 AUC and a lower log-loss (0.5925 against 0.6225). The price is that explanations become post-hoc and local. They are also approximate in different ways. LIME's local surrogate has a fidelity R2 of only about 0.2 in our evaluation, so it describes the model's neighbourhood loosely. SHAP, by contrast, is exact for the model, reconstructing its probability to about 1e-7, but it is not causal: it says what the model uses, not what would happen if an editor changed a feature.

Our position is that the choice is justified for this app. Explanations are required anyway, so LR's built-in transparency saves us little effort, and SHAP's exactness removes the main risk of explaining a tree model. Still, the margin is small. An editor who wants a simple rule of thumb (favour keyword-rich articles, publish on a weekend, aim for the social-media and tech channels) could use LR and lose little.

## 2. Explainability findings

### 2.1 LIME and SHAP implementation

The app and the offline evaluation use the same code (explainer_utils.py), so what a user sees in the app is what we measured. Both methods explain the same quantity: the probability of "popular". If they explained different outputs, any agreement score would be meaningless.

For SHAP we use TreeExplainer on the XGBoost step of the pipeline, with model_output="probability" and feature_perturbation="interventional". The background is exactly 100 training rows. This is deliberate. In an early version shap silently subsampled any background larger than 100 rows, which gave a wrong baseline (0.5029 instead of 0.5382). The model sees one-hot columns for weekday and channel, but an editor thinks in terms of "publishing day" and "section". We therefore sum the one-hot SHAP values back into a single value for each original feature, so there is one SHAP value for each of the 43 original features. For every explanation we report the baseline (expected value), the reconstructed output (baseline plus the sum of the values) and the absolute difference from the model's probability.

For LIME we use LimeTabularExplainer on the 43 original features, not on the encoded columns. Weekday and channel are label-encoded and declared categorical, and a wrapper decodes the codes back to strings before calling the pipeline. We use discretize_continuous=True (quartile bins), 5,000 samples, a fixed seed and a 1,000-row training background. Each explanation keeps 10 features, so the LIME surrogate is a 10-feature local linear model. Fidelity is exp.score, the weighted R² of that surrogate, and the surrogate prediction is exp.local_pred. Because the LIME explainer cannot be pickled and its random state is not thread-safe, the app rebuilds it for each request from the saved background with a fixed seed. This takes about 0.5 s per explanation and keeps results reproducible.

We compare the methods in two ways. Top-3 agreement is |top-3 LIME ∩ top-3 SHAP| / 3, with features ranked by absolute importance and ties broken by name. Directional agreement is the share of the shared top-3 features whose signs match; it is undefined when no feature is shared. Both numbers refer to the 10-feature surrogate on the LIME side.

### 2.2 Results on 30 and 50 test observations

The brief asks for 30 test observations in one place and 50 in another. We evaluated 50 random test rows (seed 42) and report the first 30 separately, so both requirements are met from a single run. The numbers are in the table below.

| Metric | First 30: mean | First 30: median | All 50: mean | All 50: median | Rows defined (30 / 50) |
|---|---|---|---|---|---|
| LIME fidelity R² | 0.206 | 0.207 | 0.204 | 0.208 | 30 / 50 |
| SHAP abs. reconstruction error | 5.5e-08 | 4.6e-08 | 6.4e-08 | 4.7e-08 | 30 / 50 |
| Top-3 agreement | 0.722 | 0.667 | 0.700 | 0.667 | 30 / 50 |
| Directional agreement | 1.00 | 1.00 | 1.00 | 1.00 | 29 / 48 |

*Table 4. Explanation diagnostics on random test rows (seed 42).*
**SHAP is exact.** The mean absolute reconstruction error is 6.4e-8 over all 50 rows (maximum 2.6e-7) and 5.5e-8 over the first 30 (maximum 1.5e-7). The SHAP values therefore add up to the model's probability to within about 1e-7 everywhere. This shows numerical exactness only, not that the explanation is useful.

**LIME fidelity is low.** The mean R² is 0.204 over 50 rows (median 0.208, range 0.078 to 0.380) and 0.206 over the first 30 (range 0.104 to 0.314). A local linear model with 10 features captures only about a fifth of the variance of the black box around the instance. The consequence is visible in probabilities: the surrogate's prediction differs from the black-box probability by 0.096 on average and by 0.271 at most. LIME's weights are therefore a rough local sketch and its surrogate probability should not be read as a prediction.

**Top-3 agreement is moderate.** The mean is 0.700 over 50 rows (median 0.667) and 0.722 over the first 30. Over the 50 rows, all three features matched in 16 rows, two in 25, one in 7 and none in 2. The methods usually share most of their leading features but are far from interchangeable.

**Directional agreement is 1.0, but this is a weak test.** It is defined on 29 of the first 30 rows and 48 of the 50 rows, and it is 1.0 in both. It only examines features that both methods already placed in their top 3, so it cannot detect a feature that one method ranks highly and the other ignores.

**Fidelity and agreement are linked.** Across the 50 rows, LIME R² and top-3 agreement correlate at r = 0.47. Where the local linear model fits better, the two methods agree more. This is consistent with disagreement being at least partly a symptom of LIME's poor local fit, not only of different definitions of importance.

### 2.3 Representative cases

We fixed the case-selection rules in code before looking at any explanation. The table summarises the cases.

| Case | Row | True class | P(popular) | LIME R² | Top-3 agreement | LIME top 3 | SHAP top 3 |
|---|---|---|---|---|---|---|---|
| 1 | 7075 | popular | 0.820 | 0.380 | 3/3 | Day published, Typical keyword: average shares, Section | Day published, Section, Typical keyword: average shares |
| 2 | 21998 | popular | 0.528 | 0.078 | 2/3 | Day published, Typical keyword: average shares, Linked Mashable articles: fewest shares | Typical keyword: average shares, Day published, Topic 2 match |
| 3 | 2501 | not popular | 0.648 | 0.128 | 0/3 | Linked Mashable articles: fewest shares, Day published, Linked Mashable articles: average shares | Best keyword: highest shares, Topic 1 match, Typical keyword: average shares |

*Table 5. The three representative cases (plain-English feature names).*
**Case 1 (best fidelity among well-agreeing rows).** The rule selects the highest LIME fidelity among rows with top-3 agreement of at least 2/3. This is row 7075, a truly popular article with model P = 0.820. Its LIME R² is 0.380. That is the highest we observed, but it is still low in absolute terms: no row in our sample has high absolute fidelity. The brief allows a high-fidelity case "where observed", and we state plainly that this case is only the relatively best one. Top-3 agreement is 3/3 and directional agreement is 1.0. Both methods name weekday (Sunday), channel (Entertainment) and kw_avg_avg ("typical keyword: average shares") = 3,917, which is the 82nd percentile of the training sample. In SHAP, Sunday is the largest push up (about +0.11) and Entertainment pushes down (about -0.06).

![Case 1, LIME weights.](../figures/case_1_lime.png)

*Figure 7. Case 1, LIME weights.*
![Case 1, SHAP values.](../figures/case_1_shap.png)

*Figure 8. Case 1, SHAP values.*
**Case 2 (lowest fidelity).** This is row 21998, a truly popular article with P = 0.528, right at the decision boundary. Its LIME R² is 0.078. Top-3 agreement is 2/3: the shared features are weekday and kw_avg_avg, LIME adds self_reference_min_shares ("fewest shares among linked Mashable articles") and SHAP adds LDA_01. The feature values are ordinary: kw_avg_avg is at the 61.7th percentile, self_reference_min_shares at the 58.2nd, LDA_01 at the 38.3rd, and the day is Tuesday. Nothing about the article is unusual, so the low fidelity most likely comes from where the instance sits: close to the 0.5 boundary, where the model's response is non-linear and interacts across features, which a 10-feature linear surrogate cannot follow. This is our interpretation, not a measured result.

![Case 2, LIME weights.](../figures/case_2_lime.png)

*Figure 9. Case 2, LIME weights.*
**Case 3 (lowest agreement).** This is row 2501, a truly not popular article that the model scores at P = 0.648, so it is misclassified. LIME R² is 0.128 and agreement is 0/3, so directional agreement is undefined. LIME's top 3 are self_reference_min_shares, weekday and self_reference_avg_sharess; SHAP's top 3 are kw_max_max ("best keyword: highest shares"), LDA_00 ("topic 1 match") and kw_avg_avg. The article is unusual. It links to no Mashable articles, so its self-reference minimum and average are 0, a value that LIME's lowest quartile bin shares with many articles. Its kw_max_max is 69,100, only the 4.7th percentile, whereas most articles have the maximum value 843,300. Its LDA_00 is 0.80, the 93rd percentile. Another row also has 0 agreement, and the tie is broken by lowest R².

![Case 3, LIME weights.](../figures/case_3_lime.png)

*Figure 10. Case 3, LIME weights.*
![Case 3, SHAP values.](../figures/case_3_shap.png)

*Figure 11. Case 3, SHAP values.*
We see four plausible reasons for the disagreement, which are explanations of the pattern and not tested causes:

- LIME's quartile bins reduce a feature to "inside this bin or not", so rare extreme values such as kw_max_max and LDA_00 lose their magnitude. SHAP instead measures the tree's actual response to that value against the background.
- A low R² means the local linear fit misses non-linear interactions, especially near the 0.5 boundary.
- Correlated features, such as the self_reference trio and the kw_* family, can share credit differently in each method.
- LIME samples its neighbourhood from the training distribution, which lies far from atypical articles such as Case 3.

### 2.4 Seed stability

LIME is random, so we checked how much its output depends on the seed. We reran LIME with seeds 0 to 4 on row 26668, which has the median fidelity (the exact median tie is broken by lowest row_id). The R² values were 0.227, 0.211, 0.204, 0.214 and 0.225, so fidelity is steady.

![LIME weights over seeds 0-4 on the median-fidelity row.](../figures/seed_stability.png)

*Figure 12. LIME weights over seeds 0-4 on the median-fidelity row.*
The feature rankings are less steady. Over the 5 runs, channel was in the top 3 every time (5/5), kw_min_avg ("typical keyword: lowest shares") and self_reference_avg_sharess appeared 4/5 times, and kw_avg_avg 2/5 times. The mean pairwise Jaccard similarity of the top-3 sets is 0.65 (minimum 0.5), and 3 of 10 pairs were identical. Eight features were in the top 10 of all 5 runs: channel, global_subjectivity, kw_avg_avg, kw_avg_min, kw_min_avg, kw_min_max, self_reference_avg_sharess and weekday. Our reading is that the leading feature is stable, while the second and third places are swapped among features with near-equal weights (about 0.05 to 0.065), because random sampling changes the surrogate slightly. A single LIME run should be read as "these features matter locally" and not as an exact ranking.

### 2.5 Limitations of the explanations

- **LIME fidelity is low.** With R² around 0.2, the surrogate is a weak local description, and its probability differs from the model's by 0.096 on average.
- **Agreement is only moderate.** Top-3 agreement of about 0.70 means 2 of 50 rows had no overlap at all.
- **Directional agreement is a weak check.** It only tests features that both methods already chose.
- **The sample is small.** Our conclusions rest on 50 test rows and three case studies. Seed stability was checked on one row.
- **Correlated features split credit.** Neither method can say which of several near-duplicate features "really" drove a prediction.
- **Explanations describe the model, not the world.** They show how XGBoost uses features, not what causes popularity; the model's test AUC is 0.7455.
- **Atypical articles may be explained worst.** In Case 3, an unusual article produced the largest disagreement, and the model was also wrong there; one case is not proof, but it is a warning sign.

## 3. Application and deployment

### 3.1 Interface design
Our explainable machine learning web app is deployed live at https://iml-news.streamlit.app/. The application is built for editors who want to know what makes an article spread before publishing, focusing on features like length, links, keywords, publishing day, and section. The user interface is structured into clear sections, each accompanied by a "How to read this" guide.

The workflow begins in the inputs section. Users encounter plain-English labels and help text for all 43 features derived from feature_labels.json. The 10 most useful features are presented up front, while the remaining attributes are organized into collapsible groups: Basics, Links & media, Keywords, Topics, and Tone & sentiment. Users can also click a "Load a random sample article" button, which populates the form using training medians and modes as defaults. 
> **[SCREENSHOT TO ADD: inputs section (labels, help icons, sample-article button). Save it as `report/screenshots/screenshot_inputs.png` and replace this note with `![inputs section (labels, help icons, sample-article button)](screenshots/screenshot_inputs.png)`]**
Before any inference occurs, the application validates the submitted values. It checks for missing entries, non-numeric data, values outside the training [min, max] range, non-integers for count features, and unknown categories. All detected errors are displayed simultaneously, and prediction is halted if any check fails—for example, prompting the user with an error stating: "Images: 5000 is outside the training range [0, 111]". 

Once valid inputs are provided, the app presents the prediction section, displaying the predicted class alongside both probabilities. This is followed by the LIME diagnostics section, which features a local surrogate chart, the LIME fidelity $R^2$ score (which had a mean of 0.204 and median of 0.208 across 50 test rows), and the black-box probability next to the surrogate's own prediction. 
> **[SCREENSHOT TO ADD: prediction, LIME and SHAP sections with their diagnostics. Save it as `report/screenshots/screenshot_results.png` and replace this note with `![prediction, LIME and SHAP sections with their diagnostics](screenshots/screenshot_results.png)`]**
The SHAP diagnostics section follows, displaying a bar chart of the top contributions, the baseline expected value, the reconstructed probability, the model output, the absolute reconstruction error (which averaged 6.4e-8 over 50 test rows), and a clear scale indicator noting "Scale: probability of 'popular'". The agreement section then compares both explanation methods, showing the top-3 feature lists, the fractional overlap (which averaged 0.700 across 50 test rows), the directional agreement (1.0 where defined), and an explanatory caption noting that directional agreement is a weak test because it only evaluates features both methods already selected.

Finally, the application provides a plain-language summary alongside a limitations box. Under the hood, results persist in the session state to prevent results from disappearing due to Streamlit's single-rerun button behavior. The sidebar permanently displays the active model, its cross-validation AUC (0.7413 for our chosen XGBoost), the dataset details, and a note confirming that artifacts are loaded and never retrained.
> **[SCREENSHOT TO ADD: agreement section and the plain-language summary with limitations. Save it as `report/screenshots/screenshot_summary.png` and replace this note with `![agreement section and the plain-language summary with limitations](screenshots/screenshot_summary.png)`]**
### 3.2 Deployment architecture
The deployment architecture is organized as a strict, unidirectional pipeline of script files. Raw data flows into common.py, which handles cleaning and sets up the fixed data split. From there, train.py executes cross-validation tuning, applies model selection rules, and saves the resulting artifacts: best_model.joblib (containing the preprocessing and XGBoost model pipeline), background_sample.csv (1,000 training rows; LIME uses all of them and SHAP the first 100), and metadata.json (containing the feature list, ranges, defaults, and metrics). Subsequent scripts include test_metrics.py to score the test set once, and evaluate_explanations.py to run the 50-row explanation evaluations and case studies.

The Streamlit application (app.py) loads these pre-computed artifacts directly. It never retrains models at runtime. The app repository is hosted on GitHub and automatically redeploys on Streamlit Community Cloud running Python 3.14 whenever updates are merged into the main branch.

### 3.3 MLOps practices
To guarantee reproducibility and reliability, our MLOps workflow incorporates several standard practices. We enforce a fixed random seed (seed 42) and fixed test IDs stored in data/test_ids.csv. Dependency management is handled via a full dependency lock compiled by uv from requirements.in, capturing 57 pinned packages in a universal format for both Windows and Linux.

Experiment records are systematically archived in the experiments/ directory, containing cv_results.csv with all 80 tuned settings, model_comparison.csv, final_model.json, test_metrics.json, and explanation_*.csv logs. Code quality and correctness are safeguarded by 30 automated pytest tests covering the data split, SHAP additivity, LIME/SHAP feature mapping, agreement calculations, model selection rules, case-study logic, bootstrap resampling, artifact consistency, app execution, input validation, and result persistence. Finally, our git workflow strictly utilizes feature branches and pull requests that must be reviewed before merging into main.

### 3.4 Deployment challenges and how we resolved them
Moving our model from a local environment to a live web app presented several engineering challenges, which we resolved as follows:

1. **Dependency drift on Streamlit Cloud:** Unpinned transitive packages (such as Starlette) are known to have broken Streamlit apps on Community Cloud. We resolved this by implementing a fully pinned universal lock file generated by uv.
2. **Excessive package size from GPU libraries:** XGBoost on Linux pulled a 207 MB GPU library (nvidia-nccl). We resolved this by explicitly depending on the lightweight xgboost-cpu package (5.8 MB).
3. **Inexact probability-scale explanations:** Certain LightGBM settings produced SHAP probability-scale explanations that were off by up to 0.054. We resolved this by implementing an admissibility gate requiring reconstruction error below 1e-3 during model selection, and made XGBoost the default; the tuned LightGBM later passed the gate, and XGBoost was finally chosen by the simplicity rule (Section 1.5).
4. **Incorrect SHAP baseline calculations:** The shap library silently subsampled backgrounds exceeding 100 rows, yielding an incorrect baseline (0.5029 vs the correct 0.5382). We resolved this by explicitly supplying exactly 100 background rows.
5. **LIME thread-safety limitations:** LIME's explainer object cannot be pickled and lacks thread safety. We resolved this by rebuilding the explainer per request from a saved background sample using a fixed seed, which executes in about 0.2 seconds.
6. **Class-interleaving bugs in multi-class SHAP outputs:** For Random Forest models, shap returns one array per class, which our initial code interleaved (registering an error of 0.34). We resolved this by isolating the "popular" class (dropping the error to 5.4e-9) and adding a regression test.
7. **GitHub file size limits:** A trained 300-tree Random Forest measured 122.7 MB, exceeding GitHub's 100 MB file limit. We resolved this by capping Random Forest size, deploying only the 1.6 MB XGBoost pipeline, and excluding tuned comparison models from version control.
8. **Accidental artifact overwrites:** Running `train.py --quick` risked silently overwriting the tuned model. We resolved this by adding a safety guard requiring the explicit `--force` flag.
9. **UI state loss on interaction:** Streamlit buttons reset execution state on rerun, causing prediction results to disappear. We resolved this by storing results in the Streamlit session state.
10. **Cloud resource idling:** Free Streamlit apps enter a sleep state when idle. We open the link shortly before submission; if the app is asleep, the reader may need to click "wake up" and wait briefly.

## 4. Links and team notes

### 4.1 Links
- **Deployed application:** https://iml-news.streamlit.app/
- **GitHub repository:** https://github.com/MominaAli1/IML (setup and reproduction steps in `README.md`; full plan and decision log in `PLAN.md`)

### 4.2 Individual contributions
> **[TO COMPLETE BY THE TEAM: confirm names and adjust the split below.]**

| Member | Contributions |
|---|---|
| [NAME 1] | Project planning and decision log (`PLAN.md`); dataset selection; data cleaning and leakage checks (`common.py`); EDA (`eda.ipynb`); quick training pipeline and artifacts (`train.py`); dependency lock; LIME/SHAP implementation (`explainer_utils.py`); automated tests; Streamlit app and its readability redesign (`app.py`, `feature_labels.json`); deployment on Streamlit Community Cloud; code review and cleanup of Phase 2 (including the Random Forest SHAP fix); report drafting. |
| [NAME 2] | Full hyperparameter tuning and model selection (`train.py`, full mode); held-out test evaluation, bootstrap confidence interval and LR coefficients (`test_metrics.py`); explanation evaluation on 30/50 test rows, case-study selection and seed-stability check (`evaluate_explanations.py`); ROC, confusion-matrix, case-study and seed-stability figures; [ADD REPORT SECTIONS / OTHER WORK]. |

Both members reviewed each other's pull requests and went through the full pipeline together, so that each can explain every part of the implementation and the results.

### 4.3 Declaration of AI tools used
> **[TO COMPLETE BY THE TEAM: check this matches what each of you actually used, and add the tools [NAME 2] used.]**

AI tools were used as assistants, and every result in this report comes from code in the repository that we ran and checked. [NAME 1] used **Claude Code (Anthropic)** to plan the project, write and review code (with Claude Sonnet and Claude Opus models), run experiments, test the app and draft parts of this report, plus **Google Gemini** and **Groq-hosted open models** for drafting text, writing the plain-English feature labels and reviewing code. All AI-generated text was fact-checked against the result files: one draft error (wrong background size) and several overclaims were corrected. [NAME 2] used [TOOLS, AND WHAT FOR]. Both members are responsible for, and understand, all of the submitted work.

## References
- K. Fernandes, P. Vinagre, P. Cortez and P. Sernadela (2015). *Online News Popularity* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5NS3V
- K. Fernandes, P. Vinagre and P. Cortez (2015). A Proactive Intelligent Decision Support System for Predicting the Popularity of Online News. *Portuguese Conference on Artificial Intelligence (EPIA)*.
- M. T. Ribeiro, S. Singh and C. Guestrin (2016). "Why Should I Trust You?": Explaining the Predictions of Any Classifier. *KDD*. (LIME)
- S. M. Lundberg and S.-I. Lee (2017). A Unified Approach to Interpreting Model Predictions. *NeurIPS*. (SHAP)

