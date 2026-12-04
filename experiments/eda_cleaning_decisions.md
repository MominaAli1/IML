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
