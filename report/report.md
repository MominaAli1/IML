# Predicting and Explaining News Popularity with LIME and SHAP

- **Course:** Introduction to Machine Learning, Project 2
- **Team:** [NAME 1] ([STUDENT ID]), [NAME 2] ([STUDENT ID])
- **App:** https://iml-news.streamlit.app/
- **Repository:** https://github.com/MominaAli1/IML

## Summary

We predict whether a Mashable news article will get at least 1,400 social-media shares, and explain each prediction in a public web app.

- **Model.** We compared logistic regression with three tuned tree ensembles on 38,462 articles and 43 features, and chose XGBoost. Its test ROC-AUC is 0.7455, against 0.7086 for logistic regression, a gain of 0.037 (95% interval 0.030 to 0.044).
- **SHAP is exact, LIME is approximate.** On 30 random test articles, SHAP's values add up to the model's probability with an error below 0.000001. LIME's local model fits weakly (mean R² 0.21).
- **The methods mostly agree.** They share 72% of their top-3 features on average. In the one article where they share none, we found a cause: the way LIME groups values means it cannot see the feature that SHAP ranks first.
- **Is the black box worth it?** For this app, yes. For general editorial advice, logistic regression would be the better choice.

The app may be asleep when you open it. If so, click "wake up" and wait about a minute.

## 1. Modeling workflow

Each part of this section gives the decision we made, why we made it, and what we rejected.

### 1.1 Problem and dataset

Given the features of a news article, we predict whether it becomes "popular", meaning it gets at least 1,400 social-media shares. This is binary classification. An explanation is useful here because an editor does not only want a forecast; they want to know which properties of the article (length, links, keywords, publishing day, section) drive it.

We use the UCI *Online News Popularity* dataset (Fernandes et al., 2015): 39,644 Mashable articles published over two years, with 58 predictive attributes, the article URL, the article's age at collection (`timedelta`) and the number of shares.

**Why this dataset.** It had to have at least 25,000 rows, more than 15 useful features and explanations that mean something in practice. We also wanted one that is not used in most class projects. The candidates we rejected show what we checked for:

| Candidate | Why we rejected it |
|---|---|
| Adult Income | Only 14 features, below the requirement |
| Bank Marketing | `duration` (call length) is known only after the outcome, so it leaks the answer; the standard version has too few features without it |
| Car Insurance Claims | About 40 columns, but most are fixed by the car model, so few are independent. Importance would be split among copies |
| Hotel Booking Demand | `reservation_status` reveals the target |
| Credit Card Default, CDC Diabetes Indicators | Both suitable; we preferred a less common dataset |

Online News Popularity has no missing values and, after cleaning, 43 usable features. Its signal is known to be modest: the dataset's documentation reports an AUC of 0.73 and 67% accuracy for the authors' best model. We saw that as an advantage, because a hard problem produces cases where LIME fits poorly or disagrees with SHAP, which is what Section 2 has to study. We took the original from UCI rather than a Kaggle copy because it downloads without an account, has a clear license (CC BY 4.0) and can be cited.

**Why classification and not regression.** Shares are extremely skewed: the median is 1,400, the 99th percentile 31,657 and the maximum 843,300. A regression on raw shares would be dominated by a few viral articles.

**Why 1,400.** It is the threshold the dataset's authors used, and it is the median, so the classes are nearly balanced (53.2% popular). We wrote it in the code as a fixed number instead of computing the median from our data, so that no test information enters the definition of the target.

![Figure 1. Distribution of shares and the 1,400-share threshold.](../figures/eda_target.png)

### 1.2 Exploration and cleaning

Cleaning removed 1,182 rows and left **38,462 articles and 43 features** (41 numeric, 2 categorical).

| Decision | Why | Rejected alternative |
|---|---|---|
| Strip spaces from column names | 60 of the 61 names start with a space, so ordinary column lookups fail | None |
| Drop `url` and `timedelta` | `url` is an ID. `timedelta` describes when the data was collected, which is unknown for a new article | Keeping `timedelta`: the app could not ask a user for it |
| Remove 1,181 articles with zero words | They look like failed downloads: every text feature is 0 | Imputing: there is no text to estimate from |
| Remove 1 row with a unique-word rate of 701 | A rate cannot exceed 1 | Clipping it: its other values are suspect too |
| Merge 7 weekday flags into `weekday` and 6 channel flags into `channel` | One explanation per real concept ("publishing day"). Separate flags would split one concept's importance over 7 columns and distort the top-3 lists | Leaving 13 yes/no columns |
| Label articles with no channel flag "other" | There are 4,410 in the training set and 63.9% are popular, so having no channel is informative | Dropping them |
| Drop `is_weekend` | It is fully determined by `weekday` | Keeping both |
| Keep -1 in the `kw_*` columns | It means "no keyword data", which is information in itself. In `kw_avg_min` it marks a small group (540 training articles) that is much less often popular: 34.6%, against 53.5% otherwise. Trees can split on it directly | Imputing, which would hide these articles among normal ones |
| Drop `n_non_stop_words`, `rate_negative_words` and `n_non_stop_unique_tokens` | The first is constant. The others nearly copy another feature (correlation 0.997 and 0.884), which splits credit between twins in both LIME and SHAP. Dropping all three cost almost nothing (untuned XGBoost CV AUC 0.7402 before, 0.7399 after, far less than the variation between folds) | Keeping them |
| Scale features for logistic regression only | Its penalty treats all coefficients alike, so features need a common scale. Trees only compare values with thresholds, so scaling changes nothing | A log transform for skewed features: tested, and it did not help (untuned CV AUC 0.7066 against 0.7082) |

Three other feature pairs also correlate above 0.85 (for example `kw_max_min` and `kw_avg_min`, 0.949). We kept them because we had not measured the cost of dropping them.

The exploration also told us which signals to expect. Weekend articles are popular more often (Saturday 74.9%, Sunday 68.1%, weekdays 48.7% to 54.9%), and so are articles in the social-media section (76.0%, against 37.9% for world news). The strongest single feature, `kw_avg_avg` (how well earlier articles with the same keywords did), reaches an AUC of only 0.620 on its own. No feature comes close to predicting the target alone, which would have been a warning sign of leakage.

![Figure 2. Share of popular articles by section (training set).](../figures/eda_by_channel.png)

![Figure 3. Share of popular articles by publishing day (training set).](../figures/eda_by_weekday.png)

![Figure 4. Feature correlations (training set), the basis for dropping near-duplicates.](../figures/eda_corr_heatmap.png)

### 1.3 Preventing data leakage

We made one stratified 80/20 split (30,769 training and 7,693 test articles) and saved the test row numbers in a file. **Why a file:** two people worked on the code, and a saved list guarantees that every script and both members use the same test set. **Why stratified:** it keeps 53.2% popular in both parts.

- **Cleaning before the split is safe** because every rule looks at one row at a time. The decisions that came from patterns in the data, such as which duplicates to drop, used the training set only.
- **Scaling and encoding are inside a scikit-learn `Pipeline`**, so they are re-learned in each cross-validation fold. Scaling the full data first would let validation rows influence training.
- **Tuning and model choice used cross-validation on the training set only.**
- **Input ranges, default values and explainer backgrounds** come from training rows.
- **We checked whether the keyword features contain the answer.** They summarize the shares of articles with the same keywords, so they might have included the article itself. They do not: the most-shared article has 843,300 shares while its best keyword's maximum is 690,400, and 89 other articles also have more shares than their own best keyword's maximum. That would be impossible if an article's own shares were included.

Three limits should be stated openly:

1. The keyword and linked-article features use share counts from the day the data was collected, which can include articles published later. This is part of how the dataset was built. A split by publication date would be a stricter test, and we did not run one.
2. The SHAP exactness check in Section 1.5 used the inputs of 50 test articles, but not their labels. It measures arithmetic, not accuracy.
3. The tuned models were scored on the test set once, after selection. Earlier, while planning, we had also scored two quick untuned models on it (XGBoost and LightGBM, both about 0.742). Those scores were not used to choose or tune anything, but the test set was not completely untouched.

### 1.4 Models and tuning

| Model | Why we included it |
|---|---|
| Logistic regression | The interpretable baseline: each feature has one coefficient that can be read directly |
| Random Forest | Averages many independent trees (bagging) |
| XGBoost | Builds trees one after another, each correcting the last (boosting) |
| LightGBM | Also boosting, with a different way of growing trees |

We chose two kinds of tree ensemble, bagging and boosting, so the comparison covers different ideas and not only different libraries. We left out a neural network: on tabular data of this size boosted trees are usually at least as good, and SHAP has a fast exact method for trees.

**Tuning.** We used randomized search with 5-fold stratified cross-validation, trying 80 settings in total. The reasons:

- **Randomized instead of grid search:** XGBoost alone has seven settings to tune. A grid over seven settings would be too large or too coarse, while random sampling covers wide ranges with a fixed budget.
- **5 folds:** a common balance between reliable estimates and computing time. The folds are stratified, so each has the same share of popular articles. The spread across folds is also needed for our selection rule.
- **ROC-AUC as the score:** the classes are balanced, and AUC measures how well the model ranks articles without depending on one cut-off. On the test set we also report accuracy, F1 (a balance between finding the popular articles and not raising false alarms) and log-loss (which punishes confident wrong probabilities).

| Model | Settings tried | What we searched, and why |
|---|---|---|
| Logistic regression | 20 | Penalty strength `C` from 0.001 to 100, L1 or L2. L1 can remove weak features entirely |
| XGBoost | 30 | 200 to 800 trees, depth 3 to 8, learning rate 0.01 to 0.2, plus row and column sampling, minimum leaf weight and L2 penalty to limit overfitting on a weak signal. Largest budget because it was the likely final model |
| LightGBM | 20 | Similar ranges, with the number of leaves (15 to 127) controlling tree size |
| Random Forest | 10 | 100 to 200 trees, depth 6 to 15. The size is limited on purpose: a 300-tree forest came to 122.7 MB, above GitHub's 100 MB file limit. It is also slow to train |

*Table 1. Cross-validation results (5 folds, training set only).*

| Model | CV ROC-AUC (mean ± SD) | Largest SHAP error, 50 rows | File size |
|---|---|---|---|
| Logistic regression | 0.7084 ± 0.0053 | not checked (baseline) | <0.1 MB |
| **XGBoost (chosen)** | **0.7413 ± 0.0033** | 2.6e-7 | 1.6 MB |
| LightGBM | 0.7420 ± 0.0033 | 1.1e-4 | 3.3 MB |
| Random Forest | 0.7270 ± 0.0033 | 5.4e-9 | 23.3 MB |

### 1.5 Choosing the final model

We fixed the rule before the full tuning run and before scoring any tuned model on the test set:

1. A model qualifies only if its SHAP values add up to its predicted probability with an error below 0.001 (checked on 50 test articles, without using their labels), and its file is under 100 MB.
2. Among the qualifying black-box models, we find the best mean CV AUC. If a simpler model is within one standard deviation of it, we take the simpler one, in the order XGBoost, LightGBM, Random Forest.

**Why condition 1.** The app must display the SHAP reconstruction error. A model whose explanation does not add up is not suitable for an app about explanations, however accurate it is. This was a real concern: in an early test with untuned settings, SHAP's probabilities for LightGBM were off by up to 0.054.

**Why condition 2.** If two models differ by less than the results vary from fold to fold, the difference is too small to decide between them. This is a cautious convention, not a formal significance test.

**Applying it.** All three black-box models qualified. LightGBM scored highest (0.7420), so the cut-off is 0.7420 - 0.0033 = 0.7388. XGBoost (0.7413) is above it and comes first in the order, so we chose XGBoost. Two clarifications matter:

- **LightGBM was not rejected because of SHAP.** Its tuned version passed the check. XGBoost won on the simplicity rule.
- **The order is a judgment.** XGBoost and LightGBM are similarly complex. We put XGBoost first mainly because its SHAP values had been exact in every test we ran. With LightGBM first, LightGBM would have been chosen and the results would be almost the same.

The final model has 675 trees of depth 5, learning rate 0.024, row sampling 0.69, column sampling 0.72, minimum child weight 10 and L2 penalty 8.86. Many shallow trees, a slow learning rate and strong regularization fit a problem with a weak signal. The minimum child weight is at the top of the range we searched and the L2 penalty is close to it, so a wider search might find a slightly better model. The best logistic regression used an L1 penalty with `C` = 0.37.

### 1.6 Test performance

*Table 2. Results on the 7,693 test articles, cut-off 0.5.*

| Model | ROC-AUC | Accuracy | F1 | Log-loss |
|---|---|---|---|---|
| Logistic regression | 0.7086 | 0.6533 | 0.6802 | 0.6225 |
| **XGBoost (chosen)** | **0.7455** | **0.6817** | **0.7081** | **0.5925** |
| LightGBM | 0.7456 | 0.6823 | 0.7090 | 0.5921 |
| Random Forest | 0.7286 | 0.6655 | 0.6997 | 0.6087 |

XGBoost ranks a random popular article above a random unpopular one about 75% of the time. LightGBM is 0.0001 better on the test set. We did not switch, because choosing a model by its test score would make that score unreliable. The test AUC is close to the cross-validated one (0.7413), so there is no sign of overfitting during tuning.

At the 0.5 cut-off the model finds 2,970 of the 4,093 popular articles (73%), and 69% of the articles it calls popular really are. We kept 0.5 because the classes are balanced and we have no reason to treat one kind of mistake as worse than the other.

The result is in line with the 0.73 AUC and 67% accuracy reported in the dataset's documentation, although the authors evaluated over time windows, so the two are not directly comparable.

![Figure 5. ROC curves of the four tuned models on the test set.](../figures/roc_curves.png)

![Figure 6. Confusion matrix of the chosen XGBoost model on the test set.](../figures/confusion_matrix.png)

### 1.7 Is the black box worth it?

**The gain is real but modest.** XGBoost improves AUC by 0.037 over logistic regression. To check this was not luck, we resampled the test set 1,000 times and compared both models on the same resampled articles; the 95% interval is 0.030 to 0.044. We compared them on the same articles because that cancels out how hard each sample happens to be. In practice, accuracy rises from 65.3% to 68.2%, about 3 more correct predictions per 100 articles, and roughly a third are still wrong.

**What we give up.** Logistic regression explains itself. Its largest coefficients are `kw_avg_avg` (+0.95), social-media section (+0.90), Saturday (+0.84), Sunday (+0.56) and tech section (+0.55). One table describes the whole model. XGBoost has 675 trees, so it needs LIME and SHAP, which explain one article at a time, and Section 2 shows that LIME in particular is only a rough approximation.

**Our position.** For this app the trade is justified. The gain is consistent, the app has to explain individual predictions in any case, and SHAP's values for XGBoost add up to the model's output almost exactly, so little is lost in faithfulness to the model. For an editor who only wants general rules, such as "weekend articles do better", logistic regression would be the better choice: it gives up about 3 correct predictions per 100 articles and is far easier to justify. Where a wrong decision harms someone, such as in credit or medicine, a gain of 0.037 would not convince us to give up a model that can be read directly.

## 2. Explainability findings

### 2.1 How the two methods work

Both methods explain one prediction at a time, in different ways.

- **LIME** creates thousands of variations of the article, asks the model to predict each one, and fits a simple linear model to the answers, giving more weight to variations close to the original. The linear model's weights are the explanation. Its weighted R² (fidelity) says how well it imitates the real model near this article. LIME does not use numeric values directly: it divides each numeric feature into four ranges at the 25th, 50th and 75th percentiles (quartile bins), and a weight describes the range the article falls in, not how extreme its value is.
- **SHAP** starts from the model's average prediction (the baseline) and divides the difference between that and this article's prediction fairly among the features. The baseline plus all SHAP values should equal the model's output. The difference between the two is the reconstruction error.

Comparing them only makes sense if they explain the same number in terms of the same features. Two choices follow from this:

**Both explain the probability of "popular".** LIME explains predicted probabilities. SHAP's default for XGBoost is log-odds (the logarithm of the odds), a different scale, so we set it to probabilities. This requires SHAP's "interventional" mode, which compares the article with a set of background articles. Probability is also easier for a user: "this raised the chance by 8 points".

**Both report the 43 original features.** The model sees one column per weekday and per section. We add SHAP's values for those columns back together, which keeps the total exact. LIME works on the original features directly, and we convert its variations into the model's format before each prediction.

### 2.2 Settings and reasons

| Setting | Choice | Why |
|---|---|---|
| SHAP method | `TreeExplainer` | Computes exact values quickly for tree models |
| SHAP background | Exactly 100 training articles | With more, SHAP silently samples 100 of them and the baseline shifts (Section 3.4) |
| LIME variations | 5,000 | LIME's default; about half a second per explanation |
| LIME features shown | 10 | Short enough to read. The cost is small: using all 43 raises Case 1's R² only from 0.31 to 0.34 |
| LIME value grouping | Quartile bins | LIME's default. A weight then means "being in this range raises or lowers the probability", so its sign can be compared with SHAP's. Section 2.4 shows the price of this choice |
| LIME background | 1,000 training articles | Enough for stable quartiles, and small enough to load quickly |
| LIME neighbourhood size | Left at the default | Tuning it to raise R² would make our results look better without making the explanations more correct |
| Random seed | Fixed at 42 | The same article always gets the same explanation |

**How we measure agreement.** Top-3 agreement is the number of features in both top-3 lists, ranked by absolute importance, divided by three. Directional agreement is the share of those common features to which both methods give the same sign. It is undefined when there are none.

### 2.3 Results on 30 test articles

*Table 3. Explanation quality on 30 random test articles (seed 42).*

| Measure | Mean | Median | Lowest | Highest |
|---|---|---|---|---|
| LIME fidelity (R²) | 0.206 | 0.207 | 0.104 | 0.314 |
| SHAP reconstruction error | 5.5e-8 | 4.6e-8 | 3.8e-9 | 1.5e-7 |
| Top-3 agreement | 0.722 | 0.667 | 0 | 1 |
| Directional agreement (29 articles) | 1.00 | 1.00 | 1.00 | 1.00 |

- **SHAP is numerically exact.** Its errors are rounding errors. This shows that the numbers add up, not that the model is right.
- **LIME fits weakly.** Its linear model explains about a fifth of the variation in the model's predictions around an article. Its own probability differs from the model's by 0.10 on average and 0.27 at most, and for 8 of the 30 articles it lands on the other side of 0.5. LIME's weights are a rough guide, and its probability should not be used as a prediction.
- **The top features mostly agree.** All three matched for 11 articles, two for 14, one for 4 and none for 1.
- **Directional agreement is perfect, but it is an easy test.** It only looks at features that both methods already found important.
- **Better fit goes with better agreement** (correlation 0.49). This suggests that some of the disagreement comes from LIME's weak fit.

We repeated the evaluation on 50 articles (these 30 plus 20 more). The averages barely moved: R² 0.204 and top-3 agreement 0.700.

### 2.4 Three cases

We wrote the rules for picking the cases into the code, so that we could not choose convenient examples: the best LIME fit among articles with at least 2/3 agreement, the worst LIME fit, and the lowest agreement.

*Table 4. The three cases.*

| | Case 1: best fit | Case 2: worst fit | Case 3: disagreement |
|---|---|---|---|
| Test article (row) | 5528 | 33459 | 2501 |
| Model's probability of "popular" | 0.649 | 0.493 | 0.648 |
| Actually popular? | Yes | No | No |
| LIME's own probability | 0.702 | 0.526 | 0.496 |
| LIME fidelity (R²) | 0.314 | 0.104 | 0.128 |
| Top-3 agreement | 3/3 | 2/3 | 0/3 |
| LIME's top 3 | Typical keyword: average shares; section; typical keyword: lowest shares | Linked articles: fewest shares; best keyword: lowest shares; typical keyword: average shares | Linked articles: fewest shares; day; linked articles: average shares |
| SHAP's top 3 | Section; typical keyword: average shares; typical keyword: lowest shares | Linked articles: fewest shares; best keyword: lowest shares; day | Best keyword: highest shares; topic 1 match; typical keyword: average shares |

**Case 1: the best fit, with full agreement.** Both methods tell the same story. Strong keywords push the article up (its keyword averages are higher than 87% and 93% of training articles), and being in the entertainment section pulls it down by about 0.10. The model was right. A likely reason for the better fit is that a few features dominate: SHAP's top three carry 44% of the total effect, against about a third in the other two cases. An R² of 0.31 is still low. We found no article with high fidelity in absolute terms, so this is the best one observed and not an example of a good fit.

![Figure 7. Case 1, LIME weights.](../figures/case_1_lime.png)

![Figure 8. Case 1, SHAP values.](../figures/case_1_shap.png)

**Case 2: the worst fit.** The model is undecided (0.493), and nothing dominates: SHAP's top three features carry only 32% of the total effect, and positive and negative effects nearly cancel out. LIME has no clear pattern to imitate, and it ends up just on the other side of 0.5. We checked whether this holds more generally. Across the 30 articles, LIME fits better the further the prediction is from 0.5 (correlation 0.42). That supports the explanation but does not prove it, because 30 articles is a small sample. Even here, the two strongest features are the same in both methods.

![Figure 9. Case 2, LIME weights.](../figures/case_2_lime.png)

![Figure 10. Case 2, SHAP values.](../figures/case_2_shap.png)

**Case 3: complete disagreement.** All three of LIME's top features push the article down, while all three of SHAP's push it up. LIME's probability is 0.496 and the model's is 0.648. We tested the reason:

- **LIME cannot see SHAP's most important feature.** `kw_max_max` (the most shares reached by an article with the best keyword) has the same value, 843,300, for 76% of training articles. All three quartiles are therefore equal, LIME's bins collapse into a single one, and the feature can never receive a weight. Its LIME weight here is exactly 0, even when LIME may use all 43 features.
- **The model does use it.** This article's value is unusually low (69,100). When we change only that feature to 843,300, the model's probability falls from 0.648 to 0.525.
- **Grouping also hides how extreme a value is.** The article's topic 1 score is 0.80, but LIME treats every score above 0.295 as the same. Replacing it with the median lowers the probability to 0.557.
- **LIME's strongest reason points the wrong way here.** LIME says that 0 as the fewest shares among linked articles pushes this article down. Replacing the 0 with the median (1,300) lowers the probability to 0.592, so for this article the 0 was helping. The 0 means that it links to no Mashable articles at all, but LIME's lowest bin puts it together with articles that link to unpopular ones.
- **LIME is right about the day.** It says Tuesday pushes the article down, and Tuesday does give the lowest probability of all seven days.

In this case SHAP is closer to what the model does, and much of the disagreement comes from LIME's value grouping. These tests change one feature at a time and can create unusual combinations, so they show the direction of an effect better than its exact size. `kw_max_max` is the only one of our 41 numeric features that LIME cannot see at all. The model was also wrong about this article: both methods explain the model, not the truth.

![Figure 11. Case 3, LIME weights.](../figures/case_3_lime.png)

![Figure 12. Case 3, SHAP values.](../figures/case_3_shap.png)

### 2.5 Does LIME depend on its random seed?

We explained one article five times, with seeds 0 to 4. To avoid picking a convenient example, we used the article with the median LIME fidelity (row 29675).

| Feature | Times in the top 3 |
|---|---|
| Day published | 5 of 5 |
| Section | 5 of 5 |
| Typical keyword: lowest shares | 3 of 5 |
| Typical keyword: average shares | 2 of 5 |

The two strongest features never change. Third place switches between two keyword features with almost equal weights (about 0.04 to 0.05), and these two also measure similar things. On average, two runs' top-3 lists overlap by 0.70 (Jaccard similarity: shared features divided by all features in either list). Fidelity stays between 0.208 and 0.226.

A user can trust LIME's clear leaders, but should not read meaning into the order of features with similar weights. It also shows a limit of top-3 agreement: when third place is nearly a tie, the score can change by chance.

![Figure 13. LIME weights over five seeds.](../figures/seed_stability.png)

### 2.6 Limitations

- **LIME's fit is weak** for this model, so its explanations are approximate at best, and it can never show an effect for `kw_max_max`.
- **SHAP depends on its background.** Another set of 100 articles would give a somewhat different baseline and values.
- **Related features share credit.** Several keyword features overlap, so the importance of a single one can be understated.
- **Neither method shows causes.** Publishing on a Saturday will not necessarily make an article popular.
- **The evaluation is small:** 30 articles, three cases and one article for the seed check.

## 3. Application and deployment

### 3.1 Interface design

The app is called **Hit or Miss** and is live at https://iml-news.streamlit.app/. It is meant for someone who knows news, not machine learning, and the first version failed that test: it showed raw column names such as `kw_avg_avg`, and we could not follow it ourselves. The current design comes from fixing that: the article is on the left, and on the right the prediction is a dart on an archery target with ten rings, one ring for each 10% of probability. The closer the dart is to the middle, the higher the probability, and a dotted ring marks the 50% line. The explanations are in four tabs below it, so nobody has to read them to understand the answer.

> **[SCREENSHOT TO ADD: the inputs section. Save as `report/screenshots/screenshot_inputs.png` and replace this note with `![Figure 14. Input section of the app.](screenshots/screenshot_inputs.png)`]**

| Part of the app | What it does | Why we built it this way |
|---|---|---|
| Inputs | 43 fields with plain-English labels and help text. Ten familiar ones are shown first, the other 33 are grouped under "33 more features" | All 43 are needed by the model, but nobody can fill in 43 technical fields. Every field starts at a typical training value |
| "Load an example" | Copies a real training article into the form and predicts it | Gives a realistic, consistent example in one click |
| Validation | Checks for missing values, values outside the training range, decimals in count fields and unknown categories. Errors are listed and nothing is predicted | Tree models cannot extrapolate: outside the range they have seen, a prediction looks normal but means nothing. Refusing is more honest |
| Prediction | The class and both probabilities | 51% and 95% are very different answers, even though both mean "popular" |
| LIME and SHAP | One tab each, with a bar chart, all diagnostics and a short explanation. Blue increases the probability, red decreases it | The same design makes the two methods easy to compare, and blue and red can be told apart by colour-blind users |
| Agreement | Both top-3 lists, top-3 agreement and directional agreement | Tells the user how far to trust the explanation |
| Plain-language summary | The result in words, one line on the feature that increases the probability most and the one that decreases it most, the main factors with the article's own values, and the limitations | It uses SHAP's factors, because SHAP adds up to the model's output and LIME is only approximate. The app says so |

Results stay on screen when an input changes, with a message asking the user to press Predict again. Otherwise old results could be mistaken for the new article's.

> **[SCREENSHOT TO ADD: prediction with the LIME and SHAP sections. Save as `report/screenshots/screenshot_results.png` and replace this note with `![Figure 15. Prediction and explanations.](screenshots/screenshot_results.png)`]**

> **[SCREENSHOT TO ADD: agreement and plain-language summary. Save as `report/screenshots/screenshot_summary.png` and replace this note with `![Figure 16. Agreement and plain-language summary.](screenshots/screenshot_summary.png)`]**

### 3.2 Architecture

```
data + common.py  ->  train.py  ->  artifacts/  ->  app.py  ->  Streamlit Community Cloud
(cleaning, split)     (tuning,      (saved files)   (loads        (updates on every
                       selection)                    and explains)  push to main)
                                        |
                                        +->  test_metrics.py, evaluate_explanations.py
```

Training happens offline. The app only loads saved files and never trains:

| Saved file | Contents | Why it is saved this way |
|---|---|---|
| `best_model.joblib` | Preprocessing and model in one pipeline | They cannot get out of step with each other |
| `shap_explainer.joblib` | The SHAP explainer, including its 100 background articles | The app explains with exactly the object that was evaluated |
| `lime_setup.joblib` | LIME's training sample, categories and settings | LIME's own explainer object cannot be saved to a file, so we save everything needed to recreate it |
| `background_sample.csv` | 1,000 training articles | Source of both explainers and of the sample-article button |
| `metadata.json` | Feature names, valid ranges, defaults and scores | The app's validation always matches the trained model |

**Why Streamlit Community Cloud.** It is free, the whole interface can be written in Python, and it redeploys when we push to GitHub.

**Why LIME is recreated for every request.** LIME uses random numbers. One explainer shared by all visitors would give results that depend on who clicked before. Recreating it with a fixed seed means the same article always gets the same explanation, and recreating it takes less than a quarter of a second.

### 3.3 MLOps practices

- **Reproducibility:** one random seed (42), a saved list of test rows, and 57 packages pinned to exact versions, including indirect ones. The README lists the commands that rebuild everything.
- **Experiment records:** all 80 tuning settings, the model comparison, the reason for the final choice, the test results and every explanation result are stored in `experiments/`.
- **Automated tests:** they check, among other things, that the training and test sets do not overlap, that SHAP values add up, that explanations use original feature names, that the selection rule works and that the app rejects invalid input. We aimed them at mistakes that would not cause a visible error.
- **Safeguards:** a quick test run cannot overwrite the tuned model, and the test-set script refuses to run a second time unless forced.
- **Version control:** the full training work and the later cleanup were developed on separate branches and merged through pull requests (#1 and #2).

We also chose to build a rough version of everything first (a quick model, explanations and a deployed app) and improve it afterwards, instead of finishing one stage at a time. The reason was risk: deployment and explanation problems are the hardest to fix late. This is how we found the SHAP problem below before tuning began.

### 3.4 Challenges and how we solved them

| Challenge | What we did |
|---|---|
| **SHAP was wrong for one model.** In an early test, SHAP's probabilities for an untuned LightGBM model were off by up to 0.054 | Made XGBoost the default and added the SHAP exactness check to model selection |
| **SHAP silently changed its baseline.** With more than 100 background rows it samples 100 of them without stopping, and the baseline came out at 0.503 instead of 0.538 for that test model | Always pass exactly 100 rows |
| **A bug in our own code.** For Random Forest, SHAP returns values for both classes, and our code mixed them up. It recorded an error of 0.34 and wrongly disqualified the model | Found in a code review. The correct error is 5.4e-9. We fixed the code, corrected the records and added a test. The final choice did not change |
| **Deployment size.** On Linux, the standard XGBoost package also installs a 207 MB graphics-card library we do not need | Used `xgboost-cpu`, the same version at 5.8 MB |
| **Package versions.** Community Cloud has installed incompatible versions of indirect dependencies for other projects | Pinned every package, direct and indirect, before the first deployment. We have not had this problem |
| **GitHub's 100 MB limit.** A 300-tree Random Forest came to 122.7 MB | Limited the forest's size and kept only the deployed model in the repository |
| **Results vanished** whenever an input changed, because Streamlit re-runs the whole script | Stored the results in the session |
| **First deployment.** The form expected `streamlit_app.py`, which does not exist in our project | Pointed it to `app.py` |

Free apps also go to sleep when nobody uses them, so the first visit may need a click on "wake up" and a short wait.

## 4. Links and team notes

### 4.1 Links

- **Application:** https://iml-news.streamlit.app/
- **Repository:** https://github.com/MominaAli1/IML

### 4.2 Individual contributions

> **[TO COMPLETE BY THE TEAM: add names, and correct anything that is not accurate. The rows below are based on the commit history, which shows who committed the work, not everything each person did.]**

| Member | Contributions |
|---|---|
| [NAME 1] | Chose the dataset; project plan; data cleaning, exploration and the train/test split; first version of training; LIME and SHAP code; tests; the app and its redesign; deployment; review and cleanup of the second phase; the 30-article evaluation and the investigation of the cases in Section 2.4 |
| [NAME 2] | Full hyperparameter tuning and model selection; test-set evaluation with the bootstrap interval; evaluation of the explanations, case studies and seed stability, with their figures |

> **[TO COMPLETE BY THE TEAM: one sentence on how you worked together and made sure both of you understand the whole project. Write only what is true.]**

### 4.3 AI tools used

> **[TO COMPLETE BY THE TEAM: confirm this describes what you did, and add [NAME 2]'s tools.]**

We used AI tools heavily, and we state this openly.

- **Claude Code (Anthropic)** was used by [NAME 1]. Working from our instructions and choices, it wrote most of the code for the first phase (cleaning, exploration, the first version of training, LIME and SHAP, tests and the app), ran the planning experiments, suggested many of the design decisions explained in this report, reviewed and cleaned up the second phase, and drafted this report.
- **Google Gemini** was used through Claude Code to draft the app's plain-English feature descriptions, which were then corrected, and to review the project plan and code.
- **[NAME 2]** used [TOOLS, AND WHAT FOR; or "no AI tools"].

The figures in this report were checked against the result files in the repository. We are responsible for all of the submitted work.

## References

- Fernandes, K., Vinagre, P., Cortez, P. and Sernadela, P. (2015). *Online News Popularity* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5NS3V
- Fernandes, K., Vinagre, P. and Cortez, P. (2015). A Proactive Intelligent Decision Support System for Predicting the Popularity of Online News. *Portuguese Conference on Artificial Intelligence (EPIA)*.
- Ribeiro, M. T., Singh, S. and Guestrin, C. (2016). "Why Should I Trust You?": Explaining the Predictions of Any Classifier. *KDD*.
- Lundberg, S. M. and Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. *NeurIPS*.
- Chen, T. and Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. *KDD*.
- Ke, G. et al. (2017). LightGBM: A Highly Efficient Gradient Boosting Decision Tree. *NeurIPS*.

