"""Shared settings, file paths, data loading, cleaning and the fixed train/test split.

Every other file (train.py, test_metrics.py, explainer_utils.py,
evaluate_explanations.py, app.py, eda.ipynb) imports from here, so the data is
prepared the same way everywhere.
"""

import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "OnlineNewsPopularity.csv"
TEST_IDS_PATH = ROOT / "data" / "test_ids.csv"
ARTIFACTS_DIR = ROOT / "artifacts"
EXPERIMENTS_DIR = ROOT / "experiments"
FIGURES_DIR = ROOT / "figures"
LABELS_FILE = ROOT / "feature_labels.json"

# Saved by train.py (the app and test_metrics.py only load them).
MODEL_FILE = ARTIFACTS_DIR / "best_model.joblib"
BACKGROUND_FILE = ARTIFACTS_DIR / "background_sample.csv"
METADATA_FILE = ARTIFACTS_DIR / "metadata.json"
SHAP_EXPLAINER_FILE = ARTIFACTS_DIR / "shap_explainer.joblib"  # the fitted SHAP TreeExplainer
LIME_SETUP_FILE = ARTIFACTS_DIR / "lime_setup.joblib"          # LIME's saved state (explainer_utils.LimeSetup)
TUNED_DIR = ARTIFACTS_DIR / "tuned_models"  # git-ignored: every tuned model, for test_metrics.py
CV_RESULTS_FILE = EXPERIMENTS_DIR / "cv_results.csv"
COMPARISON_FILE = EXPERIMENTS_DIR / "model_comparison.csv"
FINAL_MODEL_FILE = EXPERIMENTS_DIR / "final_model.json"

# ---------------------------------------------------------------- settings
SEED = 42
TEST_SIZE = 0.20
POPULAR_THRESHOLD = 1400  # shares >= 1400 -> popular (threshold used by the dataset authors)
N_EVAL_OBS = 30           # random test rows used to evaluate the explanations (the brief asks for 30)
SHAP_GATE_OBS = 50        # rows for train.py's SHAP admissibility gate (its recorded results were computed on 50)
N_LIME_SEEDS = 5
N_CLEAN_ROWS = 38_462     # rows left after clean()
TARGET = "popular"
BASELINE = "LogisticRegression"  # the interpretable baseline model
SHAP_TOLERANCE = 1e-3     # rule D2: max |SHAP reconstruction error| allowed

# ---------------------------------------------------------------- feature groups
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
CHANNELS = ["lifestyle", "entertainment", "bus", "socmed", "tech", "world"]
WEEKDAY_COLS = [f"weekday_is_{d}" for d in WEEKDAYS]
CHANNEL_COLS = [f"data_channel_is_{c}" for c in CHANNELS]

# Columns that are not inputs: the URL is an ID, timedelta describes when the
# data was scraped, shares is the raw target, is_weekend duplicates weekday.
#
# The last three are redundant (rule D3 in PLAN.md: constant, or a near-duplicate
# pair with |r| > 0.85 whose removal costs less than 1 SD of CV AUC):
#   n_non_stop_words         - constant
#   rate_negative_words      - |r| = 0.997 with rate_positive_words
#   n_non_stop_unique_tokens - |r| = 0.884 with n_unique_tokens
# Dropping them left CV AUC unchanged (XGBoost 0.7402 -> 0.7399).
DROP_COLS = [
    "url", "timedelta", "shares", "is_weekend",
    "n_non_stop_words", "rate_negative_words", "n_non_stop_unique_tokens",
]

CATEGORICAL_FEATURES = ["weekday", "channel"]


def load_raw(path: Path = DATA_PATH) -> pd.DataFrame:
    """Read the UCI CSV and strip the leading spaces from its column names."""
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Remove broken rows, build the target, and merge one-hot groups.

    Only row-level rules are used here (nothing is learned from the data),
    so running this before the train/test split does not leak information.
    The kw_* columns keep their -1 values: -1 means "no keyword data" and is
    left for the model to use.
    """
    df = df.copy()

    # Empty articles (0 words) and one corrupted row (unique-token rate > 1).
    df = df[(df["n_tokens_content"] > 0) & (df["n_unique_tokens"] <= 1)]

    df[TARGET] = (df["shares"] >= POPULAR_THRESHOLD).astype(int)

    # One-hot groups -> one readable categorical column each, so explanations
    # refer to "weekday" and "channel" instead of 13 separate flags.
    df["weekday"] = df[WEEKDAY_COLS].idxmax(axis=1).str.replace("weekday_is_", "", regex=False)
    has_channel = df[CHANNEL_COLS].sum(axis=1) > 0
    df["channel"] = (
        df[CHANNEL_COLS].idxmax(axis=1).str.replace("data_channel_is_", "", regex=False).where(has_channel, "other")
    )

    return df.drop(columns=DROP_COLS + WEEKDAY_COLS + CHANNEL_COLS)


def feature_columns(df: pd.DataFrame) -> list[str]:
    """All input features in a cleaned dataframe (everything except the target)."""
    return [c for c in df.columns if c != TARGET]


def numeric_features(df: pd.DataFrame) -> list[str]:
    """Input features that are not categorical."""
    return [c for c in feature_columns(df) if c not in CATEGORICAL_FEATURES]


def load_clean() -> pd.DataFrame:
    """Load and clean the dataset. The index is the original row number."""
    return clean(load_raw())


def get_split(df: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (train, test) using the saved test row IDs.

    The first call creates data/test_ids.csv (stratified, fixed seed). Commit
    that file so everyone uses exactly the same test set.
    """
    if df is None:
        df = load_clean()

    if TEST_IDS_PATH.exists():
        test_ids = pd.read_csv(TEST_IDS_PATH)["row_id"]
    else:
        _, test = train_test_split(df, test_size=TEST_SIZE, stratify=df[TARGET], random_state=SEED)
        test_ids = pd.Series(sorted(test.index), name="row_id")
        test_ids.to_frame().to_csv(TEST_IDS_PATH, index=False)

    test_mask = df.index.isin(test_ids)
    return df[~test_mask], df[test_mask]


def split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Split a cleaned dataframe into inputs and target."""
    return df[feature_columns(df)], df[TARGET]


def evaluation_rows(df: pd.DataFrame, n: int = N_EVAL_OBS) -> pd.DataFrame:
    """The rows used to evaluate the explanations: a fixed random sample of `df` (the test rows).

    train.py, evaluate_explanations.py and the tests all call this, so they use
    the same rows. The sample always has at least SHAP_GATE_OBS rows and is then
    cut to `n`, so the 30 evaluation rows are the first 30 of the 50 gate rows.
    """
    return df.sample(max(SHAP_GATE_OBS, n), random_state=SEED).head(n)


def load_labels() -> dict:
    """Plain-English feature labels, help texts and groups (feature_labels.json)."""
    return json.loads(LABELS_FILE.read_text(encoding="utf-8"))
