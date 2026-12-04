"""Train, tune and compare models, then save the final model for the app.

Run:  python train.py                    full run: 4 models, 5-fold CV (slow)
      python train.py --quick            LR + XGBoost, 2 settings each, 3-fold CV
      python train.py --n-iter 5         override the number of settings per model

Steps
1. Load the fixed train/test split from common.py (only the TRAIN part is used).
2. Cross-validate on the train set (preprocessing sits inside the pipeline, so
   it is re-fit in every fold -> no leakage):
     - interpretable baseline: logistic regression
     - black-box models: XGBoost, LightGBM, random forest
3. Tune hyperparameters with RandomizedSearchCV (ROC-AUC) and log every
   setting tried.
4. Choose the deployed model from the CV results; it is already refit on the
   full train set (refit=True).
5. Save outputs:
     experiments/cv_results.csv       every setting tried + CV scores
     experiments/model_comparison.csv best CV result per model
     experiments/final_model.json     which model was chosen and why
     artifacts/best_model.joblib      preprocessing + model in one pipeline
     artifacts/background_sample.csv  1000 train rows (raw features) for SHAP/LIME
     artifacts/metadata.json          feature names, input ranges, defaults,
                                      category options, model name, CV scores

Leakage rules: the test set is never touched here (test metrics are added in
Phase 2). The background sample and the metadata ranges/defaults come from
the train set only.

Size limit: GitHub rejects files over 100 MB, so keep the random forest
search space modest.
"""

import argparse
import json
import platform
import tempfile
from pathlib import Path

import joblib
import lightgbm
import numpy as np
import pandas as pd
import shap
import sklearn
import xgboost
from lightgbm import LGBMClassifier
from scipy.stats import loguniform, randint, uniform
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

import common

# ---------------------------------------------------------------- settings
BASELINE = "LogisticRegression"        # interpretable baseline (gets scaled inputs)
QUICK_MODELS = [BASELINE, "XGBoost"]   # models trained in --quick mode
# Black-box models, simplest first. Used to break ties within 1 SD of the best CV AUC.
SIMPLICITY_ORDER = ["XGBoost", "LightGBM", "RandomForest"]

N_FOLDS, QUICK_FOLDS = 5, 3
QUICK_N_ITER = 2
DEFAULT_N_ITER = {BASELINE: 20, "XGBoost": 30, "LightGBM": 20, "RandomForest": 10}

BACKGROUND_SIZE = 1000
MODEL_PREFIX = "model__"             # pipeline step name used in the search spaces

MODEL_FILE = common.ARTIFACTS_DIR / "best_model.joblib"
BACKGROUND_FILE = common.ARTIFACTS_DIR / "background_sample.csv"
METADATA_FILE = common.ARTIFACTS_DIR / "metadata.json"
CV_RESULTS_FILE = common.EXPERIMENTS_DIR / "cv_results.csv"
COMPARISON_FILE = common.EXPERIMENTS_DIR / "model_comparison.csv"
FINAL_MODEL_FILE = common.EXPERIMENTS_DIR / "final_model.json"


# ---------------------------------------------------------------- pipeline
def build_preprocessor(numeric: list[str], categorical: list[str], scale: bool) -> ColumnTransformer:
    """ColumnTransformer: one-hot encode categoricals; scale numerics only if `scale`."""
    return ColumnTransformer(
        [
            ("num", StandardScaler() if scale else "passthrough", numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
        ],
        # One-hot columns are named like "weekday_monday" / "channel_tech"; the
        # explainers rely on these prefixes to sum them back into one feature.
        verbose_feature_names_out=False,
    )


def candidate_models(quick: bool) -> dict:
    """Return {name: (estimator, search space)} for every model compared."""
    models = {
        BASELINE: (
            LogisticRegression(solver="saga", max_iter=3000, random_state=common.SEED),
            {"C": loguniform(1e-3, 1e2), "l1_ratio": [0, 1]},  # l1_ratio 0 = L2, 1 = L1
        ),
        "XGBoost": (
            XGBClassifier(objective="binary:logistic", eval_metric="logloss", random_state=common.SEED,
                          n_jobs=-1, tree_method="hist"),
            {
                "n_estimators": randint(200, 801),
                "max_depth": randint(3, 9),
                "learning_rate": loguniform(0.01, 0.2),
                "subsample": uniform(0.6, 0.4),
                "colsample_bytree": uniform(0.5, 0.5),
                "min_child_weight": randint(1, 11),
                "reg_lambda": loguniform(0.1, 10),
            },
        ),
        "LightGBM": (
            LGBMClassifier(verbose=-1, random_state=common.SEED),
            {
                "n_estimators": randint(200, 801),
                "num_leaves": randint(15, 128),
                "learning_rate": loguniform(0.01, 0.2),
                "min_child_samples": randint(10, 101),
                "subsample": uniform(0.6, 0.4),
                "subsample_freq": [1],
                "colsample_bytree": uniform(0.5, 0.5),
            },
        ),
        "RandomForest": (
            RandomForestClassifier(random_state=common.SEED, n_jobs=-1),
            {
                "n_estimators": randint(100, 201),
                "max_depth": randint(6, 16),
                "min_samples_leaf": randint(1, 21),
                "max_features": ["sqrt", 0.3, 0.5],
                "max_samples": uniform(0.5, 0.5),
            },
        ),
    }
    if not quick:
        return models

    # Quick mode: a small, fast search around sensible starting values.
    lr, _ = models[BASELINE]
    xgb, _ = models["XGBoost"]
    xgb.set_params(n_estimators=300, subsample=0.8, colsample_bytree=0.8)
    return {
        BASELINE: (lr, {"C": loguniform(1e-2, 1e1), "l1_ratio": [0]}),
        "XGBoost": (xgb, {"max_depth": [4, 5, 6], "learning_rate": [0.05, 0.1]}),
    }


# ---------------------------------------------------------------- tuning
def tune(name: str, estimator, space: dict, X_train: pd.DataFrame, y_train: pd.Series,
         n_iter: int, n_folds: int) -> RandomizedSearchCV:
    """Randomized CV search (ROC-AUC) for one model; returns the fitted search object."""
    numeric = [c for c in X_train.columns if c not in common.CATEGORICAL_FEATURES]
    preprocessor = build_preprocessor(numeric, common.CATEGORICAL_FEATURES, scale=(name == BASELINE))
    pipeline = Pipeline([("pre", preprocessor), ("model", estimator)])
    search = RandomizedSearchCV(
        pipeline,
        param_distributions={MODEL_PREFIX + key: values for key, values in space.items()},
        n_iter=n_iter,
        scoring="roc_auc",
        cv=StratifiedKFold(n_folds, shuffle=True, random_state=common.SEED),
        random_state=common.SEED,
        n_jobs=-1,
        refit=True,
    )
    search.fit(X_train, y_train)
    return search


def clean_params(params: dict) -> dict:
    """Drop the pipeline prefix and turn numpy numbers into plain Python ones."""
    plain = {}
    for key, value in params.items():
        plain[key.removeprefix(MODEL_PREFIX)] = value.item() if isinstance(value, np.generic) else value
    return plain


def cv_results_table(name: str, search: RandomizedSearchCV) -> pd.DataFrame:
    """One row per setting tried for one model."""
    res = search.cv_results_
    return pd.DataFrame({
        "model": name,
        "params": [json.dumps(clean_params(p)) for p in res["params"]],
        "mean_test_score": res["mean_test_score"],
        "std_test_score": res["std_test_score"],
        "mean_fit_time": res["mean_fit_time"],
    })


def file_size_mb(pipeline) -> float:
    """Size of the pipeline when saved with joblib (saved to a temp file, then deleted)."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "model.joblib"
        joblib.dump(pipeline, path)
        return path.stat().st_size / 1e6


def comparison_row(name: str, search: RandomizedSearchCV) -> dict:
    """Best setting of one model: CV AUC, parameters, fit time and file size."""
    best = search.best_index_
    res = search.cv_results_
    return {
        "model": name,
        "cv_auc_mean": res["mean_test_score"][best],
        "cv_auc_std": res["std_test_score"][best],
        "best_params": json.dumps(clean_params(search.best_params_)),
        "mean_fit_time": res["mean_fit_time"][best],
        "file_size_mb": file_size_mb(search.best_estimator_),
        # Left empty on purpose: Phase 2 fills this with the SHAP additivity
        # check (max |error| on the evaluation rows, rule D2).
        "shap_max_abs_error": None,
    }


# ---------------------------------------------------------------- model choice
def choose_model(comparison: pd.DataFrame, quick: bool) -> tuple[str, str]:
    """Pick the deployed model among the black-box models; returns (name, reason).

    Rule: best mean CV AUC, but prefer the simpler model if it is within 1 SD
    of the best. Phase 2 adds the D2 gate here (SHAP additivity error < 1e-3
    and file size < 100 MB) so that only admissible models can be chosen.
    """
    if quick:
        return "XGBoost", "quick mode: XGBoost is the only black-box model trained"

    blackbox = comparison[comparison["model"].isin(SIMPLICITY_ORDER)].set_index("model")
    best = blackbox["cv_auc_mean"].idxmax()
    threshold = blackbox.loc[best, "cv_auc_mean"] - blackbox.loc[best, "cv_auc_std"]
    within_1sd = [m for m in SIMPLICITY_ORDER if m in blackbox.index and blackbox.loc[m, "cv_auc_mean"] >= threshold]
    chosen = within_1sd[0]
    reason = (f"best mean CV AUC is {best} ({blackbox.loc[best, 'cv_auc_mean']:.4f}); "
              f"{chosen} ({blackbox.loc[chosen, 'cv_auc_mean']:.4f}) is the simplest model within 1 SD "
              f"(threshold {threshold:.4f})")
    return chosen, reason


# ---------------------------------------------------------------- artifacts
def build_metadata(X_train: pd.DataFrame, model_name: str, quick: bool, cv_auc: dict) -> dict:
    """Feature names, input ranges, defaults and versions, computed from TRAIN only."""
    categorical = {c: sorted(X_train[c].unique().tolist()) for c in common.CATEGORICAL_FEATURES}
    numeric = {}
    for col in X_train.columns.drop(common.CATEGORICAL_FEATURES):
        values = X_train[col]
        numeric[col] = {
            "min": float(values.min()),
            "max": float(values.max()),
            "median": float(values.median()),
            "integer": bool((values % 1 == 0).all()),
        }
    defaults = {col: stats["median"] for col, stats in numeric.items()}
    defaults.update({col: X_train[col].mode().iloc[0] for col in categorical})
    return {
        "model_name": model_name,
        "trained_with": "quick" if quick else "full",
        "target": common.TARGET,
        "threshold_shares": common.POPULAR_THRESHOLD,
        "features": X_train.columns.tolist(),
        "categorical": categorical,
        "numeric": numeric,
        "defaults": {col: defaults[col] for col in X_train.columns},
        "cv_auc": cv_auc,
        "test_metrics": {},  # filled in Phase 2
        "versions": {
            "python": platform.python_version(),
            "sklearn": sklearn.__version__,
            "xgboost": xgboost.__version__,
            "shap": shap.__version__,
            "lightgbm": lightgbm.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
    }


def save_artifacts(best_pipeline, X_train: pd.DataFrame, metadata: dict) -> None:
    """Write best_model.joblib, background_sample.csv and metadata.json."""
    common.ARTIFACTS_DIR.mkdir(exist_ok=True)
    joblib.dump(best_pipeline, MODEL_FILE)
    X_train.sample(BACKGROUND_SIZE, random_state=common.SEED).to_csv(BACKGROUND_FILE, index=False)
    METADATA_FILE.write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def print_summary(comparison: pd.DataFrame, chosen: str, reason: str, files: list[Path]) -> None:
    """Short readable summary of the run."""
    print("\n=== Summary ===")
    for row in comparison.itertuples():
        print(f"{row.model:<20} CV AUC {row.cv_auc_mean:.4f} +/- {row.cv_auc_std:.4f}  ({row.file_size_mb:.1f} MB)")
    print(f"\nChosen model: {chosen}\nReason: {reason}\n\nFiles written:")
    for path in files:
        print(f"  {path.relative_to(common.ROOT)}  ({path.stat().st_size / 1e6:.2f} MB)")


# ---------------------------------------------------------------- main
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true",
                        help="LR + XGBoost only, 2 settings each, 3-fold CV (fast)")
    parser.add_argument("--n-iter", type=int, default=None,
                        help="hyperparameter settings tried per model (default: per-model budget; 2 with --quick)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train, _ = common.get_split()  # the test part is deliberately ignored
    X_train, y_train = common.split_xy(train)
    n_folds = QUICK_FOLDS if args.quick else N_FOLDS

    searches, cv_tables = {}, []
    for name, (estimator, space) in candidate_models(args.quick).items():
        n_iter = args.n_iter or (QUICK_N_ITER if args.quick else DEFAULT_N_ITER[name])
        print(f"Tuning {name}: {n_iter} settings x {n_folds}-fold CV ...")
        searches[name] = tune(name, estimator, space, X_train, y_train, n_iter, n_folds)
        cv_tables.append(cv_results_table(name, searches[name]))

    comparison = pd.DataFrame([comparison_row(name, s) for name, s in searches.items()])
    chosen, reason = choose_model(comparison, args.quick)

    common.EXPERIMENTS_DIR.mkdir(exist_ok=True)
    pd.concat(cv_tables).to_csv(CV_RESULTS_FILE, index=False)
    comparison.to_csv(COMPARISON_FILE, index=False)
    FINAL_MODEL_FILE.write_text(json.dumps({"model": chosen, "reason": reason}, indent=2), encoding="utf-8")

    cv_auc = dict(zip(comparison["model"], comparison["cv_auc_mean"].round(4)))
    metadata = build_metadata(X_train, chosen, args.quick, cv_auc)
    save_artifacts(searches[chosen].best_estimator_, X_train, metadata)

    print_summary(comparison, chosen, reason,
                  [MODEL_FILE, BACKGROUND_FILE, METADATA_FILE, CV_RESULTS_FILE, COMPARISON_FILE, FINAL_MODEL_FILE])


if __name__ == "__main__":
    main()
