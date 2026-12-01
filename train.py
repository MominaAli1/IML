"""Train, tune and compare models, then save the final model for the app.

Run:  python train.py                full run
      python train.py --n-iter 5     quick test run (fewer search iterations)

Steps
1. Load the fixed train/test split from common.py.
2. Cross-validate on the TRAIN set only (preprocessing sits inside the
   pipeline, so it is re-fit in every fold -> no leakage):
     - interpretable baseline: logistic regression
     - black-box models: random forest, LightGBM, XGBoost
3. Tune hyperparameters with a systematic search; log every setting tried.
4. Pick the final model from CV results, refit it on the full train set,
   and score it once on the held-out test set.
5. Save outputs:
     experiments/cv_results.csv       every setting tried + CV scores
     experiments/model_comparison.csv best CV result per model
     experiments/test_metrics.json    final test performance (all models)
     artifacts/best_model.joblib      preprocessing + model in one pipeline
     artifacts/background_sample.csv  small train sample for SHAP/LIME
     artifacts/metadata.json          feature names, input ranges, defaults,
                                      category options, model name, metrics
     figures/                         ROC curves, confusion matrix, CV comparison

Leakage rules: the test set is touched only once, in step 4. The background
sample and the metadata ranges/defaults are computed from X_train only.

Size limit: GitHub rejects files over 100 MB. A large random forest (and its
SHAP explainer) can exceed that; keep the forest search space modest
(e.g. limit n_estimators / max_depth) or deploy a boosted model instead.
"""

import argparse

import common


def build_preprocessor(numeric: list[str], categorical: list[str]):
    """ColumnTransformer: scale numeric features, one-hot encode categorical ones."""
    raise NotImplementedError


def candidate_models() -> dict:
    """Return {name: (estimator, hyperparameter grid)} for every model compared."""
    raise NotImplementedError


def tune(name, estimator, grid, X_train, y_train, n_iter: int):
    """Randomized CV search (ROC-AUC) for one model; returns the search object."""
    raise NotImplementedError


def save_artifacts(best_pipeline, X_train, metrics: dict) -> None:
    """Write best_model.joblib, background_sample.csv and metadata.json."""
    raise NotImplementedError


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-iter", type=int, default=30,
                        help="hyperparameter settings tried per model (default: 30)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train, test = common.get_split()
    X_train, y_train = common.split_xy(train)
    X_test, y_test = common.split_xy(test)
    raise NotImplementedError


if __name__ == "__main__":
    main()
