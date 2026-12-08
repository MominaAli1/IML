"""Score every tuned model ONCE on the held-out test set, and compare to the baseline.

Run after a full `python train.py`. It needs the git-ignored artifacts/tuned_models/*.joblib
that only a full run creates, and stops if the saved artifacts come from `--quick`:
    python test_metrics.py

Writes
    experiments/test_metrics.json          ROC-AUC, accuracy, F1, log-loss for each model
                                           + confusion matrix of the chosen model
    experiments/auc_gap_bootstrap.json     paired bootstrap of AUC(chosen) - AUC(LR)
    experiments/lr_coefficients.csv        10 largest logistic-regression coefficients
    figures/roc_curves.png, figures/confusion_matrix.png
    artifacts/metadata.json                "test_metrics" filled in for the chosen model

The test set is for reporting only. Do not change any modelling decision after
looking at these numbers. The script refuses to run twice unless --force is given.
"""

import argparse
import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, log_loss, roc_auc_score,
                             roc_curve)

import common

TEST_METRICS_FILE = common.EXPERIMENTS_DIR / "test_metrics.json"
BOOTSTRAP_FILE = common.EXPERIMENTS_DIR / "auc_gap_bootstrap.json"
LR_COEF_FILE = common.EXPERIMENTS_DIR / "lr_coefficients.csv"
N_BOOTSTRAP = 1000


def score(y, proba) -> dict:
    pred = (proba >= 0.5).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y, proba)),
        "accuracy": float(accuracy_score(y, pred)),
        "f1": float(f1_score(y, pred)),
        "log_loss": float(log_loss(y, proba)),
    }


def paired_bootstrap(y: np.ndarray, p_chosen: np.ndarray, p_base: np.ndarray, seed: int) -> dict:
    """Resample test rows with replacement; the SAME rows are used for both models (paired)."""
    rng = np.random.RandomState(seed)
    n = len(y)
    gaps = []
    while len(gaps) < N_BOOTSTRAP:
        idx = rng.randint(0, n, n)
        if len(np.unique(y[idx])) < 2:  # need both classes to compute AUC
            continue
        gaps.append(roc_auc_score(y[idx], p_chosen[idx]) - roc_auc_score(y[idx], p_base[idx]))
    gaps = np.array(gaps)
    low, high = np.percentile(gaps, [2.5, 97.5])
    return {
        "n_resamples": N_BOOTSTRAP,
        "seed": seed,
        "auc_gap_point_estimate": float(roc_auc_score(y, p_chosen) - roc_auc_score(y, p_base)),
        "auc_gap_bootstrap_mean": float(gaps.mean()),
        "ci95_low": float(low),
        "ci95_high": float(high),
        "ci_excludes_zero": bool(low > 0 or high < 0),
    }


def lr_coefficients(pipeline) -> pd.DataFrame:
    """Largest standardized coefficients of the logistic-regression baseline.

    Numeric inputs are standardized, so a coefficient is the change in log-odds per
    1 SD of that feature. One-hot columns (weekday_*, channel_*) are not scaled: their
    coefficient is the log-odds change when that category is present. No category is
    dropped, so there is no reference category: each category has its own coefficient.
    """
    names = pipeline["pre"].get_feature_names_out()
    coef = pipeline["model"].coef_.ravel()
    table = pd.DataFrame({"feature": names, "coefficient": coef})
    table["odds_ratio"] = np.exp(table["coefficient"])
    table["abs_coefficient"] = table["coefficient"].abs()
    return table.sort_values("abs_coefficient", ascending=False).head(10).drop(columns="abs_coefficient")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="overwrite existing test results")
    args = parser.parse_args()
    if TEST_METRICS_FILE.exists() and not args.force:
        raise SystemExit(f"{TEST_METRICS_FILE.name} already exists. The test set should be scored once; "
                         "use --force only if the models were retrained.")

    metadata = json.loads(common.METADATA_FILE.read_text(encoding="utf-8"))
    if metadata.get("trained_with") != "full":
        raise SystemExit(f"{common.METADATA_FILE.name} says trained_with: {metadata.get('trained_with')!r}, "
                         "not 'full'. Run `python train.py` (without --quick) first.")
    final = json.loads(common.FINAL_MODEL_FILE.read_text(encoding="utf-8"))
    chosen = final["model"]
    names = sorted([common.BASELINE] + [m["model"] for m in final["black_box_models"]])  # alphabetical, like test_metrics.json
    missing = [n for n in names if not (common.TUNED_DIR / f"{n}.joblib").exists()]
    if missing:
        raise SystemExit(f"Tuned model file(s) missing in {common.TUNED_DIR}: {', '.join(missing)}. "
                         "A full `python train.py` creates them (they are git-ignored).")

    _, test = common.get_split()
    X_test, y_test = common.split_xy(test)
    y = y_test.to_numpy()

    probas, metrics = {}, {}
    for name in names:
        probas[name] = joblib.load(common.TUNED_DIR / f"{name}.joblib").predict_proba(X_test)[:, 1]
        metrics[name] = score(y, probas[name])
        print(f"{name:<20} " + "  ".join(f"{k} {v:.4f}" for k, v in metrics[name].items()))

    cm = confusion_matrix(y, (probas[chosen] >= 0.5).astype(int))
    common.EXPERIMENTS_DIR.mkdir(exist_ok=True)
    common.FIGURES_DIR.mkdir(exist_ok=True)
    TEST_METRICS_FILE.write_text(json.dumps({
        "n_test": int(len(y)), "threshold": 0.5, "chosen_model": chosen, "models": metrics,
        "confusion_matrix_chosen": {"labels": ["not popular", "popular"], "matrix": cm.tolist()},
    }, indent=2), encoding="utf-8")

    # Figures
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, p in probas.items():
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, label=f"{name} (AUC {metrics[name]['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curves on the test set")
    ax.legend(loc="lower right")
    fig.tight_layout(); fig.savefig(common.FIGURES_DIR / "roc_curves.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha="center", va="center", color="white" if v > cm.max() / 2 else "black")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["not popular", "popular"],
           yticklabels=["not popular", "popular"], xlabel="Predicted", ylabel="Actual",
           title=f"{chosen}: confusion matrix")
    fig.tight_layout(); fig.savefig(common.FIGURES_DIR / "confusion_matrix.png", dpi=200); plt.close(fig)

    # Paired bootstrap of the AUC gap vs the interpretable baseline
    gap = paired_bootstrap(y, probas[chosen], probas[common.BASELINE], common.SEED)
    gap.update({"chosen_model": chosen, "baseline": common.BASELINE})
    BOOTSTRAP_FILE.write_text(json.dumps(gap, indent=2), encoding="utf-8")
    print(f"\nAUC gap {chosen} - {common.BASELINE}: {gap['auc_gap_point_estimate']:.4f} "
          f"(95% CI {gap['ci95_low']:.4f} to {gap['ci95_high']:.4f})")

    # What "built-in interpretability" looks like
    coef = lr_coefficients(joblib.load(common.TUNED_DIR / f"{common.BASELINE}.joblib"))
    coef.to_csv(LR_COEF_FILE, index=False)

    # Record the chosen model's test metrics next to its CV scores
    metadata["test_metrics"] = metrics[chosen]
    common.METADATA_FILE.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("Saved test_metrics.json, auc_gap_bootstrap.json, lr_coefficients.csv, 2 figures, metadata.json")


if __name__ == "__main__":
    main()
