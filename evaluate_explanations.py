"""Evaluate the explanation pipeline on held-out test rows (report Section 3).

Run after train.py:  python evaluate_explanations.py              (50 rows)
                     python evaluate_explanations.py --n-obs 30  (30 rows)

Steps
1. Load artifacts/best_model.joblib and build the explainers.
2. Draw --n-obs random test rows (fixed seed; default common.N_EVAL_OBS).
3. For each row: LIME fidelity (R^2), SHAP reconstruction error,
   top-3 agreement, directional agreement.
4. Summary statistics (mean, median, min, max) for each metric.
5. Flag candidate rows for the three case studies:
     high fidelity + strong agreement, low fidelity, strong disagreement.
6. Seed stability: one row, LIME with common.N_LIME_SEEDS seeds.

Outputs
     experiments/explanation_eval.csv     one row per explained observation
     experiments/explanation_summary.csv  summary statistics
     experiments/seed_stability.csv       top features per seed
     figures/                             case-study plots, seed-stability plot
"""

import argparse

import common
import explainer_utils


def evaluate_rows(model, shap_explainer, lime_explainer, rows):
    """Per-row diagnostics and agreement metrics as a DataFrame."""
    raise NotImplementedError


def summarize(results):
    """Mean / median / min / max for each metric."""
    raise NotImplementedError


def pick_case_studies(results) -> dict:
    """Row IDs for the three representative cases."""
    raise NotImplementedError


def seed_stability(model, lime_explainer, x):
    """LIME on one row with several seeds; returns top features per seed."""
    raise NotImplementedError


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-obs", type=int, default=common.N_EVAL_OBS,
                        help=f"test rows to explain (default: {common.N_EVAL_OBS})")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raise NotImplementedError


if __name__ == "__main__":
    main()
