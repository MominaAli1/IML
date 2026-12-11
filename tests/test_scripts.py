"""The pure logic of the scripts, on small hand-made tables: model choice, case studies, summary, bootstrap."""

import numpy as np
import pandas as pd
import pytest

import evaluate_explanations as ee
import test_metrics
import train


def table(rows):
    """Comparison table: (model, cv_auc_mean, cv_auc_std, file_size_mb, shap_max_abs_error)."""
    return pd.DataFrame(rows, columns=["model", "cv_auc_mean", "cv_auc_std", "file_size_mb", "shap_max_abs_error"])


def test_choose_model_tie_within_one_sd_goes_to_simpler_model():
    comparison = table([("XGBoost", 0.740, 0.004, 2, 1e-7), ("LightGBM", 0.742, 0.004, 3, 1e-4),
                        ("RandomForest", 0.700, 0.004, 20, 1e-8)])
    assert train.choose_model(comparison, quick=False)[0] == "XGBoost"


def test_choose_model_best_wins_when_gap_is_larger_than_one_sd():
    comparison = table([("XGBoost", 0.730, 0.002, 2, 1e-7), ("LightGBM", 0.742, 0.002, 3, 1e-4)])
    assert train.choose_model(comparison, quick=False)[0] == "LightGBM"


def test_choose_model_excludes_inexact_and_too_large_models():
    comparison = table([("XGBoost", 0.700, 0.002, 2, 1e-7),
                        ("LightGBM", 0.750, 0.002, 3, 0.05),            # SHAP not additive
                        ("RandomForest", 0.745, 0.002, 150, 1e-8)])    # file over 100 MB
    chosen, reason = train.choose_model(comparison, quick=False)
    assert chosen == "XGBoost"
    assert "LightGBM" in reason and "RandomForest" in reason


def test_choose_model_fails_when_nothing_is_admissible():
    comparison = table([("XGBoost", 0.740, 0.002, 2, 0.5), ("LightGBM", 0.742, 0.002, 3, float("nan"))])
    with pytest.raises(RuntimeError):
        train.choose_model(comparison, quick=False)


def case_table():
    return pd.DataFrame({
        "row_id": [10, 20, 30, 40, 50],
        "lime_r2": [0.30, 0.10, 0.25, 0.10, 0.20],
        "top3_agreement": [1.0, 2 / 3, 0.0, 1 / 3, 0.0],
    })


def test_pick_case_studies_follows_the_rules():
    cases = ee.pick_case_studies(case_table())
    assert cases[1]["row_id"] == 10   # highest R2 among rows with agreement >= 2/3
    assert cases[2]["row_id"] == 20   # lowest R2 (tie with row 40: lowest row_id)
    assert cases[3]["row_id"] == 50   # agreement 0, lowest R2 among those (row 30 has 0.25)


def test_summarize_first_30_vs_all_and_integer_counts():
    n = 40
    rows = pd.DataFrame({
        "lime_r2": np.arange(n) / n,
        "shap_abs_error": np.full(n, 1e-8),
        "top3_agreement": np.where(np.arange(n) % 2 == 0, 1.0, 2 / 3),
        "directional_agreement": [1.0 if i % 4 else np.nan for i in range(n)],  # undefined for every 4th row
    })
    summary = ee.summarize(rows, n).set_index(["metric", "statistic"])
    assert list(summary.columns) == ["first_30", "all_40"]
    assert summary.loc[("lime_r2", "mean"), "all_40"] == pytest.approx(rows["lime_r2"].mean())
    assert summary.loc[("lime_r2", "mean"), "first_30"] == pytest.approx(rows["lime_r2"].head(30).mean())
    assert summary.loc[("directional_agreement", "n_defined"), "first_30"] == 22
    assert summary.loc[("directional_agreement", "n_defined"), "all_40"] == 30
    assert isinstance(summary.loc[("lime_r2", "n_defined"), "all_40"], int)


def test_bootstrap_of_identical_predictions_has_zero_gap():
    rng = np.random.RandomState(0)
    y = rng.randint(0, 2, 300)
    p = rng.rand(300)
    result = test_metrics.paired_bootstrap(y, p, p, seed=42)
    assert result["auc_gap_point_estimate"] == 0
    assert result["ci95_low"] == 0 and result["ci95_high"] == 0
    assert not result["ci_excludes_zero"]
