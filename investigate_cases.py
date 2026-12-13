"""Investigate why LIME and SHAP behave as they do in the case studies (report Section 2.4).

Run after evaluate_explanations.py:
    python investigate_cases.py

Loads saved artifacts only. Writes experiments/case_investigation.json with:
1. numeric features whose quartiles are all equal: LIME's quartile bins collapse
   into one bin, so LIME always gives these features a weight of 0
2. case 3: how the model's probability changes when one of the top features of
   SHAP or LIME is replaced by its median (numeric) or most common value
3. whether LIME fidelity is lower close to the 0.5 decision boundary
"""

import json

import joblib
import pandas as pd

import common
import explainer_utils as eu

OUTPUT_FILE = common.EXPERIMENTS_DIR / "case_investigation.json"


def single_bin_features(background: pd.DataFrame) -> list[str]:
    """Numeric features whose 25th, 50th and 75th percentiles are identical."""
    quartiles = background[common.numeric_features(background)].quantile([0.25, 0.5, 0.75])
    return quartiles.columns[quartiles.nunique() == 1].tolist()


def replace_with_typical(model, x: pd.DataFrame, background: pd.DataFrame, feature: str) -> dict:
    """Model probability before and after setting one feature of x to a typical training value."""
    column = background[feature]
    typical = column.mode()[0] if feature in common.CATEGORICAL_FEATURES else float(column.median())
    changed = x.copy()
    changed[feature] = typical
    value = x.iloc[0][feature]
    return {
        "value": value if isinstance(value, str) else float(value),
        "typical_value": typical,
        "probability_before": float(eu.predict_popular(model, x)[0]),
        "probability_after": float(eu.predict_popular(model, changed)[0]),
    }


def main() -> None:
    model = joblib.load(common.MODEL_FILE)
    background = pd.read_csv(common.BACKGROUND_FILE)
    metadata = json.loads(common.METADATA_FILE.read_text(encoding="utf-8"))
    _, lime_setup = eu.load_explainers(model, background, metadata)

    _, test = common.get_split()
    X_test, _ = common.split_xy(test)
    cases = pd.read_csv(common.EXPERIMENTS_DIR / "case_studies.csv").set_index("case")
    x = X_test.loc[[cases.loc[3, "row_id"]]]

    # Ask LIME for all features, so a weight of 0 means "no effect", not "outside the top 10".
    lime_all = eu.explain_lime(lime_setup, model, x, seed=common.SEED, num_features=len(metadata["features"]))
    evaluation = pd.read_csv(common.EXPERIMENTS_DIR / "explanation_eval.csv")
    distance = (evaluation["model_probability"] - 0.5).abs()

    result = {
        "single_bin_features": single_bin_features(background),
        "share_at_max_kw_max_max": float((background["kw_max_max"] == background["kw_max_max"].max()).mean()),
        "case_3_lime_weight_kw_max_max": lime_all["weights"]["kw_max_max"],
        "case_3_replace_with_typical": {
            top3: {f: replace_with_typical(model, x, background, f) for f in cases.loc[3, top3].split("; ")}
            for top3 in ("shap_top3", "lime_top3")
        },
        "n_rows": len(evaluation),
        "corr_lime_r2_vs_distance_from_0.5": float(evaluation["lime_r2"].corr(distance)),
        "corr_lime_r2_vs_top3_agreement": float(evaluation["lime_r2"].corr(evaluation["top3_agreement"])),
        "n_surrogate_predicts_other_class": int(
            ((evaluation["lime_surrogate_pred"] >= 0.5) != (evaluation["model_probability"] >= 0.5)).sum()),
    }
    OUTPUT_FILE.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
