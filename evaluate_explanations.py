"""Evaluate LIME and SHAP on random held-out test rows, pick case studies, check LIME seeds.

Run after a full `python train.py`:
    python evaluate_explanations.py              # 50 rows (the first 30 are reported separately)
    python evaluate_explanations.py --n-obs 30   # 30 rows; files get an "_n30" suffix, so the 50-row results stay

Loads saved artifacts only; nothing is retrained. The SHAP additivity gate
(rule D2) runs first: if it fails, nothing is written.

Writes (experiments/)
    explanation_eval.csv      one line per row (LIME R2, SHAP error, agreement, ...)
    explanation_summary.csv   mean/median/min/max, columns first_30 and all_<n>
    case_studies.csv          the three case studies (rules in CASE_RULES)
    seed_stability.csv        LIME weights for seeds 0..4 on the median-R2 row
    seed_stability_summary.json
and figures/case_<1|2|3>_<lime|shap>.png, figures/seed_stability.png
"""

import argparse
import itertools
import json

import joblib
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

import common
import explainer_utils as eu

FIRST_N = 30  # the brief says 30 in one section and 50 in another; report both
METRICS = ["lime_r2", "shap_abs_error", "top3_agreement", "directional_agreement"]

CASE_RULES = {
    1: "relatively highest LIME R2 among rows with top-3 agreement >= 2/3",
    2: "lowest LIME R2",
    3: "lowest top-3 agreement (ties: lowest R2), different row from case 2 where possible",
}


def output_path(directory, name: str, suffix: str):
    """directory/name with the suffix inserted before the extension (empty for the default 50 rows)."""
    path = directory / name
    return path.with_name(f"{path.stem}{suffix}{path.suffix}")


# ---------------------------------------------------------------- per-row evaluation
def load_everything():
    model = joblib.load(common.MODEL_FILE)
    background = pd.read_csv(common.BACKGROUND_FILE)
    metadata = json.loads(common.METADATA_FILE.read_text(encoding="utf-8"))
    shap_explainer = eu.build_shap_explainer(model, background)
    lime_setup = eu.build_lime_explainer(
        background, metadata["features"], common.CATEGORICAL_FEATURES, metadata["categorical"])
    return model, background, shap_explainer, lime_setup


def evaluate_rows(model, shap_explainer, lime_setup, X_eval, y_eval):
    """Run LIME + SHAP on every row; returns (table, {row_id: details})."""
    records, details = [], {}
    for n, row_id in enumerate(X_eval.index, 1):
        x = X_eval.loc[[row_id]]
        lime = eu.explain_lime(lime_setup, model, x, seed=common.SEED)
        shap_res = eu.explain_shap(shap_explainer, model, x)
        lw, sv = lime["weights"], shap_res["values"]
        lime_top, shap_top = eu.top_k(lw, 3), eu.top_k(sv, 3)
        directional = eu.directional_agreement(lw, sv, 3)
        records.append({
            "row_id": row_id,
            "true_label": int(y_eval.loc[row_id]),
            "model_probability": lime["model_pred"],
            "lime_r2": lime["fidelity_r2"],
            "lime_surrogate_pred": lime["surrogate_pred"],
            "shap_base_value": shap_res["base_value"],
            "shap_reconstructed": shap_res["reconstructed"],
            "shap_abs_error": shap_res["abs_error"],
            "lime_top3": "; ".join(lime_top),
            "shap_top3": "; ".join(shap_top),
            "top3_agreement": eu.top_k_agreement(lw, sv, 3),
            "directional_agreement": np.nan if directional is None else directional,
            "n_shared": len(set(lime_top) & set(shap_top)),
        })
        details[row_id] = {"x": x, "lime": lime, "shap": shap_res}
        print(f"[{n}/{len(X_eval)}] row {row_id}: R2 {lime['fidelity_r2']:.3f}  "
              f"agreement {records[-1]['top3_agreement']:.2f}  SHAP err {shap_res['abs_error']:.1e}")
    return pd.DataFrame(records), details


# ---------------------------------------------------------------- summary
def summarize(table: pd.DataFrame, n_obs: int) -> pd.DataFrame:
    """mean/median/min/max (and n defined) for each metric, first 30 rows vs all rows."""
    groups = {f"first_{FIRST_N}": table.head(FIRST_N), f"all_{n_obs}": table}
    rows = []
    for metric in METRICS:
        for stat in ["n_defined", "mean", "median", "min", "max"]:
            row = {"metric": metric, "statistic": stat}
            for label, part in groups.items():
                values = part[metric].dropna()  # directional agreement is undefined without shared features
                row[label] = len(values) if stat == "n_defined" else float(getattr(values, stat)())
            rows.append(row)
    return pd.DataFrame(rows, dtype=object)  # object: n_defined stays an int, not 30.0


# ---------------------------------------------------------------- case studies
def pick_case_studies(table: pd.DataFrame) -> dict[int, pd.Series]:
    """Choose three rows by explicit rules (see CASE_RULES); returns {case number: table row}."""
    good_agreement = table[table["top3_agreement"] >= 2 / 3]
    pool = good_agreement if len(good_agreement) else table  # fallback if no row agrees well
    case1 = pool.sort_values(["lime_r2", "row_id"], ascending=[False, True]).iloc[0]
    case2 = table.sort_values(["lime_r2", "row_id"], ascending=[True, True]).iloc[0]
    others = table[table["row_id"] != case2["row_id"]]
    others = others if len(others) else table
    case3 = others.sort_values(["top3_agreement", "lime_r2", "row_id"], ascending=[True, True, True]).iloc[0]
    return {1: case1, 2: case2, 3: case3}


def percentile_in_background(background: pd.DataFrame, feature: str, value) -> float | None:
    """Percentile of the row's value among the 1000-row training sample saved as the explainer
    background (an estimate of its place in the whole training set; numeric features only)."""
    if feature in common.CATEGORICAL_FEATURES:
        return None
    return float((background[feature] <= value).mean() * 100)


def names_with_values(labels: dict, x: pd.DataFrame) -> dict:
    """{feature: 'Plain label = value'} for the bars of a case-study chart."""
    return {f: f"{labels['features'][f]['label']} = {eu.format_value(labels, f, x.iloc[0][f])}"
            for f in x.columns}


def write_case_studies(cases, details, background, labels, suffix: str = "") -> pd.DataFrame:
    """Build the case-study table and save the LIME and SHAP chart of each case."""
    rows = []
    for number, row in cases.items():
        d = details[row["row_id"]]
        x = d["x"]
        union = sorted(set(row["lime_top3"].split("; ")) | set(row["shap_top3"].split("; ")))
        rows.append({
            "case": number, "rule": CASE_RULES[number], "row_id": row["row_id"],
            "true_label": row["true_label"], "model_probability": row["model_probability"],
            "lime_r2": row["lime_r2"], "top3_agreement": row["top3_agreement"],
            "directional_agreement": row["directional_agreement"],
            "lime_top3": row["lime_top3"], "shap_top3": row["shap_top3"],
            "top3_values": json.dumps({f: (x.iloc[0][f].item() if hasattr(x.iloc[0][f], "item") else x.iloc[0][f])
                                       for f in union}),
            "top3_training_percentiles": json.dumps({f: percentile_in_background(background, f, x.iloc[0][f])
                                                     for f in union}),
            "lime_weights_top10": json.dumps({f: round(w, 5) for f, w in d["lime"]["weights"].items()}),
            "shap_values_top10": json.dumps({f: round(d["shap"]["values"][f], 5)
                                             for f in eu.top_k(d["shap"]["values"], 10)}),
        })
        names = names_with_values(labels, x)
        for method, weights, title, xlabel in [
            ("lime", d["lime"]["weights"], f"Case {number} - LIME (R² {row['lime_r2']:.2f})",
             "LIME weight on P(popular)"),
            ("shap", d["shap"]["values"], f"Case {number} - SHAP (baseline {d['shap']['base_value']:.3f})",
             "SHAP value (probability points)"),
        ]:
            fig = eu.bar_chart(weights, names, title, xlabel, width=9)
            fig.savefig(output_path(common.FIGURES_DIR, f"case_{number}_{method}.png", suffix), dpi=200)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- seed stability
def seed_stability(model, lime_setup, x: pd.DataFrame, row_id: int) -> tuple[pd.DataFrame, dict]:
    """LIME on one row with seeds 0..N-1: how stable are the important features?"""
    seeds = list(range(common.N_LIME_SEEDS))
    records, tops3, tops10 = [], {}, {}
    for seed in seeds:
        res = eu.explain_lime(lime_setup, model, x, seed=seed, num_features=10)
        ranked = eu.top_k(res["weights"], 10)
        tops3[seed], tops10[seed] = set(ranked[:3]), set(ranked)
        for rank, feature in enumerate(ranked, 1):
            records.append({"seed": seed, "rank": rank, "feature": feature,
                            "weight": res["weights"][feature], "lime_r2": res["fidelity_r2"],
                            "in_top3": rank <= 3})
    table = pd.DataFrame(records)
    jaccard = [len(tops3[a] & tops3[b]) / len(tops3[a] | tops3[b]) for a, b in itertools.combinations(seeds, 2)]
    freq = table[table["in_top3"]].groupby("feature")["seed"].nunique().sort_values(ascending=False)
    summary = {
        "row_id": int(row_id), "seeds": seeds,
        "features_in_top3_of_all_runs": sorted(set.intersection(*tops3.values())),
        "features_in_top10_of_all_runs": sorted(set.intersection(*tops10.values())),
        "top3_frequency": {k: int(v) for k, v in freq.items()},
        "mean_pairwise_jaccard_top3": float(np.mean(jaccard)),
        "min_pairwise_jaccard_top3": float(np.min(jaccard)),
        "lime_r2_per_seed": {int(s): float(table[table.seed == s]["lime_r2"].iloc[0]) for s in seeds},
    }
    return table, summary


def seed_figure(table: pd.DataFrame, row_id: int, labels: dict, path) -> None:
    """Weights of every feature that reached the top 3, one bar per seed, most frequent feature on top."""
    freq = table[table["in_top3"]].groupby("feature")["seed"].nunique()
    order = sorted(freq.index, key=lambda f: (-freq[f], f))
    pivot = table[table["feature"].isin(order)].pivot(index="feature", columns="seed", values="weight")
    pivot = pivot.loc[order[::-1]]  # barh draws the first row at the bottom
    pivot.index = [labels["features"][f]["label"] for f in pivot.index]
    fig = Figure(figsize=(8, 0.6 * len(order) + 2))
    ax = fig.subplots()
    pivot.plot.barh(ax=ax, width=0.8)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_title(f"LIME weights for seeds 0-{common.N_LIME_SEEDS - 1} (row {row_id})\n"
                 "features that reached the top 3, most often first", fontsize=10)
    ax.set_xlabel("LIME weight on P(popular)")
    ax.legend(title="seed", fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=200)


# ---------------------------------------------------------------- main
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-obs", type=int, default=common.N_EVAL_OBS,
                        help="number of random test rows (default 50)")
    args = parser.parse_args()
    # Other row counts must not overwrite the 50-row results and figures.
    suffix = "" if args.n_obs == common.N_EVAL_OBS else f"_n{args.n_obs}"

    model, background, shap_explainer, lime_setup = load_everything()
    labels = common.load_labels()
    _, test = common.get_split()
    X_eval, y_eval = common.split_xy(common.evaluation_rows(test, args.n_obs))

    table, details = evaluate_rows(model, shap_explainer, lime_setup, X_eval, y_eval)

    # Additivity gate (rule D2): nothing is written unless SHAP adds up for every row.
    worst = table["shap_abs_error"].max()
    if worst >= common.SHAP_TOLERANCE:
        raise SystemExit(f"SHAP additivity gate failed: max |error| = {worst:.2e} >= {common.SHAP_TOLERANCE}. "
                         "Do not use this model for the explanations (PLAN.md rule D2).")

    common.EXPERIMENTS_DIR.mkdir(exist_ok=True)
    common.FIGURES_DIR.mkdir(exist_ok=True)
    table.to_csv(output_path(common.EXPERIMENTS_DIR, "explanation_eval.csv", suffix), index=False)

    summary = summarize(table, len(table))
    summary.to_csv(output_path(common.EXPERIMENTS_DIR, "explanation_summary.csv", suffix), index=False)
    print("\n=== Summary ===\n", summary.to_string(index=False, float_format=lambda v: f"{v:.4g}"))

    cases = pick_case_studies(table)
    case_table = write_case_studies(cases, details, background, labels, suffix)
    case_table.to_csv(output_path(common.EXPERIMENTS_DIR, "case_studies.csv", suffix), index=False)
    print("\n=== Case studies ===")
    print(case_table[["case", "row_id", "lime_r2", "top3_agreement", "directional_agreement"]].to_string(index=False))

    # Seed stability on the row whose LIME R2 is closest to the median. Two rows can be exactly
    # equally close (26668 and 29675 are, for 50 rows): ties go to the lowest row_id.
    gap = (table["lime_r2"] - table["lime_r2"].median()).abs()
    stab_row = int(table.assign(gap=gap).sort_values(["gap", "row_id"])["row_id"].iloc[0])
    stab_table, stab_summary = seed_stability(model, lime_setup, details[stab_row]["x"], stab_row)
    stab_table.to_csv(output_path(common.EXPERIMENTS_DIR, "seed_stability.csv", suffix), index=False)
    output_path(common.EXPERIMENTS_DIR, "seed_stability_summary.json", suffix).write_text(
        json.dumps(stab_summary, indent=2), encoding="utf-8")
    seed_figure(stab_table, stab_row, labels, output_path(common.FIGURES_DIR, "seed_stability.png", suffix))
    print("\n=== Seed stability ===\n", json.dumps(stab_summary, indent=2))


if __name__ == "__main__":
    main()
