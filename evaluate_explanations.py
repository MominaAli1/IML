"""T11: evaluate the LIME/SHAP pipeline on random held-out rows, pick case studies, check LIME seeds.

Run after `python train.py`:
    python evaluate_explanations.py              # 50 rows (the first 30 are reported separately)
    python evaluate_explanations.py --n-obs 30   # 30 rows only

Loads saved artifacts only; nothing is retrained.

Writes (experiments/)
    explanation_eval.csv      one line per row (LIME R2, SHAP error, agreement, ...)
    explanation_summary.csv   mean/median/min/max, columns first_30 and all_<n>
    case_studies.csv          the three case studies (rules stated below)
    seed_stability.csv        LIME weights for seeds 0..4 on the median-R2 row
    seed_stability_summary.json
and figures/case_<1|2|3>_<lime|shap>.png, figures/seed_stability.png
"""

import argparse
import itertools
import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common
import explainer_utils as eu

MODEL_FILE = common.ARTIFACTS_DIR / "best_model.joblib"
BACKGROUND_FILE = common.ARTIFACTS_DIR / "background_sample.csv"
METADATA_FILE = common.ARTIFACTS_DIR / "metadata.json"
SHAP_TOLERANCE = 1e-3
N_EVAL_OBS = getattr(common, "N_EVAL_OBS", 50)
N_LIME_SEEDS = getattr(common, "N_LIME_SEEDS", 5)
FIRST_N = 30  # the brief says 30 in one section and 50 in another; report both

CASE_RULES = {
    1: "relatively highest LIME R2 among rows with top-3 agreement >= 2/3",
    2: "lowest LIME R2",
    3: "lowest top-3 agreement (ties: lowest R2), different row from case 2 where possible",
}


# ---------------------------------------------------------------- per-row evaluation
def load_everything():
    model = joblib.load(MODEL_FILE)
    background = pd.read_csv(BACKGROUND_FILE)
    metadata = json.loads(METADATA_FILE.read_text())
    shap_explainer = eu.build_shap_explainer(model, background)
    lime_setup = eu.build_lime_explainer(
        background, metadata["features"], common.CATEGORICAL_FEATURES, metadata["categorical"])
    return model, background, metadata, shap_explainer, lime_setup


def evaluate_rows(model, shap_explainer, lime_setup, X_eval, y_eval):
    """Run LIME + SHAP on every row; returns (table, {row_id: details})."""
    records, details = [], {}
    for n, (row_id, _) in enumerate(X_eval.iterrows(), 1):
        x = X_eval.loc[[row_id]]
        lime = eu.explain_lime(lime_setup, model, x, seed=common.SEED)
        shap_res = eu.explain_shap(shap_explainer, model, x)
        lw, sv = lime["weights"], shap_res["values"]
        lime_top, shap_top = eu.top_k(lw, 3), eu.top_k(sv, 3)
        shared = sorted(set(lime_top) & set(shap_top))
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
            "n_shared": len(shared),
        })
        details[row_id] = {"x": x, "lime": lime, "shap": shap_res}
        print(f"[{n}/{len(X_eval)}] row {row_id}: R2 {lime['fidelity_r2']:.3f}  "
              f"agreement {records[-1]['top3_agreement']:.2f}  SHAP err {shap_res['abs_error']:.1e}")
    return pd.DataFrame(records), details


# ---------------------------------------------------------------- summary
METRICS = ["lime_r2", "shap_abs_error", "top3_agreement", "directional_agreement"]


def summarize(table: pd.DataFrame, n_obs: int) -> pd.DataFrame:
    """mean/median/min/max (and n defined) for each metric, first 30 rows vs all rows."""
    groups = {f"first_{FIRST_N}": table.head(FIRST_N), f"all_{n_obs}": table}
    rows = []
    for metric in METRICS:
        for stat in ["n_defined", "mean", "median", "min", "max"]:
            row = {"metric": metric, "statistic": stat}
            for label, part in groups.items():
                values = part[metric].dropna()  # directional agreement is undefined without shared features
                row[label] = len(values) if stat == "n_defined" else getattr(values, stat)()
            rows.append(row)
    return pd.DataFrame(rows)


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
    """Percentile of the row's value among the training background (numeric features only)."""
    if feature in common.CATEGORICAL_FEATURES:
        return None
    return float((background[feature] <= value).mean() * 100)


def bar_chart(weights: dict, x: pd.DataFrame, title: str, xlabel: str, path, n: int = 10) -> None:
    top = sorted(weights, key=lambda f: (-abs(weights[f]), f))[:n][::-1]
    labels = [f"{f} = {x.iloc[0][f]:,.2f}" if f not in common.CATEGORICAL_FEATURES else f"{f} = {x.iloc[0][f]}"
              for f in top]
    values = [weights[f] for f in top]
    fig, ax = plt.subplots(figsize=(7, 0.42 * len(top) + 1.4))
    ax.barh(labels, values, color=["#2E7D32" if v > 0 else "#C62828" for v in values])
    ax.axvline(0, color="black", lw=0.8)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel(xlabel)
    ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def write_case_studies(cases, details, background) -> pd.DataFrame:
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
                                             for f in sorted(d["shap"]["values"],
                                                             key=lambda k: -abs(d["shap"]["values"][k]))[:10]}),
        })
        bar_chart(d["lime"]["weights"], x, f"Case {number} - LIME (R2 {row['lime_r2']:.2f})",
                  "LIME weight on P(popular)", common.FIGURES_DIR / f"case_{number}_lime.png")
        bar_chart(d["shap"]["values"], x, f"Case {number} - SHAP (base {d['shap']['base_value']:.3f})",
                  "SHAP value (probability points)", common.FIGURES_DIR / f"case_{number}_shap.png")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- seed stability
def seed_stability(model, lime_setup, x: pd.DataFrame, row_id) -> tuple[pd.DataFrame, dict]:
    """LIME on one row with seeds 0..N-1: how stable are the important features?"""
    seeds = list(range(N_LIME_SEEDS))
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
    pairs = list(itertools.combinations(seeds, 2))
    jaccard = [len(tops3[a] & tops3[b]) / len(tops3[a] | tops3[b]) for a, b in pairs]
    in_all_top3 = sorted(set.intersection(*tops3.values()))
    in_all_top10 = sorted(set.intersection(*tops10.values()))
    freq = table[table["in_top3"]].groupby("feature")["seed"].nunique().sort_values(ascending=False)
    summary = {
        "row_id": row_id, "seeds": seeds,
        "features_in_top3_of_all_runs": in_all_top3,
        "features_in_top10_of_all_runs": in_all_top10,
        "top3_frequency": {k: int(v) for k, v in freq.items()},
        "mean_pairwise_jaccard_top3": float(np.mean(jaccard)),
        "min_pairwise_jaccard_top3": float(np.min(jaccard)),
        "lime_r2_per_seed": {int(s): float(table[table.seed == s]["lime_r2"].iloc[0]) for s in seeds},
    }
    return table, summary


def seed_figure(table: pd.DataFrame, row_id) -> None:
    top3_features = sorted(table[table["in_top3"]]["feature"].unique())
    pivot = table[table["feature"].isin(top3_features)].pivot(index="feature", columns="seed", values="weight")
    fig, ax = plt.subplots(figsize=(7, 0.6 * len(top3_features) + 1.5))
    pivot.plot.barh(ax=ax, width=0.8)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_title(f"LIME weights for seeds 0-{N_LIME_SEEDS - 1} (row {row_id}); features that reached the top 3")
    ax.set_xlabel("LIME weight on P(popular)")
    ax.legend(title="seed", fontsize=7)
    fig.tight_layout(); fig.savefig(common.FIGURES_DIR / "seed_stability.png", dpi=200); plt.close(fig)


# ---------------------------------------------------------------- main
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-obs", type=int, default=N_EVAL_OBS, help="number of random test rows (default 50)")
    args = parser.parse_args()

    common.EXPERIMENTS_DIR.mkdir(exist_ok=True)
    common.FIGURES_DIR.mkdir(exist_ok=True)
    model, background, metadata, shap_explainer, lime_setup = load_everything()

    _, test = common.get_split()
    X_test, y_test = common.split_xy(test)
    # Same sample as train.py and the tests (seed 42); the first 30 rows are a prefix of it.
    X_eval = X_test.sample(max(N_EVAL_OBS, args.n_obs), random_state=common.SEED).head(args.n_obs)

    table, details = evaluate_rows(model, shap_explainer, lime_setup, X_eval, y_test)
    table.to_csv(common.EXPERIMENTS_DIR / "explanation_eval.csv", index=False)

    worst = table["shap_abs_error"].max()
    if worst >= SHAP_TOLERANCE:
        raise SystemExit(f"SHAP additivity gate failed: max |error| = {worst:.2e} >= {SHAP_TOLERANCE}. "
                         "Do not use this model for the explanations (PLAN.md rule D2).")

    summary = summarize(table, len(table))
    summary.to_csv(common.EXPERIMENTS_DIR / "explanation_summary.csv", index=False)
    print("\n=== Summary ===\n", summary.round(4).to_string(index=False))

    cases = pick_case_studies(table)
    case_table = write_case_studies(cases, details, background)
    case_table.to_csv(common.EXPERIMENTS_DIR / "case_studies.csv", index=False)
    print("\n=== Case studies ===")
    print(case_table[["case", "row_id", "lime_r2", "top3_agreement", "directional_agreement"]].to_string(index=False))

    # Seed stability on the row whose LIME R2 is closest to the median
    median_r2 = table["lime_r2"].median()
    stab_row = table.loc[(table["lime_r2"] - median_r2).abs().idxmin(), "row_id"]
    stab_table, stab_summary = seed_stability(model, lime_setup, details[stab_row]["x"], stab_row)
    stab_table.to_csv(common.EXPERIMENTS_DIR / "seed_stability.csv", index=False)
    (common.EXPERIMENTS_DIR / "seed_stability_summary.json").write_text(
        json.dumps(stab_summary, indent=2, default=str), encoding="utf-8")
    seed_figure(stab_table, stab_row)
    print("\n=== Seed stability ===\n", json.dumps(stab_summary, indent=2, default=str))


if __name__ == "__main__":
    main()
