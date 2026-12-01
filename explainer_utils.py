"""LIME and SHAP explanations plus the diagnostics and agreement metrics.

Used by both app.py and evaluate_explanations.py, so the numbers shown in
the app match the numbers in the report.

Rules that keep the two methods comparable:
- Both explain the SAME output: the predicted probability of "popular".
- Both report importance per ORIGINAL feature: one-hot columns created by
  the preprocessor (e.g. channel_tech) are summed back into "channel".
"""

OUTPUT_SCALE = "probability of class 'popular'"


def predict_popular(model, X):
    """Probability of the positive class for raw (un-preprocessed) input rows."""
    raise NotImplementedError


# ---------------------------------------------------------------- SHAP
def build_shap_explainer(model, background):
    """SHAP explainer on the probability scale, using a background sample."""
    raise NotImplementedError


def explain_shap(explainer, model, x) -> dict:
    """Explain one row with SHAP.

    Returns
        values         {original feature: SHAP value}
        base_value     expected value (baseline)
        reconstructed  base_value + sum(values)
        model_output   model's predicted probability
        abs_error      |reconstructed - model_output|
        scale          OUTPUT_SCALE
    """
    raise NotImplementedError


# ---------------------------------------------------------------- LIME
def build_lime_explainer(background, feature_names, categorical_features):
    """LimeTabularExplainer on raw features (categoricals handled natively)."""
    raise NotImplementedError


def explain_lime(explainer, model, x, seed: int, num_features: int = 10) -> dict:
    """Explain one row with LIME.

    Returns
        weights          {original feature: local weight}
        fidelity_r2      weighted R^2 of the local surrogate
        surrogate_pred   surrogate's prediction at x
        model_pred       black-box probability at x
    """
    raise NotImplementedError


# ---------------------------------------------------------------- agreement
def top_k(weights: dict, k: int = 3) -> list[str]:
    """Features ranked by absolute importance, top k."""
    return sorted(weights, key=lambda f: abs(weights[f]), reverse=True)[:k]


def top_k_agreement(lime_weights: dict, shap_values: dict, k: int = 3) -> float:
    """|top-k(LIME) ∩ top-k(SHAP)| / k."""
    return len(set(top_k(lime_weights, k)) & set(top_k(shap_values, k))) / k


def directional_agreement(lime_weights: dict, shap_values: dict, k: int = 3) -> float | None:
    """Share of the shared top-k features whose signs match (None if none are shared)."""
    shared = set(top_k(lime_weights, k)) & set(top_k(shap_values, k))
    if not shared:
        return None
    same_sign = sum((lime_weights[f] > 0) == (shap_values[f] > 0) for f in shared)
    return same_sign / len(shared)
