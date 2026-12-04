"""Streamlit app: predict an article's popularity and explain the prediction.

Run locally:  streamlit run app.py

The app only LOADS saved artifacts (artifacts/); it never retrains.
The model, background sample, metadata and SHAP explainer are cached once per
server start. The LIME explainer is built on every request with a fixed seed
(PLAN.md D7): it is cheap, and a shared one would share random state.

Page sections
1. Input      one article (with "load a random sample article"),
              validated against the training ranges in artifacts/metadata.json
2. Prediction predicted class + class probabilities
3. LIME       chart, local fidelity R^2, black-box vs surrogate prediction
4. SHAP       chart, baseline, reconstructed output, absolute error, scale
5. Agreement  top-3 feature agreement + directional agreement
6. Summary    plain-language explanation and its limitations
"""

import json
import numbers

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.figure import Figure

import common
import explainer_utils

# Easy-to-understand features shown up front; the rest go in an expander.
KEY_FEATURES = [
    "n_tokens_title", "n_tokens_content", "num_hrefs", "num_imgs", "num_videos",
    "num_keywords", "global_sentiment_polarity", "title_sentiment_polarity",
    "weekday", "channel",
]
TOP_N_CHART = 10
UP_COLOR, DOWN_COLOR = "#2e7d32", "#c62828"  # green = towards popular, red = away


@st.cache_resource
def load_artifacts():
    """Load the model, background sample, metadata and SHAP explainer once."""
    model = joblib.load(common.ARTIFACTS_DIR / "best_model.joblib")
    background = pd.read_csv(common.ARTIFACTS_DIR / "background_sample.csv")
    metadata = json.loads((common.ARTIFACTS_DIR / "metadata.json").read_text(encoding="utf-8"))
    shap_explainer = explainer_utils.build_shap_explainer(model, background)
    return model, background, metadata, shap_explainer


# ---------------------------------------------------------------- input
def widget_value(feature: str, value, metadata: dict):
    """Convert a stored value to the type its widget expects (int, float or str)."""
    if feature in metadata["categorical"]:
        return str(value)
    return int(value) if metadata["numeric"][feature]["integer"] else float(value)


def init_state(metadata: dict) -> None:
    """Fill session_state with the training defaults before any widget is drawn."""
    for feature in metadata["features"]:
        if feature not in st.session_state:
            st.session_state[feature] = widget_value(feature, metadata["defaults"][feature], metadata)


def load_random_sample() -> None:
    """Button callback: copy a random background (training) row into the inputs."""
    _, background, metadata, _ = load_artifacts()
    row = background.sample(1).iloc[0]
    for feature in metadata["features"]:
        st.session_state[feature] = widget_value(feature, row[feature], metadata)


def render_widget(feature: str, metadata: dict) -> None:
    """One input widget; its key is exactly the feature name."""
    if feature in metadata["categorical"]:
        st.selectbox(feature, metadata["categorical"][feature], key=feature)
        return
    stats = metadata["numeric"][feature]
    # No min_value/max_value on purpose: out-of-range values must reach validate().
    if stats["integer"]:
        st.number_input(feature, step=1, format="%d", key=feature,
                        help=f"Whole number. Training range: {stats['min']:g} to {stats['max']:g}")
    else:
        st.number_input(feature, format="%.4f", key=feature,
                        help=f"Training range: {stats['min']:g} to {stats['max']:g}")


def render_inputs(metadata: dict) -> None:
    """Key features up front, every other feature inside an expander."""
    st.header("1. Article")
    st.button("Load a random sample article", key="load_sample", on_click=load_random_sample)
    columns = st.columns(2)
    for i, feature in enumerate(KEY_FEATURES):
        with columns[i % 2]:
            render_widget(feature, metadata)
    with st.expander("All other features (pre-filled with training medians)"):
        for feature in metadata["features"]:
            if feature not in KEY_FEATURES:
                render_widget(feature, metadata)


def validate(inputs: dict, metadata: dict) -> list[str]:
    """Return a list of error messages (empty if the input is valid)."""
    errors = []
    for feature in metadata["features"]:
        value = inputs.get(feature)
        if value is None or value == "":
            errors.append(f"{feature}: missing value.")
        elif feature in metadata["categorical"]:
            allowed = metadata["categorical"][feature]
            if value not in allowed:
                errors.append(f"{feature}: '{value}' is not one of {', '.join(allowed)}.")
        elif not isinstance(value, numbers.Real) or isinstance(value, bool) or np.isnan(value):
            errors.append(f"{feature}: '{value}' is not a number.")
        else:
            stats = metadata["numeric"][feature]
            if not stats["min"] <= value <= stats["max"]:
                errors.append(f"{feature}: {value:g} is outside the training range "
                              f"[{stats['min']:g}, {stats['max']:g}].")
            elif stats["integer"] and not float(value).is_integer():
                errors.append(f"{feature}: {value:g} must be a whole number.")
    return errors


def to_frame(inputs: dict, background: pd.DataFrame) -> pd.DataFrame:
    """One-row raw DataFrame in training column order and dtypes."""
    columns = background.columns
    return pd.DataFrame([{f: inputs[f] for f in columns}]).astype(background.dtypes.to_dict())


# ---------------------------------------------------------------- output
def bar_chart(weights: dict, title: str):
    """Horizontal bar chart of the top features (green = up, red = down)."""
    top = explainer_utils.top_k(weights, TOP_N_CHART)[::-1]  # largest at the top
    values = [weights[f] for f in top]
    # A plain Figure (not pyplot) keeps no global state, so it is safe in a web server.
    fig = Figure(figsize=(6, 0.4 * len(top) + 1))
    ax = fig.subplots()
    ax.barh(top, values, color=[UP_COLOR if v > 0 else DOWN_COLOR for v in values])
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("effect on probability of 'popular'")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def render_prediction(probability: float) -> None:
    """Predicted class plus both class probabilities."""
    st.header("2. Prediction")
    label = "Popular" if probability >= 0.5 else "Not popular"
    c1, c2, c3 = st.columns(3)
    c1.metric("Predicted class", label)
    c2.metric("P(popular)", f"{probability:.1%}")
    c3.metric("P(not popular)", f"{1 - probability:.1%}")


def render_lime(lime: dict) -> None:
    """LIME chart and its diagnostics."""
    st.header("3. LIME explanation")
    fig = bar_chart(lime["weights"], "LIME local weights (top 10)")
    st.pyplot(fig)
    c1, c2, c3 = st.columns(3)
    c1.metric("Fidelity R² (weighted)", f"{lime['fidelity_r2']:.3f}")
    c2.metric("Black-box probability", f"{lime['model_pred']:.4f}")
    c3.metric("Surrogate prediction", f"{lime['surrogate_pred']:.4f}")


def render_shap(shap_result: dict) -> None:
    """SHAP chart and its diagnostics, including the output scale."""
    st.header("4. SHAP explanation")
    fig = bar_chart(shap_result["values"], "SHAP contributions (top 10)")
    st.pyplot(fig)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Baseline (expected value)", f"{shap_result['base_value']:.4f}")
    c2.metric("Reconstructed output", f"{shap_result['reconstructed']:.4f}")
    c3.metric("Model output", f"{shap_result['model_output']:.4f}")
    c4.metric("|Error|", f"{shap_result['abs_error']:.2e}")
    st.caption("Scale: probability of 'popular'")


def render_agreement(lime_weights: dict, shap_values: dict) -> None:
    """Top-3 lists side by side, top-3 agreement and directional agreement."""
    st.header("5. Do LIME and SHAP agree?")
    c1, c2 = st.columns(2)
    c1.markdown("**LIME top 3**\n" + "".join(f"\n1. {f}" for f in explainer_utils.top_k(lime_weights)))
    c2.markdown("**SHAP top 3**\n" + "".join(f"\n1. {f}" for f in explainer_utils.top_k(shap_values)))
    overlap = round(explainer_utils.top_k_agreement(lime_weights, shap_values) * 3)
    direction = explainer_utils.directional_agreement(lime_weights, shap_values)
    c1, c2 = st.columns(2)
    c1.metric("Top-3 agreement", f"{overlap}/3")
    c2.metric("Directional agreement",
              f"{direction:.0%}" if direction is not None else "not defined: no shared features")
    st.caption(
        "LIME and SHAP work differently (a local straight-line fit vs. fair sharing of the "
        "prediction across features), so partial agreement is normal. Directional agreement "
        "only checks the features both methods picked, so it is a weak test on its own."
    )


def render_summary(probability: float, shap_values: dict, metadata: dict) -> None:
    """Template plain-language summary plus a fixed limitations box."""
    st.header("6. In plain language")
    likely = "likely popular" if probability >= 0.5 else "likely not popular"
    ranked = explainer_utils.top_k(shap_values, len(shap_values))
    up = [f for f in ranked if shap_values[f] > 0][:3]
    down = [f for f in ranked if shap_values[f] < 0][:3]
    st.markdown(
        f"The model thinks this article is **{likely} ({probability:.0%} chance of being popular)**. "
        f"The biggest factors pushing it up were: {', '.join(up) or 'none'}. "
        f"The biggest factors pushing it down were: {', '.join(down) or 'none'}. "
        "(Factors from SHAP.)"
    )
    auc = metadata["cv_auc"].get(metadata["model_name"])
    auc_text = f"about {auc:.2f} AUC in cross-validation" if auc is not None else "far from perfect"
    st.warning(
        "**Limitations**\n"
        "- These explanations are approximations of what the model does.\n"
        "- LIME fits a simple local linear model; a low R² means its explanation is less trustworthy.\n"
        "- SHAP values depend on the background sample of training articles used as the baseline.\n"
        "- Correlation is not causation: changing a feature will not necessarily change the popularity.\n"
        f"- The model has {auc_text}, so it is often wrong."
    )


# ---------------------------------------------------------------- page
def main() -> None:
    st.set_page_config(page_title="News Popularity Explainer", layout="wide")
    st.title("Will this article be popular?")
    model, background, metadata, shap_explainer = load_artifacts()
    st.caption(f"Model: {metadata['model_name']} ({metadata['trained_with']})")

    init_state(metadata)
    render_inputs(metadata)
    if not st.button("Predict", key="predict"):
        return

    inputs = {f: st.session_state.get(f) for f in metadata["features"]}
    errors = validate(inputs, metadata)
    if errors:
        for error in errors:
            st.error(error)
        st.stop()

    x = to_frame(inputs, background)
    probability = float(explainer_utils.predict_popular(model, x)[0])
    lime_explainer = explainer_utils.build_lime_explainer(
        background, metadata["features"], common.CATEGORICAL_FEATURES, metadata["categorical"])
    lime = explainer_utils.explain_lime(lime_explainer, model, x, seed=common.SEED)
    shap_result = explainer_utils.explain_shap(shap_explainer, model, x)

    render_prediction(probability)
    render_lime(lime)
    render_shap(shap_result)
    render_agreement(lime["weights"], shap_result["values"])
    render_summary(probability, shap_result["values"], metadata)


if __name__ == "__main__":
    main()
