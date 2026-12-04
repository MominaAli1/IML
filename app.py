"""Streamlit app: predict an article's popularity and explain the prediction.

Run locally:  streamlit run app.py

The app only LOADS saved artifacts (artifacts/); it never retrains.
The model, background sample, metadata, SHAP explainer and the plain-English
feature labels (feature_labels.json) are cached once per server start. The
LIME explainer is built on every request with a fixed seed (PLAN.md D7): it is
cheap, and a shared one would share random state.

Page sections
0. Intro      what the app does and how to use it (+ "About this app" sidebar)
1. Input      one article (with "load a random sample article"),
              validated against the training ranges in artifacts/metadata.json
2. Prediction predicted class + class probabilities
3. LIME       chart, local fidelity R^2, black-box vs surrogate prediction
4. SHAP       chart, baseline, reconstructed output, absolute error, scale
5. Agreement  top-3 feature agreement + directional agreement
6. Summary    plain-language explanation and its limitations

Results are stored in st.session_state["results"] after Predict, so they stay
visible when the page reruns (e.g. after an input changes).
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

# Easy-to-understand features shown up front; the rest go in one expander per group.
KEY_FEATURES = [
    "n_tokens_title", "n_tokens_content", "num_hrefs", "num_imgs", "num_videos",
    "num_keywords", "weekday", "channel", "global_sentiment_polarity",
    "title_sentiment_polarity",
]
# One-line explanation shown at the top of each group's expander.
GROUP_INFO = {
    "Basics": "Length and wording of the article.",
    "Publishing": "When and where on the site the article appeared.",
    "Links & media": "Links, pictures and videos, and how popular the linked Mashable articles were.",
    "Keywords": "How many shares earlier articles with the same keyword tags got (-1 means no data).",
    "Topics": "How closely the article matches five unnamed themes found automatically in the text.",
    "Tone & sentiment": "How positive, negative or opinionated the article and its headline are.",
}
DATASET_ROWS = 38_462  # articles in the cleaned UCI Online News Popularity dataset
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


@st.cache_resource
def load_labels() -> dict:
    """Load the plain-English feature labels, help texts and groups once."""
    return json.loads((common.ROOT / "feature_labels.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------- wording helpers
def label(feature: str) -> str:
    """Readable label of a feature, e.g. 'kw_avg_avg' -> 'Typical keyword: average shares'."""
    return load_labels()["features"][feature]["label"]


def category_name(feature: str, code: str) -> str:
    """Readable name of a category code, e.g. ('channel', 'bus') -> 'Business'."""
    return load_labels()["_categories"][feature].get(code, code)


def format_number(value: float) -> str:
    """Short readable number: 3,120 for large values, 0.123 for small ones."""
    return f"{value:,.0f}" if abs(value) >= 100 else f"{value:.3g}"


def format_value(feature: str, value) -> str:
    """An article's value of one feature, as shown to the user."""
    if isinstance(value, str):
        return category_name(feature, value)
    return format_number(value)


def likelihood_words(probability: float) -> str:
    """Probability of 'popular' in words, using simple thresholds."""
    if probability >= 0.7:
        return "very likely popular"
    if probability >= 0.5:
        return "leaning popular"
    if probability >= 0.3:
        return "leaning not popular"
    return "very unlikely to be popular"


# ---------------------------------------------------------------- intro
def render_intro(metadata: dict) -> None:
    """Short explanation of what the app does and how to use it."""
    st.title("Will this news article be popular?")
    st.markdown(
        "Describe a news article from the website Mashable, and a machine-learning model predicts "
        f"whether it will get **at least {metadata['threshold_shares']:,} social-media shares** "
        "(we call that *popular*). Two explanation methods, **LIME** and **SHAP**, then show which "
        "properties of the article pushed the prediction up or down.\n\n"
        "**How to use it**\n"
        "1. Load a random sample article, or edit the inputs below.\n"
        "2. Press **Predict**.\n"
        "3. Read the results from top to bottom; the plain-language summary is at the end."
    )


def render_sidebar(metadata: dict) -> None:
    """'About this app' box: model, its accuracy, the data and the threshold."""
    auc = metadata["cv_auc"].get(metadata["model_name"])
    with st.sidebar:
        st.header("About this app")
        st.markdown(
            f"- **Model:** {metadata['model_name']} (training mode: {metadata['trained_with']})\n"
            f"- **Accuracy:** cross-validated AUC "
            f"{f'{auc:.2f}' if auc is not None else 'not recorded'} "
            "(0.5 = guessing, 1.0 = perfect)\n"
            f"- **Data:** UCI Online News Popularity, {DATASET_ROWS:,} Mashable articles, "
            f"{len(metadata['features'])} features\n"
            f"- **Popular** means at least {metadata['threshold_shares']:,} shares\n"
            "- The app never retrains: it only loads the saved model files."
        )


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
    """One input widget with a readable label; its key is exactly the feature name."""
    help_text = load_labels()["features"][feature]["help"]
    if feature in metadata["categorical"]:
        # Options stay the raw codes (the model needs them); only their display is readable.
        st.selectbox(label(feature), metadata["categorical"][feature], key=feature, help=help_text,
                     format_func=lambda code: category_name(feature, code))
        return
    stats = metadata["numeric"][feature]
    help_text += f" Training range: {format_number(stats['min'])} to {format_number(stats['max'])}."
    # No min_value/max_value on purpose: out-of-range values must reach validate().
    if stats["integer"]:
        st.number_input(label(feature), step=1, format="%d", key=feature, help=help_text)
    else:
        st.number_input(label(feature), format="%.4f", key=feature, help=help_text)


def render_inputs(metadata: dict) -> None:
    """Key features up front, the other features in one expander per group."""
    st.header("1. Describe the article")
    st.caption("All inputs start with typical values from the training data. "
               "Hover over the ? next to an input to see what it means and its allowed range.")
    st.button("Load a random sample article", key="load_sample", on_click=load_random_sample)
    columns = st.columns(2)
    for i, feature in enumerate(KEY_FEATURES):
        with columns[i % 2]:
            render_widget(feature, metadata)

    st.markdown("**More details** (optional)")
    labels = load_labels()
    for group in labels["_groups"]:
        features = [f for f in metadata["features"]
                    if labels["features"][f]["group"] == group and f not in KEY_FEATURES]
        if not features:
            continue
        with st.expander(group):
            st.caption(GROUP_INFO[group])
            for feature in features:
                render_widget(feature, metadata)


def validate(inputs: dict, metadata: dict) -> list[str]:
    """Return a list of error messages (empty if the input is valid)."""
    errors = []
    for feature in metadata["features"]:
        value = inputs.get(feature)
        name = label(feature)
        if value is None or value == "":
            errors.append(f"{name}: missing value.")
        elif feature in metadata["categorical"]:
            allowed = metadata["categorical"][feature]
            if value not in allowed:
                errors.append(f"{name}: '{value}' is not one of {', '.join(allowed)}.")
        elif not isinstance(value, numbers.Real) or isinstance(value, bool) or np.isnan(value):
            errors.append(f"{name}: '{value}' is not a number.")
        else:
            stats = metadata["numeric"][feature]
            if not stats["min"] <= value <= stats["max"]:
                errors.append(f"{name}: {value:g} is outside the training range "
                              f"[{stats['min']:g}, {stats['max']:g}].")
            elif stats["integer"] and not float(value).is_integer():
                errors.append(f"{name}: {value:g} must be a whole number.")
    return errors


def to_frame(inputs: dict, background: pd.DataFrame) -> pd.DataFrame:
    """One-row raw DataFrame in training column order and dtypes."""
    columns = background.columns
    return pd.DataFrame([{f: inputs[f] for f in columns}]).astype(background.dtypes.to_dict())


def current_inputs(metadata: dict) -> dict:
    """The values currently entered in the input widgets."""
    return {f: st.session_state.get(f) for f in metadata["features"]}


# ---------------------------------------------------------------- prediction
def predict_and_explain(inputs: dict) -> dict:
    """Run the model, LIME and SHAP on one valid article and return all results."""
    model, background, metadata, shap_explainer = load_artifacts()
    x = to_frame(inputs, background)
    lime_explainer = explainer_utils.build_lime_explainer(
        background, metadata["features"], common.CATEGORICAL_FEATURES, metadata["categorical"])
    return {
        "inputs": dict(inputs),
        "probability": float(explainer_utils.predict_popular(model, x)[0]),
        "lime": explainer_utils.explain_lime(lime_explainer, model, x, seed=common.SEED),
        "shap": explainer_utils.explain_shap(shap_explainer, model, x),
    }


def on_predict(metadata: dict) -> None:
    """Validate the inputs; show all errors, or compute and store new results."""
    inputs = current_inputs(metadata)
    errors = validate(inputs, metadata)
    if errors:
        st.session_state.pop("results", None)  # never show results for other inputs
        for error in errors:
            st.error(error)
        return
    with st.spinner("Predicting and explaining..."):
        st.session_state["results"] = predict_and_explain(inputs)


# ---------------------------------------------------------------- output
def bar_chart(weights: dict, title: str):
    """Horizontal bar chart of the top features (green = up, red = down)."""
    top = explainer_utils.top_k(weights, TOP_N_CHART)[::-1]  # largest at the top
    values = [weights[f] for f in top]
    # A plain Figure (not pyplot) keeps no global state, so it is safe in a web server.
    fig = Figure(figsize=(7, 0.4 * len(top) + 1))
    ax = fig.subplots()
    ax.barh([label(f) for f in top], values,
            color=[UP_COLOR if v > 0 else DOWN_COLOR for v in values])
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("effect on probability of 'popular'")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def render_prediction(probability: float) -> None:
    """Predicted class plus both class probabilities."""
    st.header("2. Prediction")
    predicted = "Popular" if probability >= 0.5 else "Not popular"
    if probability >= 0.5:
        st.success(f"Prediction: **{predicted}**")
    else:
        st.warning(f"Prediction: **{predicted}**")
    c1, c2 = st.columns(2)
    c1.metric("P(popular)", f"{probability:.1%}")
    c2.metric("P(not popular)", f"{1 - probability:.1%}")
    st.caption("How to read this: P(popular) is the model's estimated chance that the article gets "
               "at least 1,400 shares. At 50% or more the model predicts 'Popular'.")


def render_lime(lime: dict) -> None:
    """LIME chart and its diagnostics."""
    st.header("3. LIME explanation")
    st.caption("How to read this: LIME builds a simple straight-line approximation of the model "
               "around this one article. Each bar is a property's effect on the probability of "
               "'popular': green pushes it up, red pushes it down.")
    st.pyplot(bar_chart(lime["weights"], "LIME: top 10 properties"))
    c1, c2, c3 = st.columns(3)
    c1.metric("Fidelity R² (weighted)", f"{lime['fidelity_r2']:.3f}")
    c2.metric("Black-box probability", f"{lime['model_pred']:.4f}")
    c3.metric("Surrogate prediction", f"{lime['surrogate_pred']:.4f}")
    st.caption("R² shows how well the simple approximation fits the real model near this article "
               "(1 = perfect). Low values are common for this data and mean: treat LIME with caution. "
               "'Surrogate prediction' is the approximation's own prediction; 'Black-box probability' "
               "is the real model's.")


def render_shap(shap_result: dict) -> None:
    """SHAP chart and its diagnostics, including the output scale."""
    st.header("4. SHAP explanation")
    st.caption("How to read this: SHAP starts from the baseline (the model's average prediction) "
               "and splits the difference to this article's prediction fairly among its properties. "
               "The bars add up exactly from the baseline to this prediction: green pushes it up, "
               "red pushes it down.")
    st.pyplot(bar_chart(shap_result["values"], "SHAP: top 10 properties"))
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Baseline (expected value)", f"{shap_result['base_value']:.4f}")
    c2.metric("Reconstructed output", f"{shap_result['reconstructed']:.4f}")
    c3.metric("Model output", f"{shap_result['model_output']:.4f}")
    c4.metric("|Error|", f"{shap_result['abs_error']:.2e}")
    st.caption("Scale: probability of 'popular'")
    st.caption("Reconstructed output = baseline + all bars. An |error| close to 0 shows the numbers "
               "add up to the real model output.")


def numbered(features: list[str]) -> str:
    """Markdown numbered list of readable feature labels."""
    return "".join(f"\n1. {label(f)}" for f in features)


def render_agreement(lime_weights: dict, shap_values: dict) -> None:
    """Top-3 lists side by side, top-3 agreement and directional agreement."""
    st.header("5. Do LIME and SHAP agree?")
    c1, c2 = st.columns(2)
    c1.markdown("**LIME top 3**\n" + numbered(explainer_utils.top_k(lime_weights)))
    c2.markdown("**SHAP top 3**\n" + numbered(explainer_utils.top_k(shap_values)))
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


def agreement_sentence(overlap: int) -> str:
    """One sentence on how far LIME and SHAP agree, and what that means."""
    if overlap == 3:
        return "LIME and SHAP agree on all 3 most important properties, so this explanation is fairly consistent."
    if overlap > 0:
        return (f"LIME and SHAP share {overlap} of their 3 most important properties: they partly "
                "agree, so treat the details of the explanation with some caution.")
    return ("LIME and SHAP share none of their 3 most important properties: the explanation is "
            "uncertain, so do not rely on any single property's effect.")


def factor_list(features: list[str], inputs: dict) -> str:
    """Readable 'label = value' list of an article's factors."""
    if not features:
        return "none"
    return "; ".join(f"**{label(f)}** = {format_value(f, inputs[f])}" for f in features)


def render_summary(results: dict, metadata: dict) -> None:
    """Template plain-language summary plus a fixed limitations box."""
    st.header("6. In plain language")
    probability, inputs = results["probability"], results["inputs"]
    shap_values, lime_weights = results["shap"]["values"], results["lime"]["weights"]
    ranked = explainer_utils.top_k(shap_values, len(shap_values))
    up = [f for f in ranked if shap_values[f] > 0][:3]
    down = [f for f in ranked if shap_values[f] < 0][:3]
    overlap = round(explainer_utils.top_k_agreement(lime_weights, shap_values) * 3)
    st.markdown(
        f"The model thinks this article is **{likelihood_words(probability)}** "
        f"({probability:.0%} chance of getting at least {metadata['threshold_shares']:,} shares).\n\n"
        f"- **Raising** the chance the most: {factor_list(up, inputs)}.\n"
        f"- **Lowering** the chance the most: {factor_list(down, inputs)}.\n\n"
        f"(These factors come from SHAP.) {agreement_sentence(overlap)}"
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


def render_results(results: dict, metadata: dict) -> None:
    """All result sections for one stored prediction."""
    render_prediction(results["probability"])
    render_lime(results["lime"])
    render_shap(results["shap"])
    render_agreement(results["lime"]["weights"], results["shap"]["values"])
    render_summary(results, metadata)


# ---------------------------------------------------------------- page
def main() -> None:
    st.set_page_config(page_title="News Popularity Explainer", layout="wide")
    _, _, metadata, _ = load_artifacts()
    render_sidebar(metadata)
    render_intro(metadata)

    init_state(metadata)
    render_inputs(metadata)
    if st.button("Predict", key="predict", type="primary"):
        on_predict(metadata)

    results = st.session_state.get("results")
    if results is None:
        return
    if results["inputs"] != current_inputs(metadata):
        st.info("The inputs have changed since the last prediction. "
                "Press **Predict** again to update the results below.")
    render_results(results, metadata)


if __name__ == "__main__":
    main()
