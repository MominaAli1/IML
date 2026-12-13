"""Streamlit app: predict an article's popularity and explain the prediction.

Run locally:  streamlit run app.py

The app only LOADS saved artifacts (artifacts/); it never retrains.
The model, background sample, metadata, the saved SHAP explainer and LIME setup
(artifacts/*.joblib) and the plain-English feature labels (feature_labels.json)
are loaded once per server start. The seeded LIME explainer is created from the
saved setup on every request (PLAN.md D7): a shared one would share random state.

Page layout (the look is in ui.py and .streamlit/config.toml)
- Left:  one article. Ten familiar features first, the other 33 in "More
         details". Validated against the training ranges in artifacts/metadata.json.
- Right: the answer (class + both probabilities), then four tabs:
         Plain words (summary + limitations), SHAP, LIME, Agreement.

Results are stored in st.session_state["results"] after Predict, so they stay
visible when the page reruns (e.g. after an input changes). The first visit
shows the result for a typical article (training medians).
"""

import json
import numbers

import joblib
import numpy as np
import pandas as pd
import streamlit as st

import common
import explainer_utils
import ui

# Easy-to-understand features shown up front; the rest go in one tab per group.
KEY_FEATURES = [
    "channel", "weekday", "n_tokens_title", "n_tokens_content", "num_imgs",
    "num_videos", "num_hrefs", "num_keywords", "title_sentiment_polarity",
    "global_sentiment_polarity",
]
CHART_ROWS = 10
# One-line explanation shown at the top of each group's tab.
GROUP_INFO = {
    "Basics": "Length and wording of the article.",
    "Publishing": "When and where on the site the article appeared.",
    "Links & media": "Links, pictures and videos, and how popular the linked Mashable articles were.",
    "Keywords": "How many shares earlier articles with the same keyword tags got (-1 means no data).",
    "Topics": "How closely the article matches five unnamed themes found automatically in the text.",
    "Tone & sentiment": "How positive, negative or opinionated the article and its headline are.",
}


@st.cache_resource
def load_artifacts():
    """Load the model, background sample, metadata and both saved explainers once."""
    model = joblib.load(common.MODEL_FILE)
    background = pd.read_csv(common.BACKGROUND_FILE)
    metadata = json.loads(common.METADATA_FILE.read_text(encoding="utf-8"))
    shap_explainer, lime_setup = explainer_utils.load_explainers(model, background, metadata)
    return model, background, metadata, shap_explainer, lime_setup


@st.cache_resource
def load_labels() -> dict:
    """Load the plain-English feature labels, help texts and groups once."""
    return common.load_labels()


# ---------------------------------------------------------------- wording helpers
def label(feature: str) -> str:
    """Readable label of a feature, e.g. 'kw_avg_avg' -> 'Typical keyword: average shares'."""
    return load_labels()["features"][feature]["label"]


def likelihood_words(probability: float) -> str:
    """Probability of 'popular' in words, using simple thresholds."""
    if probability >= 0.7:
        return "likely to be popular"
    if probability >= 0.5:
        return "leaning towards popular"
    if probability >= 0.3:
        return "leaning towards not popular"
    return "unlikely to be popular"


def value_text(feature: str, value) -> str:
    """An input value as shown to people, e.g. 'tech' -> 'Tech', 3120.4 -> '3,120'."""
    return explainer_utils.format_value(load_labels(), feature, value)


# ---------------------------------------------------------------- top of the page
def render_header(metadata: dict) -> None:
    """Title, one line on what the app does, and an 'About' button."""
    left, right = st.columns([5, 1], vertical_alignment="top")
    with left:
        st.title("Will this article take off?")
        ui.show('<p class="lede">Describe a Mashable news article. A model estimates its chance of '
                f'reaching {metadata["threshold_shares"]:,} shares, and shows why.</p>')
    with right.popover("About", width="stretch"):
        auc = metadata["cv_auc"].get(metadata["model_name"])
        st.markdown(
            f"**Model:** {metadata['model_name']} (training mode: {metadata['trained_with']})\n\n"
            f"**Accuracy:** cross-validated AUC {f'{auc:.2f}' if auc is not None else 'not recorded'}, "
            "where 0.5 is guessing and 1.0 is perfect\n\n"
            f"**Data:** UCI Online News Popularity, {common.N_CLEAN_ROWS:,} articles, "
            f"{len(metadata['features'])} features\n\n"
            "The app only loads saved files. It never retrains."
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
    """Button callback: copy a random training article into the inputs and ask for a prediction."""
    _, background, metadata, _, _ = load_artifacts()
    row = background.sample(1).iloc[0]
    for feature in metadata["features"]:
        st.session_state[feature] = widget_value(feature, row[feature], metadata)
    st.session_state["predict_now"] = True


def render_widget(feature: str, metadata: dict) -> None:
    """One input widget with a readable label; its key is exactly the feature name."""
    help_text = load_labels()["features"][feature]["help"]
    if feature in metadata["categorical"]:
        # Options stay the raw codes (the model needs them); only their display is readable.
        st.selectbox(label(feature), metadata["categorical"][feature], key=feature, help=help_text,
                     format_func=lambda code: value_text(feature, code))
        return
    stats = metadata["numeric"][feature]
    help_text += (f" Training range: {explainer_utils.format_number(stats['min'])} "
                  f"to {explainer_utils.format_number(stats['max'])}.")
    # No min_value/max_value on purpose: out-of-range values must reach validate().
    if stats["integer"]:
        st.number_input(label(feature), step=1, format="%d", key=feature, help=help_text)
    else:
        st.number_input(label(feature), format="%.4f", key=feature, help=help_text)


def render_inputs(metadata: dict) -> bool:
    """The article form; returns True when a prediction is asked for."""
    ui.show('<p class="side">The article</p>')
    st.button("Try a real example", key="load_sample", on_click=load_random_sample, width="stretch")
    for first, second in zip(KEY_FEATURES[::2], KEY_FEATURES[1::2]):  # pairs stay together on a phone
        for column, feature in zip(st.columns(2), (first, second)):
            with column:
                render_widget(feature, metadata)

    labels = load_labels()
    groups = {}
    for feature in metadata["features"]:
        if feature not in KEY_FEATURES:
            groups.setdefault(labels["features"][feature]["group"], []).append(feature)
    with st.expander(f"More details ({sum(map(len, groups.values()))}, already filled in)"):
        for tab, (group, features) in zip(st.tabs(list(groups)), groups.items()):
            with tab:
                st.caption(GROUP_INFO[group])
                for feature in features:
                    render_widget(feature, metadata)
    clicked = st.button("Predict", key="predict", type="primary", width="stretch")
    return clicked or st.session_state.pop("predict_now", False)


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
                errors.append(f"{name}: {value:g} is outside the range the model knows "
                              f"({stats['min']:g} to {stats['max']:g}).")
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
    model, background, metadata, shap_explainer, lime_setup = load_artifacts()
    x = to_frame(inputs, background)
    lime = explainer_utils.explain_lime(lime_setup, model, x, seed=common.SEED)
    shap_result = explainer_utils.explain_shap(shap_explainer, model, x)
    return {
        "inputs": dict(inputs),
        "probability": float(explainer_utils.predict_popular(model, x)[0]),
        "lime": lime,
        "shap": shap_result,
    }


def update_results(metadata: dict) -> None:
    """Compute and store new results, or remove the old ones if the inputs are invalid."""
    inputs = current_inputs(metadata)
    if validate(inputs, metadata):
        st.session_state["results"] = None  # never show results for other inputs
        return
    with st.spinner("Working it out..."):
        st.session_state["results"] = predict_and_explain(inputs)


# ---------------------------------------------------------------- output
def render_errors(metadata: dict) -> None:
    """Shown instead of an answer: what to correct, or that the inputs are fine again."""
    errors = validate(current_inputs(metadata), metadata)
    if not errors:
        st.info("The inputs are fine now. Press **Predict**.")
        return
    st.subheader("No prediction: please correct this")
    for error in errors:
        st.error(error)


def render_answer(probability: float, metadata: dict) -> None:
    """Predicted class and both class probabilities."""
    verdict = "Popular" if probability >= 0.5 else "Not popular"
    if abs(probability - 0.5) < 0.05:
        verdict += ", but a close call"
    ui.show(ui.answer(probability, f"Prediction: {verdict}",
                      f"Chance of reaching {metadata['threshold_shares']:,} shares. From 50%, we call it popular."))


def chart_rows(effects: dict, inputs: dict) -> list[tuple[str, str, float]]:
    """(label, value, effect) of the strongest features, strongest first."""
    return [(label(f), value_text(f, inputs[f]), effects[f])
            for f in explainer_utils.top_k(effects, CHART_ROWS)]


def render_plain_words(results: dict, metadata: dict) -> None:
    """Summary for non-technical readers, and the limits of the explanations."""
    probability, inputs = results["probability"], results["inputs"]
    shap_values = results["shap"]["values"]
    ranked = explainer_utils.top_k(shap_values, len(shap_values))
    strongest = {sign: [(label(f), value_text(f, inputs[f])) for f in ranked if shap_values[f] * sign > 0][:3]
                 for sign in (1, -1)}
    overlap = round(explainer_utils.top_k_agreement(results["lime"]["weights"], shap_values) * 3)
    ui.show(f'<p class="words">This article is <b>{likelihood_words(probability)}</b>. The model gives it a '
            f'{probability:.0%} chance of at least {metadata["threshold_shares"]:,} shares. '
            'These things about the article mattered most:</p>')
    ui.show(ui.pushes(strongest[1], strongest[-1]))
    ui.show(f'<p class="words">{agreement_sentence(overlap)}</p>')

    auc = metadata["cv_auc"].get(metadata["model_name"])
    auc_text = f" (AUC {auc:.2f}, where 1.0 is perfect)" if auc is not None else ""
    st.markdown(
        "##### Limitations\n"
        f"- **The model is often wrong**{auc_text}.\n"
        "- **It shows patterns, not causes.** Changing one of these things will not necessarily change the shares.\n"
        "- **The reasons come from SHAP**, which compares the article with 100 others. "
        "A different 100 would give slightly different numbers.\n"
        "- **LIME is a rough approximation.** The lower its R², the less you should rely on it."
    )


def render_shap(results: dict) -> None:
    """SHAP chart and its diagnostics, including the output scale."""
    shap_result = results["shap"]
    rows = chart_rows(shap_result["values"], results["inputs"])
    rest = sum(shap_result["values"].values()) - sum(effect for _, _, effect in rows)
    st.markdown(f"SHAP starts at the average prediction, **{shap_result['base_value']:.1%}**, and shares out the "
                f"difference to this article's **{shap_result['model_output']:.1%}** among its features. "
                "The bars add up exactly.")
    ui.show(ui.bars(rows, rest))
    ui.show(ui.facts([
        ("Baseline (expected value)", f"{shap_result['base_value']:.4f}", "Average prediction"),
        ("Reconstructed output", f"{shap_result['reconstructed']:.4f}", "Baseline plus all bars"),
        ("Model output", f"{shap_result['model_output']:.4f}", "What the model really predicts"),
        ("Absolute error", f"{shap_result['abs_error']:.1e}", "Gap between the two; close to 0 is right"),
    ]))
    st.caption("Scale: probability of 'popular'")


def render_lime(results: dict) -> None:
    """LIME chart and its diagnostics."""
    lime = results["lime"]
    st.markdown("LIME tries thousands of small variations of the article and fits a simple model to the answers. "
                "Each bar is the effect of the range a value falls in.")
    ui.show(ui.bars(chart_rows(lime["weights"], results["inputs"])))
    ui.show(ui.facts([
        ("Fidelity R² (weighted)", f"{lime['fidelity_r2']:.3f}", "How well the simple model fits; 1 is perfect, and low is normal here"),
        ("Black-box prediction", f"{lime['model_pred']:.4f}", "What the model really predicts"),
        ("Surrogate prediction", f"{lime['surrogate_pred']:.4f}", "What the simple model predicts"),
    ]))
    st.caption("Scale: probability of 'popular'")


def render_agreement(results: dict) -> None:
    """Top-3 lists side by side, top-3 agreement and directional agreement."""
    lime_weights, shap_values = results["lime"]["weights"], results["shap"]["values"]
    overlap = round(explainer_utils.top_k_agreement(lime_weights, shap_values) * 3)
    direction = explainer_utils.directional_agreement(lime_weights, shap_values)
    st.markdown("The three strongest features according to each method. Highlighted ones are in both lists.")
    ui.show(ui.top_three([label(f) for f in explainer_utils.top_k(shap_values)],
                         [label(f) for f in explainer_utils.top_k(lime_weights)]))
    ui.show(ui.facts([
        ("Top-3 agreement", f"{overlap}/3", "Features in both lists, divided by three"),
        ("Directional agreement", f"{direction:.0%}" if direction is not None else "not defined",
         "Shared features pushing the same way" if direction is not None else "There are no shared features"),
    ]))
    st.markdown("The methods work differently, so partial agreement is normal. Directional agreement only looks at "
                "features both methods picked, so it is an easy test to pass.")


def agreement_sentence(overlap: int) -> str:
    """One sentence on how far LIME and SHAP agree, and what that means."""
    if overlap == 3:
        return "Both explanation methods name the same three strongest reasons, so this explanation is fairly consistent."
    if overlap > 0:
        return (f"The two explanation methods share {overlap} of their three strongest reasons, "
                "so treat the details with some caution.")
    return "The two explanation methods share none of their three strongest reasons, so do not rely on any single one."


def render_results(results: dict, metadata: dict) -> None:
    """The answer, then one tab per kind of explanation."""
    if results["inputs"] != current_inputs(metadata):
        st.info("The inputs have changed. Press **Predict** to update this answer.")
    render_answer(results["probability"], metadata)
    words, shap_tab, lime_tab, agreement = st.tabs(["Plain words", "SHAP", "LIME", "Agreement"])
    with words:
        render_plain_words(results, metadata)
    with shap_tab:
        render_shap(results)
    with lime_tab:
        render_lime(results)
    with agreement:
        render_agreement(results)


# ---------------------------------------------------------------- page
def main() -> None:
    st.set_page_config(page_title="Will this article take off?", layout="wide")
    ui.show(ui.STYLES)
    _, _, metadata, _, _ = load_artifacts()
    render_header(metadata)
    init_state(metadata)

    article, answer = st.columns([5, 7], gap="large")
    with article:
        asked = render_inputs(metadata)
    with answer:
        if asked or "results" not in st.session_state:
            update_results(metadata)
        if st.session_state["results"] is None:
            render_errors(metadata)
        else:
            render_results(st.session_state["results"], metadata)


if __name__ == "__main__":
    main()
