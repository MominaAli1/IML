"""Hit or Miss, a Streamlit app: predict an article's popularity and explain the prediction.

Run locally:  streamlit run app.py

The app only LOADS saved artifacts (artifacts/); it never retrains.
The model, background sample, metadata, the saved SHAP explainer and LIME setup
(artifacts/*.joblib) and the plain-English feature labels (feature_labels.json)
are loaded once per server start. The seeded LIME explainer is created from the
saved setup on every request (PLAN.md D7): a shared one would share random state.

Page layout (the look is in ui.py and .streamlit/config.toml)
- Left:  one article. Ten familiar features first, the other 33 in "33 more
         features". Validated against the training ranges in artifacts/metadata.json.
- Right: the target (class + both probabilities), then four tabs:
         Summary (plain words + limitations), SHAP, LIME, Agreement.

Results are stored in st.session_state["results"] after Predict, so they stay
visible when the page reruns (e.g. after an input changes). The first visit
shows the result for a typical article (training medians).
"""

import json
import numbers
from html import escape

import joblib
import numpy as np
import pandas as pd
import streamlit as st

import common
import explainer_utils
import ui

# Easy-to-understand features shown up front; the rest go in one tab per group.
CHOICES = ["channel", "weekday"]  # shown as buttons
SLIDERS = {"title_sentiment_polarity": "Headline tone", "global_sentiment_polarity": "Article tone"}
COUNTS = {"n_tokens_title": "Title words", "n_tokens_content": "Article words", "num_keywords": "Keywords",
          "num_imgs": "Images", "num_videos": "Videos", "num_hrefs": "Links"}
KEY_FEATURES = CHOICES + list(SLIDERS) + list(COUNTS)
SHORT_NAMES = {"other": "Other", "monday": "Mon", "tuesday": "Tue", "wednesday": "Wed", "thursday": "Thu",
               "friday": "Fri", "saturday": "Sat", "sunday": "Sun"}
CHART_ROWS = 8
# One-line explanation shown at the top of each group's tab.
GROUP_INFO = {
    "Basics": "How the article is written.",
    "Publishing": "When and where it appeared.",
    "Links & media": "How well the Mashable articles it links to performed.",
    "Keywords": "How well earlier articles with the same keywords performed. -1 means no data.",
    "Topics": "How closely it matches five themes found automatically.",
    "Tone & sentiment": "How positive, negative or opinionated it is.",
}


@st.cache_resource(show_spinner="Loading the model...")
def load_artifacts():
    """Load the model, background sample, metadata and both saved explainers once."""
    model = joblib.load(common.MODEL_FILE)
    background = pd.read_csv(common.BACKGROUND_FILE)
    metadata = json.loads(common.METADATA_FILE.read_text(encoding="utf-8"))
    shap_explainer, lime_setup = explainer_utils.load_explainers(model, background, metadata)
    return model, background, metadata, shap_explainer, lime_setup


@st.cache_resource(show_spinner=False)
def load_labels() -> dict:
    """Load the plain-English feature labels, help texts and groups once."""
    return common.load_labels()


# ---------------------------------------------------------------- wording helpers
def label(feature: str) -> str:
    """Readable label of a feature, e.g. 'kw_avg_avg' -> 'Typical keyword: average shares'."""
    return load_labels()["features"][feature]["label"]


def value_text(feature: str, value) -> str:
    """An input value as shown to people, e.g. 'tech' -> 'Tech', 3120.4 -> '3,120'."""
    return explainer_utils.format_value(load_labels(), feature, value)


# ---------------------------------------------------------------- top of the page
def render_header(metadata: dict) -> None:
    """Title and one line on what the app does."""
    ui.show(ui.title())
    ui.show(f'<p class="tagline">Will a news article reach {metadata["threshold_shares"]:,} shares?</p>')


def render_about(metadata: dict) -> None:
    """Small print about the model and the data, behind a button."""
    auc = metadata["cv_auc"].get(metadata["model_name"])
    with st.popover("About the model"):
        st.markdown(
            f"**{metadata['model_name']}** (training mode: {metadata['trained_with']}), trained on Mashable articles "
            f"from the UCI Online News Popularity data: {common.N_CLEAN_ROWS:,} articles, "
            f"{len(metadata['features'])} features.\n\n"
            f"Cross-validated AUC: **{f'{auc:.2f}' if auc is not None else 'not recorded'}** "
            "(0.5 is guessing, 1.0 is perfect).\n\n"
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


def render_widget(feature: str, metadata: dict, name: str | None = None) -> None:
    """One input widget; its key is exactly the feature name."""
    name = name or label(feature)
    help_text = load_labels()["features"][feature]["help"]
    if feature in metadata["categorical"]:
        # Options stay the raw codes (the model needs them); only their display is readable.
        order = [code for code in load_labels()["_categories"][feature] if code in metadata["categorical"][feature]]
        st.pills(name, order, key=feature, help=help_text, required=True, wrap=True,
                 format_func=lambda code: SHORT_NAMES.get(code) or value_text(feature, code))
        return
    stats = metadata["numeric"][feature]
    if feature in SLIDERS:
        st.slider(name, stats["min"], stats["max"], step=0.01, format="%.2f", key=feature, help=help_text)
        return
    help_text += (f" From {explainer_utils.format_number(stats['min'])} "
                  f"to {explainer_utils.format_number(stats['max'])}.")
    # No min_value/max_value on purpose: out-of-range values must reach validate().
    if stats["integer"]:
        st.number_input(name, step=1, format="%d", key=feature, help=help_text)
    else:
        st.number_input(name, format="%.4f", key=feature, help=help_text)


def render_inputs(metadata: dict) -> bool:
    """The article form; returns True when a prediction is asked for."""
    for feature in CHOICES:
        render_widget(feature, metadata)
    for column, (feature, name) in zip(st.columns(2, gap="medium"), SLIDERS.items()):
        with column:
            render_widget(feature, metadata, name)
    counts = list(COUNTS.items())
    for row in (counts[:3], counts[3:]):
        for column, (feature, name) in zip(st.columns(3), row):
            with column:
                render_widget(feature, metadata, name)

    labels = load_labels()
    groups = {}
    for feature in metadata["features"]:
        if feature not in KEY_FEATURES:
            groups.setdefault(labels["features"][feature]["group"], []).append(feature)
    with st.expander(f"{sum(map(len, groups.values()))} more features (filled with typical values)"):
        for tab, (group, features) in zip(st.tabs(list(groups)), groups.items()):
            with tab:
                st.caption(GROUP_INFO[group])
                for feature in features:
                    render_widget(feature, metadata)

    with st.container(key="actions"):  # stays in view while scrolling (ui.py)
        predict, example = st.columns(2)
    clicked = predict.button("Predict", key="predict", type="primary", width="stretch")
    example.button("Load an example", key="load_sample", on_click=load_random_sample, width="stretch")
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
                errors.append(f"{name}: {value:g} is outside the training range "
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
    with st.spinner("Running the model..."):
        st.session_state["results"] = predict_and_explain(inputs)


# ---------------------------------------------------------------- output
def render_errors(metadata: dict) -> None:
    """Shown instead of an answer: what to correct, or that the inputs are fine again."""
    errors = validate(current_inputs(metadata), metadata)
    if not errors:
        st.info("The inputs are valid now. Press Predict.")
        return
    st.subheader("No prediction. Please correct this input:")
    for error in errors:
        st.error(error)


def chart_rows(effects: dict, inputs: dict) -> list[tuple[str, str, float]]:
    """(label, value, effect) of the strongest features, strongest first."""
    return [(label(f), value_text(f, inputs[f]), effects[f])
            for f in explainer_utils.top_k(effects, CHART_ROWS)]


def render_summary(results: dict, metadata: dict) -> None:
    """The main reasons in everyday words, and the limits of the explanations."""
    inputs, shap_values = results["inputs"], results["shap"]["values"]
    ranked = explainer_utils.top_k(shap_values, len(shap_values))
    strongest = {sign: [(label(f), value_text(f, inputs[f])) for f in ranked if shap_values[f] * sign > 0][:3]
                 for sign in (1, -1)}
    overlap = round(explainer_utils.top_k_agreement(results["lime"]["weights"], shap_values) * 3)
    auc = metadata["cv_auc"].get(metadata["model_name"])
    ui.show(f'<p class="say">{summary_sentence(results["probability"])}</p>')
    ui.show(f'<p class="say">{escape(reason_sentence(results))}</p>')
    ui.show(ui.sides(strongest[1], strongest[-1]))
    ui.show(
        '<div class="trust"><h4>Limitations</h4><ul>'
        f'<li>The model makes mistakes{f" (AUC {auc:.2f}, where 1 is perfect)" if auc is not None else ""}.</li>'
        "<li>Features show correlation, not cause. Changing one does not guarantee more shares.</li>"
        f"<li>{agreement_sentence(overlap)}</li>"
        "<li>LIME and SHAP both simplify the model. The features above come from SHAP, which adds up to the exact prediction.</li></ul></div>"
    )


def summary_sentence(probability: float) -> str:
    """One sentence on how sure the model is."""
    if abs(probability - 0.5) < 0.05:
        return "The model is uncertain: the probability is close to 50%."
    side = "popular" if probability >= 0.5 else "not popular"
    confidence = "high" if abs(probability - 0.5) >= 0.25 else "moderate"
    return f"The model predicts \u201c{side}\u201d with {confidence} confidence."


def reason_sentence(results: dict) -> str:
    """Why the model predicts this: the strongest SHAP feature in each direction."""
    inputs, shap_values = results["inputs"], results["shap"]["values"]
    parts = {}
    for sign, direction in ((1, "increase"), (-1, "decrease")):
        feature = max(shap_values, key=lambda f: shap_values[f] * sign)
        size = shap_values[feature] * sign
        if size > 0:
            parts[sign] = (f"Largest {direction} in probability: \u201c{label(feature)}\u201d "
                           f"({value_text(feature, inputs[feature])}), by {size * 100:.1f} percentage points.")
    order = (1, -1) if results["probability"] >= 0.5 else (-1, 1)  # reason for the prediction first
    return " ".join(parts[sign] for sign in order if sign in parts)


def render_shap(results: dict) -> None:
    """SHAP chart and its diagnostics, including the output scale."""
    shap_result = results["shap"]
    rows = chart_rows(shap_result["values"], results["inputs"])
    rest = sum(shap_result["values"].values()) - sum(effect for _, _, effect in rows)
    ui.show(f'<p class="say">The average prediction is {shap_result["base_value"]:.1%}. '
            f'SHAP shows how each feature moves it to {shap_result["model_output"]:.1%} for this article.</p>')
    ui.show(ui.bars(rows, rest))
    ui.show(ui.tiles([
        ("Baseline (expected value)", f"{shap_result['base_value']:.4f}", "Average model prediction"),
        ("Reconstructed output", f"{shap_result['reconstructed']:.4f}", "Baseline plus all SHAP values"),
        ("Model output", f"{shap_result['model_output']:.4f}", "The model's actual prediction"),
        ("Absolute error", f"{shap_result['abs_error']:.0e}", "Difference between the last two"),
    ]))
    ui.show('<p class="small">Scale: probability of &quot;popular&quot;. Effects are in percentage points.</p>')


def render_lime(results: dict) -> None:
    """LIME chart and its diagnostics."""
    lime = results["lime"]
    ui.show('<p class="say">LIME fits a simple linear model to the predictions for many similar articles.</p>')
    ui.show(ui.bars(chart_rows(lime["weights"], results["inputs"])))
    ui.show(ui.tiles([
        ("Fidelity R² (weighted)", f"{lime['fidelity_r2']:.3f}", "How well the linear model fits. 1 is perfect; low is common here"),
        ("Black-box prediction", f"{lime['model_pred']:.4f}", "The model's actual prediction"),
        ("Surrogate prediction", f"{lime['surrogate_pred']:.4f}", "The linear model's prediction"),
    ]))
    ui.show('<p class="small">Scale: probability of &quot;popular&quot;. Effects are in percentage points.</p>')


def render_agreement(results: dict) -> None:
    """Top-3 lists side by side, top-3 agreement and directional agreement."""
    lime_weights, shap_values = results["lime"]["weights"], results["shap"]["values"]
    overlap = round(explainer_utils.top_k_agreement(lime_weights, shap_values) * 3)
    direction = explainer_utils.directional_agreement(lime_weights, shap_values)
    ui.show('<p class="say">The three most important features from each method. Yellow means both methods chose it.</p>')
    ui.show(ui.podium([label(f) for f in explainer_utils.top_k(shap_values)],
                      [label(f) for f in explainer_utils.top_k(lime_weights)]))
    ui.show(ui.tiles([
        ("Top-3 agreement", f"{overlap}/3", "Features in both top-3 lists"),
        ("Directional agreement", f"{direction:.0%}" if direction is not None else "None shared",
         "Shared features with the same direction of effect" if direction is not None else "No shared features to compare"),
    ]))


def agreement_sentence(overlap: int) -> str:
    """One sentence on how far LIME and SHAP agree, and what that means."""
    if overlap == 3:
        return "SHAP and LIME have the same top three features, which makes the explanation more reliable."
    if overlap > 0:
        return f"SHAP and LIME share {overlap} of their top three features, so treat the explanation with some caution."
    return "SHAP and LIME share none of their top three features, so this explanation is not reliable."


def render_results(results: dict, metadata: dict) -> None:
    """The target, then one tab per kind of explanation."""
    if results["inputs"] != current_inputs(metadata):
        st.info("The inputs have changed. Press Predict to update the result.")
    probability = results["probability"]
    ui.show(ui.result(probability, "Popular" if probability >= 0.5 else "Not popular",
                     metadata["threshold_shares"]))
    with st.container(key="why"):
        summary, shap_tab, lime_tab, agreement = st.tabs(["Summary", "SHAP", "LIME", "Agreement"])
        with summary:
            render_summary(results, metadata)
        with shap_tab:
            render_shap(results)
        with lime_tab:
            render_lime(results)
        with agreement:
            render_agreement(results)


# ---------------------------------------------------------------- page
def main() -> None:
    st.set_page_config(page_title="Hit or Miss", page_icon="🎯", layout="wide")
    ui.show(ui.STYLES)
    _, _, metadata, _, _ = load_artifacts()
    init_state(metadata)

    article, result = st.columns([5, 7], gap="large")
    with article:
        render_header(metadata)
        asked = render_inputs(metadata)
        render_about(metadata)
    with result:
        if asked or "results" not in st.session_state:
            update_results(metadata)
        if st.session_state["results"] is None:
            render_errors(metadata)
        else:
            render_results(st.session_state["results"], metadata)


if __name__ == "__main__":
    main()
