"""Hit or Miss, a Streamlit app: predict an article's popularity and explain the prediction.

Run locally:  streamlit run app.py

The app only LOADS saved artifacts (artifacts/); it never retrains.
The model, background sample, metadata, the saved SHAP explainer and LIME setup
(artifacts/*.joblib) and the plain-English feature labels (feature_labels.json)
are loaded once per server start. The seeded LIME explainer is created from the
saved setup on every request (PLAN.md D7): a shared one would share random state.

Page layout (the look is in ui.py and .streamlit/config.toml)
- Left:  one story. Ten familiar features first, the other 33 in "33 more
         details". Validated against the training ranges in artifacts/metadata.json.
- Right: the target (class + both probabilities), then four tabs:
         In short (summary + limitations), SHAP, LIME, Agreement.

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
SLIDERS = {"title_sentiment_polarity": "Headline tone", "global_sentiment_polarity": "Story tone"}
COUNTS = {"n_tokens_title": "Title words", "n_tokens_content": "Story words", "num_keywords": "Keywords",
          "num_imgs": "Images", "num_videos": "Videos", "num_hrefs": "Links"}
KEY_FEATURES = CHOICES + list(SLIDERS) + list(COUNTS)
SHORT_NAMES = {"other": "Other", "monday": "Mon", "tuesday": "Tue", "wednesday": "Wed", "thursday": "Thu",
               "friday": "Fri", "saturday": "Sat", "sunday": "Sun"}
CHART_ROWS = 8
# One-line explanation shown at the top of each group's tab.
GROUP_INFO = {
    "Basics": "How the story is written.",
    "Publishing": "When and where it appeared.",
    "Links & media": "How well the Mashable stories it links to did.",
    "Keywords": "How well earlier stories with the same keywords did. -1 means no data.",
    "Topics": "How closely it matches five themes found automatically.",
    "Tone & sentiment": "How positive, negative or opinionated it is.",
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


def verdict(probability: float) -> str:
    """The throw in a word or two."""
    if abs(probability - 0.5) < 0.05:
        return "Just in!" if probability >= 0.5 else "So close"
    if probability >= 0.5:
        return "Bullseye!" if probability >= 0.8 else "Hit!"
    return "Way off" if probability < 0.2 else "Miss"


def value_text(feature: str, value) -> str:
    """An input value as shown to people, e.g. 'tech' -> 'Tech', 3120.4 -> '3,120'."""
    return explainer_utils.format_value(load_labels(), feature, value)


# ---------------------------------------------------------------- top of the page
def render_header(metadata: dict) -> None:
    """Title and one line on what the app does."""
    ui.show(ui.title())
    ui.show(f'<p class="tagline">Will your news story get {metadata["threshold_shares"]:,} shares?</p>')


def render_about(metadata: dict) -> None:
    """Small print about the model and the data, behind a button."""
    auc = metadata["cv_auc"].get(metadata["model_name"])
    with st.popover("About the model"):
        st.markdown(
            f"**{metadata['model_name']}** (training mode: {metadata['trained_with']}), trained on Mashable stories "
            f"from the UCI Online News Popularity data: {common.N_CLEAN_ROWS:,} stories, "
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
    """The story form; returns True when a prediction is asked for."""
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
    with st.expander(f"{sum(map(len, groups.values()))} more details, already filled in"):
        for tab, (group, features) in zip(st.tabs(list(groups)), groups.items()):
            with tab:
                st.caption(GROUP_INFO[group])
                for feature in features:
                    render_widget(feature, metadata)

    with st.container(key="actions"):  # stays in view while scrolling (ui.py)
        throw, example = st.columns(2)
    clicked = throw.button("Throw!", key="predict", type="primary", width="stretch")
    example.button("Use a real story", key="load_sample", on_click=load_random_sample, width="stretch")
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
    with st.spinner("Taking aim..."):
        st.session_state["results"] = predict_and_explain(inputs)


# ---------------------------------------------------------------- output
def render_errors(metadata: dict) -> None:
    """Shown instead of an answer: what to correct, or that the inputs are fine again."""
    errors = validate(current_inputs(metadata), metadata)
    if not errors:
        st.info("All good now. Throw!")
        return
    st.subheader("No throw yet. Fix this first:")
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
        f'<li>The model is often wrong{f" (AUC {auc:.2f} out of 1)" if auc is not None else ""}.</li>'
        "<li>These are patterns, not causes. Changing one will not guarantee more shares.</li>"
        f"<li>{agreement_sentence(overlap)}</li>"
        "<li>Both methods simplify what the model does. These reasons come from SHAP, the more exact one.</li></ul></div>"
    )


def summary_sentence(probability: float) -> str:
    """One sentence on how sure the model is."""
    if abs(probability - 0.5) < 0.05:
        return "Too close to call. This story could go either way."
    side = "will be popular" if probability >= 0.5 else "will not be popular"
    return f"The model {'is fairly sure' if abs(probability - 0.5) >= 0.25 else 'leans towards thinking'} this story {side}."


def reason_sentence(results: dict) -> str:
    """Why the story leans that way: its strongest SHAP factor for and against, in points."""
    inputs, shap_values = results["inputs"], results["shap"]["values"]
    parts = {}
    for sign, opening, effect in ((1, "in its favour", "adds"), (-1, "against it", "takes away")):
        feature = max(shap_values, key=lambda f: shap_values[f] * sign)
        size = shap_values[feature] * sign
        if size > 0:
            parts[sign] = (f"The biggest thing {opening} is \u201c{label(feature)}\u201d "
                           f"({value_text(feature, inputs[feature])}), which {effect} {size * 100:.1f} points.")
    order = (1, -1) if results["probability"] >= 0.5 else (-1, 1)  # reason for the prediction first
    return " ".join(parts[sign] for sign in order if sign in parts)


def render_shap(results: dict) -> None:
    """SHAP chart and its diagnostics, including the output scale."""
    shap_result = results["shap"]
    rows = chart_rows(shap_result["values"], results["inputs"])
    rest = sum(shap_result["values"].values()) - sum(effect for _, _, effect in rows)
    ui.show(f'<p class="say">An average story gets {shap_result["base_value"]:.1%}. '
            f'These steps lead to this story\'s {shap_result["model_output"]:.1%}.</p>')
    ui.show(ui.bars(rows, rest))
    ui.show(ui.tiles([
        ("Baseline (expected value)", f"{shap_result['base_value']:.4f}", "Average prediction"),
        ("Reconstructed output", f"{shap_result['reconstructed']:.4f}", "Baseline plus all steps"),
        ("Model output", f"{shap_result['model_output']:.4f}", "The real prediction"),
        ("Absolute error", f"{shap_result['abs_error']:.0e}", "Gap between the last two"),
    ]))
    ui.show('<p class="small">Scale: probability of &quot;popular&quot;. One point is 1%.</p>')


def render_lime(results: dict) -> None:
    """LIME chart and its diagnostics."""
    lime = results["lime"]
    ui.show('<p class="say">LIME tries thousands of similar stories and draws a simple rule from the answers.</p>')
    ui.show(ui.bars(chart_rows(lime["weights"], results["inputs"])))
    ui.show(ui.tiles([
        ("Fidelity R² (weighted)", f"{lime['fidelity_r2']:.3f}", "How well the rule fits. 1 is perfect; low is normal here"),
        ("Black-box prediction", f"{lime['model_pred']:.4f}", "The real prediction"),
        ("Surrogate prediction", f"{lime['surrogate_pred']:.4f}", "The simple rule's prediction"),
    ]))
    ui.show('<p class="small">Scale: probability of &quot;popular&quot;. One point is 1%.</p>')


def render_agreement(results: dict) -> None:
    """Top-3 lists side by side, top-3 agreement and directional agreement."""
    lime_weights, shap_values = results["lime"]["weights"], results["shap"]["values"]
    overlap = round(explainer_utils.top_k_agreement(lime_weights, shap_values) * 3)
    direction = explainer_utils.directional_agreement(lime_weights, shap_values)
    ui.show('<p class="say">The top three reasons from each method. Yellow means both picked it.</p>')
    ui.show(ui.podium([label(f) for f in explainer_utils.top_k(shap_values)],
                      [label(f) for f in explainer_utils.top_k(lime_weights)]))
    ui.show(ui.tiles([
        ("Top-3 agreement", f"{overlap}/3", "Reasons both methods picked"),
        ("Directional agreement", f"{direction:.0%}" if direction is not None else "None shared",
         "Shared reasons pushing the same way. An easy test to pass" if direction is not None else "Nothing to compare"),
    ]))


def agreement_sentence(overlap: int) -> str:
    """One sentence on how far LIME and SHAP agree, and what that means."""
    if overlap == 3:
        return "Two methods, SHAP and LIME, found the same top three reasons. That is a good sign."
    if overlap > 0:
        return f"Two methods, SHAP and LIME, share only {overlap} of their top three reasons, so stay a little sceptical."
    return "Two methods, SHAP and LIME, share none of their top three reasons, so do not rely on any single one."


def render_results(results: dict, metadata: dict) -> None:
    """The target, then one tab per kind of explanation."""
    if results["inputs"] != current_inputs(metadata):
        st.info("You changed the story. Throw again!")
    probability = results["probability"]
    ui.show(ui.throw(probability, verdict(probability), "popular" if probability >= 0.5 else "not popular",
                     metadata["threshold_shares"]))
    with st.container(key="why"):
        short, shap_tab, lime_tab, agreement = st.tabs(["In short", "SHAP", "LIME", "Agreement"])
        with short:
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

    story, result = st.columns([5, 7], gap="large")
    with story:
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
