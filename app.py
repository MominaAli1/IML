"""Streamlit app: predict an article's popularity and explain the prediction.

Run locally:  streamlit run app.py

The app only LOADS saved artifacts (artifacts/); it never retrains.
LIME's explainer can't be pickled (its discretizer holds lambdas), so it is
rebuilt at start-up from artifacts/background_sample.csv; building it fits
nothing, and it is cached with st.cache_resource.

Page sections
1. Input      form for one article (with "load a sample article"),
              validated against ranges in artifacts/metadata.json
2. Prediction predicted class + class probabilities
3. LIME       chart, local fidelity R^2, black-box vs surrogate prediction
4. SHAP       chart, baseline, reconstructed output, absolute error, scale
5. Agreement  top-3 feature agreement + directional agreement
6. Summary    plain-language explanation and its limitations
"""

import streamlit as st

import common
import explainer_utils


@st.cache_resource
def load_artifacts():
    """Load model, SHAP explainer, background sample and metadata, and rebuild
    the LIME explainer, once per server start."""
    raise NotImplementedError


def validate(inputs: dict, metadata: dict) -> list[str]:
    """Return a list of error messages (empty if the input is valid)."""
    raise NotImplementedError


def main() -> None:
    st.set_page_config(page_title="News Popularity Explainer", layout="wide")
    st.title("Will this article be popular?")
    st.info("Coming soon: the model has not been trained yet.")


if __name__ == "__main__":
    main()
