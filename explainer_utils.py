"""LIME and SHAP explanations, agreement metrics, and the bar chart and labels both use.

Used by both app.py and evaluate_explanations.py, so the numbers and charts
shown in the app match the ones in the report.

Rules that keep the two methods comparable (PLAN.md D4-D6):
- Same output: both explain the predicted probability of "popular"
  (model.predict_proba(X)[:, 1]), never log-odds.
- Original features: both report one number per ORIGINAL input feature.
  SHAP works on the preprocessed columns, so its one-hot columns
  (e.g. channel_tech) are summed back into "channel". LIME works on the
  original 43 columns directly, with weekday/channel label-encoded as
  integer codes that a wrapper turns back into strings for the pipeline.
"""

import logging
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer
from matplotlib.figure import Figure

import common

OUTPUT_SCALE = "probability of class 'popular'"

SHAP_BACKGROUND_ROWS = 100  # shap silently subsamples to 100 above this (D5)
LIME_NUM_SAMPLES = 5000

logger = logging.getLogger(__name__)

UP_COLOR, DOWN_COLOR = "#2e7d32", "#c62828"  # green = towards popular, red = away


def predict_popular(model, X):
    """Probability of the positive class for raw (un-preprocessed) input rows."""
    return model.predict_proba(X)[:, 1]


# ---------------------------------------------------------------- SHAP
def build_shap_explainer(model, background):
    """SHAP explainer on the probability scale, using a background sample.

    Uses exactly the first 100 background rows, preprocessed by the
    pipeline's own "pre" step, as the interventional background.
    """
    background_pre = model["pre"].transform(background.head(SHAP_BACKGROUND_ROWS))
    return shap.TreeExplainer(
        model["model"],
        data=background_pre,
        model_output="probability",
        feature_perturbation="interventional",
    )


def _original_feature(column: str) -> str:
    """Map a preprocessed column name (e.g. "channel_tech") to its original feature."""
    for feature in common.CATEGORICAL_FEATURES:
        if column.startswith(f"{feature}_"):
            return feature
    return column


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
    pre = model["pre"]
    columns = pre.get_feature_names_out()
    raw_values = np.asarray(explainer.shap_values(pre.transform(x)))
    if raw_values.ndim == 3:  # random forests: one array per class, shape (rows, columns, 2)
        raw_values = raw_values[:, :, 1]  # keep "popular", or the two classes interleave
    raw_values = raw_values.reshape(-1)

    values = {}
    for column, value in zip(columns, raw_values):
        feature = _original_feature(column)
        values[feature] = values.get(feature, 0.0) + float(value)

    base_value = float(np.ravel(explainer.expected_value)[-1])
    reconstructed = base_value + sum(values.values())
    model_output = float(predict_popular(model, x)[0])
    return {
        "values": values,
        "base_value": base_value,
        "reconstructed": reconstructed,
        "model_output": model_output,
        "abs_error": abs(reconstructed - model_output),
        "scale": OUTPUT_SCALE,
    }


# ---------------------------------------------------------------- LIME
def _encode(X: pd.DataFrame, feature_names: list[str], categories: dict) -> np.ndarray:
    """Raw rows -> float array with categoricals replaced by their integer codes."""
    X = X[feature_names].copy()
    for feature, cats in categories.items():
        X[feature] = X[feature].map({c: i for i, c in enumerate(cats)})
    return X.to_numpy(dtype=float)


@dataclass
class LimeSetup:
    """Everything needed to build a LimeTabularExplainer for one request.

    This is the saved LIME explainer state (artifacts/lime_setup.joblib). The
    explainer itself is created inside explain_lime with the requested seed,
    so every call is reproducible and nothing random is shared.
    """
    feature_names: list[str]
    categories: dict[str, list[str]]  # categorical feature -> sorted category list
    training_data: np.ndarray         # background with categoricals as integer codes
    dtypes: pd.Series                 # original column dtypes, restored before predicting

    @property
    def categorical_indices(self) -> list[int]:
        return [self.feature_names.index(f) for f in self.categories]

    def encode(self, X: pd.DataFrame) -> np.ndarray:
        """Raw rows -> float array with categoricals replaced by their codes."""
        return _encode(X, self.feature_names, self.categories)

    def decode(self, codes: np.ndarray) -> pd.DataFrame:
        """LIME's perturbed array -> raw DataFrame the pipeline accepts.

        Category codes are rounded and clipped to a valid index, then mapped
        back to strings, because the pipeline's OneHotEncoder only knows strings.
        """
        X = pd.DataFrame(codes, columns=self.feature_names)
        for feature, cats in self.categories.items():
            idx = np.clip(np.rint(X[feature].to_numpy()), 0, len(cats) - 1).astype(int)
            X[feature] = np.asarray(cats, dtype=object)[idx]
        return X.astype(self.dtypes.to_dict())


def build_lime_explainer(background, feature_names, categorical_features, categories=None):
    """LimeTabularExplainer on raw features (categoricals handled natively).

    Returns a LimeSetup holding the label-encoded background, the category
    lists and the feature order. `categories` maps each categorical feature to
    its allowed values (e.g. metadata["categorical"]); if omitted, the sorted
    values seen in the background are used. Cheap and deterministic. The result
    is saved by save_explainers; the seeded LimeTabularExplainer is created
    from it per request in explain_lime (D7).
    """
    feature_names = list(feature_names)
    if categories is None:
        categories = {f: sorted(background[f].unique().tolist()) for f in categorical_features}
    categories = {f: list(categories[f]) for f in categorical_features}
    return LimeSetup(
        feature_names=feature_names,
        categories=categories,
        training_data=_encode(background, feature_names, categories),
        dtypes=background[feature_names].dtypes,
    )


def explain_lime(explainer, model, x, seed: int, num_features: int = 10) -> dict:
    """Explain one row with LIME.

    Returns
        weights          {original feature: local weight}
        fidelity_r2      weighted R^2 of the local surrogate
        surrogate_pred   surrogate's prediction at x
        model_pred       black-box probability at x
    """
    setup = explainer
    lime_explainer = LimeTabularExplainer(
        setup.training_data,
        mode="classification",
        feature_names=setup.feature_names,
        categorical_features=setup.categorical_indices,
        categorical_names={setup.feature_names.index(f): cats for f, cats in setup.categories.items()},
        class_names=["not popular", "popular"],
        discretize_continuous=True,
        random_state=seed,
    )
    exp = lime_explainer.explain_instance(
        setup.encode(x)[0],
        lambda codes: model.predict_proba(setup.decode(codes)),
        labels=(1,),
        num_features=num_features,
        num_samples=LIME_NUM_SAMPLES,
    )
    # as_map() gives (column index, weight) pairs: no parsing of rule text.
    weights = {setup.feature_names[i]: float(w) for i, w in exp.as_map()[1]}
    return {
        "weights": weights,
        "fidelity_r2": float(exp.score),
        "surrogate_pred": float(np.ravel(exp.local_pred)[0]),
        "model_pred": float(predict_popular(model, x)[0]),
    }


# ---------------------------------------------------------------- saved explainers
def save_explainers(model, background, metadata) -> None:
    """Save the SHAP explainer and LIME's state to artifacts/ (called by train.py).

    LimeTabularExplainer itself can't be pickled (it holds lambdas), so for LIME
    the saved explainer is the LimeSetup; explain_lime builds the seeded
    LimeTabularExplainer from it on every request.
    """
    shap_explainer = build_shap_explainer(model, background)
    lime_setup = build_lime_explainer(
        background, metadata["features"], common.CATEGORICAL_FEATURES, metadata["categorical"])
    joblib.dump(shap_explainer, common.SHAP_EXPLAINER_FILE, compress=3)
    joblib.dump(lime_setup, common.LIME_SETUP_FILE, compress=3)


def load_explainers(model, background, metadata):
    """Return (shap_explainer, lime_setup) from the saved files in artifacts/.

    A file that is missing or can't be unpickled (e.g. saved on Windows and
    read on the Linux host, or by other library versions) is rebuilt from the
    background sample instead, with a warning, so the app still starts.
    """
    try:
        shap_explainer = joblib.load(common.SHAP_EXPLAINER_FILE)
    except Exception as exc:  # noqa: BLE001 - any failure means "rebuild"
        logger.warning("Could not load %s (%s: %s); rebuilding the SHAP explainer.",
                       common.SHAP_EXPLAINER_FILE.name, type(exc).__name__, exc)
        shap_explainer = build_shap_explainer(model, background)
    try:
        lime_setup = joblib.load(common.LIME_SETUP_FILE)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not load %s (%s: %s); rebuilding the LIME setup.",
                       common.LIME_SETUP_FILE.name, type(exc).__name__, exc)
        lime_setup = build_lime_explainer(
            background, metadata["features"], common.CATEGORICAL_FEATURES, metadata["categorical"])
    return shap_explainer, lime_setup


# ---------------------------------------------------------------- agreement
def top_k(weights: dict, k: int = 3) -> list[str]:
    """Features ranked by absolute importance, top k (ties broken by name)."""
    return sorted(weights, key=lambda f: (-abs(weights[f]), f))[:k]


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


# ---------------------------------------------------------------- labels and charts
def format_number(value: float) -> str:
    """Short readable number: 3,120 for large values, 0.123 for small ones, no trailing '.00'."""
    return f"{value:,.0f}" if abs(value) >= 100 else f"{value:.3g}"


def format_value(labels: dict, feature: str, value) -> str:
    """A feature value as shown to people: categories by their plain name, numbers shortened."""
    if isinstance(value, str):
        return labels["_categories"][feature].get(value, value)
    return format_number(value)


def bar_chart(weights: dict, names: dict, title: str, xlabel: str = "effect on probability of 'popular'",
              n: int = 10, width: float = 7) -> Figure:
    """Horizontal bar chart of the top n features (green = up, red = down).

    `names` maps each feature to the text shown next to its bar. A plain
    Figure (not pyplot) keeps no global state, so it is safe in a web server;
    save it with fig.savefig(path).
    """
    top = top_k(weights, n)[::-1]  # largest at the top
    values = [weights[f] for f in top]
    fig = Figure(figsize=(width, 0.4 * len(top) + 1))
    ax = fig.subplots()
    ax.barh([names[f] for f in top], values, color=[UP_COLOR if v > 0 else DOWN_COLOR for v in values])
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    fig.tight_layout()
    return fig
