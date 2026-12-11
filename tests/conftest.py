"""Shared pytest fixtures: load the saved artifacts once per test session."""

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # so `import common` works from any directory

import common  # noqa: E402
import explainer_utils  # noqa: E402


@pytest.fixture(scope="session")
def split():
    return common.get_split()


@pytest.fixture(scope="session")
def model():
    return joblib.load(common.MODEL_FILE)


@pytest.fixture(scope="session")
def background():
    return pd.read_csv(common.BACKGROUND_FILE)


@pytest.fixture(scope="session")
def metadata():
    return json.loads(common.METADATA_FILE.read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def eval_rows(split):
    """First 10 of the 50 evaluation rows (same rows as evaluate_explanations.py)."""
    _, test = split
    X, _ = common.split_xy(common.evaluation_rows(test, 10))
    return X


@pytest.fixture(scope="session")
def shap_explainer(model, background):
    return explainer_utils.build_shap_explainer(model, background)


@pytest.fixture(scope="session")
def lime_explainer(background, metadata):
    return explainer_utils.build_lime_explainer(
        background, metadata["features"], common.CATEGORICAL_FEATURES, metadata["categorical"])


@pytest.fixture(scope="session")
def explanations(model, shap_explainer, lime_explainer, eval_rows):
    """SHAP and LIME results for every evaluation row, computed once."""
    results = []
    for i in range(len(eval_rows)):
        x = eval_rows.iloc[[i]]
        results.append((
            x,
            explainer_utils.explain_shap(shap_explainer, model, x),
            explainer_utils.explain_lime(lime_explainer, model, x, seed=common.SEED),
        ))
    return results
