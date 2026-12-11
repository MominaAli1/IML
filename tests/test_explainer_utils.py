"""LIME/SHAP explanations on the first 10 evaluation rows, plus agreement metrics."""

import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

import common
import explainer_utils as eu
import train


def test_shap_reconstruction_error(explanations):
    for _, shap_result, _ in explanations:
        assert shap_result["abs_error"] < 1e-3
        assert shap_result["scale"] == eu.OUTPUT_SCALE


def test_keys_are_original_features(explanations, metadata):
    features = set(metadata["features"])
    for _, shap_result, lime in explanations:
        for keys in (set(shap_result["values"]), set(lime["weights"])):
            assert keys <= features
            assert not any(k.startswith(("weekday_", "channel_")) for k in keys)
        # SHAP gives every feature exactly one value, so the categoricals are single keys.
        assert set(shap_result["values"]) == features


def test_lime_model_pred_matches_model(explanations, model):
    for x, _, lime in explanations:
        assert lime["model_pred"] == pytest.approx(eu.predict_popular(model, x)[0])


def test_lime_fidelity_in_range(explanations):
    for _, _, lime in explanations:
        assert 0 <= lime["fidelity_r2"] <= 1


def test_lime_same_seed_same_weights(model, lime_explainer, eval_rows):
    x = eval_rows.iloc[[0]]
    first = eu.explain_lime(lime_explainer, model, x, seed=common.SEED)
    second = eu.explain_lime(lime_explainer, model, x, seed=common.SEED)
    assert first["weights"] == second["weights"]


def test_top_k_tie_break():
    assert eu.top_k({"b": 1.0, "a": -1.0, "c": 0.5}, k=2) == ["a", "b"]


def test_top_k_agreement_known_answer():
    lime = {"a": 0.5, "b": -0.4, "c": 0.3, "d": 0.01}
    shap = {"a": 0.2, "b": 0.3, "e": -0.25, "c": 0.0}
    assert eu.top_k_agreement(lime, shap) == pytest.approx(2 / 3)
    # Shared features a (same sign) and b (opposite sign).
    assert eu.directional_agreement(lime, shap) == pytest.approx(1 / 2)


def test_directional_agreement_none_without_overlap():
    lime = {"a": 1.0, "b": 0.9, "c": 0.8}
    shap = {"d": 1.0, "e": 0.9, "f": 0.8}
    assert eu.top_k_agreement(lime, shap) == 0
    assert eu.directional_agreement(lime, shap) is None


def test_shap_random_forest_is_additive(split):
    """shap returns one array per class for random forests; mixing them up once gave errors of 0.3."""
    train_df, _ = split
    X, y = common.split_xy(train_df.head(600))
    pre = train.build_preprocessor(common.numeric_features(train_df), common.CATEGORICAL_FEATURES, scale=False)
    forest = RandomForestClassifier(n_estimators=5, max_depth=4, random_state=0)
    pipeline = Pipeline([("pre", pre), ("model", forest)]).fit(X, y)
    explainer = eu.build_shap_explainer(pipeline, X)
    for i in range(3):
        assert eu.explain_shap(explainer, pipeline, X.iloc[[i]])["abs_error"] < 1e-3
