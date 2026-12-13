"""The saved artifacts and experiment files agree with each other."""

import json

import logging

import pandas as pd
import pytest

import common
import explainer_utils as eu


def test_metadata_features_match_background_columns(metadata, background):
    assert metadata["features"] == background.columns.tolist()


def test_metadata_model_matches_final_model_json(metadata):
    final = json.loads(common.FINAL_MODEL_FILE.read_text(encoding="utf-8"))
    assert metadata["model_name"] == final["model"]
    assert metadata["trained_with"] == final["trained_with"]


def test_all_black_box_models_pass_the_shap_gate():
    final = json.loads(common.FINAL_MODEL_FILE.read_text(encoding="utf-8"))
    for entry in final["black_box_models"]:
        assert entry["shap_max_abs_error"] < common.SHAP_TOLERANCE, entry["model"]


def test_explanation_eval_covers_the_evaluation_rows(split):
    _, test = split
    saved = pd.read_csv(common.EXPERIMENTS_DIR / "explanation_eval.csv")["row_id"]
    assert saved.tolist() == common.evaluation_rows(test).index.tolist()
    assert len(saved) == 30


def test_explainer_files_exist_and_load_without_rebuilding(model, background, metadata, monkeypatch, caplog):
    assert common.SHAP_EXPLAINER_FILE.exists() and common.LIME_SETUP_FILE.exists()

    def must_not_rebuild(*args, **kwargs):
        raise AssertionError("the loader fell back to rebuilding an explainer")

    monkeypatch.setattr(eu, "build_shap_explainer", must_not_rebuild)
    monkeypatch.setattr(eu, "build_lime_explainer", must_not_rebuild)
    with caplog.at_level(logging.WARNING):
        shap_explainer, lime_setup = eu.load_explainers(model, background, metadata)
    assert not caplog.records
    assert isinstance(lime_setup, eu.LimeSetup)
    assert shap_explainer.model_output == "probability"


def test_loader_rebuilds_with_a_warning_when_a_file_is_missing(model, background, metadata, monkeypatch, caplog,
                                                              tmp_path):
    monkeypatch.setattr(common, "SHAP_EXPLAINER_FILE", tmp_path / "missing_shap.joblib")
    monkeypatch.setattr(common, "LIME_SETUP_FILE", tmp_path / "missing_lime.joblib")
    with caplog.at_level(logging.WARNING):
        shap_explainer, lime_setup = eu.load_explainers(model, background, metadata)
    assert len(caplog.records) == 2
    assert isinstance(lime_setup, eu.LimeSetup) and shap_explainer is not None


def test_saved_explainers_give_identical_results_to_freshly_built_ones(model, background, metadata, eval_rows):
    saved_shap, saved_lime = eu.load_explainers(model, background, metadata)
    fresh_shap = eu.build_shap_explainer(model, background)
    fresh_lime = eu.build_lime_explainer(
        background, metadata["features"], common.CATEGORICAL_FEATURES, metadata["categorical"])
    for i in range(5):
        x = eval_rows.iloc[[i]]
        saved_s, fresh_s = eu.explain_shap(saved_shap, model, x), eu.explain_shap(fresh_shap, model, x)
        assert saved_s["values"] == fresh_s["values"]
        assert saved_s["base_value"] == fresh_s["base_value"]
        saved_l = eu.explain_lime(saved_lime, model, x, seed=common.SEED)
        fresh_l = eu.explain_lime(fresh_lime, model, x, seed=common.SEED)
        assert saved_l["weights"] == fresh_l["weights"]
        assert saved_l["fidelity_r2"] == fresh_l["fidelity_r2"]
