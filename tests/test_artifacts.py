"""The saved artifacts and experiment files agree with each other."""

import json

import pandas as pd

import common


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
