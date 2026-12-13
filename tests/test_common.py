"""Data loading, cleaning and the fixed train/test split."""

import pandas as pd

import common


def test_43_features(split):
    train, _ = split
    X, _ = common.split_xy(train)
    assert X.shape[1] == 43


def test_no_target_in_features(split):
    train, _ = split
    X, y = common.split_xy(train)
    assert common.TARGET not in X.columns
    assert y.name == common.TARGET


def test_train_test_do_not_overlap(split):
    train, test = split
    assert len(train) + len(test) == common.N_CLEAN_ROWS
    assert not set(train.index) & set(test.index)


def test_test_ids_reproducible(split):
    _, test = split
    saved = pd.read_csv(common.TEST_IDS_PATH)["row_id"]
    assert sorted(test.index) == saved.tolist()
    _, test_again = common.get_split()
    assert test_again.index.equals(test.index)


def test_evaluation_rows_default_to_30_and_are_a_prefix_of_the_50_gate_rows(split):
    _, test = split
    rows = common.evaluation_rows(test)
    assert len(rows) == common.N_EVAL_OBS == 30
    gate_rows = common.evaluation_rows(test, common.SHAP_GATE_OBS)
    assert len(gate_rows) == common.SHAP_GATE_OBS == 50
    assert rows.index.equals(gate_rows.index[:30])
