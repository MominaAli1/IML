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
    assert len(train) + len(test) == 38462
    assert not set(train.index) & set(test.index)


def test_test_ids_reproducible(split):
    _, test = split
    saved = pd.read_csv(common.TEST_IDS_PATH)["row_id"]
    assert sorted(test.index) == saved.tolist()
    _, test_again = common.get_split()
    assert test_again.index.equals(test.index)
