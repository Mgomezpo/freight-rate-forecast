import numpy as np
import pandas as pd
import pytest

from src import data, features, models
from src.tune import TUNE_FOLDS

ROOT = data.ROOT


@pytest.fixture(scope="module")
def raw():
    return data.load("train_test.csv")


def test_data_contract(raw):
    assert len(raw) == 48_000
    assert raw.load_id.is_unique
    assert set(raw.equipment) == set(features.EQUIPMENT)
    assert raw.date.between("2025-01-01", "2025-10-31").all()
    assert (raw.posted_rate > 0).all() and (raw.distance > 0).all()


def test_cleaning_fixes_weights_and_never_touches_target(raw):
    out = data.clean_inputs(raw)
    assert (out.weight.dropna() >= 0).all()
    assert out.weight_was_negative.sum() == (raw.weight < 0).sum()
    pd.testing.assert_series_equal(out.posted_rate, raw.posted_rate)


def test_bad_label_flag_is_small_and_targets_extremes(raw):
    flag = data.flag_bad_labels(raw)
    assert 0.005 < flag.mean() < 0.03
    rpm = raw.posted_rate / raw.distance
    assert rpm[~flag].between(0.9, 6).all()


@pytest.mark.parametrize("folds", [models.FOLDS, TUNE_FOLDS])
def test_folds_only_look_forward(folds):
    for tr_start, tr_end, te_start, te_end in folds:
        assert pd.Timestamp(tr_end) < pd.Timestamp(te_start)


def test_tuning_never_sees_october_holdout():
    assert max(pd.Timestamp(f[3]) for f in TUNE_FOLDS) < pd.Timestamp("2025-10-01")


def test_model_features_have_no_target_names_or_market():
    feats = set(features.MODEL_FEATURES)
    assert "posted_rate" not in feats
    assert not feats & {"pickup", "delivery", "load_id", "date"}
    assert not feats & features.MARKET


def test_market_calendar_is_causal_for_rolling_mean():
    df = pd.DataFrame({"date": pd.date_range("2025-01-01", periods=10), "market_index": np.arange(10.0)})
    cal = features.market_calendar([df])
    assert cal.loc["2025-01-05", "mi_7d"] == pytest.approx(np.mean([0, 1, 2, 3, 4]))


def test_target_round_trip():
    df = pd.DataFrame({"posted_rate": [1000.0, 2500.0], "distance": [400.0, 1200.0]})
    np.testing.assert_allclose(models.to_rate(models.target(df), df.distance), df.posted_rate)


def test_submission_format():
    path = ROOT / "validation_predictions.csv"
    if not path.exists():
        pytest.skip("run python -m src.train first")
    sub = pd.read_csv(path)
    tmpl = pd.read_csv(data.DATA / "validation_predictions_template.csv")
    assert list(sub.columns) == ["load_id", "predicted_rate"]
    assert sub.load_id.tolist() == tmpl.load_id.tolist()
    assert (sub.predicted_rate > 0).all() and np.isfinite(sub.predicted_rate).all()


def test_december_file_keeps_shape():
    path = ROOT / "december_chart_predictions.csv"
    if not path.exists():
        pytest.skip("run python -m src.train first")
    dec = pd.read_csv(path)
    assert list(dec.columns) == ["pickup", "delivery", "distance", "equipment", "weight", "date", "predicted_rate"]
    assert len(dec) == 31 and (dec.predicted_rate > 0).all()
