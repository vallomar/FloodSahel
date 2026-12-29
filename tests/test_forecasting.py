"""Synthetic series below only test the software. They are never used as evidence."""

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from floodsahel.forecasting import train
from floodsahel.forecasting.features import FEATURES, build, fit_thresholds

LOCS = [
    {"id": "town", "hazards": ["river", "rain"], "upstream": "up"},
    {"id": "up", "hazards": [], "upstream": None},
]
CFG = {"train_end": "2004-12-31", "val_end": "2006-12-31", "river_quantile": 0.95,
       "rain_quantile": 0.9, "horizons": [1, 2, 3], "sequence": 30, "hidden": 8, "dropout": 0.0,
       "batch_size": 256, "epochs": 1, "patience": 1, "lr": 1e-3}


@pytest.fixture
def daily():
    days = pd.date_range("2000-01-01", "2008-12-31")
    rng = np.random.default_rng(0)
    season = np.clip(np.sin(2 * np.pi * (days.dayofyear - 120) / 365), 0, None)
    frames = []
    for loc in ("town", "up"):
        rain = rng.gamma(0.4, 12, len(days)) * season * (rng.random(len(days)) < 0.4)
        flow = pd.Series(rain).ewm(halflife=8).mean().to_numpy() * 100 + 20
        frames.append(pd.DataFrame({"location_id": loc, "date": days, "rain": rain,
                                    "rain_max_1h": rain / 3, "soil_moisture": 0.1 + 0.2 * season,
                                    "discharge": flow}))
    return pd.concat(frames, ignore_index=True)


def test_features_ignore_the_future_and_targets_do_not(daily):
    limits = fit_thresholds(daily, LOCS, CFG)
    cut = pd.Timestamp("2003-08-15")
    changed = daily.copy()
    changed.loc[changed.date > cut, ["rain", "rain_max_1h", "soil_moisture", "discharge"]] = 1e6
    a, b = build(daily, LOCS, limits, CFG), build(changed, LOCS, limits, CFG)
    for hazard, cols in FEATURES.items():
        sel = (a.hazard == hazard) & (a.date <= cut)
        pd.testing.assert_frame_equal(a.loc[sel, cols], b.loc[sel, cols])
    assert b.loc[(b.hazard == "river") & (b.date == cut), "y_24h"].item() == 1


def test_thresholds_use_training_years_only(daily):
    changed = daily.copy()
    changed.loc[changed.date > CFG["train_end"], ["rain", "discharge"]] *= 50
    assert fit_thresholds(daily, LOCS, CFG) == fit_thresholds(changed, LOCS, CFG)


def test_target_windows_and_embargo(daily):
    df = build(daily, LOCS, fit_thresholds(daily, LOCS, CFG), CFG)
    known = df.dropna(subset=["y_72h"])
    assert (known.y_24h <= known.y_48h).all() and (known.y_48h <= known.y_72h).all()
    river = df[df.hazard == "river"].set_index("date")
    day = river.index[river.active == 1][0]
    assert river.y_24h[day - pd.Timedelta(days=1)] == 1
    assert river.y_24h[day - pd.Timedelta(days=3)] == 0 and river.y_72h[day - pd.Timedelta(days=3)] == 1
    assert df[df.split == "train"].date.max() == pd.Timestamp("2004-12-28")
    # the last days have no complete future: unknown, never a silent "no flood"
    assert river.y_72h.iloc[-3:].isna().all()


def test_missing_rain_is_unknown_not_dry(daily):
    limits = fit_thresholds(daily, LOCS, CFG)
    holes = daily.copy()
    day = pd.Timestamp("2003-08-15")
    holes.loc[(holes.date == day) & (holes.location_id == "town"), "rain"] = np.nan
    df = build(holes, LOCS, limits, CFG)
    rain = df[df.hazard == "rain"].set_index("date")
    assert np.isnan(rain.y_24h[day - pd.Timedelta(days=1)]) and rain.missing[day] == 1


def test_lstm_probabilities_are_ordered():
    p = train.HazardLSTM(5, 8, 0.0)(torch.randn(64, 30, 5) * 5)
    assert (p[:, 0] <= p[:, 1]).all() and (p[:, 1] <= p[:, 2]).all()
    assert (p >= 0).all() and (p <= 1).all()


def test_episode_lead_time():
    days = pd.date_range("2020-08-01", periods=6)
    rows = pd.DataFrame({"location_id": "a", "date": days, "active": [0, 0, 0, 0, 1, 1]})
    res = train.episodes(rows, np.array([0, 0, 0.9, 0.9, 0, 0]), 0.5)
    assert res == {"episodes": 1, "detected": 1, "detection_rate": 1.0, "mean_lead_days": 2.0}


def test_training_end_to_end(daily, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    build(daily, LOCS, fit_thresholds(daily, LOCS, CFG), CFG).to_parquet("d.parquet")
    cfg = {**CFG, "dataset": "d.parquet", "out_dir": "out", "metrics": "m.json"}
    (tmp_path / "p.yaml").write_text(yaml.safe_dump(
        {"seed": 0, "mlflow_uri": f"sqlite:///{tmp_path}/m.db", "forecasting": cfg}))
    report = train.main(["--params", "p.yaml"])
    for hazard in ("river", "rain"):
        assert {"persistence", "climatology", "xgboost", "lstm"} <= set(report[hazard]["models"])
        assert (tmp_path / f"out/{hazard}_lstm.safetensors").exists()


def test_a_model_must_clearly_beat_the_baselines():
    assert train.pick_champion({"climatology": 0.060, "persistence": 0.01, "xgboost": 0.063}) == "climatology"
    assert train.pick_champion({"climatology": 0.060, "trend": 0.5, "xgboost": 0.7, "lstm": 0.6}) == "xgboost"
