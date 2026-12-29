"""Turn daily series into leak-free features and hazard-proxy targets.

Issue time = end of day t. Features use days <= t only. The target for horizon h is
"does the hazard threshold get exceeded at least once during days t+1 .. t+h", so the
three windows are cumulative and y_24h <= y_48h <= y_72h by construction.

These are HAZARD PROXIES (extreme modelled discharge, extreme rainfall). They are not
observations of a village being flooded.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from floodsahel.common import load_params, write_json

RAIN_WINDOWS = (3, 7, 14, 30)
COMMON = ["rain", *[f"rain_{w}d" for w in RAIN_WINDOWS], "rain_max_1h", "soil_moisture",
          "doy_sin", "doy_cos", "level", "missing"]
FEATURES = {
    "rain": COMMON,
    "river": [*COMMON, "level_change_1d", "level_change_3d", "upstream_level",
              "upstream_change_3d", "upstream_rain_7d"],
}


def fit_thresholds(daily: pd.DataFrame, locs: list[dict], cfg: dict) -> dict:
    """Quantiles from the training years only."""
    train = daily[daily.date <= cfg["train_end"]]
    out = {}
    for loc in locs:
        d = train[train.location_id == loc["id"]]
        wet = d.rain[d.rain >= 1]
        out[loc["id"]] = {
            "rain": float(wet.quantile(cfg["rain_quantile"])),
            "river": float(d.discharge.quantile(cfg["river_quantile"]))
            if d.discharge.notna().any() else None,
        }
    return out


def build(daily: pd.DataFrame, locs: list[dict], thresholds: dict, cfg: dict) -> pd.DataFrame:
    by_loc = {
        k: g.set_index("date").sort_index().asfreq("1D").drop(columns="location_id")
        for k, g in daily.groupby("location_id")
    }
    rows = []
    for loc in locs:
        base = by_loc[loc["id"]]
        for hazard in loc["hazards"]:
            f = pd.DataFrame(index=base.index)
            f["rain"], f["rain_max_1h"] = base.rain, base.rain_max_1h
            f["soil_moisture"] = base.soil_moisture
            for w in RAIN_WINDOWS:
                f[f"rain_{w}d"] = base.rain.rolling(w).sum()
            angle = 2 * np.pi * f.index.dayofyear / 365.25
            f["doy_sin"], f["doy_cos"] = np.sin(angle), np.cos(angle)
            # "level" = today's value divided by the local threshold: comparable between sites
            signal = base.rain if hazard == "rain" else base.discharge
            f["level"] = signal / thresholds[loc["id"]][hazard]
            if hazard == "river":
                up = by_loc[loc["upstream"]]
                up_level = (up.discharge / thresholds[loc["upstream"]]["river"]).reindex(f.index)
                f["level_change_1d"], f["level_change_3d"] = f.level.diff(1), f.level.diff(3)
                f["upstream_level"], f["upstream_change_3d"] = up_level, up_level.diff(3)
                f["upstream_rain_7d"] = up.rain.rolling(7).sum().reindex(f.index)
            f["missing"] = f.isna().any(axis=1).astype(float)

            exceed = (f.level > 1).astype(float).where(f.level.notna())
            for h in cfg["horizons"]:
                ahead = pd.concat([exceed.shift(-k) for k in range(1, h + 1)], axis=1)
                f[f"y_{24 * h}h"] = ahead.max(axis=1, skipna=False)
            f["active"] = exceed  # hazard already under way at issue time
            f.insert(0, "hazard", hazard)
            f.insert(0, "location_id", loc["id"])
            rows.append(f.rename_axis("date").reset_index())
    df = pd.concat(rows, ignore_index=True)
    df["split"] = assign_split(df.date, cfg)
    df["label_quality"] = "proxy"
    return df


def assign_split(dates: pd.Series, cfg: dict) -> np.ndarray:
    """Chronological split. Days whose target window crosses a boundary are dropped."""
    gap = pd.Timedelta(days=max(cfg["horizons"]))
    t1, t2 = pd.Timestamp(cfg["train_end"]), pd.Timestamp(cfg["val_end"])
    return np.select(
        [dates <= t1 - gap, dates <= t1, dates <= t2 - gap, dates <= t2],
        ["train", "embargo", "val", "embargo"], default="test")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", default="params.yaml")
    ap.add_argument("--locations", default="configs/locations.yaml")
    args = ap.parse_args()
    cfg = load_params(args.params)["forecasting"]
    locs = yaml.safe_load(Path(args.locations).read_text(encoding="utf-8"))["locations"]
    daily = pd.read_parquet(Path(cfg["raw_dir"]) / "daily.parquet")
    if daily.duplicated(["location_id", "date"]).any():
        raise ValueError("duplicate location/date rows")
    thresholds = fit_thresholds(daily, locs, cfg)
    df = build(daily, locs, thresholds, cfg)
    Path(cfg["dataset"]).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cfg["dataset"], index=False)
    write_json(cfg["thresholds"], thresholds)
    print(df.groupby(["hazard", "split"])[["y_24h", "y_72h"]].agg(["count", "mean"]).round(3))


if __name__ == "__main__":
    main()
