"""Download daily river discharge (GloFAS v4) and hourly rainfall / soil moisture (ERA5).

Both come through the free, key-less, non-commercial Open-Meteo API. They are MODEL
data, not gauge measurements. Every reply is cached on disk, so an interrupted
download continues where it stopped.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd
import yaml

from floodsahel.common import load_params, record

FLOOD = "https://flood-api.open-meteo.com/v1/flood"
ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
STEP = 0.05  # GloFAS v4 cell, degrees
MIN_RIVER_MEAN = 50.0  # m3/s, July-December: below this the cell is not the Senegal River


def get_json(url: str, query: dict, cache: Path, tries: int = 6):
    if cache.exists():
        return json.loads(cache.read_text())
    full = f"{url}?{urllib.parse.urlencode(query, safe=',')}"
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(full, timeout=120) as r:
                data = json.load(r)
            break
        except urllib.error.HTTPError as err:
            if err.code not in (429, 500, 502, 503, 504) or attempt == tries - 1:
                raise RuntimeError(f"HTTP {err.code}: {err.read()[:300]!r}") from err
            time.sleep(65 if err.code == 429 else 5 * (attempt + 1))
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(data))
    return data


def snap_to_river(loc: dict, raw: Path) -> tuple[float, float]:
    """Among the 9 x 9 cells (about 20 km) around the town, take the one with the most discharge.

    `river_cell` in locations.yaml overrides the search where the modelled channel is elsewhere.
    """
    if loc.get("river_cell"):
        return tuple(loc["river_cell"])
    offsets = [i * STEP for i in range(-4, 5)]
    pts = [(round(loc["lat"] + a, 4), round(loc["lon"] + b, 4)) for a in offsets for b in offsets]
    data = get_json(FLOOD, {
        "latitude": ",".join(str(p[0]) for p in pts), "longitude": ",".join(str(p[1]) for p in pts),
        "daily": "river_discharge", "start_date": "2010-07-01", "end_date": "2010-12-31",
    }, raw / "snap" / f"{loc['id']}_9x9.json")
    means = [pd.Series(d["daily"]["river_discharge"], dtype=float).mean() for d in data]
    best = int(pd.Series(means).idxmax())
    if means[best] < MIN_RIVER_MEAN:
        raise RuntimeError(f"{loc['id']}: no river cell found (best mean {means[best]:.1f} m3/s)")
    print(f"{loc['id']}: river cell {pts[best]}, mean {means[best]:.0f} m3/s")
    return pts[best]


def discharge(loc: dict, start: str, end: str, raw: Path) -> pd.Series:
    lat, lon = snap_to_river(loc, raw)
    data = get_json(FLOOD, {"latitude": lat, "longitude": lon, "daily": "river_discharge",
                            "start_date": start, "end_date": end},
                    raw / "discharge" / f"{loc['id']}_{lat}_{lon}_{start}_{end}.json")
    days = pd.to_datetime(data["daily"]["time"])
    return pd.Series(data["daily"]["river_discharge"], index=days, dtype=float, name="discharge")


def weather(loc: dict, start: str, end: str, raw: Path) -> pd.DataFrame:
    parts = []
    for year in range(int(start[:4]), int(end[:4]) + 1):
        data = get_json(ARCHIVE, {
            "latitude": loc["lat"], "longitude": loc["lon"], "timezone": "GMT", "models": "era5",
            "hourly": "precipitation,soil_moisture_0_to_7cm",
            "start_date": max(start, f"{year}-01-01"), "end_date": min(end, f"{year}-12-31"),
        }, raw / "weather" / loc["id"] / f"{year}.json")
        parts.append(pd.DataFrame(data["hourly"]))
    hourly = pd.concat(parts)
    hourly.index = pd.to_datetime(hourly.pop("time"))
    hourly = hourly.astype(float)
    daily = hourly.resample("1D")
    # min_count: a day with missing hours stays missing instead of becoming a small total
    return pd.DataFrame({
        "rain": daily["precipitation"].sum(min_count=24),
        "rain_max_1h": daily["precipitation"].max(),
        "soil_moisture": daily["soil_moisture_0_to_7cm"].mean(),
    })


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", default="params.yaml")
    ap.add_argument("--locations", default="configs/locations.yaml")
    args = ap.parse_args()
    cfg = load_params(args.params)["forecasting"]
    raw = Path(cfg["raw_dir"])
    locs = yaml.safe_load(Path(args.locations).read_text(encoding="utf-8"))["locations"]
    frames = []
    for loc in locs:
        df = weather(loc, cfg["start"], cfg["end"], raw)
        if "river" in loc["hazards"] or not loc["hazards"]:
            df = df.join(discharge(loc, cfg["start"], cfg["end"], raw))
        else:
            df["discharge"] = float("nan")
        df.insert(0, "location_id", loc["id"])
        frames.append(df.rename_axis("date").reset_index())
        print(loc["id"], len(df), "days")
    out = raw / "daily.parquet"
    pd.concat(frames, ignore_index=True).to_parquet(out, index=False)
    record([out], "GloFAS v4 discharge + ERA5 weather via Open-Meteo",
           "https://open-meteo.com/en/docs/flood-api", "Open-Meteo non-commercial terms")


if __name__ == "__main__":
    main()
