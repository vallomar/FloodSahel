"""Download the hand-labelled part of Sen1Floods11 v1.1 (Sentinel-1 + labels).

Source: https://github.com/cloudtostreet/Sen1Floods11 (public bucket sen1floods11).
Plain HTTPS, no account needed. Files already present with the right size are kept.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from floodsahel.common import load_params, record
from floodsahel.detection.data import index_chips

BUCKET = "https://storage.googleapis.com/storage/v1/b/sen1floods11/o"
PREFIX = "v1.1/data/flood_events/HandLabeled"


def list_objects(layer: str) -> list[dict]:
    items, token = [], None
    while True:
        query = {"prefix": f"{PREFIX}/{layer}/", "maxResults": 1000,
                 "fields": "nextPageToken,items(name,size,md5Hash,mediaLink)"}
        if token:
            query["pageToken"] = token
        with urllib.request.urlopen(f"{BUCKET}?{urllib.parse.urlencode(query)}", timeout=60) as r:
            page = json.load(r)
        items += [o for o in page.get("items", []) if o["name"].endswith(".tif")]
        token = page.get("nextPageToken")
        if not token:
            return items


def fetch(obj: dict, folder: Path) -> None:
    path = folder / Path(obj["name"]).name
    if path.exists() and path.stat().st_size == int(obj["size"]):
        return
    for attempt in range(4):
        try:
            with urllib.request.urlopen(obj["mediaLink"], timeout=120) as r:
                data = r.read()
        except OSError:
            if attempt == 3:
                raise
            continue
        if base64.b64encode(hashlib.md5(data).digest()).decode() == obj["md5Hash"]:
            path.write_bytes(data)
            return
    raise RuntimeError(f"checksum mismatch: {obj['name']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", default="params.yaml")
    args = ap.parse_args()
    root = Path(load_params(args.params)["detection"]["data_dir"])
    for layer in ("S1Hand", "LabelHand"):
        (root / layer).mkdir(parents=True, exist_ok=True)
        objects = list_objects(layer)
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(lambda o, d=root / layer: fetch(o, d), objects))
        print(layer, len(objects), "files")
    chips = index_chips(root)
    if len(chips) != 446:
        print(f"WARNING: expected 446 hand-labelled chips, found {len(chips)}")
    print(chips.groupby("event").size().to_string())
    record(
        sorted(root.rglob("*.tif")), "Sen1Floods11 v1.1 HandLabeled",
        "https://github.com/cloudtostreet/Sen1Floods11",
        "not stated in the repository: do not redistribute, cite Bonafilia et al. 2020",
    )


if __name__ == "__main__":
    main()
