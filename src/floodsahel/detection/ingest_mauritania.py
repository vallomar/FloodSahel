"""Fetch matching pre-flood and flood Sentinel-1 scenes over a Mauritanian town.

Uses Earth Engine COPERNICUS/S1_GRD because Sen1Floods11 was built from the same
product (dB, no radiometric terrain correction). Mixing in RTC data would shift the
input distribution of the model.

    earthengine authenticate
    EE_PROJECT=my-project python -m floodsahel.detection.ingest_mauritania \
        --lat 14.90 --lon -12.45 --name gouraye-2024 \
        --before 2024-05-01 2024-06-15 --after 2024-10-14 2024-10-31
"""

from __future__ import annotations

import argparse
import json
import os
import urllib.request
from pathlib import Path

from floodsahel.common import record


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lat", type=float, required=True)
    ap.add_argument("--lon", type=float, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--before", nargs=2, required=True, metavar=("START", "END"))
    ap.add_argument("--after", nargs=2, required=True, metavar=("START", "END"))
    ap.add_argument("--half", type=float, default=0.07, help="half size of the box, in degrees")
    ap.add_argument("--out", default="data/raw/mauritania")
    args = ap.parse_args()

    import ee

    ee.Initialize(project=os.environ["EE_PROJECT"])
    box = ee.Geometry.Rectangle([args.lon - args.half, args.lat - args.half,
                                 args.lon + args.half, args.lat + args.half])

    def scenes(period, orbit=None, direction=None):
        col = (ee.ImageCollection("COPERNICUS/S1_GRD").filterDate(*period)
               .filter(ee.Filter.contains(".geo", box))
               .filter(ee.Filter.eq("instrumentMode", "IW"))
               .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
               .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH")))
        if orbit is not None:
            col = (col.filter(ee.Filter.eq("relativeOrbitNumber_start", orbit))
                   .filter(ee.Filter.eq("orbitProperties_pass", direction)))
        return col.sort("system:time_start")

    def describe(image):
        info = image.toDictionary(["relativeOrbitNumber_start", "orbitProperties_pass"]).getInfo()
        info["scene"] = image.get("system:index").getInfo()
        info["acquired"] = ee.Date(image.get("system:time_start")).format().getInfo()
        return info

    # Earliest flood scene that also has a pre-flood scene on the same orbit track.
    after_col = scenes(args.after)
    n = after_col.size().getInfo()
    after_list = after_col.toList(n)
    for i in range(n):
        after = ee.Image(after_list.get(i))
        meta_after = describe(after)
        before_col = scenes(args.before, meta_after["relativeOrbitNumber_start"],
                            meta_after["orbitProperties_pass"])
        if before_col.size().getInfo():
            break
    else:
        raise SystemExit(f"No before/after pair on the same orbit ({n} scenes in the flood window).")
    before = ee.Image(before_col.sort("system:time_start", False).first())
    metas = {"before": describe(before), "after": meta_after}

    out = Path(args.out) / args.name
    out.mkdir(parents=True, exist_ok=True)
    files = []
    for key, image in (("before", before), ("after", after)):
        url = image.select(["VV", "VH"]).toFloat().getDownloadURL(
            {"region": box, "scale": 10, "crs": "EPSG:4326", "format": "GEO_TIFF"})
        urllib.request.urlretrieve(url, out / f"{key}.tif")
        files.append(out / f"{key}.tif")
    (out / "scenes.json").write_text(json.dumps(metas, indent=2), encoding="utf-8")
    record(files, "Copernicus Sentinel-1 GRD via Earth Engine",
           "https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S1_GRD",
           "Copernicus Sentinel data legal notice")
    print(json.dumps(metas, indent=2))


if __name__ == "__main__":
    main()
