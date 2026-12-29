"""Before/after flood mapping: align, predict water twice, subtract, measure, export."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import rasterio
import torch
from pyproj import Transformer
from rasterio.features import shapes
from rasterio.warp import Resampling, reproject, transform_geom

from floodsahel.detection.data import normalise

EQUAL_AREA = "EPSG:6933"  # global equal-area grid, metres


def pixel_areas_km2(transform, shape: tuple[int, int], crs) -> np.ndarray:
    """True ground area of every pixel, from its four corners in an equal-area CRS."""
    h, w = shape
    cols, rows = np.meshgrid(np.arange(w + 1), np.arange(h + 1))
    x = transform.a * cols + transform.b * rows + transform.c
    y = transform.d * cols + transform.e * rows + transform.f
    x, y = Transformer.from_crs(crs, EQUAL_AREA, always_xy=True).transform(x, y)
    d1x, d1y = x[1:, 1:] - x[:-1, :-1], y[1:, 1:] - y[:-1, :-1]
    d2x, d2y = x[1:, :-1] - x[:-1, 1:], y[1:, :-1] - y[:-1, 1:]
    return np.abs(d1x * d2y - d1y * d2x) / 2 / 1e6


def read_pair(before: str | Path, after: str | Path, min_overlap: float = 0.5):
    """Read both scenes in dB, with `before` resampled onto the grid of `after`."""
    with rasterio.open(after) as a, rasterio.open(before) as b:
        for src in (a, b):
            if src.count != 2:
                raise ValueError(f"{src.name}: expected 2 bands (VV, VH), found {src.count}")
            if src.crs is None:
                raise ValueError(f"{src.name}: no coordinate reference system")
        img_a = a.read(masked=True).astype(np.float32).filled(np.nan)
        src_b = b.read(masked=True).astype(np.float32).filled(np.nan)
        img_b = np.full_like(img_a, np.nan)
        reproject(src_b, img_b, src_transform=b.transform, src_crs=b.crs, src_nodata=np.nan,
                  dst_transform=a.transform, dst_crs=a.crs, dst_nodata=np.nan,
                  resampling=Resampling.bilinear)
        grid = {"transform": a.transform, "crs": a.crs, "height": a.height, "width": a.width}
    overlap = float((np.isfinite(img_a).all(0) & np.isfinite(img_b).all(0)).mean())
    if overlap < min_overlap:
        raise ValueError(f"valid overlap is {overlap:.0%}, below the required {min_overlap:.0%}")
    return img_b, img_a, grid, overlap


@torch.no_grad()
def water_probability(model, db: np.ndarray, tile: int = 512, device: str = "cpu"):
    """Tile a scene of any size, predict, and return probabilities and the valid mask."""
    img, valid = normalise(db)
    h, w = valid.shape
    padded = np.pad(img, ((0, 0), (0, -h % tile), (0, -w % tile)), mode="reflect" if min(h, w) >= tile
                    else "edge")
    out = np.zeros(padded.shape[1:], dtype=np.float32)
    model.eval()
    for r in range(0, padded.shape[1], tile):
        for c in range(0, padded.shape[2], tile):
            x = torch.from_numpy(padded[None, :, r:r + tile, c:c + tile].copy()).to(device)
            out[r:r + tile, c:c + tile] = torch.sigmoid(model(x))[0, 0].float().cpu().numpy()
    return out[:h, :w], valid


def flood_masks(p_before, p_after, valid_before, valid_after, threshold: float):
    """New water only: water after AND NOT water before, where both scenes are valid."""
    valid = valid_before & valid_after
    before, after = (p_before >= threshold) & valid, (p_after >= threshold) & valid
    return before, after, after & ~before, valid


def map_flood(model, before, after, out_dir, threshold: float, meta: dict | None = None,
              device: str = "cpu") -> dict:
    img_b, img_a, grid, overlap = read_pair(before, after)
    p_b, v_b = water_probability(model, img_b, device=device)
    p_a, v_a = water_probability(model, img_a, device=device)
    w_b, w_a, flood, valid = flood_masks(p_b, p_a, v_b, v_a, threshold)
    area = pixel_areas_km2(grid["transform"], flood.shape, grid["crs"])

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    prob = np.where(valid, p_a, np.nan).astype(np.float32)
    with rasterio.open(out / "water_probability.tif", "w", driver="GTiff", count=1, dtype="float32",
                       nodata=np.nan, compress="deflate", **grid) as dst:
        dst.write(prob, 1)
    for name, mask in (("water_before", w_b), ("water_after", w_a), ("new_flood", flood)):
        with rasterio.open(out / f"{name}.tif", "w", driver="GTiff", count=1, dtype="uint8",
                           nodata=255, compress="deflate", **grid) as dst:
            dst.write(np.where(valid, mask, 255).astype(np.uint8), 1)
    features = [
        {"type": "Feature", "properties": {"class": "new_flood"},
         "geometry": transform_geom(grid["crs"], "EPSG:4326", geom)}
        for geom, _ in shapes(flood.astype(np.uint8), mask=flood, transform=grid["transform"])
    ]
    (out / "new_flood.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "features": features}), encoding="utf-8")

    valid_km2 = float(area[valid].sum())
    report = {
        "analysed_km2": valid_km2, "new_flood_km2": float(area[flood].sum()),
        "water_before_km2": float(area[w_b].sum()), "water_after_km2": float(area[w_a].sum()),
        "new_flood_percent": 100 * float(area[flood].sum()) / valid_km2,
        "valid_overlap": overlap, "threshold": threshold, **(meta or {}),
        "limitations": "Radar cannot see water under dense vegetation or between buildings, and "
                       "smooth dry sand can look like water.",
    }
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
