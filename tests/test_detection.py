"""Synthetic rasters below only test the software. They are never used as evidence."""

import json

import numpy as np
import pytest
import rasterio
import torch
import yaml
from pyproj import Geod
from rasterio.transform import from_origin

from floodsahel.detection import train
from floodsahel.detection.change import flood_masks, map_flood, pixel_areas_km2, read_pair
from floodsahel.detection.data import index_chips, normalise, split_by_event
from floodsahel.detection.model import bce_dice, build_unet, confusion, otsu_water, scores

RES = 8.983152841195215e-05


def write(path, data, transform=None, crs="EPSG:4326"):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.asarray(data)
    with rasterio.open(path, "w", driver="GTiff", count=data.shape[0], height=data.shape[1],
                       width=data.shape[2], dtype=data.dtype, crs=crs,
                       transform=transform or from_origin(-12.5, 14.95, RES, RES)) as dst:
        dst.write(data)


def scene(water, seed=0):
    rng = np.random.default_rng(seed)
    vv = np.where(water, -20, -9) + rng.normal(0, 1, water.shape)
    vh = np.where(water, -27, -16) + rng.normal(0, 1, water.shape)
    return np.stack([vv, vh]).astype(np.float32)


def test_pixel_area_matches_the_ellipsoid():
    t = from_origin(-12.5, 14.95, RES, RES)
    lon, lat = [-12.5, -12.5 + 200 * RES], [14.95, 14.95 - 100 * RES]
    truth = abs(Geod(ellps="WGS84").polygon_area_perimeter(
        [lon[0], lon[1], lon[1], lon[0]], [lat[0], lat[0], lat[1], lat[1]])[0]) / 1e6
    assert pixel_areas_km2(t, (100, 200), "EPSG:4326").sum() == pytest.approx(truth, rel=1e-4)


def test_permanent_water_and_invalid_pixels_are_not_flood():
    p_before = np.array([[0.9, 0.1, 0.1, 0.1]])
    p_after = np.array([[0.9, 0.9, 0.1, 0.9]])
    ok, bad_before = np.ones((1, 4), bool), np.array([[True, True, True, False]])
    _, _, flood, _ = flood_masks(p_before, p_after, bad_before, ok, 0.5)
    assert flood.tolist() == [[False, True, False, False]]


def test_nodata_does_not_change_loss_or_metrics():
    logits = torch.randn(1, 1, 4, 4)
    target = torch.randint(0, 2, (1, 4, 4))
    target[0, 0] = -1
    other = logits.clone()
    other[0, 0, 0] = 50
    assert torch.isclose(bce_dice(logits, target), bce_dice(other, target))
    assert confusion(np.ones((4, 4)), target[0].numpy()).sum() == 12


def test_normalise_masks_nan_and_rejects_wrong_bands():
    db = np.full((2, 3, 3), -10, np.float32)
    db[1, 0, 0] = np.nan
    img, valid = normalise(db)
    assert not valid[0, 0] and valid.sum() == 8
    assert np.isfinite(img).all() and img.min() >= 0 and img.max() <= 1
    with pytest.raises(ValueError, match="2 bands"):
        normalise(np.zeros((3, 4, 4)))


def test_otsu_separates_water():
    water = np.zeros((64, 64), bool)
    water[:, :20] = True
    img, valid = normalise(scene(water))
    assert scores(confusion(otsu_water(img, valid), water.astype(int)))["iou"] > 0.95


def test_misaligned_pair_is_aligned_and_disjoint_pair_is_refused(tmp_path):
    water = np.zeros((64, 64), bool)
    data = scene(water)
    write(tmp_path / "a.tif", data)
    write(tmp_path / "b.tif", data, from_origin(-12.5 - 10 * RES, 14.95, RES, RES))
    before, after, _, overlap = read_pair(tmp_path / "b.tif", tmp_path / "a.tif")
    assert overlap == pytest.approx(54 / 64, abs=0.02)
    np.testing.assert_allclose(before[:, 5:-5, :50], data[:, 5:-5, 10:60], atol=0.2)
    write(tmp_path / "far.tif", data, from_origin(0, 0, RES, RES))
    with pytest.raises(ValueError, match="overlap"):
        read_pair(tmp_path / "far.tif", tmp_path / "a.tif")


def make_chips(root):
    rng = np.random.default_rng(1)
    for event in ("Ghana", "India", "Spain", "Bolivia"):
        for i in range(2):
            water = np.zeros((64, 64), bool)
            water[:, : int(rng.integers(10, 50))] = True
            label = water.astype(np.int16)
            label[0] = -1
            write(root / "S1Hand" / f"{event}_{i}_S1Hand.tif", scene(water, i))
            write(root / "LabelHand" / f"{event}_{i}_LabelHand.tif", label[None])


def test_splits_never_share_an_event(tmp_path):
    make_chips(tmp_path)
    parts = split_by_event(index_chips(tmp_path), ["Spain"], ["Bolivia"])
    events = {k: set(v.event) for k, v in parts.items()}
    assert events == {"train": {"Ghana", "India"}, "val": {"Spain"}, "test": {"Bolivia"}}
    with pytest.raises(ValueError):
        split_by_event(index_chips(tmp_path), ["Spain"], ["Spain"])


def test_training_resume_and_mapping_end_to_end(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    make_chips(tmp_path / "chips")
    cfg = {"seed": 0, "mlflow_uri": f"sqlite:///{tmp_path}/m.db", "detection": {
        "data_dir": "chips", "val_events": ["Spain"], "test_events": ["Bolivia"],
        "encoder": "resnet18", "encoder_weights": "none", "crop": 32, "batch_size": 2, "epochs": 1,
        "patience": 5, "lr": 1e-3, "weight_decay": 0.0, "workers": 0, "out_dir": "out",
        "metrics": "metrics.json"}}
    (tmp_path / "p.yaml").write_text(yaml.safe_dump(cfg))
    train.main(["--params", "p.yaml"])
    cfg["detection"]["epochs"] = 2
    (tmp_path / "p.yaml").write_text(yaml.safe_dump(cfg))
    report = train.main(["--params", "p.yaml", "--resume"])
    assert [h["epoch"] for h in report["history"]] == [0, 1]
    assert (tmp_path / "out/unet.safetensors").exists()

    dry, wet = np.zeros((64, 64), bool), np.zeros((64, 64), bool)
    wet[:, :30] = True
    write(tmp_path / "before.tif", scene(dry))
    write(tmp_path / "after.tif", scene(wet))
    rep = map_flood(build_unet("resnet18", None), tmp_path / "before.tif", tmp_path / "after.tif",
                    tmp_path / "map", 0.5)
    assert rep["new_flood_km2"] <= rep["analysed_km2"]
    assert json.loads((tmp_path / "map/new_flood.geojson").read_text())["type"] == "FeatureCollection"
