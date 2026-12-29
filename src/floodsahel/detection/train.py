"""Train the U-Net and evaluate it, with the Otsu baseline, on held-out flood events.

    python -m floodsahel.detection.train
    python -m floodsahel.detection.train --resume      # after a Colab disconnection
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import mlflow
import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader

from floodsahel.common import git_commit, load_params, seed_everything, write_json
from floodsahel.detection.data import ChipDataset, index_chips, split_by_event
from floodsahel.detection.model import bce_dice, build_unet, confusion, otsu_water, scores


@torch.no_grad()
def predict_probs(model, x: torch.Tensor) -> np.ndarray:
    return torch.sigmoid(model(x)).squeeze(1).float().cpu().numpy()


def evaluate(model, loader, device, threshold: float) -> dict:
    """Pixel metrics for the U-Net and the baseline: overall and per event."""
    model.eval()
    unet, otsu = {}, {}
    for x, y, events in loader:
        probs = predict_probs(model, x.to(device))
        for i, ev in enumerate(events):
            target = y[i].numpy()
            valid = target != -1
            base = otsu_water(x[i].numpy(), valid)
            unet[ev] = unet.get(ev, 0) + confusion(probs[i] >= threshold, target)
            otsu[ev] = otsu.get(ev, 0) + confusion(base, target)
    return {
        name: {"all": scores(sum(cms.values())), "per_event": {e: scores(c) for e, c in cms.items()}}
        for name, cms in (("unet", unet), ("otsu_baseline", otsu))
    }


def best_threshold(model, loader, device) -> float:
    """Threshold with the best validation F1. The test events are never used here."""
    grid = np.round(np.arange(0.2, 0.81, 0.05), 2)
    cms = np.zeros((len(grid), 4), dtype=np.int64)
    model.eval()
    for x, y, _ in loader:
        probs, target = predict_probs(model, x.to(device)), y.numpy()
        for k, t in enumerate(grid):
            cms[k] += confusion(probs >= t, target)
    return float(grid[int(np.argmax([scores(c)["f1"] or 0 for c in cms]))])


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", default="params.yaml")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args(argv)
    params = load_params(args.params)
    cfg = params["detection"]
    seed_everything(params["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)

    splits = split_by_event(index_chips(cfg["data_dir"]), cfg["val_events"], cfg["test_events"])
    sizes = {k: len(v) for k, v in splits.items()}
    print("chips:", sizes)
    train = DataLoader(
        ChipDataset(splits["train"], crop=cfg["crop"], augment=True), cfg["batch_size"],
        shuffle=True, num_workers=cfg["workers"], drop_last=len(splits["train"]) > cfg["batch_size"],
    )
    val = DataLoader(ChipDataset(splits["val"]), 4, num_workers=cfg["workers"])
    test = DataLoader(ChipDataset(splits["test"]), 4, num_workers=cfg["workers"])

    model = build_unet(cfg["encoder"], cfg["encoder_weights"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", patience=3, factor=0.5)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")

    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    best_file, last_file = out / "unet.safetensors", out / "last.pt"
    start, best, bad, history = 0, -1.0, 0, []
    if args.resume and last_file.exists():
        ck = torch.load(last_file, map_location=device, weights_only=True)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start, best, bad, history = ck["epoch"] + 1, ck["best"], ck["bad"], ck["history"]
        print("resuming at epoch", start)

    mlflow.set_tracking_uri(params["mlflow_uri"])
    mlflow.set_experiment("FloodSahel-Detection")
    with mlflow.start_run():
        mlflow.log_params({**cfg, "seed": params["seed"], "device": device,
                           "git_commit": git_commit(), **{f"n_{k}": v for k, v in sizes.items()}})
        t0 = time.time()
        for epoch in range(start, cfg["epochs"]):
            if bad >= cfg["patience"]:
                break
            model.train()
            losses = []
            for x, y, _ in train:
                x, y = x.to(device), y.to(device)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device, enabled=device == "cuda"):
                    loss = bce_dice(model(x), y)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                losses.append(loss.item())
            val_iou = evaluate(model, val, device, 0.5)["unet"]["all"]["iou"] or 0.0
            sched.step(val_iou)
            row = {"train_loss": float(np.mean(losses)), "val_iou": val_iou}
            history.append({"epoch": epoch, **row})
            mlflow.log_metrics(row, step=epoch)
            print(f"epoch {epoch:3d}  loss {row['train_loss']:.4f}  val IoU {val_iou:.4f}")
            if val_iou > best:
                best, bad = val_iou, 0
                save_file(model.state_dict(), best_file)
            else:
                bad += 1
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": epoch,
                        "sched": sched.state_dict(), "best": best, "bad": bad,
                        "history": history}, last_file)

        model.load_state_dict(load_file(best_file, device=device))
        threshold = best_threshold(model, val, device)
        report = {
            "threshold": threshold, "chips": sizes, "train_seconds": round(time.time() - t0, 1),
            "split": {"val": cfg["val_events"], "test": cfg["test_events"]},
            "validation": evaluate(model, val, device, threshold),
            "test": evaluate(model, test, device, threshold), "history": history,
        }
        write_json(cfg["metrics"], report)
        write_json(out / "config.json", {
            "encoder": cfg["encoder"], "threshold": threshold, "bands": ["VV", "VH"], "units": "dB",
            "db_min": [-30, -35], "db_max": [5, 0], "git_commit": git_commit()})
        for name in ("unet", "otsu_baseline"):
            res = report["test"][name]["all"]
            mlflow.log_metrics({f"test_{name}_{k}": res[k] for k in ("iou", "f1", "precision", "recall")
                                if res[k] is not None})
        for f in (cfg["metrics"], best_file, out / "config.json"):
            mlflow.log_artifact(str(f))
    print("TEST U-Net:", report["test"]["unet"]["all"])
    print("TEST Otsu :", report["test"]["otsu_baseline"]["all"])
    return report


if __name__ == "__main__":
    main()
