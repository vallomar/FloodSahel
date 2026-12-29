"""Figure: one chip per test event, chosen by a fixed rule (see `key`), with the U-Net errors."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import ListedColormap
from safetensors.torch import load_file

from floodsahel.common import load_params
from floodsahel.detection.data import index_chips, read_chip
from floodsahel.detection.model import build_unet, confusion, scores

out = Path("models/detection_cpu15")
cfg = json.loads((out / "config.json").read_text())
net = build_unet(cfg["encoder"], None)
net.load_state_dict(load_file(out / "unet.safetensors"))
net.eval()
chips = index_chips(load_params()["detection"]["data_dir"])
picks = []
for ev in ("Bolivia", "Somalia"):
    rows = []
    for r in chips[chips.event == ev].itertuples():
        img, lab = read_chip(r.s1, r.label)
        with torch.no_grad():
            p = torch.sigmoid(net(torch.tensor(img[None])))[0, 0].numpy() >= cfg["threshold"]
        s = scores(confusion(p, lab))
        rows.append((r.chip, img, lab, p, s))
        print(r.chip, "water", s["tp"] + s["fn"], "fp", s["fp"], "iou", None if s["iou"] is None else round(s["iou"], 2))
    # the chip with the most errors in Somalia, the one with the most water in Bolivia
    key = (lambda q: q[4]["fp"] + q[4]["fn"]) if ev == "Somalia" else (lambda q: q[4]["tp"] + q[4]["fn"])
    picks.append(max(rows, key=key))
cmap = ListedColormap(["#eeeeee", "#1f77b4", "#d62728", "#ff9f1c", "#777777"])
fig, ax = plt.subplots(2, 3, figsize=(12, 8.4))
for a, (chip, img, lab, p, s) in zip(ax, picks, strict=True):
    err = np.select([lab == -1, p & (lab == 1), p & (lab == 0), ~p & (lab == 1)], [4, 1, 2, 3], 0)
    a[0].imshow(img[1], cmap="gray")
    a[0].set_title(f"{chip}: radar, VH")
    a[1].imshow(np.where(lab == -1, 4, lab), cmap=cmap, vmin=0, vmax=4)
    a[1].set_title("Reference (blue = water, grey = no data)")
    a[2].imshow(err, cmap=cmap, vmin=0, vmax=4)
    a[2].set_title(f"IoU {s['iou']:.2f}: red = false water, orange = missed")
    for b in a:
        b.axis("off")
fig.tight_layout()
fig.savefig("reports/figures/detection_test_examples.png", dpi=90)
