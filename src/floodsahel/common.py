"""Helpers shared by both model families: config, seeds, checksums, provenance."""

from __future__ import annotations

import csv
import hashlib
import json
import random
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
import yaml

MANIFEST = Path("data/manifests/manifest.csv")
MANIFEST_FIELDS = [
    "source_name", "source_url", "license", "download_date", "file_path", "bytes", "sha256",
]


def load_params(path: str | Path = "params.yaml") -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def record(files: list[Path], name: str, url: str, licence: str, manifest: Path = MANIFEST) -> None:
    """Add or refresh the provenance rows of downloaded files."""
    rows: dict[str, dict] = {}
    if manifest.exists():
        with open(manifest, newline="", encoding="utf-8") as fh:
            rows = {r["file_path"]: r for r in csv.DictReader(fh)}
    now = datetime.now(UTC).strftime("%Y-%m-%d")
    for f in files:
        rows[f.as_posix()] = {
            "source_name": name, "source_url": url, "license": licence, "download_date": now,
            "file_path": f.as_posix(), "bytes": f.stat().st_size, "sha256": sha256(f),
        }
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows[k] for k in sorted(rows))


def write_json(path: str | Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def git_commit() -> str:
    out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    return out.stdout.strip() or "unknown"
