"""Compare simple baselines, XGBoost and LSTM; the validation set picks the winner.

Baselines: persistence (how close today's value is to the threshold), trend (today's
rise continues, river only) and climatology. A trained model becomes champion only if
it beats the best baseline by MIN_GAIN on validation; otherwise the baseline is kept.

Scores are reported on all days and on "onset" days (hazard not yet active at issue
time). Onset is the useful case: when a river is already high, saying it stays high is
easy and persistence looks excellent.
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from safetensors.torch import save_file
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from torch import nn

from floodsahel.common import git_commit, load_params, seed_everything, write_json
from floodsahel.forecasting.features import FEATURES


BASELINES = ("persistence", "trend", "climatology")
MIN_GAIN = 1.10  # relative gain in validation onset PR-AUC


class HazardLSTM(nn.Module):
    """LSTM whose three outputs are always ordered: p(24h) <= p(48h) <= p(72h).

    The head predicts q_k = P(first exceedance on day k | none before) and
    p(h) = 1 - (1 - q_1) ... (1 - q_h), which can only grow with h.
    """

    def __init__(self, n_features: int, hidden: int, dropout: float, horizons: int = 3):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 32), nn.ReLU(),
                                  nn.Linear(32, horizons))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.head(self.lstm(x)[0][:, -1])
        log_none = torch.cumsum(nn.functional.logsigmoid(-logits), dim=1)
        return -torch.expm1(log_none)


def sequences(df: pd.DataFrame, cols: list[str], length: int, mean: pd.Series, std: pd.Series):
    """Window of `length` days ending at each row; missing values become 0 (= the mean)."""
    xs, ids = [], []
    for _, g in df.groupby("location_id", sort=False):
        g = g.sort_values("date")
        z = ((g[cols] - mean) / std).fillna(0).to_numpy(np.float32)
        win = np.lib.stride_tricks.sliding_window_view(z, length, axis=0).transpose(0, 2, 1)
        xs.append(win)
        ids.append(g.index.to_numpy()[length - 1:])
    return np.concatenate(xs), np.concatenate(ids)


def fit_lstm(x, y, xv, yv, cfg) -> HazardLSTM:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = HazardLSTM(x.shape[2], cfg["hidden"], cfg["dropout"], y.shape[1]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    x, y = torch.tensor(x), torch.tensor(y)
    best, bad, state = np.inf, 0, copy.deepcopy(model.state_dict())
    for epoch in range(cfg["epochs"]):
        model.train()
        for idx in torch.randperm(len(x)).split(cfg["batch_size"]):
            opt.zero_grad()
            # Plain BCE (no class weights) keeps the probabilities calibrated.
            p = model(x[idx].to(device)).clamp(1e-6, 1 - 1e-6)
            loss = nn.functional.binary_cross_entropy(p, y[idx].to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        pv = np.clip(run_lstm(model, xv), 1e-6, 1 - 1e-6)
        val = float(-(yv * np.log(pv) + (1 - yv) * np.log(1 - pv)).mean())
        mlflow.log_metric("lstm_val_logloss", val, step=epoch)
        if val < best - 1e-5:
            best, bad, state = val, 0, copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    model.load_state_dict(state)
    return model


@torch.no_grad()
def run_lstm(model, x, batch: int = 2048) -> np.ndarray:
    model.eval()
    device = next(model.parameters()).device
    return np.concatenate([model(torch.tensor(b).to(device)).cpu().numpy()
                           for b in np.array_split(x, max(1, len(x) // batch))])


def climatology(train: pd.DataFrame, rows: pd.DataFrame, targets: list[str]) -> np.ndarray:
    """Training frequency of the target at that place within 15 days of that date."""
    out = np.zeros((len(rows), len(targets)))
    doy_rows = rows.date.dt.dayofyear.to_numpy()
    for loc, g in train.groupby("location_id"):
        sel = (rows.location_id == loc).to_numpy()
        doy = g.date.dt.dayofyear.to_numpy()
        table = np.zeros((367, len(targets)))
        for d in range(1, 367):
            gap = np.abs(doy - d)
            table[d] = g[targets].to_numpy()[np.minimum(gap, 365 - gap) <= 15].mean(axis=0)
        out[sel] = table[doy_rows[sel]]
    return out


def best_f1_threshold(y, p) -> float:
    grid = np.unique(np.quantile(p, np.linspace(0.5, 0.999, 100)))
    f1 = [2 * (y * (p >= t)).sum() / max(y.sum() + (p >= t).sum(), 1) for t in grid]
    return float(grid[int(np.argmax(f1))])


def score(y: np.ndarray, p: np.ndarray, threshold: float, is_prob: bool = True) -> dict:
    alarm = p >= threshold
    tp, fp, fn = (alarm & (y == 1)).sum(), (alarm & (y == 0)).sum(), (~alarm & (y == 1)).sum()
    both = 0 < y.sum() < len(y)
    return {
        "n": int(len(y)), "positives": int(y.sum()),
        "pr_auc": float(average_precision_score(y, p)) if both else None,
        "roc_auc": float(roc_auc_score(y, p)) if both else None,
        "brier": float(brier_score_loss(y, np.clip(p, 0, 1))) if len(y) and is_prob else None,
        "precision": float(tp / (tp + fp)) if tp + fp else None,
        "recall": float(tp / (tp + fn)) if tp + fn else None,
        "f1": float(2 * tp / (2 * tp + fp + fn)) if tp + fp + fn else None,
        "false_alarm_ratio": float(fp / (tp + fp)) if tp + fp else None,
        "missed_event_rate": float(fn / (tp + fn)) if tp + fn else None,
    }


def episodes(rows: pd.DataFrame, p72: np.ndarray, threshold: float) -> dict:
    """Share of hazard episodes announced 1 to 3 days before they start, and the lead time."""
    leads, total = [], 0
    for _, g in rows.assign(alarm=p72 >= threshold).groupby("location_id"):
        g = g.set_index("date").sort_index()
        starts = g.index[(g.active == 1) & (g.active.shift(1) == 0)]
        for s in starts:
            total += 1
            lead = [k for k in (1, 2, 3) if g.alarm.get(s - pd.Timedelta(days=k), False)]
            if lead:
                leads.append(max(lead))
    return {"episodes": total, "detected": len(leads),
            "detection_rate": len(leads) / total if total else None,
            "mean_lead_days": float(np.mean(leads)) if leads else None}


def pr_auc_interval(y, p, years, n: int = 300, seed: int = 0) -> list[float] | None:
    """90 % bootstrap interval, resampling whole years because days are not independent."""
    rng, uniq, vals = np.random.default_rng(seed), np.unique(years), []
    where = {u: np.flatnonzero(years == u) for u in uniq}
    for _ in range(n):
        idx = np.concatenate([where[u] for u in rng.choice(uniq, len(uniq))])
        if 0 < y[idx].sum() < len(idx):
            vals.append(average_precision_score(y[idx], p[idx]))
    return [float(v) for v in np.quantile(vals, [0.05, 0.95])] if vals else None


def pick_champion(selection: dict[str, float]) -> str:
    base = max((m for m in selection if m in BASELINES), key=selection.get)
    model = max((m for m in selection if m not in BASELINES), key=selection.get)
    return model if selection[model] >= MIN_GAIN * selection[base] else base


def run_hazard(df: pd.DataFrame, hazard: str, cfg: dict, seed: int, out: Path) -> dict:
    cols = FEATURES[hazard]
    targets = [f"y_{24 * h}h" for h in cfg["horizons"]]
    df = df[df.hazard == hazard].reset_index(drop=True)
    train_rows = df[df.split == "train"]
    mean, std = train_rows[cols].mean(), train_rows[cols].std().replace(0, 1).fillna(1)

    x, ids = sequences(df, cols, cfg["sequence"], mean, std)
    rows = df.loc[ids].reset_index(drop=True)
    known = rows[[*targets, "active"]].notna().all(axis=1).to_numpy()
    part = {s: np.flatnonzero(known & (rows.split == s).to_numpy()) for s in ("train", "val", "test")}
    y = rows[targets].to_numpy(np.float32)
    if min(y[part[s]].sum() for s in part) == 0:
        raise ValueError(f"{hazard}: a split has no positive day; metrics would be meaningless")

    preds = {
        "persistence": np.repeat(rows.level.fillna(0).to_numpy()[:, None], len(targets), axis=1),
        "climatology": climatology(rows.iloc[part["train"]], rows, targets),
    }
    if "level_change_1d" in cols:
        rise = rows.level_change_1d.fillna(0).clip(lower=0).to_numpy()[:, None]
        preds["trend"] = preds["persistence"] + rise * np.array(cfg["horizons"])
    boosters, columns = [], []
    flat = rows[cols]
    for k in range(len(targets)):
        clf = xgb.XGBClassifier(n_estimators=600, max_depth=4, learning_rate=0.03, subsample=0.8,
                                colsample_bytree=0.8, eval_metric="logloss",
                                early_stopping_rounds=40, random_state=seed)
        clf.fit(flat.iloc[part["train"]], y[part["train"], k],
                eval_set=[(flat.iloc[part["val"]], y[part["val"], k])], verbose=False)
        boosters.append(clf)
        columns.append(clf.predict_proba(flat)[:, 1])
    # Separate boosters can disagree on the order, so enforce p24 <= p48 <= p72.
    preds["xgboost"] = np.maximum.accumulate(np.stack(columns, axis=1), axis=1)
    lstm = fit_lstm(x[part["train"]], y[part["train"]], x[part["val"]], y[part["val"]], cfg)
    preds["lstm"] = run_lstm(lstm, x)

    onset = (rows.active == 0).to_numpy()
    vi, ti = part["val"], part["test"]
    report, selection = {}, {}
    for name, p in preds.items():
        res = {}
        is_prob = name not in ("persistence", "trend")  # those two are scores, not probabilities
        for k, t in enumerate(targets):
            vo, to = vi[onset[vi]], ti[onset[ti]]
            cut = best_f1_threshold(y[vo, k], p[vo, k])
            res[t] = {
                "threshold": cut, "val_onset": score(y[vo, k], p[vo, k], cut, is_prob),
                "test_all": score(y[ti, k], p[ti, k], cut, is_prob),
                "test_onset": score(y[to, k], p[to, k], cut, is_prob),
                "test_onset_pr_auc_90ci": pr_auc_interval(
                    y[to, k], p[to, k], rows.date.dt.year.to_numpy()[to]),
            }
        res["episodes"] = episodes(rows.iloc[ti], p[ti, -1], res[targets[-1]]["threshold"])
        report[name] = res
        selection[name] = float(np.mean([res[t]["val_onset"]["pr_auc"] or 0 for t in targets]))
    champion = pick_champion(selection)

    out.mkdir(parents=True, exist_ok=True)
    save_file(lstm.state_dict(), out / f"{hazard}_lstm.safetensors")
    for t, b in zip(targets, boosters, strict=True):
        b.save_model(out / f"{hazard}_xgb_{t}.json")
    write_json(out / f"{hazard}_config.json", {
        "champion": champion, "features": cols, "sequence": cfg["sequence"], "hidden": cfg["hidden"],
        "mean": mean.to_dict(), "std": std.to_dict(), "output": "hazard proxy, not a flood probability",
        "git_commit": git_commit()})
    return {"champion": champion, "validation_onset_pr_auc": selection,
            "days": {k: int(len(v)) for k, v in part.items()}, "models": report}


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", default="params.yaml")
    args = ap.parse_args(argv)
    params = load_params(args.params)
    cfg = params["forecasting"]
    df = pd.read_parquet(cfg["dataset"])
    mlflow.set_tracking_uri(params["mlflow_uri"])
    mlflow.set_experiment("FloodSahel-Forecasting")
    report = {}
    for hazard in ("river", "rain"):
        seed_everything(params["seed"])
        with mlflow.start_run(run_name=hazard):
            mlflow.log_params({**cfg, "hazard": hazard, "git_commit": git_commit()})
            res = run_hazard(df, hazard, cfg, params["seed"], Path(cfg["out_dir"]))
            for name, m in res["models"].items():
                for t, v in m.items():
                    if t != "episodes" and v["test_onset"]["pr_auc"] is not None:
                        mlflow.log_metric(f"{name}_{t}_test_onset_pr_auc", v["test_onset"]["pr_auc"])
            mlflow.set_tag("champion", res["champion"])
            report[hazard] = res
            print(hazard, "champion:", res["champion"], res["validation_onset_pr_auc"])
    write_json(cfg["metrics"], report)
    return report


if __name__ == "__main__":
    main()
