# -*- coding: utf-8 -*-
"""
GSIPCAS3.0 训练 / 评估（避障协议）

1) Stage1 @25%：区域 → REFUEL vs STORE
2) Stage2：驶入对应区域后，用在线前缀非停指数 → THROUGH，并统计提前量
see docs/PROTOCOL.md
"""
from __future__ import annotations

import json
import os
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from cascade import apply_online_nonstop, search_online_nonstop_thresholds
from config import PathConfig, TrainConfig, Stage2Config
from data import SpatialDataset, fit_centroids, get_zones, load_splits, make_loader, obs_prefix, spatial_features
from model import Stage1SpatialMLP


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def log(msg: str) -> None:
    print(msg, flush=True)


@torch.no_grad()
def eval_stage1(model, loader, device):
    model.eval()
    ys, preds = [], []
    for batch in loader:
        x = batch["feat"].to(device)
        y = batch["label01"].to(device)
        _, probs = model(x)
        ys.append(y.cpu().numpy())
        preds.append(probs.argmax(dim=1).cpu().numpy())
    return float(accuracy_score(np.concatenate(ys), np.concatenate(preds)))


@torch.no_grad()
def predict_stage1(model, samples, centroids, device, ratio=0.25):
    model.eval()
    feats, y3 = [], []
    for s in samples:
        feats.append(spatial_features(obs_prefix(s.xy, ratio), centroids))
        y3.append(s.label)
    x = torch.from_numpy(np.stack(feats)).to(device)
    _, probs = model(x)
    conf, pred = probs.max(dim=1)
    return pred.cpu().numpy(), conf.cpu().numpy(), np.asarray(y3)


def train_stage1(model, train_loader, val_loader, device, out_dir: Path) -> float:
    opt = torch.optim.Adam(model.parameters(), lr=TrainConfig.LR, weight_decay=TrainConfig.WEIGHT_DECAY)
    crit = nn.CrossEntropyLoss(weight=torch.tensor([TrainConfig.W_REFUEL, TrainConfig.W_STORE], device=device))
    best, patience = 0.0, 0
    for epoch in range(TrainConfig.EPOCHS):
        model.train()
        for batch in train_loader:
            x = batch["feat"].to(device)
            y = batch["label01"].to(device)
            opt.zero_grad()
            logits, _ = model(x)
            crit(logits, y).backward()
            opt.step()
        acc = eval_stage1(model, val_loader, device)
        log(f"  epoch {epoch+1}/{TrainConfig.EPOCHS} val_01_acc={acc:.4f} best={best:.4f} pat={patience}")
        if acc > best:
            best, patience = acc, 0
            torch.save(model.state_dict(), out_dir / "stage1.pth")
            torch.save(model.state_dict(), PathConfig.CHECKPOINT_DIR / "stage1.pth")
        else:
            patience += 1
            if patience >= TrainConfig.PATIENCE:
                log("  early stop")
                break
    model.load_state_dict(torch.load(out_dir / "stage1.pth", map_location=device))
    return best


def _report(y3, y_pred, p01, th, best01, acc01, metas, zones, centroids, out_dir: Path, split: str):
    acc = float(accuracy_score(y3, y_pred))
    cm = confusion_matrix(y3, y_pred, labels=[0, 1, 2])
    rep = classification_report(
        y3, y_pred, target_names=["REFUEL", "STORE", "THROUGH"], output_dict=True, zero_division=0
    )
    pred2 = y_pred == 2
    prec_through = float((y3[pred2] == 2).mean()) if pred2.any() else 0.0
    f1_through = float(f1_score(y3 == 2, pred2, zero_division=0))

    through_metas = [m for m, t in zip(metas, pred2) if t]
    lead_f = np.array([m["lead_frames"] for m in through_metas], float) if through_metas else np.array([])
    lead_s = np.array([m["lead_stay"] for m in through_metas], float) if through_metas else np.array([])
    entered = np.mean([m["entered"] for m in metas]) if metas else 0.0

    def _stat(a):
        if len(a) == 0:
            return {"mean": 0.0, "median": 0.0, "p25": 0.0, "p75": 0.0}
        return {
            "mean": float(a.mean()),
            "median": float(np.median(a)),
            "p25": float(np.percentile(a, 25)),
            "p75": float(np.percentile(a, 75)),
        }

    metrics = {
        "model": "GSIPCAS3.0",
        "protocol": "stage1@25% + online_nonstop_on_zone_entry (避障)",
        "application": "robot_obstacle_avoidance",
        "staytime_role": "online_tracker_state_prefix_proxy",
        "paper_protocol_doc": "docs/PAPER_PROTOCOL_避障与在线StayTime.md",
        "split": split,
        "stage1_val_01_acc": best01,
        "stage1_test_01_acc": acc01,
        "test_accuracy_3class": acc,
        "REFUEL.recall": float(rep["REFUEL"]["recall"]),
        "STORE.recall": float(rep["STORE"]["recall"]),
        "THROUGH.recall": float(rep["THROUGH"]["recall"]),
        "THROUGH.precision": prec_through,
        "THROUGH.f1": f1_through,
        "n_pred_through": int(pred2.sum()),
        "frac_entered_target_zone": float(entered),
        "lead_time_frames_on_pred_through": _stat(lead_f),
        "lead_time_stay_on_pred_through": _stat(lead_s),
        "confusion_matrix": cm.tolist(),
        "classification_report": rep,
        "stage2_thresholds": th,
        "centroids": {k: v.tolist() for k, v in centroids.items()},
        "zones": {k: list(v) for k, v in zones.boxes.items()},
        "test_n": int(len(y3)),
    }
    (out_dir / f"metrics_{split}.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    if split == "test":
        (PathConfig.OUTPUT_DIR / "metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    log("")
    log(f"======== GSIPCAS3.0 {split.upper()} (避障/在线非停) ========")
    log(f"[PRIMARY] Stage1 REFUEL vs STORE Acc={acc01*100:.2f}%")
    log(f"Cascade 3-class Acc={acc*100:.2f}%")
    log(
        f"  R0={rep['REFUEL']['recall']*100:.2f}%  "
        f"R1={rep['STORE']['recall']*100:.2f}%  "
        f"R2={rep['THROUGH']['recall']*100:.2f}%  "
        f"P2={prec_through*100:.2f}%  F1_2={f1_through*100:.2f}%"
    )
    if len(lead_f):
        log(
            f"  Lead-time on THROUGH preds: frames med={np.median(lead_f):.1f} "
            f"(p25={np.percentile(lead_f,25):.1f}, p75={np.percentile(lead_f,75):.1f}); "
            f"stay-rem med={np.median(lead_s):.1f}s"
        )
    if th.get("note"):
        log(f"  Stage2 note: {th['note']}")
    log(f"CM:\n{cm}")
    return metrics


def main() -> None:
    set_seed(TrainConfig.SEED)
    device = torch.device(TrainConfig.DEVICE if torch.cuda.is_available() else "cpu")
    PathConfig.CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    PathConfig.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_dir = PathConfig.RUNS_DIR / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)

    zones = get_zones()
    log("=== GSIPCAS3.0 | 避障协议：Stage1@25% + 进区在线非停 Stage2 ===")
    log("protocol doc: docs/PAPER_PROTOCOL_避障与在线StayTime.md")
    train_s, val_s, test_s = load_splits()
    log(f"n={len(train_s)}/{len(val_s)}/{len(test_s)} device={device}")

    centroids = fit_centroids(train_s)
    cent_json = json.dumps({k: v.tolist() for k, v in centroids.items()}, indent=2)
    (out_dir / "centroids.json").write_text(cent_json, encoding="utf-8")
    (PathConfig.CHECKPOINT_DIR / "centroids.json").write_text(cent_json, encoding="utf-8")

    train_loader = make_loader(SpatialDataset(train_s, centroids, stage1_only_01=True), TrainConfig.BATCH_SIZE, True)
    val_loader = make_loader(SpatialDataset(val_s, centroids, stage1_only_01=True), TrainConfig.BATCH_SIZE, False)

    model = Stage1SpatialMLP().to(device)
    reuse = os.environ.get("GSIP3_REUSE_STAGE1", "1") == "1"
    ckpt = PathConfig.CHECKPOINT_DIR / "stage1.pth"
    if reuse and ckpt.is_file():
        try:
            model.load_state_dict(torch.load(ckpt, map_location=device))
            log(f"reuse {ckpt}")
            torch.save(model.state_dict(), out_dir / "stage1.pth")
            best01 = eval_stage1(model, val_loader, device)
        except Exception as e:
            log(f"reuse failed ({e}); retraining")
            best01 = train_stage1(model, train_loader, val_loader, device, out_dir)
    else:
        best01 = train_stage1(model, train_loader, val_loader, device, out_dir)
    log(f"Stage1 val_01={best01:.4f}")

    log("search online Stage2 thresholds on val ...")
    p01_va, _, y3_va = predict_stage1(model, val_s, centroids, device)
    xy_va = [s.xy.astype(np.float32) for s in val_s]
    stay_va = [s.stay_time for s in val_s]
    th = search_online_nonstop_thresholds(y3_va, p01_va, xy_va, stay_va, zones)
    log(f"Stage2 th={th}")
    (out_dir / "stage2_thresholds.json").write_text(json.dumps(th, indent=2), encoding="utf-8")
    (PathConfig.CHECKPOINT_DIR / "stage2_thresholds.json").write_text(json.dumps(th, indent=2), encoding="utf-8")

    kw = {
        "max_stay_per_n": float(th["max_stay_per_n"]),
        "confirm_points": int(th.get("confirm_points", 1)),
        "min_points_in_zone": int(th.get("min_points_in_zone", 1)),
        "zone_mode": str(th.get("zone_mode", Stage2Config.ZONE_MODE)),
    }
    y_pred_va, metas_va = apply_online_nonstop(p01_va, xy_va, stay_va, zones, **kw)
    m01 = y3_va < 2
    acc01_va = float(accuracy_score(y3_va[m01], p01_va[m01]))
    _report(y3_va, y_pred_va, p01_va, th, best01, acc01_va, metas_va, zones, centroids, out_dir, "val")

    p01_te, _, y3_te = predict_stage1(model, test_s, centroids, device)
    xy_te = [s.xy.astype(np.float32) for s in test_s]
    stay_te = [s.stay_time for s in test_s]
    y_pred, metas = apply_online_nonstop(p01_te, xy_te, stay_te, zones, **kw)
    m01 = y3_te < 2
    acc01 = float(accuracy_score(y3_te[m01], p01_te[m01]))
    _report(y3_te, y_pred, p01_te, th, best01, acc01, metas, zones, centroids, out_dir, "test")

    np.savez_compressed(
        out_dir / "test_preds.npz",
        y3=y3_te,
        pred01=p01_te,
        pred3=y_pred,
        lead_frames=np.array([m["lead_frames"] for m in metas]),
        lead_stay=np.array([m["lead_stay"] for m in metas]),
        entry_idx=np.array([m["entry_idx"] for m in metas]),
        decision_idx=np.array([m["decision_idx"] for m in metas]),
        sn=np.array([m["sn_at_decision"] for m in metas]),
    )
    (PathConfig.RUNS_DIR / "LATEST.txt").write_text(str(out_dir), encoding="utf-8")
    log(f"saved -> {out_dir}")


if __name__ == "__main__":
    main()
