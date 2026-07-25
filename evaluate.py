# -*- coding: utf-8 -*-
from __future__ import annotations

import json

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from cascade import apply_online_nonstop
from config import PathConfig, TrainConfig
from data import get_zones, load_splits
from model import Stage1SpatialMLP
from train import predict_stage1, set_seed


def main() -> None:
    set_seed(TrainConfig.SEED)
    device = torch.device(TrainConfig.DEVICE if torch.cuda.is_available() else "cpu")
    _, _, test_s = load_splits()
    zones = get_zones()
    cent = json.loads((PathConfig.CHECKPOINT_DIR / "centroids.json").read_text(encoding="utf-8"))
    centroids = {k: np.asarray(v) for k, v in cent.items()}
    th = json.loads((PathConfig.CHECKPOINT_DIR / "stage2_thresholds.json").read_text(encoding="utf-8"))
    model = Stage1SpatialMLP().to(device)
    model.load_state_dict(torch.load(PathConfig.CHECKPOINT_DIR / "stage1.pth", map_location=device))

    pred01, _, y3 = predict_stage1(model, test_s, centroids, device)
    xy = [s.xy.astype(np.float32) for s in test_s]
    stay = [s.stay_time for s in test_s]
    y_pred, metas = apply_online_nonstop(
        pred01,
        xy,
        stay,
        zones,
        max_stay_per_n=float(th["max_stay_per_n"]),
        confirm_points=int(th.get("confirm_points", 1)),
        min_points_in_zone=int(th.get("min_points_in_zone", 1)),
        zone_mode=str(th.get("zone_mode", "stage1")),
    )
    m01 = y3 < 2
    print("[PRIMARY] Stage1 0vs1 Acc", float(accuracy_score(y3[m01], pred01[m01])))
    print(classification_report(y3, y_pred, target_names=["REFUEL", "STORE", "THROUGH"], digits=4, zero_division=0))
    print("3class Acc", float(accuracy_score(y3, y_pred)))
    print(confusion_matrix(y3, y_pred, labels=[0, 1, 2]))
    leads = [m["lead_frames"] for m, t in zip(metas, y_pred == 2) if t]
    if leads:
        print(
            "Lead frames on THROUGH preds: "
            f"med={np.median(leads):.1f} mean={np.mean(leads):.1f} "
            f"p25={np.percentile(leads,25):.1f} p75={np.percentile(leads,75):.1f}"
        )


if __name__ == "__main__":
    main()
