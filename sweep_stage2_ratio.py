# -*- coding: utf-8 -*-
"""Sweep Stage2 observation ratio for StayTime-proxy."""
from __future__ import annotations

import json

import numpy as np
import torch
from sklearn.metrics import accuracy_score

from cascade import apply_stage2, build_stage2_matrix, search_stage2_threshold, train_stage2_through_clf
from config import PathConfig
from data import get_zones, load_splits, obs_prefix
from model import Stage1SpatialMLP
from train import predict_stage1, set_seed


def main() -> None:
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train, val, test = load_splits()
    z = get_zones()
    cent = {
        k: np.asarray(v)
        for k, v in json.loads((PathConfig.CHECKPOINT_DIR / "centroids.json").read_text(encoding="utf-8")).items()
    }
    model = Stage1SpatialMLP().to(device)
    model.load_state_dict(torch.load(PathConfig.CHECKPOINT_DIR / "stage1.pth", map_location=device))

    def pack(samples, ratio_s2):
        p01, conf, y3, _ = predict_stage1(model, samples, cent, device, ratio=0.25)
        xy_s2 = [obs_prefix(s.xy, ratio_s2).astype(np.float32) for s in samples]
        X = build_stage2_matrix(xy_s2, p01, conf, z)
        return p01, y3, X

    for r2 in (0.25, 0.40, 0.50, 0.75, 1.0):
        p_tr, y_tr, X_tr = pack(train, r2)
        clf = train_stage2_through_clf(X_tr, y_tr, C=0.5)
        p_va, y_va, X_va = pack(val, r2)
        th = search_stage2_threshold(clf, X_va, y_va, p_va, fuel_protect=True, min_r0=0.97, min_r1=0.92)
        p_te, y_te, X_te = pack(test, r2)
        pred_te, _ = apply_stage2(clf, X_te, p_te, th)
        acc = accuracy_score(y_te, pred_te)
        r0 = float((pred_te[y_te == 0] == 0).mean())
        r1 = float((pred_te[y_te == 1] == 1).mean())
        r2r = float((pred_te[y_te == 2] == 2).mean())
        n2 = int((pred_te == 2).sum())
        p2 = float((y_te[pred_te == 2] == 2).mean()) if n2 else 0.0
        note = th.get("note", "")
        print(
            f"r2={r2:.2f} thr={th['threshold']:.2f} fe={th['fuel_extra']:.2f} "
            f"acc={acc:.3f} R0={r0:.3f} R1={r1:.3f} R2={r2r:.3f} P2={p2:.3f} n2={n2} {note}"
        )


if __name__ == "__main__":
    main()
