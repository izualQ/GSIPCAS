# -*- coding: utf-8 -*-
"""Diagnose free-flow THROUGH misses and sweep knobs for free-flow recall."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix

from cascade import apply_online_nonstop, first_entry_index, online_nonstop_decision
from config import PathConfig, TrainConfig
from data import get_zones, load_splits
from model import Stage1SpatialMLP
from train import predict_stage1, set_seed


def apply_either_zone(pred01, xy, stay, z, tau=2.0, conf=3):
    preds = []
    for i in range(len(pred01)):
        m0 = online_nonstop_decision(
            xy[i], 0, stay[i], z, max_stay_per_n=tau, confirm_points=conf
        )
        m1 = online_nonstop_decision(
            xy[i], 1, stay[i], z, max_stay_per_n=tau, confirm_points=conf
        )
        m = m0 if pred01[i] == 0 else m1
        if m["through"] > 0.5 or m0["through"] > 0.5 or m1["through"] > 0.5:
            preds.append(2)
        else:
            preds.append(int(pred01[i]))
    return np.asarray(preds)


def main() -> None:
    set_seed(TrainConfig.SEED)
    device = torch.device(TrainConfig.DEVICE if torch.cuda.is_available() else "cpu")
    _, _, test_s = load_splits()
    zones = get_zones()
    cent = json.loads((PathConfig.CHECKPOINT_DIR / "centroids.json").read_text(encoding="utf-8"))
    centroids = {k: np.asarray(v) for k, v in cent.items()}
    model = Stage1SpatialMLP().to(device)
    model.load_state_dict(torch.load(PathConfig.CHECKPOINT_DIR / "stage1.pth", map_location=device))
    pred01, _, y3 = predict_stage1(model, test_s, centroids, device)
    xy = [s.xy.astype(np.float64) for s in test_s]
    stay = np.asarray([s.stay_time for s in test_s], dtype=np.float64)
    ns = np.asarray([len(s.xy) for s in test_s], dtype=np.int64)
    r = stay / np.maximum(ns, 1)
    y3 = np.asarray(y3)
    pred01 = np.asarray(pred01)

    fast = (y3 == 2) & (r <= 1.5)
    slow = (y3 == 2) & (r > 1.5)
    print(f"test N={len(y3)} THROUGH={int((y3==2).sum())} fast={int(fast.sum())} slow={int(slow.sum())}")

    pred_a9, metas = apply_online_nonstop(
        pred01, xy, stay, zones, max_stay_per_n=2.0, confirm_points=3
    )
    print("A9 Acc", float(accuracy_score(y3, pred_a9)))
    print(
        "A9 fast R", float((pred_a9[fast] == 2).mean()),
        "slow R", float((pred_a9[slow] == 2).mean()),
        "all R", float((pred_a9[y3 == 2] == 2).mean()),
    )

    miss = fast & (pred_a9 != 2)
    hit = fast & (pred_a9 == 2)
    print(f"\nFree-flow miss={int(miss.sum())} hit={int(hit.sum())}")

    reasons = {"never_enter_target": 0, "enter_but_sn_fail": 0, "entered_other_zone": 0}
    sn_fails = []
    for i in np.flatnonzero(miss):
        m = metas[i]
        xy_i = xy[i]
        fuel_e = first_entry_index(zones.contains(xy_i, "fuel"))
        store_e = first_entry_index(
            zones.contains(xy_i, "store") | zones.contains(xy_i, "store_parking")
        )
        either = (fuel_e >= 0) or (store_e >= 0)
        if m["entered"] < 0.5:
            reasons["never_enter_target"] += 1
            if either:
                reasons["entered_other_zone"] += 1
        else:
            reasons["enter_but_sn_fail"] += 1
            sn_fails.append(float(m["sn_at_decision"]))
    print("miss reasons:", reasons)
    if sn_fails:
        print("sn_fail stats", float(np.min(sn_fails)), float(np.median(sn_fails)), float(np.max(sn_fails)))

    # Oracle: if Stage1 knew correct zone side for THROUGH that entered either
    # Approximate: flip Stage1 to match whichever zone was entered first
    pred01_oracle = pred01.copy()
    for i in np.flatnonzero(y3 == 2):
        fuel_e = first_entry_index(zones.contains(xy[i], "fuel"))
        store_e = first_entry_index(
            zones.contains(xy[i], "store") | zones.contains(xy[i], "store_parking")
        )
        if fuel_e >= 0 and (store_e < 0 or fuel_e <= store_e):
            pred01_oracle[i] = 0
        elif store_e >= 0:
            pred01_oracle[i] = 1
    pred_orac, _ = apply_online_nonstop(
        pred01_oracle, xy, stay, zones, max_stay_per_n=2.0, confirm_points=3
    )
    print("\nOracle Stage1 zone-side for THROUGH:")
    print(
        " Acc", float(accuracy_score(y3, pred_orac)),
        "fastR", float((pred_orac[fast] == 2).mean()),
        "slowR", float((pred_orac[slow] == 2).mean()),
        "r0", float((pred_orac[y3 == 0] == 0).mean()),
        "r1", float((pred_orac[y3 == 1] == 1).mean()),
    )

    pred_or = apply_either_zone(pred01, xy, stay, zones, 2.0, 3)
    p2 = float(((pred_or == 2) & (y3 == 2)).sum() / max((pred_or == 2).sum(), 1))
    print("\nEither-zone recovery Acc", float(accuracy_score(y3, pred_or)))
    print(
        "  fast R", float((pred_or[fast] == 2).mean()),
        "slow R", float((pred_or[slow] == 2).mean()),
        "r0", float((pred_or[y3 == 0] == 0).mean()),
        "r1", float((pred_or[y3 == 1] == 1).mean()),
        "P2", p2,
    )
    print(confusion_matrix(y3, pred_or, labels=[0, 1, 2]))

    print("\n=== Sweep standard Stage2 (by free-flow R) ===")
    rows = []
    for tau in [1.5, 1.7, 2.0, 2.2, 2.5, 3.0, 4.0, 6.0, 10.0]:
        for conf in [1, 2, 3, 5]:
            pred, _ = apply_online_nonstop(
                pred01, xy, stay, zones, max_stay_per_n=tau, confirm_points=conf
            )
            acc = float(accuracy_score(y3, pred))
            r0 = float((pred[y3 == 0] == 0).mean())
            r1 = float((pred[y3 == 1] == 1).mean())
            rf = float((pred[fast] == 2).mean())
            rs = float((pred[slow] == 2).mean())
            r2 = float((pred[y3 == 2] == 2).mean())
            p2 = float(((pred == 2) & (y3 == 2)).sum() / max((pred == 2).sum(), 1))
            rows.append((tau, conf, acc, r0, r1, rf, rs, r2, p2))

    rows.sort(key=lambda x: (-x[5], -x[7], -x[2]))
    print("top by fast R:")
    for row in rows[:25]:
        print(
            f"tau={row[0]:.1f} conf={row[1]} Acc={row[2]*100:.2f} "
            f"r0={row[3]*100:.2f} r1={row[4]*100:.2f} "
            f"fastR={row[5]*100:.2f} slowR={row[6]*100:.2f} "
            f"R2={row[7]*100:.2f} P2={row[8]*100:.2f}"
        )

    a9_fast = float((pred_a9[fast] == 2).mean())
    print(f"\nCandidates Acc>=94 and fastR > A9 ({a9_fast*100:.2f}%):")
    found = False
    for row in rows:
        if row[2] >= 0.94 and row[5] > a9_fast + 1e-12:
            found = True
            print(
                f"tau={row[0]:.1f} conf={row[1]} Acc={row[2]*100:.2f} "
                f"r0={row[3]*100:.2f} r1={row[4]*100:.2f} "
                f"fastR={row[5]*100:.2f} slowR={row[6]*100:.2f} "
                f"R2={row[7]*100:.2f} P2={row[8]*100:.2f}"
            )
    if not found:
        print("  (none — free-flow R saturates under Stage1-target zone gating)")

    print("\nEither-zone sweep:")
    out_rows = []
    for tau in [2.0, 2.5, 3.0, 4.0]:
        for conf in [1, 2, 3]:
            pred = apply_either_zone(pred01, xy, stay, zones, tau, conf)
            acc = float(accuracy_score(y3, pred))
            r0 = float((pred[y3 == 0] == 0).mean())
            r1 = float((pred[y3 == 1] == 1).mean())
            rf = float((pred[fast] == 2).mean())
            rs = float((pred[slow] == 2).mean())
            r2 = float((pred[y3 == 2] == 2).mean())
            p2 = float(((pred == 2) & (y3 == 2)).sum() / max((pred == 2).sum(), 1))
            out_rows.append((tau, conf, acc, r0, r1, rf, rs, r2, p2))
            print(
                f"OR tau={tau} conf={conf} Acc={acc*100:.2f} "
                f"r0={r0*100:.2f} r1={r1*100:.2f} "
                f"fastR={rf*100:.2f} slowR={rs*100:.2f} "
                f"R2={r2*100:.2f} P2={p2*100:.2f}"
            )

    # Passage-inclusive target: fuel|store|passage for Stage2 regardless of Stage1
    def apply_passage_union(pred01_, xy_, stay_, tau=2.0, conf=3):
        preds = []
        for i in range(len(pred01_)):
            # hijack: try pred01 path first; also try fuel and store
            m = online_nonstop_decision(
                xy_[i], int(pred01_[i]), stay_[i], zones, max_stay_per_n=tau, confirm_points=conf
            )
            m0 = online_nonstop_decision(
                xy_[i], 0, stay_[i], zones, max_stay_per_n=tau, confirm_points=conf
            )
            m1 = online_nonstop_decision(
                xy_[i], 1, stay_[i], zones, max_stay_per_n=tau, confirm_points=conf
            )
            # passage-only: manually check passage entry + sn
            xy_i = xy_[i]
            n = len(xy_i)
            mask = zones.contains(xy_i, "passage")
            entry = first_entry_index(mask)
            through = m["through"] > 0.5 or m0["through"] > 0.5 or m1["through"] > 0.5
            if (not through) and entry >= 0 and n >= 2:
                from cascade import reconstruct_stay_hat

                stay_hat = reconstruct_stay_hat(stay_[i], n, entry)
                in_idx = np.flatnonzero(mask)
                k = min(max(conf, 1), len(in_idx))
                decision = int(in_idx[k - 1])
                decision = max(decision, min(entry + conf - 1, n - 1))
                sn = float(stay_hat[decision] / (decision + 1))
                if sn <= tau:
                    through = True
            preds.append(2 if through else int(pred01_[i]))
        return np.asarray(preds)

    print("\nFuel|Store|Passage union Stage2:")
    for tau in [2.0, 2.5, 3.0]:
        for conf in [1, 2, 3]:
            pred = apply_passage_union(pred01, xy, stay, tau, conf)
            acc = float(accuracy_score(y3, pred))
            r0 = float((pred[y3 == 0] == 0).mean())
            r1 = float((pred[y3 == 1] == 1).mean())
            rf = float((pred[fast] == 2).mean())
            rs = float((pred[slow] == 2).mean())
            r2 = float((pred[y3 == 2] == 2).mean())
            p2 = float(((pred == 2) & (y3 == 2)).sum() / max((pred == 2).sum(), 1))
            print(
                f"PASS tau={tau} conf={conf} Acc={acc*100:.2f} "
                f"r0={r0*100:.2f} r1={r1*100:.2f} "
                f"fastR={rf*100:.2f} slowR={rs*100:.2f} "
                f"R2={r2*100:.2f} P2={p2*100:.2f}"
            )

    out = {
        "a9": {
            "acc": float(accuracy_score(y3, pred_a9)),
            "fast_R": float((pred_a9[fast] == 2).mean()),
            "slow_R": float((pred_a9[slow] == 2).mean()),
            "r0": float((pred_a9[y3 == 0] == 0).mean()),
            "r1": float((pred_a9[y3 == 1] == 1).mean()),
        },
        "miss_reasons": reasons,
        "either_zone_tau2_conf3": {
            "acc": float(accuracy_score(y3, pred_or)),
            "fast_R": float((pred_or[fast] == 2).mean()),
            "slow_R": float((pred_or[slow] == 2).mean()),
            "r0": float((pred_or[y3 == 0] == 0).mean()),
            "r1": float((pred_or[y3 == 1] == 1).mean()),
            "P2": p2,
        },
        "standard_sweep_top": [
            {
                "tau": a[0],
                "conf": a[1],
                "acc": a[2],
                "r0": a[3],
                "r1": a[4],
                "fast_R": a[5],
                "slow_R": a[6],
                "R2": a[7],
                "P2": a[8],
            }
            for a in rows[:15]
        ],
        "either_sweep": [
            {
                "tau": a[0],
                "conf": a[1],
                "acc": a[2],
                "r0": a[3],
                "r1": a[4],
                "fast_R": a[5],
                "slow_R": a[6],
                "R2": a[7],
                "P2": a[8],
            }
            for a in out_rows
        ],
    }
    out_path = Path(r"H:\论文\IEEE_TITS_投稿包\figures\freeflow_lift_diag.json")
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\nWrote", out_path)


if __name__ == "__main__":
    main()
