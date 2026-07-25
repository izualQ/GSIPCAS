# -*- coding: utf-8 -*-
"""
Stage2：驶入 fuel/store 后的【在线】非停指数（避障协议）

协议（见 docs/PROTOCOL.md）：
  - Stage1 早期给出去向（加油/店）
  - 车辆驶入对应区域后，用前缀停留代理做非停判断
  - 仍像不停车 → THROUGH，给机器人避障留出提前量
  - StayTime 视为跟踪器在线状态；离线用因果重建模拟「点到达时刻」的累计停留

重建（因果）：
  - 每个轨迹点计 1 个运动 tick（与穿越 stay≈n 对齐）
  - 额外停驻 mass = max(0, StayTime - N) 只分配到【进入目标区之后】的点上
  - 点 i 到达时：stay_hat(i) = (i+1) + 已分配到 0..i 的停驻
  - 因此进入瞬间双方都尚未堆停驻；进入后若开始停，stay_hat/n 升高 → 不判穿越
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from zones import StationZones, load_zones


def _in_box(xy: np.ndarray, box: Dict[str, float]) -> np.ndarray:
    x, y = xy[:, 0], xy[:, 1]
    return (
        (x >= box["x_min"])
        & (x <= box["x_max"])
        & (y >= box["y_min"])
        & (y <= box["y_max"])
    )


def target_zone_mask(
    xy: np.ndarray,
    pred01: int,
    zones: StationZones,
    *,
    mode: str = "stage1",
) -> np.ndarray:
    """Stage2 进区掩码。

    mode='stage1'：仅 Stage1 目标区（0→fuel；1→store∪store_parking）。
    mode='either'：fuel ∪ store ∪ store_parking（纠正 Stage1 错侧导致的穿越漏检；
                   快速穿越刚需：不因加油/店侧判错而错过非停穿越）。
    """
    fuel = zones.contains(xy, "fuel")
    store = zones.contains(xy, "store") | zones.contains(xy, "store_parking")
    if mode == "either":
        return fuel | store
    if pred01 == 0:
        return fuel
    return store


def first_entry_index(mask: np.ndarray) -> int:
    """返回首次进入目标区的点下标；从未进入返回 -1。"""
    idx = np.flatnonzero(mask)
    return int(idx[0]) if len(idx) else -1


def reconstruct_stay_hat(stay_time: float, n: int, entry: int) -> np.ndarray:
    """
    因果重建每个点到达时的累计 StayTime 代理。
    stay_hat[i]：第 i 个点刚到达时的累计停留。
    """
    n = int(n)
    stay_hat = np.arange(1, n + 1, dtype=np.float64)  # 运动 tick
    extra = max(0.0, float(stay_time) - float(n))
    if extra <= 0 or entry < 0 or entry >= n:
        return stay_hat
    weights = np.zeros(n, dtype=np.float64)
    weights[entry:] = 1.0
    weights /= max(weights.sum(), 1e-9)
    stop_at_point = weights * extra
    return stay_hat + np.cumsum(stop_at_point)


def online_nonstop_decision(
    xy: np.ndarray,
    pred01: int,
    stay_time: float,
    zones: StationZones,
    *,
    max_stay_per_n: float = 1.9,
    min_points_in_zone: int = 1,
    confirm_points: int = 1,
    zone_mode: str = "stage1",
) -> Dict[str, float]:
    """
    在线决策：
      进入目标区后，再观察 confirm_points 个点；
      若非停指数 stay_hat/n 仍 <= 阈值 → THROUGH。
    返回决策下标、提前量等；未判穿越则 pred 保持 pred01。
    zone_mode: 'stage1' | 'either'（见 target_zone_mask）。
    """
    xy = np.asarray(xy, dtype=np.float64)
    n = len(xy)
    out = {
        "pred": int(pred01),
        "entered": 0.0,
        "entry_idx": -1.0,
        "decision_idx": -1.0,
        "lead_frames": 0.0,
        "lead_stay": 0.0,
        "sn_at_decision": float("nan"),
        "through": 0.0,
        "zone_mode": 1.0 if zone_mode == "either" else 0.0,
    }
    if n < 2:
        return out

    mask = target_zone_mask(xy, pred01, zones, mode=zone_mode)
    entry = first_entry_index(mask)
    out["entry_idx"] = float(entry)
    if entry < 0:
        return out
    out["entered"] = 1.0

    stay_hat = reconstruct_stay_hat(stay_time, n, entry)
    # 决策点：进入后第 confirm_points 个区内点（或进入后偏移）
    in_idx = np.flatnonzero(mask)
    if len(in_idx) < min_points_in_zone:
        return out
    # 取进入后第 confirm_points 个点（1-based）
    k = min(max(confirm_points, 1), len(in_idx))
    decision = int(in_idx[k - 1])
    # 也允许进入后固定再看若干全局点
    decision = max(decision, min(entry + confirm_points - 1, n - 1))

    n_so_far = decision + 1
    sn = float(stay_hat[decision] / n_so_far)
    out["decision_idx"] = float(decision)
    out["sn_at_decision"] = sn
    out["lead_frames"] = float(max(0, n - 1 - decision))
    out["lead_stay"] = float(max(0.0, float(stay_time) - float(stay_hat[decision])))

    if sn <= max_stay_per_n:
        out["pred"] = 2
        out["through"] = 1.0
    return out


def apply_online_nonstop(
    pred01: np.ndarray,
    xy_list: List[np.ndarray],
    stay_times: Sequence[float],
    zones: Optional[StationZones] = None,
    **kwargs,
) -> Tuple[np.ndarray, List[Dict[str, float]]]:
    z = zones or load_zones()
    preds = []
    metas = []
    for i in range(len(pred01)):
        meta = online_nonstop_decision(
            xy_list[i], int(pred01[i]), float(stay_times[i]), z, **kwargs
        )
        preds.append(int(meta["pred"]))
        metas.append(meta)
    return np.asarray(preds, dtype=np.int64), metas


def search_online_nonstop_thresholds(
    y3: np.ndarray,
    pred01: np.ndarray,
    xy_list: List[np.ndarray],
    stay_times: Sequence[float],
    zones: Optional[StationZones] = None,
    *,
    min_prec: float = 0.80,
    min_r0: float = 0.95,
    min_r1: float = 0.95,
) -> Dict[str, float]:
    z = zones or load_zones()
    best = None
    for thr in np.linspace(1.2, 2.4, 25):
        for conf in [1, 2, 3]:
            pred, metas = apply_online_nonstop(
                pred01,
                xy_list,
                stay_times,
                z,
                max_stay_per_n=float(thr),
                confirm_points=conf,
                min_points_in_zone=1,
            )
            r0 = float((pred[y3 == 0] == 0).mean()) if (y3 == 0).any() else 0.0
            r1 = float((pred[y3 == 1] == 1).mean()) if (y3 == 1).any() else 0.0
            if r0 < min_r0 or r1 < min_r1:
                continue
            pred2 = pred == 2
            n2 = int(pred2.sum())
            p2 = float((y3[pred2] == 2).mean()) if n2 else 0.0
            if n2 > 0 and p2 < min_prec:
                continue
            r2 = float((pred[y3 == 2] == 2).mean()) if (y3 == 2).any() else 0.0
            f1_2 = float(f1_score(y3 == 2, pred2, zero_division=0))
            acc = float(accuracy_score(y3, pred))
            # 提前量（仅对判成 THROUGH 的样本）
            leads_f = [m["lead_frames"] for m, t in zip(metas, pred2) if t]
            leads_s = [m["lead_stay"] for m, t in zip(metas, pred2) if t]
            score = (f1_2, p2, acc, r2)
            if best is None or score > best["score"]:
                best = {
                    "score": score,
                    "max_stay_per_n": float(thr),
                    "confirm_points": int(conf),
                    "min_points_in_zone": 1,
                    "accuracy": acc,
                    "r0": r0,
                    "r1": r1,
                    "r2": r2,
                    "through_precision": p2,
                    "through_f1": f1_2,
                    "n_pred_through": n2,
                    "lead_frames_mean": float(np.mean(leads_f)) if leads_f else 0.0,
                    "lead_frames_median": float(np.median(leads_f)) if leads_f else 0.0,
                    "lead_stay_mean": float(np.mean(leads_s)) if leads_s else 0.0,
                    "lead_stay_median": float(np.median(leads_s)) if leads_s else 0.0,
                    "feasible": True,
                    "rule": "online_nonstop_on_zone_entry",
                    "protocol": "避障：驶入fuel/store后用前缀stay_hat/n",
                }
    if best is None:
        return {
            "max_stay_per_n": -1.0,
            "confirm_points": 1,
            "min_points_in_zone": 1,
            "accuracy": float(accuracy_score(y3, pred01)),
            "r0": float((pred01[y3 == 0] == 0).mean()) if (y3 == 0).any() else 0.0,
            "r1": float((pred01[y3 == 1] == 1).mean()) if (y3 == 1).any() else 0.0,
            "r2": 0.0,
            "through_precision": 0.0,
            "through_f1": 0.0,
            "n_pred_through": 0,
            "lead_frames_mean": 0.0,
            "lead_frames_median": 0.0,
            "lead_stay_mean": 0.0,
            "lead_stay_median": 0.0,
            "feasible": True,
            "note": "fallback_pure_binary_stage1_only",
            "rule": "online_nonstop_on_zone_entry",
        }
    best.pop("score")
    return best
