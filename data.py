# -*- coding: utf-8 -*-
"""Load gas-station trajectory presplit and compute spatial + zone features."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from config import DataConfig, PathConfig, Stage2Config
from zones import StationZones, load_zones

_ZONES: StationZones | None = None


@dataclass
class RawSample:
    xy: np.ndarray  # (T, 2) absolute
    label: int
    stay_time: float
    res_name: str
    sort_key: str = ""


def get_zones() -> StationZones:
    global _ZONES
    if _ZONES is None:
        _ZONES = load_zones()
    return _ZONES


def _parse_xy(datajson: str) -> np.ndarray:
    pts = json.loads(datajson)
    xy = [[float(p["resultP"]["x"]), float(p["resultP"]["y"])] for p in pts]
    return np.asarray(xy, dtype=np.float64) if xy else np.zeros((1, 2), dtype=np.float64)


def load_split(path: Path) -> List[RawSample]:
    with path.open(encoding="utf-8") as f:
        payload = json.load(f)
    rows = payload["samples"] if isinstance(payload, dict) else payload
    out: List[RawSample] = []
    for r in rows:
        if str(r.get("Kind", "1")) != DataConfig.KIND_FILTER:
            continue
        xy = _parse_xy(r.get("datajson", "[]"))
        if len(xy) < DataConfig.MIN_TRAJ_POINTS:
            continue
        out.append(
            RawSample(
                xy=xy,
                label=int(r["intention"]),
                stay_time=float(r.get("StayTime", 0)),
                res_name=str(r.get("resName", "")),
                sort_key=str(r.get("Start_Time", r.get("objID", ""))),
            )
        )
    return out


def obs_prefix(xy: np.ndarray, ratio: float = DataConfig.PREDICTION_RATIO) -> np.ndarray:
    n = max(2, int(len(xy) * ratio))
    return xy[:n].copy()


def fit_centroids(samples: List[RawSample]) -> Dict[str, np.ndarray]:
    """用训练集 REFUEL/STORE 的轨迹均值点估计区域质心。"""
    fuel, store = [], []
    for s in samples:
        if s.label == 0:
            fuel.append(s.xy.mean(axis=0))
        elif s.label == 1:
            store.append(s.xy.mean(axis=0))
    return {
        "fuel": np.mean(fuel, axis=0) if fuel else np.zeros(2),
        "store": np.mean(store, axis=0) if store else np.zeros(2),
    }


def spatial_features(xy_obs: np.ndarray, centroids: Dict[str, np.ndarray]) -> np.ndarray:
    """
    22-D Stage1 特征：
      16-D 绝对坐标几何 + 6-D 平面图区域占比
      (entrance, exit, fuel, store, store_parking, passage)
    """
    scale = DataConfig.XY_SCALE
    start, end = xy_obs[0], xy_obs[-1]
    mean = xy_obs.mean(axis=0)
    disp = end - start
    heading = np.arctan2(disp[1], disp[0])
    segs = np.linalg.norm(np.diff(xy_obs, axis=0), axis=1) if len(xy_obs) > 1 else np.array([0.0])
    avg_spd, max_spd = float(segs.mean()), float(segs.max()) if len(segs) else 0.0
    cf, cs = centroids["fuel"], centroids["store"]
    d_fuel = np.linalg.norm(mean - cf)
    d_store = np.linalg.norm(mean - cs)
    disp_n = disp / (np.linalg.norm(disp) + 1e-6)
    to_f = (cf - start) / (np.linalg.norm(cf - start) + 1e-6)
    to_s = (cs - start) / (np.linalg.norm(cs - start) + 1e-6)
    align_f = float(np.dot(disp_n, to_f))
    align_s = float(np.dot(disp_n, to_s))
    zone6 = get_zones().zone_feature_vector(xy_obs)
    feat = np.asarray(
        [
            start[0] / scale,
            start[1] / scale,
            end[0] / scale,
            end[1] / scale,
            mean[0] / scale,
            mean[1] / scale,
            disp[0] / scale,
            disp[1] / scale,
            heading / np.pi,
            avg_spd / scale,
            max_spd / scale,
            d_fuel / scale,
            d_store / scale,
            align_f,
            align_s,
            np.log1p(len(xy_obs)) / 5.0,
            *zone6.tolist(),
        ],
        dtype=np.float32,
    )
    assert feat.shape[0] == 22
    return feat


def region_slow_stats(
    xy_obs: np.ndarray,
    pred01: int,
    centroids: Dict[str, np.ndarray],
) -> Dict[str, float]:
    """Stage2：在预测目标邻域内的低速统计（仅用观测前缀）。"""
    c = centroids["fuel"] if pred01 == 0 else centroids["store"]
    radius = Stage2Config.FUEL_RADIUS if pred01 == 0 else Stage2Config.STORE_RADIUS
    dist = np.linalg.norm(xy_obs - c[None, :], axis=1)
    in_region = dist <= radius
    if len(xy_obs) < 2:
        return {"entered": float(in_region.any()), "slow_ratio": 0.0, "min_dist": float(dist.min())}
    disp = np.linalg.norm(np.diff(xy_obs, axis=0), axis=1)
    slow = np.zeros(len(xy_obs), dtype=bool)
    slow[:-1] = disp < Stage2Config.SLOW_DISP
    slow[-1] = slow[-2] if len(slow) > 1 else False
    in_and_slow = in_region & slow
    n_in = int(in_region.sum())
    slow_ratio = float(in_and_slow.sum() / max(n_in, 1)) if n_in > 0 else 0.0
    return {
        "entered": float(in_region.any()),
        "slow_ratio": slow_ratio,
        "min_dist": float(dist.min()),
        "n_in": float(n_in),
    }


class SpatialDataset(Dataset):
    def __init__(
        self,
        samples: List[RawSample],
        centroids: Dict[str, np.ndarray],
        *,
        stage1_only_01: bool = False,
        ratio: float = DataConfig.PREDICTION_RATIO,
    ) -> None:
        self.centroids = centroids
        self.ratio = ratio
        if stage1_only_01:
            self.samples = [s for s in samples if s.label in (0, 1)]
        else:
            self.samples = list(samples)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        s = self.samples[idx]
        xy_obs = obs_prefix(s.xy, self.ratio)
        feat = spatial_features(xy_obs, self.centroids)
        return {
            "feat": torch.from_numpy(feat),
            "label3": torch.tensor(s.label, dtype=torch.long),
            "label01": torch.tensor(0 if s.label == 0 else 1, dtype=torch.long),
            "stay_time": torch.tensor(s.stay_time, dtype=torch.float32),
            "xy_obs": torch.from_numpy(xy_obs.astype(np.float32)),
        }


def collate(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "feat": torch.stack([b["feat"] for b in batch]),
        "label3": torch.stack([b["label3"] for b in batch]),
        "label01": torch.stack([b["label01"] for b in batch]),
        "stay_time": torch.stack([b["stay_time"] for b in batch]),
        "xy_obs": [b["xy_obs"] for b in batch],
    }


def make_loader(ds: Dataset, batch_size: int, shuffle: bool) -> DataLoader:
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, collate_fn=collate, num_workers=0)


def load_splits() -> Tuple[List[RawSample], List[RawSample], List[RawSample]]:
    d = PathConfig.DATA_DIR
    return (
        load_split(d / DataConfig.TRAIN),
        load_split(d / DataConfig.VAL),
        load_split(d / DataConfig.TEST),
    )


# backward-compatible alias
load_zz26 = load_splits
