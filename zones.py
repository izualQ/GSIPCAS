# -*- coding: utf-8 -*-
"""
Gas-station floor-plan zone boxes in station coordinates.

原点 (0,0)：外侧罩棚右上柱（靠店、靠入口一侧的罩棚柱）。
  X>0 入口侧；X<0 出口/泵岛侧
  Y>0 罩棚内加油；Y<0 便利店侧

平面图对照：
  - 右入口 / 左出口
  - 罩棚内 = 加油区；原点上方 = 便利店与停车
  - 罩棚上沿与店之间通道易穿越

业务先验：
  - 加油区内穿越很少（加油员会拦）→ Stage1 判加油后一般不改 THROUGH
  - 便利店方向 / 中间通道更可能穿越
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent
DEFAULT_ZONES_PATH = ROOT / "zones_example.json"

Box = Tuple[float, float, float, float]  # x_min, x_max, y_min, y_max


def _as_box(d: dict) -> Box:
    return float(d["x_min"]), float(d["x_max"]), float(d["y_min"]), float(d["y_max"])


class StationZones:
    def __init__(self, path: Path | None = None) -> None:
        p = path or DEFAULT_ZONES_PATH
        raw = json.loads(p.read_text(encoding="utf-8"))
        self.meta = {k: v for k, v in raw.items() if k != "boxes"}
        self.boxes: Dict[str, Box] = {name: _as_box(b) for name, b in raw["boxes"].items()}
        self.descs = {name: b.get("desc", "") for name, b in raw["boxes"].items()}

    def contains(self, xy: np.ndarray, name: str) -> np.ndarray:
        """xy (N,2) → bool mask."""
        x0, x1, y0, y1 = self.boxes[name]
        x, y = xy[:, 0], xy[:, 1]
        return (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)

    def occupancy(self, xy: np.ndarray) -> Dict[str, float]:
        """各区域帧占比。"""
        n = max(len(xy), 1)
        out = {}
        for name in self.boxes:
            out[name] = float(self.contains(xy, name).sum() / n)
        return out

    def dominant_zone(self, xy: np.ndarray, candidates: Iterable[str] | None = None) -> str:
        occ = self.occupancy(xy)
        keys = list(candidates) if candidates is not None else list(occ.keys())
        return max(keys, key=lambda k: occ.get(k, 0.0))

    def zone_feature_vector(self, xy: np.ndarray) -> np.ndarray:
        """固定顺序 6 维：entrance, exit, fuel, store, store_parking, passage。"""
        order = ["entrance", "exit", "fuel", "store", "store_parking", "passage"]
        occ = self.occupancy(xy)
        return np.asarray([occ[k] for k in order], dtype=np.float32)


def load_zones(path: Path | None = None) -> StationZones:
    return StationZones(path)


def fuel_vs_store_score(occ: Dict[str, float]) -> Tuple[float, float]:
    """
    返回 (fuel_score, store_score)。
    店停车并入便利店侧；通道略偏向 store/through 侧特征。
    """
    fuel = occ.get("fuel", 0.0)
    store = occ.get("store", 0.0) + 0.85 * occ.get("store_parking", 0.0)
    return float(fuel), float(store)
