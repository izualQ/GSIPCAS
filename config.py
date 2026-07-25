# -*- coding: utf-8 -*-
"""GSIPCAS3.0 configuration."""
from __future__ import annotations

import os
from pathlib import Path


class PathConfig:
    ROOT = Path(__file__).resolve().parent
    DATA_DIR = Path(os.environ.get("GSIP3_DATA", "./data"))
    CHECKPOINT_DIR = ROOT / "checkpoints"
    OUTPUT_DIR = ROOT / "outputs"
    RUNS_DIR = ROOT / "runs"


class DataConfig:
    PREDICTION_RATIO = 0.25
    MIN_TRAJ_POINTS = 10
    KIND_FILTER = "1"
    XY_SCALE = 1000.0
    TRAIN = "train_set.json"
    VAL = "val_set.json"
    TEST = "test_set.json"


class TrainConfig:
    SEED = 42
    BATCH_SIZE = 512
    EPOCHS = 80
    LR = 1e-3
    WEIGHT_DECAY = 1e-4
    PATIENCE = 12
    DEVICE = "cuda"
    W_REFUEL = 1.0
    W_STORE = 1.2


class Stage1Config:
    """空间特征 MLP：绝对坐标 + 平面图区域占比 → 加油 vs 便利店。"""
    INPUT_DIM = 22
    HIDDEN = (64, 32)
    DROPOUT = 0.2
    NUM_CLASSES = 2


class Stage2Config:
    """避障协议：驶入 fuel/store 后用在线前缀非停指数。"""
    MAX_STAY_PER_N = 2.0
    CONFIRM_POINTS = 3
    MIN_POINTS_IN_ZONE = 1
    # either：双侧进区（抬高快速穿越召回；A10 冻结）
    ZONE_MODE = "either"
    ROBOT_TASK = "obstacle_avoidance"
    FUEL_RADIUS = 900.0
    STORE_RADIUS = 450.0
    SLOW_DISP = 40.0

