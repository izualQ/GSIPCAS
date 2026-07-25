# GSIPCAS3.0

**Repo:** https://github.com/izualQ/GSIPCAS


**Gas Station Intention Prediction via Cascaded Architecture**

Early vehicle-intention prediction on gas-station forecourts for traffic management and **service-robot obstacle avoidance**.

Predict three intents from short trajectory prefixes:

| Label | Meaning |
|:---|:---|
| **REFUEL** | Stop for fueling |
| **STORE** | Stop at the convenience store / parking |
| **THROUGH** | Pass through without stopping |

---

## Why this matters

Gas-station aprons are compact, mixed pedestrian–vehicle spaces. Open-road motion predictors optimize ADE/FDE on city roads; they do **not** answer *refuel vs store vs pass-through* with residual reaction time for robots.

**GSIPCAS** uses a two-stage cascade aligned with avoidance timing:

```
25% trajectory prefix
        │
        ▼
  GSIPCAS-S1 (SpatialMLP)  →  REFUEL / STORE
        │
        ▼  vehicle enters fuel ∪ store apron
  GSIPCAS-S2 (online nonstop)  →  THROUGH if still nonstop
        │
        ▼
  lead time (remaining frames / residual stay) for avoidance
```

Frozen operating point (**A10**): `zone_mode=either`, `τ_sn=2.0`, `confirm_points=3`.

---

## Results (paper freeze)

On the official test split (seed 42):

| Metric | Value |
|:---|---:|
| Overall Acc | **97.20%** |
| THROUGH recall | **79.38%** |
| THROUGH precision | **91.64%** |
| Free-flow THROUGH recall | **87.97%** |
| Hesitation THROUGH recall | **62.70%** |
| Median lead (pred. THROUGH) | **7** frames |

Trajectory-only baselines under the same 25% prefix (no Stage-2 stay cues) collapse THROUGH recall near zero; GSIPCAS recovers THROUGH via online nonstop after apron entry.

---

## Install

```bash
pip install -r requirements.txt
```

Requires Python 3.10+, PyTorch, NumPy, scikit-learn.

---

## Data layout

Set the trajectory root (JSON splits). Trajectories are **not** redistributed here (site agreements / hazardous facility).

```bash
export GSIP3_DATA=/path/to/your/splits
# Windows PowerShell:
# $env:GSIP3_DATA="D:\your\splits"
```

Expected files under `$GSIP3_DATA`:

- `train_set.json` / `val_set.json` / `test_set.json`

Each track needs station-frame polylines, `StayTime`, and class labels (`REFUEL` / `STORE` / `THROUGH`). See `data.py`.

Zone boxes: edit `zones_example.json` for your station layout.

---

## Run

```bash
# reuse a trained Stage-1 checkpoint if present
export GSIP3_REUSE_STAGE1=1   # optional

python train.py
python evaluate.py
```

---

## Repository layout

| File | Role |
|:---|:---|
| `model.py` | GSIPCAS-S1 SpatialMLP |
| `cascade.py` | GSIPCAS-S2 online nonstop + lead time |
| `data.py` | features, loaders |
| `zones.py` / `zones_example.json` | apron zone boxes |
| `train.py` / `evaluate.py` | train & eval entrypoints |
| `config.py` | A10 freeze defaults |

---

## Citation

If you use this code, please cite the forthcoming IET *Intelligent Transport Systems* manuscript on gas-station early intention prediction (GSIPCAS).

---

## License

MIT — see `LICENSE`.

## Disclaimer

This release provides **method code** for research. It does not include raw CCTV or proprietary trajectory dumps. Intention outputs for robots should remain advisory until a formal safety case exists.
