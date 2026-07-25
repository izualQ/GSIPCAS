# Obstacle-avoidance protocol (GSIPCAS-S2)

## Idea

1. Early destination from a short prefix (REFUEL vs STORE) via GSIPCAS-S1.
2. After the vehicle enters the fuel ∪ store apron, evaluate an **online** nonstop index from the tracker’s causal stay prefix.
3. If still nonstop after a short confirmation window → **THROUGH**, and report remaining lead time for robot avoidance.

## A10 freeze

- `zone_mode = either` (fuel ∪ store ∪ store_parking)
- `τ_sn = 2.0` (`max_stay_per_n`)
- `confirm_points = 3`

StayTime is treated as an online tracker state co-available with positions. Offline evaluation reconstructs a causal stay prefix so decisions are scored by residual avoidance budget, not by pasting end-of-track StayTime at test time.
