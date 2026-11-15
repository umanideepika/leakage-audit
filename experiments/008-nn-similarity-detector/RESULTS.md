# 008 — Results (2026-11-15)

Source: `outputs/008-nn-similarity-detector/metrics/{summary.csv,trials.csv,calibration.json}`. Threshold 0.9578 (clean calibration statistics range 0.9553–0.9583).

| Split | Severity | NN-similarity flag rate (no ids) | Structural flag rate (recovered ids) |
|---|---|---|---|
| injected, clean arm | any | **0.05** (= designed FPR) | 0.00 |
| injected, leaky arm | 0.02 | 0.05 | 1.00 |
| injected, leaky arm | 0.05 | 0.50 | 1.00 |
| injected, leaky arm | 0.10 | 0.95 | 1.00 |
| injected, leaky arm | ≥ 0.25 | 1.00 | 1.00 |
| random 80/20 (paper practice) | — | **1.00** | 1.00 |

**Reading.** Without any patient ids, nearest-neighbour similarity detects the naive split used in the literature every time, and injected leakage once about 10% of subjects cross the split, at a held-out-calibrated 5% FPR. Faint leakage (≤ 5% of subjects) is missed. There the structural detector, which needs ids, remains necessary. The structural detector's perfect rates hold by construction (it checks the definition of leakage against the registry) and are reported as a property, not as an empirical result.
