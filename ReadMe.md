# NASA C-MAPSS Engine Imminent Fault Detection — Sea Level (FD001)

An XGBoost classifier that watches turbofan sensor streams cycle-by-cycle and raises a calibrated alert when an engine is likely to fail within the next 20 cycles. Framed as a probability-estimation problem (not RUL regression) so the alert carries an honest, calibrated risk: "this engine has an X% chance of fault within 20 cycles."

---

## 1. Problem statement

* **Unit of prediction:** one engine-cycle.
* **Label:** `fault_within_20` — 1 when the engine's remaining useful life (RUL) is ≤ 20 cycles.
* **Deliverable:** a calibrated per-cycle fault probability plus a single operating threshold (chosen for F1 on out-of-fold data), packaged as a registered Unity Catalog model.
* **Why calibrated probability:** an operations team acts on risk levels, not raw scores; the model output is mapped to true frequencies via isotonic calibration.

## 2. Dataset

NASA C-MAPSS turbofan degradation simulation, **subset FD001** — a single operating condition (sea level), one fault mode.

| File | Contents |
| --- | --- |
| `train_FD001.txt` | Run-to-failure trajectories, 100 engines, 21 sensors + 3 operating settings per cycle |
| `test_FD001.txt` | Truncated trajectories, 100 engines (censored before failure) |
| `RUL_FD001.txt` | Remaining cycles at the last observed cycle for each test engine |

* Raw files are headerless; columns are `unit_id, cycle, op_1..op_3, s_1..s_21`.
* The folder also holds the FD002–FD004 raw files for the sibling projects (multi-flight-condition variants).

## 3. Project structure

| Asset | Role |
| --- | --- |
| `Dataset 1 EDA` | Exploratory analysis: sensor health, drift screens, feature discovery |
| `Imminent Fault Alert - Model Training` | Feature engineering, training, calibration, threshold selection, tuning |
| `model_serving_engine_fault_detection` | Serving notebook for the registered model (status: drafted, not yet run) |
| `imminent-fault-alert` (MLflow experiment) | Run tracking for all training experiments |
| Unity Catalog model | `workspace.default.aircraft_engine_imminent_fault_alert_ensemble`, version 1 |

## 4. Pipeline

1. **EDA** — identify dead/constant sensors, screen per-regime drift, design features.
2. **Feature engineering** — per-sensor drift features against each engine's healthy baseline (mean of its first 10 cycles, 10-cycle rolling windows): 12 active sensors → 49 features (baseline deviation, rolling mean, rolling variance, slope + a health index).
3. **Training** — XGBoost, GroupKFold(5) grouped by engine (no engine leaks across folds), per-fold class weighting, early stopping.
4. **Tuning** — Optuna (seeded) study on the original 8-sensor feature set; a 12-sensor re-tune was evaluated and rejected when the refit lost the in-search gain.
5. **Calibration** — isotonic regression on out-of-fold probabilities; F1-optimal alert threshold on the calibrated scale.
6. **Evaluation** — out-of-fold (train) and untouched last-cycle test split.
7. **Packaging** — model logged to MLflow and registered in Unity Catalog.

## 5. Results

| Metric | Out-of-fold | Test (last cycle) |
| --- | --- | --- |
| ROC-AUC | 0.9824 | 0.9568 |
| PR-AUC | 0.8515 | 0.7626 |
| Brier (raw) | 0.0482 | 0.0861 (no-skill for this split: 0.1344) |
| Brier (isotonic) | 0.0307 (nested honest check: 0.0342) | 0.0715 |
| F1 @ chosen threshold | 0.7876 | ~0.76 (13 of 16 imminent-fault engines flagged, 5 false alerts) |

* **Alert threshold:** 0.755 on the raw scale, 0.399 on the calibrated scale (equivalent F1 = 0.788), chosen by max-F1 on out-of-fold data only — the holdout was never used to tune it.
* **Calibration:** isotonic on OOF probabilities improves Brier 0.0482 -> 0.0307 (log loss 0.1583 -> 0.0955); the honest nested check (each fold's map fit on the other folds only) holds at 0.0342, so the gain is real. Test Brier improves 0.0861 -> 0.0715.
* **Known limitation:** the test holdout has only 16 positive engines, so test-level numbers are noisier than the OOF estimates (~2,100 fault windows). The 3 missed engines are slow, quiet failures still rising toward the threshold when their data ends.
* Source: FD001 training notebook — tuning cell (baseline vs tuned), threshold-selection cell, isotonic-calibration audit cell, and wrap-up summary.

## 6. Reproducibility

* Constants: `RUL_CAP = 125`, `HORIZON = 20`, `N_SPLITS = 5`, seed `42`.
* All notebooks are deterministic when run top-to-bottom in order (EDA → Training).
* MLflow experiment `imminent-fault-alert` records every training run; the registered UC model version pins the deployable artifact.

## 7. References

* Saxena, A., Goebel, K., Simon, D., & Eklund, N. (2008). *Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation*. PHM 2008. (NASA C-MAPSS dataset)
* Sibling project (FD002, multiple operating conditions): `Dataset 2 EDA` and `Imminent Fault Alert- Multi Regime - Training` in the folder `Portfolio/NASA engine fault detection - Multi Flight Condition, HPC`.

