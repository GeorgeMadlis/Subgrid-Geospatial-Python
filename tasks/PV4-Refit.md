# P_v4 refitted inside the WP0 partitions

## Scope agreed on 25 December 2026

The user asked to retrain P_v4 inside the WP0 partitions. This is the operational baseline for the [full development comparison](../../Second-Brain-Subgrid-Geospatial/03_Disciplines/JEPA_Power_Line_Detection_Plan.md#full-development-comparison).

- **Recipe unchanged.** The [linear_v4](../subgrid/linear_v4.py) P_v4 recipe uses the same 218 cached features (158 v3 Track B multi-year features and 60 v4 strip features). It keeps the same v3 power target: OSM power ≥35 kV or of unknown voltage, positive within 15 m, ignored to 100 m, plus the Pärnu manual axis in that area's own labels. It keeps the same sampling (all positives and up to 12,000 negatives per area, seed 0) and the same HistGradientBoosting settings.
- **What changed.** Only which areas are used for training: the [WP0 split](JEPA-WP0.md) replaces the old five folds.
- **Outer partition.** Its maps were written and hashed but not scored.
- **Module:** [pv4_refit.py](../subgrid/pv4_refit.py), SHA-256 `e6997ac31778d4cdc7d5e78cc5a62d3ff2ab72310de6e5357d5d4eca855af8bf`. Test: [test_pv4_refit.py](../tests/test_pv4_refit.py).

## Runs

Both ran on the MacBook Pro with four BLAS threads.

### 1. `check`: reproduce the archived maps (4 min)

The recipe was refitted on the old five folds and compared with `runs/linear-v4/oof/P_v4.npz` (`206491e9…`). All 29 areas matched exactly: maximum difference 0.0, with identical NaN masks. Record: `runs/pv4-refit-20261225/check/check.json` (`8e0c0e4c…`).

### 2. `refit` (10 min)

**Full fit.** Fitted on the 16 training areas (219,053 samples). It predicted the 8 inner-validation areas and the 5 outer areas.

**Training out-of-fold maps.** Four folds of whole components were balanced by area count (seed 20261226). These maps are for choosing thresholds and costs from training data alone.

| Fold | Held-out areas | Samples |
|---|---|---:|
| 0 | `dev_01`, `dev_04`, `dev_05`, `dev_19` (component 1) | 154,548 |
| 1 | `dev_02`, `dev_06`, `dev_11`, `dev_21` | 167,885 |
| 2 | `dev_09`, `dev_15`, `dev_18`, `dev_24` | 168,202 |
| 3 | `dev_03`, `dev_12`, `dev_25`, `dev_27` | 166,524 |

**Outputs** in `runs/pv4-refit-20261225/refit/`:

| File | SHA-256 |
|---|---|
| `P_v4_inner_val.npz` | `482b8a2311bc644281fd9d4b888e4b2f82f58656a378749f24ce3e32f29fe207` |
| `P_v4_train_oof.npz` | `08a7a7941e9db6535d79ea9739ea33c6436db1dec83ad18dee06aff15613edf7` |
| `P_v4_outer_SEALED.npz` | `a2967b9a7b6a5e07df7549b9fc788839cf02f3734df67b64b2f21bac0e524291` |
| `refit.json` | `a47633395ae57b7ef93236b45e0698e13cd272450c8d480beb1b9223273003f9` |

## Results on inner validation

These use the WP1 G1 measure: AP against the WP0 weak high-voltage labels by component, on the same trimmed grid.

| Component | Prevalence | Refit P_v4 | Archived old-fold P_v4 | Dense JEPA probe, 5-seed mean |
|---|---:|---:|---:|---:|
| c5: `parnu`, `dev_07/10/13/22` | 0.018 | **0.058** | 0.128 | 0.052 |
| c6: `dev_08` | 0.016 | 0.023 | 0.030 | 0.019 |
| c16: `dev_23` | 0.020 | 0.397 | 0.325 | 0.041 |
| c19: `dev_26` | 0.017 | 0.241 | 0.218 | 0.083 |
| Mean | | **0.180** | 0.175 | 0.049 |

Pooled AP against P_v4's own v3 target: refit 0.171, archived 0.161.

- **Observation: the old folds leaked.** Component 5 was split across old folds 0 and 1. Its AP halves when the model can no longer train on part of the same line system (0.128 → 0.058). The other three components were in a single old fold and score similar or higher after the refit. The mean barely moves (0.175 → 0.180) because these changes offset.
- **Observation: P_v4 is the stronger baseline.** On this screen the refitted P_v4 scores 3.7 times the dense JEPA linear probe's mean AP (0.180 against 0.049). The two are not matched comparisons. P_v4 is supervised, uses 218 features including six years of imagery, and is fitted with boosted trees on a broader power target. The JEPA probe is linear on single-date four-band features after 500 self-supervised updates. On component 5 the two are close (0.058 against 0.052).
- **Interpretation.** The leak inflated earlier development figures for that system; the WP2a tracer selection used the archived maps. For the comparison, a JEPA feature set must add to P_v4's evidence, or beat it, under the same ridge extraction and budget; the 0.007 AP margin over simple probes will not do that by itself. The plan already says a representation can be useful yet fall short of the operational standard.
- **Limits.** Weak labels. Four inner components, one of which (c6) is near chance for every model. No route measure yet.

## Commands

```sh
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
.venv/bin/python -u -m subgrid.pv4_refit check --out runs/pv4-refit-20261225/check
.venv/bin/python -u -m subgrid.pv4_refit refit --out runs/pv4-refit-20261225/refit
.venv/bin/python -m unittest discover -s tests          # 107 tests
```
