# WP1: local JEPA feasibility pilot on 2025 Sentinel-2

## Scope agreed on 25 December 2026

Follow [WP1 feasibility](../../Second-Brain-Subgrid-Geospatial/03_Disciplines/JEPA_Power_Line_Detection_Plan.md#wp1-feasibility) on the frozen [WP0 split](JEPA-WP0.md). The user asked to commit WP0 and start WP1.

- **Arms:** masked pixels, masked JEPA and dense JEPA.
- **Simple probes:** raw bands with fixed directional contrasts, and a frozen random encoder.
- **Outer partition:** sealed. Its inputs are not in the bundle.
- **Inner-validation labels:** they never left the MacBook. The worker returned only probabilities.
- **Not in the pilot:** the matched supervised model belongs to the full development comparison. Heads for other linear structures are absent because WP0 froze labels for high-voltage lines only.

## Code and inputs

| Item | Detail |
|---|---|
| Local side | [jepa_wp1.py](../subgrid/jepa_wp1.py): `stage` and `score` |
| Worker | [jepa_wp1_worker.py](../subgrid/jepa_wp1_worker.py), which needs only NumPy and PyTorch. SHA-256 `80a46c9734f13cf4dc70efaafdf33d18f45683f474961e75f1844ce475a73590` |
| Tests | [test_jepa_wp1.py](../tests/test_jepa_wp1.py), seven tests: masks and halo, stream determinism, context excludes hidden tokens, crop validity, token round trip, tile assignment, contrast response, and component AP |
| Bundle | `runs/jepa-wp1-20261225/stage/data.npz` (`93e58623…`). 16 training and 8 inner-validation areas |
| Protocol | `protocol.json` (`51daab61…`). Records worker and data hashes, the configuration, the G1 rule, the normalisation and the exclusions |

**Bundle contents.** B02, B03, B04 and B08 are converted to reflectance as (DN − 1000)/10000. Each band is then standardised with the training valid-cell mean and standard deviation:

| | B02 | B03 | B04 | B08 |
|---|---:|---:|---:|---:|
| Mean | 0.0321 | 0.0539 | 0.0374 | 0.3061 |
| Std | 0.0155 | 0.0211 | 0.0260 | 0.0971 |

Invalid cells are set to 0, and the bundle carries the WP0 validity masks.

**Settings fixed before fitting** (`CFG` in the worker):

- **Model.** 64 × 64 cell crops, 2 × 2 cell tokens, 32 × 32 token grid. Sin-cos positions within each crop. Encoder: four pre-norm blocks of width 128 with four heads. Predictor: two blocks of width 128.
- **Masks.** A 4 × 12 token strip at a uniform random angle, or an 8 × 8 square, each with probability 0.5. A one-token halo around the mask is excluded from both context and loss.
- **Training.** Teacher momentum 0.996. Mean L1 loss, with dense λ_V = 0.5 at the final layer. AdamW at 3 × 10⁻⁴ with weight decay 0.04 and a constant learning rate. Batch 8, 500 updates, seed 17. The crop and mask stream is identical across arms, and so is the encoder and predictor initialisation.
- **Probe.** Context-encoder features on intact images, one logit per 10 m cell, class-balanced, L2 10⁻³, L-BFGS (up to 200 iterations, in float64).
- **Tolerances.** Leak ≤ 10⁻⁵. Median channel std ≥ 10⁻³. Effective rank ≥ 4.
- **Diagnostic batch.** 16 inner-validation crops, 4 per component. The shuffled-context control always draws context from another component. The mean and position controls come from 256 fixed training crops.

## Runs

The worker ran on the Mac mini (Apple M4 Pro, 24 GB) with MPS, Python 3.12.12, PyTorch 2.14.0 and NumPy 2.5.3. It ran in a temporary directory, `/Users/server/subgrid.4NjnOebN`, with the checksums checked on both sides. Staging and scoring ran on the MacBook (Python 3.11.8, NumPy 2.4.6, scikit-learn 1.9.1, Rasterio 1.3.10).

1. **Smoke run, 3 updates per arm, pipeline check.** It exposed two bugs. First, float64 conversion on MPS raised an error, so features now move to the CPU first. Second, the probe recorded the pre-optimisation loss (log 2), so it now records the final loss. Both fixes changed the worker hash, so the bundle was re-staged. I scored the smoke output to test the scoring path and saw its inner-validation AP values. No rule, setting or tolerance changed afterwards.
2. **Full run, 178 s in total.** A median JEPA step with the teacher took 0.136 s, a projected 68 s per arm against a 3,600 s arm budget, so all three arms ran. The stream had 1,952 strips and 2,048 squares, with target sizes of 41–64 tokens (median 64).

## Results

**Diagnostics at update 500.** Every arm finished 500 updates, kept finite features and passed the leak check. Replacing hidden pixels changed neither the context tokens, nor the context features, nor the predictions (maximum change 0.0).

| Arm | Error | Mean control | Position control | Shuffled control | Effective rank (0 / 250 / 500) |
|---|---:|---:|---:|---:|---|
| Pixel | 0.703 | 1.009 | 1.013 | 0.982 | 9.94 / 4.82 / 5.47 |
| JEPA | 0.438 | 0.753 | 0.714 | 0.758 | 9.94 / 4.06 / 5.21 |
| Dense | 0.448 | 0.747 | 0.669 | 0.692 | 9.94 / 8.41 / 10.81 |

Errors are mean L1 and are not comparable between pixel and feature targets. At update 0 the position control already beat the untrained JEPA predictor (0.540 against 0.906), because teacher targets carry positional structure. By update 500 all arms beat it.

**G1 screen.** Average precision against weak high-voltage labels on inner validation. Prevalence is 1.6–2.0% of labelled cells.

| Features | Mean AP | c5 (`parnu`, `dev_07/10/13/22`) | c6 (`dev_08`) | c16 (`dev_23`) | c19 (`dev_26`) |
|---|---:|---:|---:|---:|---:|
| Dense JEPA | **0.0484** | 0.0555 | 0.0190 | 0.0370 | 0.0823 |
| Raw + contrasts | 0.0415 | 0.0378 | 0.0171 | 0.0348 | 0.0761 |
| Random encoder | 0.0408 | 0.0478 | 0.0190 | 0.0341 | 0.0625 |
| Masked JEPA | 0.0349 | 0.0379 | 0.0187 | 0.0400 | 0.0429 |
| Masked pixels | 0.0329 | 0.0445 | 0.0193 | 0.0301 | 0.0376 |
| Prevalence | | 0.0182 | 0.0156 | 0.0204 | 0.0169 |

Components c5–c19 contain 4,324, 746, 955 and 804 positive cells. 1,428 labelled cells in the trimmed last column were not scored.

- **Rule outcome.** G1 passes on the dense arm. Its mean AP is above both simple probes, and its diagnostics pass. The masked JEPA arm passes the diagnostics but not the probe test. The difference from pixels is +0.0156 mean AP for dense and +0.0020 for JEPA.
- **Observation.** All APs are 1.1 to 4.9 times prevalence. Dense leads raw contrasts in all four components but ties the random encoder on c6. The pixel and masked JEPA arms fall below the random encoder. Their effective rank fell from 9.9 at initialisation to about 5 of 128. The dense arm's rank stayed near 11.
- **Interpretation.** One seed and four inner components give no uncertainty estimate. The margin over the simple probes is 0.007 AP. The dense loss may help mainly by preventing the dimensional collapse seen in the other two arms; this is a hypothesis. The Bootleg ablation (J12) found the opposite in its image recipe, so the two settings differ.
- **Limits.** 500 updates on 4,000 crops are very little pretraining. Absolute AP values are not comparable with the v3 test AP because targets and areas differ. This screen says nothing about route coverage.

## Consequences

1. **G1's formal condition is met.** The plan then moves to the paired development comparison with fixed ridge extraction and an agreed cost. That still needs P_v4 refitted inside the WP0 partitions, the training-only budget and verified breaks.
2. **Compute is not the constraint.** The three arms used 2.5% of the two-hour cap. Longer training, more seeds or a larger encoder need a recorded change to the protocol before any new fit. Rerunning this configuration with more seeds would give the uncertainty that this screen lacks.
3. **Feature rank needs monitoring.** The 4.0 tolerance was nearly reached by the JEPA arm at update 250 (4.06).

## Commands

```sh
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m unittest discover -s tests          # 106 tests
.venv/bin/python -u -m subgrid.jepa_wp1 stage --wp0 runs/jepa-wp0-20261225 --out runs/jepa-wp1-20261225/stage
# copy data.npz, protocol.json, jepa_wp1_worker.py and SHA256SUMS to a temporary directory on the mini, then there:
nohup nice -n 10 python -B jepa_wp1_worker.py run --data data.npz --protocol protocol.json --out run > run.log 2>&1 &
# copy run/ back to runs/jepa-wp1-20261225/incoming/ and check SHA256SUMS, then:
.venv/bin/python -m subgrid.jepa_wp1 score --stage runs/jepa-wp1-20261225/stage --result runs/jepa-wp1-20261225/incoming/run
```

## Output hashes (SHA-256)

| File | SHA-256 |
|---|---|
| `result.json` | `22e73668580fb6e0f7cb2aebf219fb98ee05fd3313ab03cb133b63c9dc81a477` |
| `inner_val_probs.npz` | `6f39f09f9488ff90b7eb0c9eafa66e4fc30022afd718a40f620f25f651c0092c` |
| `score.json` | `31d1e2187d77ee97de545c11969f2c1a75eda05f65259d61e1f48e32040dcfc7` |
| `jepa_wp1.py` | `e9e7ae50576a26de889a1571b908d4e1b5d519a8496604aa866578a6bd9e89ca` |
| Encoder checkpoints | `encoder_{pixel,jepa,dense}.pt` in the same directory, covered by its `SHA256SUMS` |

## Five-seed rerun, 25 December 2026

The user asked for a five-seed rerun after the single-seed screen.

**Rule, fixed before any new seed was fitted.** `SEED_RULE` in [jepa_wp1.py](../subgrid/jepa_wp1.py) sets the seeds to 17, 18, 19, 20 and 21. A seed changes the model initialisation (including the random encoder) and the training crop and mask stream. The data, normalisation, diagnostic batch, reference crops, probe and scoring stay fixed. The dense lead **holds** if dense JEPA passes the diagnostics and beats both same-seed simple probes in at least 4 of 5 seeds, and its mean margin over the better simple probe is positive.

**Code change.** The worker gained `--seed`, accepted only when the seed is listed in the protocol. The new worker hash is `014699f2…868234dd`; the configuration is otherwise unchanged. The `seeds` command summarises the runs. Its first version assumed every arm finished, so it crashed. It now reports each arm over the seeds where it completed and never fills in missing ones.

**Runs.** New stage `runs/jepa-wp1-seeds-20261225/stage`: protocol `95f6a7ea…`, with the same `data.npz` (`93e58623…`) as the first run. The seeds ran one after another on the Mac mini in `/Users/server/subgrid.mMEH0EcJ`, taking 147–184 s each, with checksums checked both ways. Summary: `seed_summary.json`, SHA-256 `fbac5d8d311d5c7cf67f1aaad480451b2e2288d24c0a4ecce41ea7547a00b548`.

**Reproducibility.** Seed 17 reproduced the first run exactly: same stream hash, same diagnostics, and a maximum difference of 0.0 in inner-validation probabilities.

### Results

| Seed | Dense JEPA | Masked JEPA | Masked pixels | Random encoder | Raw + contrasts | Dense margin over the better simple probe |
|---|---:|---:|---:|---:|---:|---:|
| 17 | 0.0484 | 0.0349 | 0.0329 | 0.0408 | 0.0415 | +0.0070 |
| 18 | 0.0450 | stopped | 0.0415 | 0.0415 | 0.0415 | +0.0035 |
| 19 | 0.0491 | stopped | 0.0363 | 0.0460 | 0.0415 | +0.0031 |
| 20 | 0.0492 | 0.0355 | 0.0364 | 0.0434 | 0.0415 | +0.0058 |
| 21 | 0.0528 | stopped | 0.0374 | 0.0357 | 0.0415 | +0.0114 |
| Mean ± SD | **0.0489 ± 0.0028** | 0.0352 (2 seeds) | 0.0369 ± 0.0031 | 0.0415 ± 0.0038 | 0.0415 | +0.0062 |

Values are mean AP over the four inner-validation components. "stopped" means the frozen collapse rule ended the arm at update 250 (effective rank 3.68, 3.72 and 3.92, below 4), so it has no probe result.

- **Rule outcome: the dense lead holds.** Dense JEPA was viable in 5 of 5 seeds. Its paired differences were positive in every seed against raw contrasts (+0.0075 mean), the random encoder (+0.0074) and masked pixels (+0.0120).
- **Masked JEPA** collapsed in three of five seeds. In the two that completed, it was below both simple probes. The masked pixel arm stayed above the collapse limit, with rank 5.3–7.3, against 10.6–11.6 for dense.
- **Mean AP by component over seeds:**

  | Component | Dense | Random | Raw | Pixels |
  |---|---:|---:|---:|---:|
  | c5 | 0.0522 | 0.0457 | 0.0378 | 0.0417 |
  | c6 | 0.0188 | 0.0193 | 0.0171 | 0.0191 |
  | c16 | 0.0413 | 0.0310 | 0.0348 | 0.0395 |
  | c19 | 0.0833 | 0.0699 | 0.0761 | 0.0474 |

  No arm rises clearly above prevalence (0.0156) in c6 (`dev_08`).
- **Interpretation.** In this setting the visible-token loss is what keeps the JEPA objective from losing feature dimensions. Without it, the masked objective is unstable at 500 updates. The dense gain over simple probes is consistent in sign but small, about 0.006 AP, against absolute APs of 2–5 times prevalence. These are still weak-label screens on four components; none measures route coverage.
