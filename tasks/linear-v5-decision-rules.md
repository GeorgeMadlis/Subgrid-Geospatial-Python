# v5 decision rules (written 2026-12-11 before the v5 U-Net variant results and before any test-AOI output)

1. **LAS map.** Candidates: UNET_L (v4, single task), UNET_LP_s0 (two heads, 13 layers), UNETS_LP_s0
   (two heads, 13 layers + 60 strip features), UNET_LP_E5_s0 (two heads, edge-negative weight 5).
   Choose the one with the highest development F-score (all LAS classes) of NMS centrelines + NFA at
   log10 eps = 0. If two are within 0.01, choose the simpler (fewer channels, no edge weight, single task first).
2. **Seeds.** Train the chosen configuration with seeds 1 and 2 as well; the protocol uses the mean of the
   three seed probability maps (out-of-fold on development, final fits on test).
3. **Power map.** The power head of the chosen two-head model; if the single-task UNET_L wins, a single-task
   power U-Net with the same settings and seeds.
4. **Centrelines.** NMS if its development F-score (LAS) is higher than the skeleton's for the chosen map;
   otherwise skeleton. log10 eps = 0 for the LAS output.
5. **Stage B.** Candidates from the chosen centrelines at log10 NFA < 8, united with power-map and P_v4
   lines (deduplicated); extended features (strip/edge contrasts, straight runs) only if they raise the
   development power F-score at p >= 0.5 by at least 0.01 over v4 features on the same candidates.
   Primary power output: p_power >= 0.5 (highest development F in the 2026-12-11 morning run);
   secondary: 0.3, 0.7, 0.8, 0.9.
6. **Test.** Run `python -m subgrid.linear_v5 test` once, after `protocol_v5.json` is committed.
   Report every pre-declared output, whatever the result. Baselines on test: v4 L_v4 skeleton + NFA (LAS),
   v4 P_v4 + NFA (power). 95% intervals from a 2 km tile bootstrap (200 x 200 px tiles).
