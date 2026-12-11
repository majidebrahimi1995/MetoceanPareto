# Job 674612 load assessment

The Chapter 4 CLI and both DEL stages use `SelectedPyWake` in `selected_pywake.py`. It reads the selected candidate from the joint run and the turbine and tilt tables from the deployment directory. It checks the coefficient values for job 674612. The incumbent configuration in the deployment directory is not used for inference. The selection and table files stay external to this module.

From the checkout on the cluster:

```bash
PYTHON=/global-scratch/bulk_pool/mebrahimi/conda-envs/pywake-hgb180/bin/python
"$PYTHON" -I chapter4/check_selected.py
"$PYTHON" -I chapter4/run_pywake.py Tampen_full --ws 8 --ti-percent 5.86 --flow-to 76.2 \
  --yaw 1=15 --yaw 3=-10 --pitch 1=1 --pitch 3=0.5 --no-plot
```

The check compares 11 keyed rows at Tampen 1T with the numerical PyWake outputs in `candidate_greedy.csv` from the joint run. It also checks the rounded 38.331 MW total. The default run is `../results/joint_pywake_20261209_175459` relative to the repository. Use `--run DIR` to point to a copy of that job. The load workflow runs this check first.

For a Python caller started with the same isolated interpreter from the checkout:

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path("chapter4").resolve()))
from selected_pywake import SelectedPyWake

model = SelectedPyWake()
turbines = model.farm("Tampen_full", ws=7.14, ti_percent=5.86, flow_to=76.2)
print(turbines[["turbine", "ws_eff_mps", "ti_eff_pct", "power_MW"]])
```

`simulate(x, y, ws=..., ti_percent=..., flow_to=..., yaw=..., pitch=...)` accepts a custom layout. Controls are signed offsets in degrees and ordered by turbine. Flow-to is CCW from layout +x. PyWake wind-from is (270 − flow-to) modulo 360. Neither call calculates a flow map. The original CLI still writes its contour unless `--no-plot` is given.

## Compare Mild Greedy load corrections

Run `bash chapter4/run_mild_comparison.sh` from the cluster checkout. The command checks all 11 reference turbines against job 674612, fits on the two-turbine CSV, and writes a timestamp-independent, unique result directory. The comparison reads the versioned training and assessment tables from `chapter4/load_inputs/pairs.csv` and `chapter4/load_inputs/greedy.csv`. Use `LOAD_INPUTS` to select another directory, or `PAIRS` and `GREEDY` to override individual files. The launcher accepts the archived 92-row campaign and scores its 46 Mild rows. Environment overrides for the interpreter, run directory, output parent and workers are `PYTHON`, `JOINT_RUN`, `LOAD_OUTPUT` and `NSLOTS` (default 4 workers).

| Output stage | Calculation |
| --- | --- |
| base | Frozen four-channel load surrogate at the Mild anchor using selected PyWake inflow |
| pair | Base times the wake correction learned on T2, with channel strength selected on pair data |
| upstream | Base times the upstream calibration learned on Mild, neutral T1 |
| upstream_pair | Pair prediction times the same upstream calibration |

At each nominal speed (6, 7, 8, 9 m/s) the upstream calibration averages log(observed T1 DEL / base T1 DEL). T1 features use measured effective speed and TI, bounded as in the base replay, zero yaw and pitch, and fixed physical load heading zero. The lookup interpolates these log ratios linearly in ambient speed. The wake model separately learns a residual centered on weak-wake T2 observations. The combined variant tests applying both factors. Fitting and spacing-fold tuning use pair records only. The 400 five-turbine records do not enter this workflow. The large-farm DELs are held out for scoring. Their aerodynamic observations previously contributed to wake calibration.

In the external CSV, `WD_deg` means flow-to, counterclockwise from layout +x. Add `load_wd_deg` in the platform reference frame if independently known. Otherwise the replay assumes the load heading equals the flow-to heading. Both angles and the source of the load heading are exported. Confirm this assumption before interpreting directional errors or transferring a five-turbine heading. The workflow fits no correction against physical direction.

Inspect `fit/upstream_speed_factors.csv` for dimensionless multipliers. In `greedy/`, `scores.csv` reports pooled and per-layout errors at turbine and farm-mean levels, `case_scores.csv` breaks those down by condition, and `greedy_predictions.csv` contains paired predictions and signed percentage error (positive means overprediction). All scores are descriptive. To evaluate an updated external file using a saved fit, rerun only `score-greedy --compare-mild` with that fit's `--model`, the same `--run`, the updated `--greedy` and a new `--out` directory.

## Assess only the wake correction on the two larger farms

From the repository root, set `PYTHON` to the PyWake interpreter and `JOINT_RUN` to the selected job 674612 directory. Set `PAIRS` to `GPR_FASTFarm_final.csv` (or its `pairs.csv` copy), `GREEDY` to the 92-row load and geometry CSV, and `OUT` to a new results directory.

```bash
"$PYTHON" -I chapter4/check_selected.py --run "$JOINT_RUN" &&
"$PYTHON" -I chapter4/run_load_assessment.py fit-pairs \
  --run "$JOINT_RUN" --pairs "$PAIRS" --workers 4 --out "$OUT/fit" &&
"$PYTHON" -I chapter4/run_load_assessment.py score-greedy --pair-only \
  --run "$JOINT_RUN" --model "$OUT/fit/load_models.joblib" \
  --greedy "$GREEDY" --out "$OUT/greedy"
```

The pair campaign has fixed physical load heading and flow-to of zero. The receiver position varies. Signed along-wind and crosswind distance encode this displacement. The base uses the four frozen OpenFAST outputs at the reference seas. The pair GPR models the downstream departure from a weak-wake reference. Free-stream correction tends to zero with the modeled deficit. Cases outside the supported geometry use the base prediction. The 400 five-turbine records are unnecessary for this comparison. See `fit/pair_strengths.csv` for the channel weights selected on pair data and `greedy/scores.csv` for the external comparison.

## Reproduce the load study

Place the four CSVs from the companion input bundle in `../load_inputs` and submit from the repository root:

```bash
qsub chapter4/run_load_assessment.sge
```

Defaults are 16 slots on meccsys1.q@node-m-12.local and the pywake-hgb180 interpreter. Environment overrides are `LOAD_INPUTS`, `JOINT_RUN`, `LOAD_OUTPUT` and `PYTHON`, passed with `qsub -v`. The output is a fresh subdirectory of `../results`. The fit and external assessment run in separate processes. The fit command has no external evaluation input.

| File | Role |
| --- | --- |
| pairs.csv | GPR_FASTFarm_final.csv, 2,324 two-turbine states averaged over six seeds. |
| five.csv | The four FAST.Farm targets for each of the 400 five-turbine records, matched by farm, centroid, strategy, turbine. The supplied copy uses the FAST.Farm columns from predictions_connected_ALL_5T.csv. |
| setpoints.csv | Selected controls for the 80 five-turbine states from the exact-direction optimizer export. |
| greedy.csv | Evaluation only. Contains the 92 five-seed-averaged Greedy DEL records with their geometry and ambient conditions. |

The five-turbine replay uses the repository's canonical FAST.Farm rotation and separate physical load direction, with C2 at 167.83°. The external replay uses the archived farm coordinates and flow-to angles. External load heading defaults to that archived angle in the layout frame. If the support has a separate reference heading, supply the independently documented `load_wd_deg` column in greedy.csv. Headings must not be selected by minimizing held-out load errors.

The three assessment stages are:

1. **Base.** Evaluate the two OpenFAST base anchors on local PyWake speed and TI. Log-interpolate by wave height for the five intermediate seas. External cases lie at the anchors. No learned intermediate-sea correction is loaded. Effective speed and TI for this DEL evaluator are bounded to the archived training range. Each row records whether bounding occurred; the original PyWake outputs remain available.
2. **Pair GPR.** Fit a log correction for each load and anchor sea, centered on the weak-wake training residual at matched speed. Inputs are signed along-wind and crosswind distance in units of 240 m, source yaw and pitch, and nominal ambient speed. Inflow replay follows the calibration code's T1 effective-speed and TI convention. A smooth gate based on local deficit attenuates the correction near free stream. Use a single geometrically eligible unwaked source (±15°, 7–9D), neutral receiver and supported controls. Farm TI and intermediate seas represent transfer. Other geometries retain the base estimate. Leave an entire spacing out for each reported pair fold.
   The pair GPR strength is chosen per channel from 0, 0.5 and 1 using neutral T1 actions and spacing-held-out MARE from the pair campaign. Nested spacing folds assess that choice. Zero retains the base prediction.
3. **Farm control-response GPR.** Fit only the difference between observed and predicted log(controlled / Greedy) at the same turbine and metocean condition. The covariance models the difference between the controlled features and the matching Greedy features. Consequently the correction is exactly zero in log space at Greedy, even if the intermediate seas have a common absolute offset. The intermediate-sea training ratios use a log blend of the two frozen base anchors as a baseline. External Mild and Normal predictions select their respective base anchors. No learned sea-state correction is used. Control-by-sea interactions may still affect transfer. The 92 Greedy cases can assess only absolute transfer of the first stages. Assess the control-response model on held-out five-turbine centroids.

**Turbine protection.** The function `turbine_constraints(candidate, greedy, tau=1.025)` returns one inequality per turbine and channel (candidate DEL / Greedy DEL minus tau). Feasibility requires every entry to be nonpositive. Evaluate both predictions with the same model and same condition. Use the farm GPR with neutral PyWake features from the same turbine, even if the candidate is yawed or derated. The runner audits the 70 held-out controlled actions and writes `local_load_ratios.csv`, `protection_by_channel.csv`, and `protection_by_action.csv`. A false-safe action has all four channels within the limit at every turbine in the model and at least one FAST.Farm exceedance. Existing optimizer runs keep their configured backend. Validate the new model before activating it for setpoint selection.

Only two- and five-turbine DELs enter model fitting. No large-farm DELs enter training, tuning, normalization, model selection or uncertainty calibration. The frozen aerodynamic model previously used the 92 large-farm aerodynamic observations during calibration. The fitted GPs supply posterior means; calibrated uncertainty intervals are outside this run.

Both score files report MAE, MARE, RMSE, NRMSE and signed bias per load, layout and pooled. NRMSE is 100 × RMSE / mean observed DEL. For the farm-level scores, average turbine predictions and reference loads within farm/condition/strategy before computing errors. Turbine-level scores use all seed-averaged rows individually. The four channels are evaluated in their respective native DEL units. The final external comparison includes eight farm means and 92 turbine records. Five-turbine controlled changes are also exported relative to the matching Greedy turbine in the same held-out centroid.

Use `fit/five_held_out.csv` for the five-turbine cross-validation, `fit/load_models.joblib` for fitted coefficients, and `greedy/greedy_predictions.csv` and `greedy/greedy_farm_condition_means.csv` for the external assessment. A lower development error does not guarantee a lower external error.

For a reference-sea optimizer, construct one `ProtectedLoadCase` per environmental condition. Set `load_wd` from the physical platform-relative heading for that case. The declared farm must exist in the shared model's registry. A candidate is admissible only if every entry of its constraint matrix is nonpositive.

```python
from protected_loads import ProtectedLoadCase

case = ProtectedLoadCase(model, correction_file, "Tampen_full", ws=7.14, ti_percent=5.86,
                         flow_to=76.2, load_wd=platform_relative_heading, sea="Mild")
turbines, constraints = case.evaluate(yaw_offsets_deg, pitch_offsets_deg, tau=1.025)
feasible = (constraints <= 0).all()
```

### Predict a new Mild Greedy case

Use the fitted correction bundle with the same PyWake calibration. Supply the actual layout flow-to and the independently established platform-relative load heading. For example, to reproduce the assumption in the archived Tampen 1T comparison:

```bash
"$PYTHON" -I chapter4/predict_mild_greedy.py --model "$OUT/fit/load_models.joblib" \
  --run "$JOINT_RUN" --farm Tampen_full --ws 7.14 --ti-percent 5.86 \
  --flow-to 76.2 --load-wd 76.2 --out "$OUT/tampen_mild.csv"
```

This predictor uses zero yaw and pitch offsets, the Mild anchor (2 m, 8 s), and the calibrated speed range of 6–9 m/s. Predictions require no FAST.Farm labels.
