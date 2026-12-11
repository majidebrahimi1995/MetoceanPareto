# Large-farm static Pmax

Eight fixed inflows, each evaluated with Greedy, yaw-only, and joint yaw–pitch commands. The objective is the sum of turbine rotor power in MW from the job 674612 calibrated PyWake model. Command bounds match the earlier centroid pilot, with yaw from −20° to +20° and pitch offset from 0° to 3°. Greedy sets both to zero. The result is a best-found feasible command.

## Reproduce

From the repository root in an environment with PyWake 2.6.20 and its h5py backend:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python chapter4/pmax/optimize.py --workers 8 --out results/large_farm_pmax
```

The committed run used Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, pandas 3.1.2 and PyWake 2.6.20.

## Inputs and checks

- The eight rows in cases.csv come from [the large-farm Greedy inputs](https://github.com/majidebrahimi1995/MetoceanPareto/blob/244fd4f83aef6074888e24545a7bd12fd6591ebc/chapter4/load_inputs/greedy.csv). The layout coordinates were checked by turbine ID against chapter4/farms.json.
- The source WD_deg is flow-to, counterclockwise from layout +x. PyWake wind-from is (270 − flow_to_deg) modulo 360. Use the fixed layout coordinates in their recorded order for every case.
- SelectedPyWake(run=None) uses the wrapper's frozen WAKE and CRESPO coefficients and the deployed OpenFAST 3D turbine table. The usual constructor still loads and verifies the external calibration result.
- Each case checks independent batched commands against individual calls to SelectedPyWake.farm. Every winning command is replayed with that scalar wrapper. Tampen 1T Greedy also has an archived 38.331 MW reference.

## Search and outputs

Each mode uses two seeded differential-evolution searches (1103 and 2207, up to 60 generations each, population multiplier 5). The yaw-only search retains Greedy as a feasible candidate. The joint search retains the yaw-only winner. Bounded coordinate refinement and a per-turbine coupled yaw–pitch grid search refine the incumbents. Time samples in the batched calculation are independent steady-state PyWake evaluations.

- results/summary.csv contains case inputs, both direction conventions, farm rotor power and gain versus same-case Greedy.
- results/turbines.csv contains full-precision commands in degrees, turbine IDs, coordinates, tilt, rotor-effective wind speed, TI and power. Select rows by farm, case and mode and sort by turbine before exporting commands. A controller expecting pitch in radians requires conversion.

## Cluster run with contours

On the cluster, update the existing checkout and submit from the repository root:

```bash
cd /global-scratch/bulk_pool/mebrahimi/zero_model/Main_model/chapter4/MetoceanPareto
git switch chapter4/pywake-fast-calibration
git pull --ff-only origin chapter4/pywake-fast-calibration
job=$(qsub -terse chapter4/pmax/run.sge)
echo "$job"
qstat -u "$USER"
```

The SGE job requests 16 SMP slots on meccsys1.q@node-m-9.local and uses the existing pywake-hgb180 Python environment. It runs two independent starts per case in parallel. Each performs yaw-only followed by joint yaw–pitch using a pair of DE seeds. The second pair is 3301 and 4409. The highest absolute MW across starts is retained for each mode.

```bash
out="../results/pmax_${job}"
cat "$out/summary.csv"
ls "$out/contours"
```

restarts.csv records both runs. The eight PNGs each compare Greedy, yaw-only and joint commands at hub height with shared color limits across modes. To plot a previous run without repeating optimization, pass its output directory to contours.py:

```bash
/global-scratch/bulk_pool/mebrahimi/conda-envs/pywake-hgb180/bin/python chapter4/pmax/contours.py --results chapter4/pmax/results --workers 1
```
