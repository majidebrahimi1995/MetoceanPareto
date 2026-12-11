#!/usr/bin/env bash
# Run from any directory after placing pairs.csv and greedy.csv in ../load_inputs.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(dirname "$here")
inputs=${LOAD_INPUTS:-"$repo/../load_inputs"}
run=${JOINT_RUN:-"$repo/../results/joint_pywake_20261209_175459"}
python_bin=${PYTHON:-/global-scratch/bulk_pool/mebrahimi/conda-envs/pywake-hgb180/bin/python}
workers=${NSLOTS:-4}
out_root=${LOAD_OUTPUT:-"$repo/../results"}
mkdir -p "$out_root"
out=$(mktemp -d "$out_root/mild_greedy_XXXXXXXX")
echo "Writing comparison to $out"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
"$python_bin" -I "$here/check_selected.py" --run "$run"
"$python_bin" -I "$here/run_load_assessment.py" fit-pairs --run "$run" \
    --pairs "${PAIRS:-$inputs/pairs.csv}" --workers "$workers" --out "$out/fit"
"$python_bin" -I "$here/run_load_assessment.py" score-greedy --compare-mild --run "$run" \
    --model "$out/fit/load_models.joblib" --greedy "${GREEDY:-$inputs/greedy.csv}" \
    --workers "$workers" --out "$out/greedy"
echo "Mild Greedy scores: $out/greedy/scores.csv"
