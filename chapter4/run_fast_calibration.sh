#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
inputs="$root/deployment/CURRENT/pywake"
data=${1:?Supply the FAST.Farm two-turbine calibration CSV}
out=${2:?Supply a new calibration output directory}
if [[ -e "$out" ]]; then echo "Choose a fresh output directory: $out" >&2; exit 1; fi
exec "${PYTHON:-python3}" "$root/pywake/calibration/openfast_turbine_calibration/refit_absolute3d_seeded_all_data_corrected.py" \
  --main "$root/pywake" --data "$data" --output-dir "$out" \
  --table3d "$inputs/openfast_absolute_3d_pywake_table_TI6_PROJECTED_CT_BOUNDED.csv" \
  --old-pitch-table "$inputs/pitch_ct_tilt_map.csv" \
  --incumbent-json "$inputs/pywake_absolute3d_calibration.json" \
  --workers "${NSLOTS:-1}" --maxiter-ws 6 --popsize-ws 8 --maxiter-ti 5 --popsize-ti 8
