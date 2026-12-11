"""Predict four Mild Greedy DEL variants for a farm without FAST.Farm observations."""

import argparse
from pathlib import Path

import sys
import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_load_assessment import DEFAULT_RUN, apply_pairs, apply_upstream_speed, assets, replay


def predict_mild_greedy(model, farm, ws, ti_percent, flow_to, load_wd, run=DEFAULT_RUN):
    """Use a fitted pair model and the selected job 674612 PyWake calibration."""
    if not np.isfinite([ws, ti_percent, flow_to, load_wd]).all() or ti_percent < 0:
        raise ValueError("Expected finite inputs and nonnegative ambient TI (%)")
    layout = assets(run)[0].farms[farm]
    x, y = layout["x_m"], layout["y_m"]
    neutral = np.zeros(len(x))
    frame = replay((run, x, y, ws, ti_percent, flow_to, neutral, neutral, load_wd, 2.0, ws))
    frame["Farm"], frame["flow_to_deg"] = farm, flow_to
    frame["load_heading_source"] = "explicit"
    return apply_upstream_speed(apply_pairs(frame, model["pair"], model["strength"]), model["upstream"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--farm", required=True)
    parser.add_argument("--ws", type=float, required=True)
    parser.add_argument("--ti-percent", type=float, required=True)
    parser.add_argument("--flow-to", type=float, required=True, help="CCW degrees from layout +x")
    parser.add_argument("--load-wd", type=float, required=True, help="Platform-relative degrees")
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    frame = predict_mild_greedy(joblib.load(args.model), args.farm, args.ws, args.ti_percent,
                                args.flow_to, args.load_wd, args.run)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
