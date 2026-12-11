"""Compare the job 674612 Tampen 1T case against its 11 archived predictions."""

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from selected_pywake import DEFAULT_RUN, SelectedPyWake


def check(run, engine):
    ref = pd.read_csv(
        Path(run) / "candidate_greedy.csv",
        usecols=[
            "Farm",
            "MetoceanCase",
            "Turbine",
            "pywake_ws_mps",
            "pywake_ti_pct",
            "pywake_power_kw",
        ],
    )
    ref = ref[(ref.Farm == "Tampen_full") & (ref.MetoceanCase == "1T")].sort_values("Turbine")
    result = engine.farm("Tampen_full", ws=7.14, ti_percent=5.86, flow_to=76.2)
    np.testing.assert_array_equal(ref.Turbine, np.arange(1, 12))
    np.testing.assert_array_equal(result.turbine, ref.Turbine)
    actual = result[["ws_eff_mps", "ti_eff_pct", "power_MW"]].to_numpy() * [1, 1, 1000]
    expected = ref[["pywake_ws_mps", "pywake_ti_pct", "pywake_power_kw"]].to_numpy()
    np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(result.power_MW.sum(), 38.331, rtol=0, atol=0.0005)
    print(
        f"11/11 turbines matched. Rotor power {result.power_MW.sum():.8f} MW. "
        f"Max differences (m/s, TI percentage points, kW): {np.abs(actual-expected).max(axis=0)}"
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    args = parser.parse_args()
    check(args.run, SelectedPyWake(run=args.run))
