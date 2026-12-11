"""Replay saved static controls and compare PyWake hub-height flow fields."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from py_wake.flow_map import HorizontalGrid

from optimize import SelectedPyWake


def plot_case(job):
    directory, farm, case = job
    summary = pd.read_csv(directory / "summary.csv")
    controls = pd.read_csv(directory / "turbines.csv")
    engine = SelectedPyWake(run=None)
    layout = engine.farms[farm]
    x, y = np.array(layout["x_m"]), np.array(layout["y_m"])
    grid = HorizontalGrid(x=np.linspace(x.min()-1200, x.max()+1200, 181),
                          y=np.linspace(y.min()-1200, y.max()+1200, 181), h=150.)
    fields = []
    modes = [("greedy", "Greedy"), ("yaw_only", "Yaw only"), ("yaw_pitch", "Yaw + pitch")]
    for mode, title in modes:
        def select(table):
            return table[(table.farm == farm) & (table.case == case) & (table["mode"] == mode)]
        row, = select(summary).itertuples()
        commands = select(controls).sort_values("turbine")
        np.testing.assert_array_equal(commands.turbine, np.arange(1, len(x)+1))
        frame, sim = engine.farm(farm, ws=row.ws_mps, ti_percent=row.ti_percent,
                                 flow_to=row.flow_to_deg, yaw=commands.yaw_deg.to_numpy(),
                                 pitch=commands.pitch_offset_deg.to_numpy(), return_sim=True)
        np.testing.assert_allclose(frame.power_MW, commands.power_MW, rtol=1e-8, atol=1e-8)
        np.testing.assert_allclose(frame.power_MW.sum(), row.power_MW, rtol=1e-8)
        flow = sim.flow_map(grid)
        fields.append((title, row.power_MW, flow.WS_eff.squeeze().transpose("y","x"),
                       100 * flow.TI_eff.squeeze().transpose("y","x")))
    fig, axes = plt.subplots(2, 3, figsize=(14, 9), constrained_layout=True, sharex=True, sharey=True)
    for k, unit in enumerate(["Wind speed (m/s)", "Turbulence intensity (%)"]):
        arrays = [f[k+2] for f in fields]
        low, high = min(float(a.min()) for a in arrays), max(float(a.max()) for a in arrays)
        levels = np.linspace(low, max(low + 1e-6, high), 31)
        for ax, (title, power, *_), a in zip(axes[k], fields, arrays):
            panel = ax.contourf(a.x/1000, a.y/1000, a, levels=levels)
            ax.scatter(x/1000, y/1000, s=12, color="white", edgecolors="black", linewidths=.5)
            ax.set_aspect("equal")
            if k == 0:
                ax.set_title(f"{title} | {power:.3f} MW")
            else:
                ax.set_xlabel("Layout x (km)")
        axes[k,0].set_ylabel("Layout y (km)")
        fig.colorbar(panel, ax=list(axes[k]), label=unit, shrink=.8)
    fig.suptitle(f"{farm} {case} | {row.ws_mps:g} m/s | TI {row.ti_percent:g}% | "
                 f"wind from {row.wind_from_deg:g}° | height 150 m")
    fig.savefig(directory / "contours" / f"{farm}_{case}.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    pairs = pd.read_csv(args.results / "summary.csv")[["farm","case"]].drop_duplicates()
    (args.results / "contours").mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(plot_case, [(args.results, *p) for p in pairs.itertuples(index=False, name=None)]))
