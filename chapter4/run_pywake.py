"""Simulate a registered farm with the selected PyWake calibration and plot hub-height flow fields."""
import argparse
import json
from datetime import datetime
import sys
from pathlib import Path

import numpy as np

repo = Path(__file__).resolve().parents[1]
base = repo.parent
farms = json.loads(Path(__file__).with_name("farms.json").read_text())
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("farm", choices=sorted(farms))
parser.add_argument("--ws", type=float, default=8.)
parser.add_argument("--ti-percent", type=float, default=5.86)
direction = parser.add_mutually_exclusive_group()
direction.add_argument("--flow-to", type=float, help="Degrees counterclockwise from layout +x (default from farms.json)")
direction.add_argument("--wind-from", type=float, help="PyWake meteorological degrees clockwise from north")
parser.add_argument("--yaw", action="append", default=[], metavar="TURBINE=DEG")
parser.add_argument("--pitch", action="append", default=[], metavar="TURBINE=DEG")
parser.add_argument("--repo", type=Path, default=repo)
parser.add_argument("--run", type=Path, default=base / "results/joint_pywake_20261209_175459")
parser.add_argument("--out", type=Path)
parser.add_argument("--no-plot", action="store_true")
args = parser.parse_args()
sys.path.insert(0, str(args.repo.resolve() / "chapter4"))
from selected_pywake import SelectedPyWake

engine = SelectedPyWake(args.repo.resolve(), args.run)
layout = engine.farms[args.farm]
ids = np.arange(1, len(layout["x_m"])+1)
flow_to = layout["flow_to_deg"] if args.flow_to is None else args.flow_to
if args.wind_from is not None:
    flow_to = (270. - args.wind_from) % 360.
wd = (270. - flow_to) % 360.

def offsets(entries):
    values = np.zeros(len(ids))
    for entry in entries:
        tur, angle = entry.split("=")
        if int(tur) not in ids:
            parser.error(f"Unknown turbine {tur}")
        values[int(tur)-1] = float(angle)
    return values

yaw, pitch = offsets(args.yaw), offsets(args.pitch)
frame, sim = engine.farm(args.farm, ws=args.ws, ti_percent=args.ti_percent, flow_to=flow_to,
                         yaw=yaw, pitch=pitch, return_sim=True)
x, y = frame.x_m.to_numpy(), frame.y_m.to_numpy()
out = args.out or base / "results" / f"{args.farm}_{datetime.now():%Y%m%d_%H%M%S_%f}"
out.mkdir(parents=True, exist_ok=True)
frame.to_csv(out / "turbines.csv", index=False)
print(frame.round(3).to_string(index=False))
print(f"Farm power {frame.power_MW.sum():.3f} MW | wind-from {wd:.2f} deg | model {engine.selected['model']}")
if args.no_plot:
    print(out.resolve())
    sys.exit(0)
from py_wake.flow_map import HorizontalGrid
from matplotlib import pyplot as plt

gx = np.linspace(x.min()-1200, x.max()+1200, 221)
gy = np.linspace(y.min()-1200, y.max()+1200, 221)
flow = sim.flow_map(HorizontalGrid(x=gx, y=gy, h=150.))
fig, axes = plt.subplots(1, 2, figsize=(12, 6), constrained_layout=True)
for ax, field, label in zip(axes, [flow.WS_eff, 100*flow.TI_eff],
                             ["Hub-height wind speed (m/s)", "Hub-height turbulence intensity (%)"]):
    z = field.squeeze().transpose("y", "x")
    panel = ax.contourf(gx/1000, gy/1000, z.values, levels=24, cmap="viridis")
    fig.colorbar(panel, ax=ax, shrink=.75)
    ax.scatter(x/1000, y/1000, s=12, c="white", edgecolors="black", linewidths=.6)
    for k, xx, yy in zip(ids, x, y):
        ax.annotate(str(k), (xx/1000, yy/1000), xytext=(3,3), textcoords="offset points",
                    fontsize=8, bbox=dict(facecolor="white", alpha=.75, pad=.1, edgecolor="none"))
    ax.set(title=label, xlabel="Layout x (km)", ylabel="Layout y (km)", aspect="equal")
fig.suptitle(f"{args.farm} | {args.ws:g} m/s | TI {args.ti_percent:g}% | wind from {wd:g}°")
fig.savefig(out / "contours.png", dpi=200)
print(out.resolve())
