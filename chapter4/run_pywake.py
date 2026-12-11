"""Simulate a registered farm with the selected PyWake calibration and plot hub-height flow fields."""
import argparse
import json
from datetime import datetime
import sys
from pathlib import Path

import numpy as np
import pandas as pd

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
args = parser.parse_args()
sys.path.insert(0, str(args.repo.resolve() / "chapter4"))
import joint_pywake as j
from py_wake.flow_map import HorizontalGrid
from matplotlib import pyplot as plt

selected_run = json.loads((args.run / "joint_result.json").read_text())
selected = selected_run["selected"]
layout = farms[args.farm]
x = np.asarray(layout["x_m"], dtype=float)
y = np.asarray(layout["y_m"], dtype=float)
if x.ndim != 1 or x.shape != y.shape or not x.size or not np.isfinite([x, y]).all():
    parser.error(f"Invalid coordinate arrays for {args.farm}")
ids = np.arange(1, x.size + 1)
flow_to = layout["flow_to_deg"] if args.flow_to is None else args.flow_to
wd = 270 - flow_to if args.wind_from is None else args.wind_from
wd %= 360

def offsets(entries):
    values = np.zeros(len(ids))
    for entry in entries:
        tur, angle = entry.split("=")
        if int(tur) not in ids:
            parser.error(f"Unknown turbine {tur}")
        values[int(tur)-1] = float(angle)
    return values

yaw, pitch = offsets(args.yaw), offsets(args.pitch)
bundle = args.repo.resolve() / "deployment/CURRENT/pywake"
table = str(bundle / "pitch_ct_tilt_map.csv")
turbine, _ = j.build_absolute_openfast_3d_turbine(
    bundle / "openfast_absolute_3d_pywake_table_TI6_PROJECTED_CT_BOUNDED.csv",
    diameter_m=240., hub_height_m=150.)
c = j.c
old = c.build_pitch_table_model_cached(table, 240., 150., 1.225)
composite = c.PitchTableModel(turbine=turbine, table=old.table, ws_grid=old.ws_grid,
    pitch_grid=old.pitch_grid, platform_pitch_table=old.platform_pitch_table)
c.build_pitch_table_model_cached = lambda *args: composite
spec = c.CandidateSpec(model="zong", rotor_model="gaussian_overlap", yaw_sign=1,
    tilt_mode="six_plus_csv", fixed_tilt_deg=6., tilt_iterations=2, diameter=240.,
    hub_height=150., rho=1.225, pitch_table=table)
model = c.build_wfm(spec, c.UniformSite(p_wd=[1.], ti=args.ti_percent/100),
    selected["wake_parameters"], selected["crespo_c"][0], selected["crespo_c"][3])
guess = np.full(len(ids), args.ws)
for _ in range(spec.tilt_iterations):
    tilt = c.compute_tilt(composite, guess, pitch, spec.tilt_mode, spec.fixed_tilt_deg)
    sim = model(x, y, wd=[wd], ws=[args.ws], yaw=yaw[:, None, None],
                tilt=tilt[:, None, None], pitch_offset_deg=pitch[:, None, None])
    u = sim.WS_eff.values.ravel()
    guess = np.clip(u, old.ws_grid[0], old.ws_grid[-1])
out = args.out or base / "results" / f"{args.farm}_{datetime.now():%Y%m%d_%H%M%S_%f}"
out.mkdir(parents=True, exist_ok=True)
frame = pd.DataFrame(dict(turbine=ids, x_m=x, y_m=y, yaw_deg=yaw, pitch_offset_deg=pitch,
    tilt_deg=tilt, ws_eff_mps=u, ti_eff_pct=100*sim.TI_eff.values.ravel(),
    power_MW=sim.Power.values.ravel()/1e6))
frame.to_csv(out / "turbines.csv", index=False)
print(frame.round(3).to_string(index=False))
print(f"Farm power {frame.power_MW.sum():.3f} MW | wind-from {wd:.2f} deg | model {selected['model']}")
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
