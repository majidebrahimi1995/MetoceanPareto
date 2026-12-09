"""Joint PyWake pilot using the FAST.Farm observations in a completed FLORIS restart."""
import argparse
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution

ROOT = Path(__file__).resolve().parents[1]
CAL = ROOT / "pywake/calibration"
sys.path[:0] = [str(CAL), str(CAL / "openfast_turbine_calibration"), str(ROOT / "pywake/src")]
import calibrate_pywake_t2 as c
from openfast_absolute_3d_turbine import build_absolute_openfast_3d_turbine


class WindSpeedOutsideTable(ValueError):
    """The candidate's effective speed exceeds the turbine table domain."""


def replay(inputs, wake, ti):
    x, y, wd, ws, tipct, yaw, pitch = inputs
    model = c.build_wfm(spec, c.UniformSite(p_wd=[1.0], ti=tipct / 100), wake, *ti)
    guess = np.full(len(x), ws)
    for _ in range(spec.tilt_iterations):
        tilt = c.compute_tilt(composite, guess, pitch, spec.tilt_mode, spec.fixed_tilt_deg)
        try:
            sim = model(x, y, wd=[wd], ws=[ws], yaw=yaw[:, None, None],
                        tilt=tilt[:, None, None], pitch_offset_deg=pitch[:, None, None])
        except ValueError as exc:
            if str(exc).startswith("Input, ws, with value, ") and " outside range " in str(exc):
                raise WindSpeedOutsideTable(str(exc)) from exc
            raise
        u = sim.WS_eff.values.ravel()
        guess = np.clip(u, composite.ws_grid[0], composite.ws_grid[-1])
    result = np.column_stack((u, sim.TI_eff.values.ravel()*100, sim.Power.values.ravel()/1000))
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite PyWake prediction")
    return result


def pair_inputs(frame):
    for r in frame.itertuples():
        yield ([r.T1_X, r.T2_X], [r.T1_Y, r.T2_Y], 270., r.T1_Mean_RotorEffectiveSpeed_mps,
               r.T1_TI_RotorEffective_pct, np.array([r.Yaw_T1,0.]), np.array([r.Pitch_T1,0.]))


def evaluate(inputs, actual, wake, ti):
    pairs = np.array([replay(case, wake, ti)[1] for case in inputs])
    farms = np.vstack([replay(case, wake, ti) for case in farm_inputs])
    delta = pairs - actual
    error = farms - farm_actual
    total = np.add.reduceat(farms[:,2], starts)
    def speed_loss(e):
        return np.mean((e[:,0]/.25)**2 + .35*(e[:,2]/600)**2)
    losses = np.array([speed_loss(delta), speed_loss(error[exposed]) +
                       .20*np.mean(((total-totals)/(.03*totals))**2),
                       np.mean(delta[:,1]**2), .25*np.mean(error[:,1]**2) +
                       .75*np.mean(error[exposed,1]**2)])
    return losses, pairs, farms, total


def objective(theta):
    w, t = (wake, theta) if stage == "ti" else (theta, ti)
    try:
        loss = evaluate(search_inputs, search_actual, w, t)[0]
    except WindSpeedOutsideTable:
        return float("inf")
    return loss[2:].mean() if stage == "ti" else loss[:2].mean()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("restart", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=20261134)
    args = parser.parse_args()
    pair = pd.read_csv(args.restart / "full_pair_predictions.csv")
    subset = pd.read_csv(args.restart / "pair_search_subset.csv")
    farm = pd.read_csv(args.restart / "greedy_farm_predictions.csv").sort_values(
        ["Farm","MetoceanCase","Turbine"]).reset_index(drop=True)
    if len(pair)!=1176 or not pair.case_key.is_unique or subset.case_key.nunique()!=196 or len(subset)!=196:
        raise ValueError("Expected 1176 unique pair states and 196 search keys")
    if len(farm)!=92 or ("StrategyTag" in farm and not farm.StrategyTag.eq("GREEDY").all()):
        raise ValueError("Expected 92 GREEDY observations")
    farm_inputs, starts = [], []
    for (name, case), rows in farm.groupby(["Farm","MetoceanCase"], sort=False):
        n = {"Staggered":12,"Tampen_full":11}[name]
        if rows.Turbine.tolist()!=list(range(1,n+1)) or len(rows[["WD_deg","WS_mps","TI_pct"]].drop_duplicates())!=1:
            raise ValueError(f"Invalid geometry or metocean rows: {name} {case}")
        r = rows.iloc[0]
        wd = (270.-r.WD_deg)%360.
        print(name, case, "flow-to", r.WD_deg, "PyWake wind-from", wd, flush=True)
        farm_inputs.append((rows.x_m.to_numpy(), rows.y_m.to_numpy(), wd, r.WS_mps,
                            r.TI_pct, np.zeros(n), np.zeros(n)))
        starts.append(rows.index[0])
    if len(starts)!=8:
        raise ValueError("Expected eight farms")
    farm_actual = farm[["Mean_RotorEffectiveSpeed_mps","TI_RotorEffective_pct","Mean_RotPwr"]].to_numpy()
    exposed = farm_actual[:,0] < .98*farm.WS_mps.to_numpy()
    if not exposed.any():
        exposed[:] = True
    totals = np.add.reduceat(farm_actual[:,2], starts)
    cols = ["T2_Mean_RotorEffectiveSpeed_mps","T2_TI_RotorEffective_pct","T2_Mean_RotPwr_kW"]
    search = pair.set_index("case_key").loc[subset.case_key]
    search_inputs, search_actual = list(pair_inputs(search)), search[cols].to_numpy()
    bundle = ROOT / "deployment/CURRENT/pywake"
    pitch_table = str(bundle / "pitch_ct_tilt_map.csv")
    turbine, _ = build_absolute_openfast_3d_turbine(bundle / "openfast_absolute_3d_pywake_table_TI6_PROJECTED_CT_BOUNDED.csv", diameter_m=240., hub_height_m=150.)
    old = c.build_pitch_table_model_cached(pitch_table,240.,150.,1.225)
    composite = c.PitchTableModel(turbine=turbine, table=old.table, ws_grid=old.ws_grid,
             pitch_grid=old.pitch_grid, platform_pitch_table=old.platform_pitch_table)
    c.build_pitch_table_model_cached = lambda *args: composite
    spec = c.CandidateSpec(model="zong", rotor_model="gaussian_overlap", yaw_sign=1,
             tilt_mode="six_plus_csv", fixed_tilt_deg=6., tilt_iterations=2, diameter=240.,
             hub_height=150., rho=1.225, pitch_table=pitch_table)
    cfg = json.loads((bundle/"pywake_absolute3d_calibration.json").read_text())
    wake = np.array(cfg["wake_parameters"])
    ti = np.array(cfg["crespo_c"])[[0,3]]
    args.output.mkdir(parents=True, exist_ok=False)
    initial = (wake.copy(), ti.copy())
    for i, (stage, generations) in enumerate([("speed",6),("ti",5),("speed_final",3)]):
        start = ti if stage=="ti" else wake
        bounds = [(.1,6.),(-2.,-.05)] if stage=="ti" else [(.015,.12),(.15,.60),(0.,1.5)]
        baseline = objective(start)
        if not np.isfinite(baseline):
            raise ValueError(f"{stage} starting parameters have no finite objective")
        print(stage, "incumbent objective", baseline, flush=True)
        with mp.get_context("fork").Pool(int(os.environ.get("NSLOTS","1"))) as pool:
            result = differential_evolution(objective,bounds,x0=start,workers=pool.map,
                    updating="deferred",popsize=8,maxiter=generations,seed=args.seed+i,
                    polish=False,disp=True)
        if result.fun < baseline:
            if stage=="ti":
                ti = result.x
            else:
                wake = result.x
    audits = []
    for label, (w,t) in [("incumbent",initial),("candidate",(wake,ti))]:
        try:
            loss, pp, fp, total = evaluate(list(pair_inputs(pair)),pair[cols].to_numpy(),w,t)
        except WindSpeedOutsideTable as exc:
            if label == "incumbent":
                raise
            audits.append(dict(model=label, rejected=str(exc)))
            continue
        audits.append(dict(model=label,pair_speed=loss[0],farm_speed=loss[1],pair_ti=loss[2],
                           farm_ti=loss[3],full_score=loss.mean(),wake_parameters=w.tolist(),
                           crespo_c=[t[0],cfg["crespo_c"][1],cfg["crespo_c"][2],t[1]]))
        for frame, prediction, name, keys in [(pair,pp,"pair",["case_key"]),
                    (farm,fp,"greedy",["Farm","MetoceanCase","Turbine"])]:
            observed = pair[cols].to_numpy() if name=="pair" else farm_actual
            table = frame[keys].copy()
            for j, field in enumerate(["ws_mps","ti_pct","power_kw"]):
                table["fastfarm_"+field] = observed[:,j]
                table["pywake_"+field] = prediction[:,j]
            table.to_csv(args.output/f"{label}_{name}.csv",index=False)
        fig, axes = plt.subplots(1,3,figsize=(12,4),layout="constrained")
        for ax, observed, predicted, unit in zip(axes,[farm_actual[:,0],farm_actual[:,1],totals/1000],
                    [fp[:,0],fp[:,1],total/1000],["speed (m/s)","TI (%)","farm rotor power (MW)"]):
            ax.scatter(observed,predicted)
            lo,hi = min(observed.min(),predicted.min()),max(observed.max(),predicted.max())
            ax.plot([lo,hi],[lo,hi],"k--")
            ax.set(xlabel="FAST.Farm "+unit,ylabel="PyWake "+unit)
        fig.savefig(args.output/f"{label}_greedy_parity.png",dpi=180)
        plt.close(fig)
    selected = min((audit for audit in audits if "full_score" in audit), key=lambda audit:audit["full_score"])
    (args.output/"joint_result.json").write_text(json.dumps(dict(audits=audits,
        selected=selected,source_restart=str(args.restart.resolve())),indent=2))
    print("Joint audit complete", selected, flush=True)
