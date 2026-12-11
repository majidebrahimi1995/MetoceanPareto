"""Best-found static Pmax for the eight large-farm validation cases."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from selected_pywake import SelectedPyWake
from joint_pywake import c


class FarmPower:
    """Evaluate independent commands as PyWake time samples at a fixed inflow."""

    def __init__(self, engine, case):
        self.engine = engine
        self.case = case
        self.layout = engine.farms[case.farm]
        self.n = len(self.layout["x_m"])
        self.wd = (270.0 - case.flow_to_deg) % 360

    def scalar(self, command):
        yaw, pitch = np.split(command, 2)
        return self.engine.farm(self.case.farm, ws=self.case.ws_mps,
                                ti_percent=self.case.ti_percent, flow_to=self.case.flow_to_deg,
                                yaw=yaw, pitch=pitch)

    def evaluate(self, commands):
        yaw, pitch = np.split(np.atleast_2d(commands).T, 2, axis=0)
        size = yaw.shape[1]
        ws = np.full(size, self.case.ws_mps)
        guess = np.broadcast_to(ws, yaw.shape)
        engine = self.engine
        model = engine._wake_model(self.case.ti_percent)
        for _ in range(engine.spec.tilt_iterations):
            tilt = c.compute_tilt(engine.composite, guess, pitch, engine.spec.tilt_mode,
                                  engine.spec.fixed_tilt_deg).reshape(yaw.shape)
            sim = model(self.layout["x_m"], self.layout["y_m"], ws=ws,
                        wd=np.full(size, self.wd), time=True, yaw=yaw, tilt=tilt,
                        pitch_offset_deg=pitch)
            guess = np.clip(sim.WS_eff.values, *engine.composite.ws_grid[[0, -1]])
        power = sim.Power.sum("wt", skipna=False).values / 1e6
        if not np.isfinite(power).all():
            raise ValueError("Nonfinite farm power")
        return power


def search(farm, initial, joint, seeds):
    n = farm.n
    bounds = [(-20., 20.)] * n + ([(0., 3.)] * n if joint else [])
    dimensions = len(bounds)

    def objective(population):
        commands = np.atleast_2d(population.T)
        if not joint:
            commands = np.column_stack((commands, np.zeros_like(commands)))
        return -farm.evaluate(commands)

    best = initial[:dimensions].copy()
    best_power = -objective(best).item()
    for seed in seeds:
        result = differential_evolution(objective, bounds, seed=seed, x0=best,
                                        vectorized=True, updating="deferred", popsize=5,
                                        maxiter=60, tol=1e-7, polish=False)
        if -result.fun > best_power:
            best, best_power = result.x.copy(), -result.fun

    # Refine the DE result and the nested feasible incumbent independently.
    for start in (initial[:dimensions], best.copy()):
        trial = start.copy()
        value = -objective(trial).item()
        for yaw_step, pitch_step in [(5., 1.), (1., .25), (.25, .05)]:
            for _ in range(8):
                previous = value
                for i, (low, high) in enumerate(bounds):
                    step = yaw_step if i < n else pitch_step
                    points = np.unique(np.clip([trial[i]-step, trial[i], trial[i]+step,
                                                low, high, 0.], low, high))
                    group = np.tile(trial, (len(points), 1))
                    group[:, i] = points
                    scores = -objective(group.T)
                    k = np.argmax(scores)
                    if scores[k] > value + 1e-9:
                        trial, value = group[k].copy(), scores[k]
                if value - previous < 1e-8:
                    break
        if value > best_power:
            best, best_power = trial, value
    # A pitch change can pay off only after yaw moves to a different basin.
    # Scan yaw and pitch together for one turbine at a time around the best farm.
    for coarse, yaw_grid, pitch_grid in [(True, np.arange(-20, 21, 5), np.arange(0, 3.1, .5)),
                                         (False, np.arange(-1, 1.1, .25), np.arange(-.3, .31, .05))]:
        for _ in range(5):
            previous = best_power
            for i in range(n):
                angles = yaw_grid if coarse else np.clip(best[i] + yaw_grid, -20, 20)
                offsets = [0.]
                if joint:
                    offsets = pitch_grid if coarse else np.clip(best[n+i] + pitch_grid, 0, 3)
                angles, offsets = np.meshgrid(np.unique(angles), np.unique(offsets))
                group = np.tile(best, (angles.size, 1))
                group[:, i] = angles.ravel()
                if joint:
                    group[:, n+i] = offsets.ravel()
                scores = -objective(group.T)
                k = np.argmax(scores)
                if scores[k] > best_power + 1e-9:
                    best, best_power = group[k].copy(), scores[k]
            if best_power - previous < 1e-8:
                break
    command = best if joint else np.r_[best, np.zeros(n)]
    frame = farm.scalar(command)
    np.testing.assert_allclose(frame.power_MW.sum(), best_power, atol=1e-8, rtol=1e-9)
    return command, frame


def solve(row, seeds):
    from types import SimpleNamespace
    case = SimpleNamespace(**row)
    farm = FarmPower(SelectedPyWake(run=None), case)
    zero = np.zeros(2*farm.n)
    greedy = farm.scalar(zero)
    baseline = greedy.power_MW.sum()
    if case.case == "1T":
        np.testing.assert_allclose(baseline, 38.331, atol=.0005, rtol=0)
    rng = np.random.default_rng(42)
    probes = np.column_stack((rng.uniform(-20,20,(3,farm.n)), rng.uniform(0,3,(3,farm.n))))
    np.testing.assert_allclose(farm.evaluate(probes),
                               [farm.scalar(p).power_MW.sum() for p in probes], rtol=1e-9)
    frames = [greedy]
    command = zero
    for joint in (False, True):
        command, frame = search(farm, command, joint, seeds)
        frames.append(frame)
    rows, turbines = [], []
    for mode, frame in zip(("greedy", "yaw_only", "yaw_pitch"), frames):
        power = frame.power_MW.sum()
        rows.append(dict(**row, wind_from_deg=farm.wd, mode=mode, power_MW=power,
                         gain_vs_greedy_pct=100*(power/baseline-1)))
        turbines.append(frame.assign(farm=case.farm, case=case.case, mode=mode))
    print(case.case, [round(r["power_MW"], 5) for r in rows], flush=True)
    return rows, turbines


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--extra-restart", action="store_true",
                        help="Run a second search per case using seeds 3301 and 4409")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cases = pd.read_csv(HERE / "cases.csv").to_dict("records")
    seeds = [(1103, 2207)]
    if args.extra_restart:
        seeds.append((3301, 4409))
    jobs = [(case, pair) for pair in seeds for case in cases]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(solve, *zip(*jobs)))
    summary = pd.DataFrame([row for rows, _ in results for row in rows])
    summary["restart"] = [i // len(cases) + 1 for i in range(len(jobs)) for _ in range(3)]
    frames = [frame.assign(restart=row_id // len(cases) + 1)
              for row_id, (_, tables) in enumerate(results) for frame in tables]
    turbines = pd.concat(frames)
    keys = ["farm", "case", "mode"]
    winners = summary.loc[summary.groupby(keys, sort=False).power_MW.idxmax()]
    args.out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.out / "restarts.csv", index=False)
    winners.to_csv(args.out / "summary.csv", index=False)
    turbines.merge(winners[keys + ["restart"]], on=keys + ["restart"],
                   validate="many_to_one").to_csv(args.out / "turbines.csv", index=False)
