"""Fit on pairs and five-turbine cases; score external Greedy loads in a separate invocation."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from selected_pywake import ROOT, DEFAULT_RUN, SelectedPyWake
from load_correction import (
    CHANNELS,
    columns,
    baseline,
    select_sources,
    fit_pairs,
    fit_upstream_speed,
    apply_upstream_speed,
    apply_pairs,
    fit_farm,
    apply_farm,
    score,
    protection_report,
)
from rotation_convention import canonical_state_from_rotation, layout_rotation_from_physical_wd

sys.path.insert(0, str(ROOT / "optimization_pareto/simple_cross_validation"))
import run_all_validation as validation

KEYS = ["Farm", "MetoceanCase", "StrategyTag", "Turbine"]
ACTUAL = [
    "DEL_TowerBase_Max_NoGoodman",
    "DEL_BladeRoot_Max_FixedMean",
    "DEL_YawBearing_Max_NoGoodman",
]
STAGES = ["base", "pair", "farm"]


@lru_cache(maxsize=1)
def assets(run):
    return SelectedPyWake(run=run), joblib.load(ROOT / "models/october_20261013/base.joblib")


def replay(task):
    run, x, y, speed, ti, flow, yaw, pitch, heading, hs, nominal = task
    engine, pack = assets(run)
    f = engine.simulate(x, y, ws=speed, ti_percent=ti, flow_to=flow, yaw=yaw, pitch=pitch)
    f["ambient_ws"], f["deficit"] = nominal, 1 - f.ws_eff_mps / speed
    f["load_wd"], f["hs"] = heading, hs
    return baseline(select_sources(f, flow), pack)


def batch(tasks, workers):
    if workers == 1:
        return list(map(replay, tasks))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(replay, tasks, chunksize=8))


def pair_data(path, run, workers):
    d = pd.read_csv(path)
    if not (
        len(d) == 2324
        and set(d.Spacing_D) == {7, 8, 9}
        and set(d.WaveCase) == {"Mild", "Normal"}
        and d.SeedCount.eq(6).all()
        and d.DEL_UniqueSeedCount.eq(6).all()
        and d.Yaw_T2.eq(0).all()
        and d.Pitch_T2.eq(0).all()
        and np.allclose(d.TI, 0.06)
        and np.allclose(d.WD_physical_deg, -d.Rotation_deg)
    ):
        raise ValueError("Expected the six-seed neutral-receiver pair campaign")
    tasks = [
        (
            run,
            [r.T1_X, r.T2_X],
            [r.T1_Y, r.T2_Y],
            r.T1_Mean_RotorEffectiveSpeed_mps,
            r.T1_TI_RotorEffective_pct,
            0.0,
            [r.Yaw_T1, 0.0],
            [r.Pitch_T1, 0.0],
            0.0,
            {"Mild": 2, "Normal": 6}[r.WaveCase],
            r.WS,
        )
        for r in d.itertuples()
    ]
    out = pd.DataFrame([f.iloc[1] for f in batch(tasks, workers)]).reset_index(drop=True)
    out[columns("actual")] = d[["T2_" + ch for ch in CHANNELS]].to_numpy()
    out["spacing"], out["pair_angle"], out["Farm"] = d.Spacing_D, d.Rotation_deg, "two_turbine"
    out["MetoceanCase"], out["StrategyTag"] = d.GroupID, d.ControllerKey
    if not out.source_turbine.eq(1).all():
        raise ValueError("Pair geometry failed to identify T1 as the source")
    return out


def attach_truth(frame):
    frame = frame.copy()
    if "FASTFarm_DEL_FairTenMax" not in frame:
        lines = frame[[f"DEL_Fairlead{i}_NoGoodman" for i in (1, 2, 3)]]
        frame["FASTFarm_DEL_FairTenMax"] = lines.max(axis=1, skipna=False)
    y = frame[ACTUAL + ["FASTFarm_DEL_FairTenMax"]].to_numpy()
    if not np.isfinite(y).all() or (y <= 0).any():
        raise ValueError("Missing or nonpositive FAST.Farm targets")
    frame[columns("actual")] = y
    return frame


def farm_data(args, external=False):
    d = attach_truth(pd.read_csv(args.greedy if external else args.five))
    expected = {"Tampen_full": 11, "Staggered": 12} if external else {"Tampen": 5, "Rectangle": 5}
    if set(d.Farm) != set(expected) or not d.SeedCount.eq(5).all() or d.duplicated(KEYS).any():
        raise ValueError("Wrong layouts, seed count or duplicate turbine keys")
    if external:
        if len(d) != 92 or set(d.StrategyTag) != {"GREEDY"}:
            raise ValueError("Expected 92 external Greedy rows")
        for farm, block in d.groupby("Farm"):
            suffix = "S" if farm == "Staggered" else "T"
            if set(block.MetoceanCase) != {n + suffix for n in "1345"}:
                raise ValueError("Incorrect external metocean cases")
        layouts = assets(args.run)[0].farms
    else:
        d["StrategyTag"] = d.StrategyTag.map(validation.normalize_strategy)
        env = {
            int(k): v
            for k, v in json.loads(
                (ROOT / "config/validation_environment.json").read_text()
            ).items()
        }
        if (
            len(d) != 400
            or set(d.MetoceanCase) != set(env)
            or set(d.StrategyTag) != set(validation.STRATEGY_TO_OPT)
        ):
            raise ValueError("Expected all five centroids and all eight five-turbine strategies")
        groups = list(d.groupby(KEYS[:3]))
        if len(groups) != 80:
            raise ValueError("Missing five-turbine operating blocks")
        validation.VALIDATION_ENV = env
        commands = validation.build_setpoint_lookup(args.setpoints, {key for key, _ in groups})
    tasks, tags = [], []
    for key, rows in d.sort_values(KEYS).groupby(KEYS[:3], sort=False):
        farm, case, strategy = key
        n = expected[farm]
        np.testing.assert_array_equal(rows.Turbine, np.arange(1, n + 1))
        if external:
            env_keys = ["WS_mps", "TI_pct", "WD_deg", "Hs_m", "Tp_s"]
            if len(rows[env_keys].drop_duplicates()) != 1:
                raise ValueError("Inconsistent external metadata")
            speed, ti, flow, hs, tp = rows.iloc[0][env_keys]
            if (hs, tp) not in ((2, 8), (6, 12)):
                raise ValueError("Unexpected external sea state")
            x, y = layouts[farm]["x_m"], layouts[farm]["y_m"]
            np.testing.assert_allclose(
                rows[["x_m", "y_m"]], np.column_stack((x, y)), atol=1e-5, rtol=0
            )
            heading = flow
            if "load_wd_deg" in rows:
                if rows.load_wd_deg.nunique(dropna=False) != 1:
                    raise ValueError("Inconsistent platform-relative heading")
                heading = rows.load_wd_deg.iloc[0]
            if not np.isfinite(heading):
                raise ValueError(f"Missing load heading for {farm}/{case}")
            yaw = pitch = np.zeros(n)
        else:
            e = env[case]
            speed, ti, heading, hs = (e[k] for k in ("ws", "ti", "wd", "hs"))
            state = canonical_state_from_rotation(farm, layout_rotation_from_physical_wd(heading))
            x, y, flow = state["x_m"], state["y_m"], 0.0
            yaw, pitch = commands[key]["yaw"], commands[key]["pitch"]
        tasks.append((args.run, x, y, speed, ti, flow, yaw, pitch, heading, hs, speed))
        tag = rows[KEYS + columns("actual")].reset_index(drop=True)
        if external:
            tag["flow_to_deg"] = flow
            tag["load_heading_source"] = "load_wd_deg" if "load_wd_deg" in rows else "assumed_flow_to"
        tags.append(tag)
    return pd.concat(
        [
            pd.concat([keys, result], axis=1)
            for keys, result in zip(tags, batch(tasks, args.workers))
        ],
        ignore_index=True,
    )


def train_pairs(args):
    p = pair_data(args.pairs, args.run, args.workers)
    from itertools import combinations

    spacings = sorted(p.spacing.unique())
    # One fit per distinct training subset. Inner folds choose shrinkage without the outer spacing.
    fits = {
        subset: fit_pairs(p[p.spacing.isin(subset)])
        for size in (1, 2, 3)
        for subset in combinations(spacings, size)
    }

    def choose_strength(available):
        inner = []
        for validation_spacing in available:
            rest = tuple(k for k in available if k != validation_spacing)
            block = p[
                (p.spacing == validation_spacing) & p.source_yaw.eq(0) & p.source_pitch.eq(0)
            ].copy()
            inner.append(apply_pairs(block, fits[rest]))
        validation = pd.concat(inner)
        base = validation[columns("base")].to_numpy()
        obs = validation[columns("actual")].to_numpy()
        raw = np.log(validation[columns("pair")].to_numpy() / base)
        choices = np.array([0.0, 0.5, 1.0])
        errors = [np.mean(np.abs(base * np.exp(w * raw) / obs - 1), axis=0) for w in choices]
        return choices[np.argmin(errors, axis=0)]

    folds = []
    weights = []
    for spacing in spacings:
        rest = tuple(k for k in spacings if k != spacing)
        strength = choose_strength(rest)
        weights.append([spacing, *strength])
        folds.append(apply_pairs(p[p.spacing == spacing].copy(), fits[rest], strength))
    held_pairs = pd.concat(folds)
    pair_model = fits[tuple(spacings)]
    strength = choose_strength(tuple(spacings))
    pd.DataFrame([*weights, ["final", *strength]], columns=["held_out_spacing", *CHANNELS]).to_csv(
        args.out / "pair_strengths.csv", index=False
    )
    held_pairs.to_csv(args.out / "pairs_held_out.csv", index=False)
    return pair_model, strength, score(held_pairs, STAGES[:2], "spacing_holdout")


def train(args):
    pair_model, strength, pair_scores = train_pairs(args)
    if args.mode == "fit-pairs":
        log_factors = fit_upstream_speed(pd.read_csv(args.pairs), assets(args.run)[1])
        np.exp(log_factors).to_csv(args.out / "upstream_speed_factors.csv")
        joblib.dump(dict(version=3, pair=pair_model, strength=strength, upstream=log_factors),
                    args.out / "load_models.joblib")
        return pair_scores

    five = apply_pairs(farm_data(args), pair_model, strength)
    folds = []
    for _, test in five.groupby("MetoceanCase"):
        folds.append(apply_farm(test.copy(), fit_farm(five.drop(test.index))))
    held_five = pd.concat(folds)
    scores = pd.concat(
        [
            pair_scores,
            score(held_five, STAGES, "centroid_holdout"),
        ]
    )
    joblib.dump(
        dict(version=2, pair=pair_model, strength=strength, farm=fit_farm(five)),
        args.out / "load_models.joblib",
    )
    protection_report(held_five, STAGES, args.out)
    held_five.to_csv(args.out / "five_held_out.csv", index=False)
    # Percentage-point error of the change in each load relative to the same turbine under Greedy.
    keys = ["Farm", "MetoceanCase", "Turbine"]
    neutral = held_five.loc[held_five.StrategyTag == "GREEDY"].set_index(
        keys, verify_integrity=True
    )
    controlled = held_five.loc[held_five.StrategyTag != "GREEDY"].set_index(keys)
    changes = controlled[["StrategyTag"]].copy()
    for stage in ["actual", *STAGES]:
        cols = columns(stage)
        changes[cols] = 100 * (
            controlled[cols].to_numpy() / neutral.loc[controlled.index, cols].to_numpy() - 1
        )
    changes.reset_index().to_csv(args.out / "five_controlled_changes_pct.csv", index=False)
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    fit = sub.add_parser("fit")
    for option in ("pairs", "five", "setpoints"):
        fit.add_argument("--" + option, type=Path, required=True)
    pair_fit = sub.add_parser("fit-pairs")
    pair_fit.add_argument("--pairs", type=Path, required=True)
    test = sub.add_parser("score-greedy")
    options = test.add_mutually_exclusive_group()
    options.add_argument("--compare-mild", action="store_true", help="Compare four corrections on Mild Greedy rows")
    options.add_argument("--pair-only", action="store_true", help="Compare base and wake correction only")
    test.add_argument("--model", type=Path, required=True)
    test.add_argument("--greedy", type=Path, required=True)
    for cmd in (fit, pair_fit, test):
        cmd.add_argument("--run", type=Path, default=DEFAULT_RUN)
        cmd.add_argument("--workers", type=int, default=1)
        cmd.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    args.out.mkdir(parents=True, exist_ok=False)
    if args.mode in ("fit", "fit-pairs"):
        scores = train(args)
    else:
        model = joblib.load(args.model)
        if args.compare_mild and "upstream" not in model:
            parser.error("--compare-mild needs a model created with the current fit-pairs command")
        if not (args.pair_only or args.compare_mild) and "farm" not in model:
            parser.error("Use --pair-only to assess a model fitted with fit-pairs")
        stages = STAGES[:2] if args.pair_only else STAGES
        scored = apply_pairs(farm_data(args, external=True), model["pair"], model["strength"])
        if args.compare_mild:
            stages = ["base", "pair", "upstream", "upstream_pair"]
            scored = apply_upstream_speed(scored.loc[scored.hs.eq(2)].copy(), model["upstream"])
            case_scores = [
                score(block, stages, case).query("subset != 'pooled'")
                for case, block in scored.groupby("MetoceanCase")
            ]
            pd.concat(case_scores).rename(columns={"dataset": "case"}).to_csv(
                args.out / "case_scores.csv", index=False
            )
            for stage in stages:
                truth = scored[columns("actual")].to_numpy()
                scored[columns(stage + "_error_pct")] = 100 * (scored[columns(stage)].to_numpy() / truth - 1)
        elif not args.pair_only:
            scored = apply_farm(scored, model["farm"])
        scored.to_csv(args.out / "greedy_predictions.csv", index=False)
        scores = score(scored, stages, "external_loads")
        averaged = scored.groupby(KEYS[:3])[
            sum((columns(s) for s in ["actual", *stages]), [])
        ].mean()
        averaged.to_csv(args.out / "greedy_farm_condition_means.csv")
    scores.to_csv(args.out / "scores.csv", index=False)
    print(args.out / "scores.csv")


if __name__ == "__main__":
    main()
