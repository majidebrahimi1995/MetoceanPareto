"""Two-stage residual models for DELs from the frozen job-674612 inflow."""

import sys

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from sklearn.gaussian_process.kernels import Matern

if __package__:
    from .selected_pywake import ROOT
else:
    from selected_pywake import ROOT
sys.path.insert(0, str(ROOT / "surrogate/smooth_del_v1"))
from surrogate_core import TARGETS, predict_base

CHANNELS = list(TARGETS)
PAIR_FEATURES = ["dx_D", "dy_D", "source_yaw", "source_pitch", "ambient_ws"]
FARM_FEATURES = [
    "ws_eff_mps",
    "ti_eff_pct",
    "yaw_deg",
    "pitch_offset_deg",
    "heading_cos",
    "deficit",
]
PAIR_KERNEL = Matern([1.5, 0.8, 15, 2, 2], nu=1.5)
FARM_KERNEL = Matern([2.0, 4.0, 15.0, 2.0, 1.0, 0.12], nu=1.5)


def columns(prefix):
    return [prefix + "_" + name for name in CHANNELS]


def baseline(frame, pack):
    u = frame.ws_eff_mps.clip(*pack["bounds"]["ws"])
    ti = frame.ti_eff_pct.clip(*pack["bounds"]["ti"])
    frame["base_inflow_clipped"] = (u != frame.ws_eff_mps) | (ti != frame.ti_eff_pct)
    common = (u, ti, frame.load_wd, frame.yaw_deg, frame.pitch_offset_deg)
    mild = predict_base(pack, *common, "Mild")
    normal = predict_base(pack, *common, "Normal")
    weight = ((frame.hs.to_numpy() - 2.0) / 4.0)[:, None]
    if not ((weight >= 0) & (weight <= 1)).all():
        raise ValueError("Wave height outside the two base anchors")
    frame[columns("base")] = np.exp((1 - weight) * np.log(mild) + weight * np.log(normal))
    frame["heading_cos"] = np.cos(np.deg2rad(3 * frame.load_wd))
    return frame


def fit_upstream_speed(pairs, pack):
    """Mean T1 log-ratio at each nominal speed in Mild Greedy pair cases."""
    rows = pairs.loc[
        pairs.WaveCase.eq("Mild") & pairs.Yaw_T1.eq(0) & pairs.Pitch_T1.eq(0)
        & pairs.Yaw_T2.eq(0) & pairs.Pitch_T2.eq(0)
    ]
    if set(rows.WS) != {6, 7, 8, 9} or not rows.SeedCount.eq(6).all():
        raise ValueError("Expected Mild, neutral, six-seed upstream data at 6, 7, 8 and 9 m/s")
    # All pair cases have the same physical heading. Rotation moves the receiver.
    frame = pd.DataFrame({
        "ws_eff_mps": rows.T1_Mean_RotorEffectiveSpeed_mps,
        "ti_eff_pct": rows.T1_TI_RotorEffective_pct,
        "load_wd": 0.0, "yaw_deg": 0.0, "pitch_offset_deg": 0.0, "hs": 2.0,
    })
    base = baseline(frame, pack)[columns("base")].to_numpy()
    truth = rows[["T1_" + ch for ch in CHANNELS]].to_numpy()
    if not (np.isfinite(truth).all() and (truth > 0).all() and np.isfinite(base).all()):
        raise ValueError("Invalid upstream DEL or baseline")
    ratios = pd.DataFrame(np.log(truth / base), columns=CHANNELS)
    ratios["ambient_ws"] = rows.WS.to_numpy()
    return ratios.groupby("ambient_ws").mean().sort_index()


def apply_upstream_speed(frame, log_factors):
    """Apply the saved T1 calibration to Mild Greedy turbine predictions."""
    if not frame.hs.eq(2).all() or not (frame[["yaw_deg", "pitch_offset_deg"]] == 0).all().all():
        raise ValueError("Upstream-speed comparison requires Mild sea and Greedy controls")
    speeds = frame.ambient_ws.to_numpy()
    grid = log_factors.index.to_numpy()
    if not (np.isfinite(speeds).all() and speeds.min() >= grid.min() and speeds.max() <= grid.max()):
        raise ValueError("Ambient speed outside the upstream calibration range")
    factors = np.column_stack([
        np.exp(np.interp(speeds, grid, log_factors[ch])) for ch in CHANNELS
    ])
    frame[columns("upstream")] = frame[columns("base")].to_numpy() * factors
    frame[columns("upstream_pair")] = frame[columns("pair")].to_numpy() * factors
    return frame


def select_sources(frame, flow_to):
    """Apply a pair residual only to an isolated, supported source/receiver geometry."""
    angle = np.deg2rad(flow_to)
    along = (frame.x_m * np.cos(angle) + frame.y_m * np.sin(angle)).to_numpy() / 240.0
    cross = (-frame.x_m * np.sin(angle) + frame.y_m * np.cos(angle)).to_numpy() / 240.0
    dx = along[:, None] - along
    dy = cross[:, None] - cross
    candidates = (dx > 0) & (np.abs(dy) <= dx * np.tan(np.deg2rad(15)) + 1e-8)
    frame["source_turbine"] = 0
    for name in PAIR_FEATURES[:-1]:
        frame[name] = 0.0
    for receiver in range(len(frame)):
        ids = np.flatnonzero(candidates[receiver])
        if len(ids) != 1:
            continue
        source = ids[0]
        if candidates[source].any() or not (
            7 - 1e-8 <= np.hypot(dx[receiver, source], dy[receiver, source]) <= 9 + 1e-8
        ):
            continue
        emitter, target = frame.iloc[source], frame.iloc[receiver]
        if (
            abs(target.yaw_deg) > 1e-8
            or abs(target.pitch_offset_deg) > 1e-8
            or abs(emitter.yaw_deg) > 25
            or not 0 <= emitter.pitch_offset_deg <= 2
        ):
            continue
        frame.loc[frame.index[receiver], ["source_turbine", *PAIR_FEATURES[:-1]]] = [
            emitter.turbine,
            dx[receiver, source],
            dy[receiver, source],
            emitter.yaw_deg,
            emitter.pitch_offset_deg,
        ]
    return frame


def gate(frame):
    return -np.expm1(-((frame.deficit.to_numpy().clip(0) / 0.03) ** 2))


def posterior(x, target, weights, kernel, nugget):
    cov = kernel(x) * np.outer(weights, weights)
    cov.flat[:: len(x) + 1] += nugget
    dual = cho_solve(cho_factor(cov), target)
    return x, weights[:, None] * dual


def fit_pairs(frame):
    result = {}
    for hs, rows in frame.groupby("hs"):
        residual = np.log(rows[columns("actual")].to_numpy() / rows[columns("base")].to_numpy())
        for speed in rows.ambient_ws.unique():
            same = rows.ambient_ws.to_numpy() == speed
            weak = (
                same
                & (rows.pair_angle.abs().to_numpy() == 15)
                & (rows.deficit.abs().to_numpy() < 0.01)
            )
            if not weak.any():
                raise ValueError(f"No low-deficit training reference at {speed} m/s and Hs={hs}")
            residual[same] -= residual[weak].mean(axis=0)
        result[hs] = posterior(
            rows[PAIR_FEATURES].to_numpy(), residual, gate(rows), PAIR_KERNEL, 0.04
        )
    return result


def apply_pairs(frame, models, strength=1.0):
    log_factor = np.zeros((len(frame), len(CHANNELS)))
    use = frame.source_turbine.gt(0) & frame.ambient_ws.between(6, 9)
    rows = frame[use]
    if len(rows):
        x = rows[PAIR_FEATURES].to_numpy()
        w = ((rows.hs.to_numpy() - 2) / 4)[:, None]
        estimates = [PAIR_KERNEL(x, models[h][0]) @ models[h][1] for h in (2, 6)]
        log_factor[use] = gate(rows)[:, None] * ((1 - w) * estimates[0] + w * estimates[1])
    frame[columns("pair")] = frame[columns("base")].to_numpy() * np.exp(log_factor * strength)
    return frame


REFERENCE_KEYS = ["Farm", "MetoceanCase", "Turbine"]


def greedy_rows(frame):
    neutral = frame.loc[frame.StrategyTag == "GREEDY"].set_index(
        REFERENCE_KEYS, verify_integrity=True
    )
    return neutral.loc[pd.MultiIndex.from_frame(frame[REFERENCE_KEYS])].reset_index()


def change_kernel(x, g, y, h):
    # Covariance between f(x)-f(g) and f(y)-f(h); identical control and neutral give zero.
    return FARM_KERNEL(x, y) - FARM_KERNEL(x, h) - FARM_KERNEL(g, y) + FARM_KERNEL(g, h)


def fit_farm(frame):
    if set(frame.Farm) != {"Tampen", "Rectangle"}:
        raise ValueError("Only the two five-turbine layouts may train the control correction")
    refs = greedy_rows(frame)
    controlled = frame.StrategyTag.ne("GREEDY").to_numpy()
    x = frame.loc[controlled, FARM_FEATURES].to_numpy()
    g = refs.loc[controlled, FARM_FEATURES].to_numpy()

    def log_ratio(stage):
        cols = columns(stage)
        return np.log(
            frame.loc[controlled, cols].to_numpy() / refs.loc[controlled, cols].to_numpy()
        )

    target = log_ratio("actual") - log_ratio("pair")
    cov = change_kernel(x, g, x, g)
    cov.flat[:: len(x) + 1] += 0.5
    return x, g, cho_solve(cho_factor(cov), target)


def apply_farm(frame, model, neutral=None):
    """For an optimizer, pass neutral features aligned with the candidate's turbine identities."""
    if neutral is None:
        neutral = greedy_rows(frame)
    elif not np.array_equal(frame[REFERENCE_KEYS].to_numpy(), neutral[REFERENCE_KEYS].to_numpy()):
        raise ValueError(
            "Greedy features must match the candidate farm, condition and turbine order"
        )
    x, g, dual = model
    residual = (
        change_kernel(frame[FARM_FEATURES].to_numpy(), neutral[FARM_FEATURES].to_numpy(), x, g)
        @ dual
    )
    frame[columns("farm")] = frame[columns("pair")].to_numpy() * np.exp(residual)
    return frame


def turbine_constraints(candidate, greedy, tau=1.025):
    """Return all turbine/channel inequalities; feasible only when every entry is <= 0."""
    candidate, greedy = np.asarray(candidate, float), np.asarray(greedy, float)
    if (
        candidate.ndim != 2
        or candidate.shape != greedy.shape
        or candidate.shape[1] != len(CHANNELS)
        or not np.isfinite(candidate).all()
        or not np.isfinite(greedy).all()
        or np.any(candidate <= 0)
        or np.any(greedy <= 0)
        or not np.isfinite(tau)
        or tau <= 0
    ):
        raise ValueError(
            "Expected matched positive [turbine, channel] DEL arrays and a positive limit"
        )
    return candidate / greedy - tau


def protection_report(frame, stages, out, tau=1.025):
    refs = greedy_rows(frame)
    mask = frame.StrategyTag.ne("GREEDY").to_numpy()
    keys = ["Farm", "MetoceanCase", "StrategyTag", "Turbine"]
    records = []
    actual = turbine_constraints(frame[columns("actual")], refs[columns("actual")], tau)[mask]
    for stage in stages:
        predicted = turbine_constraints(frame[columns(stage)], refs[columns(stage)], tau)[mask]
        for j, channel in enumerate(CHANNELS):
            rows = frame.loc[mask, keys].copy()
            rows["stage"], rows["channel"] = stage, channel
            rows["observed_ratio"], rows["predicted_ratio"] = (
                actual[:, j] + tau,
                predicted[:, j] + tau,
            )
            rows["observed_exceedance"], rows["predicted_exceedance"] = (
                actual[:, j] > 0,
                predicted[:, j] > 0,
            )
            rows["missed_exceedance"] = rows.observed_exceedance & ~rows.predicted_exceedance
            rows["underprediction_pp"] = 100 * np.maximum(0, actual[:, j] - predicted[:, j])
            records.append(rows)
    detail = pd.concat(records, ignore_index=True)
    detail.to_csv(out / "local_load_ratios.csv", index=False)
    actions = (
        detail.groupby(["stage", *keys[:3]])
        .agg(
            predicted_exceedance=("predicted_exceedance", "any"),
            observed_exceedance=("observed_exceedance", "any"),
            worst_predicted_ratio=("predicted_ratio", "max"),
            worst_observed_ratio=("observed_ratio", "max"),
        )
        .reset_index()
    )
    actions["false_safe"] = actions.observed_exceedance & ~actions.predicted_exceedance
    actions.to_csv(out / "protection_by_action.csv", index=False)
    detail.groupby(["stage", "channel"]).agg(
        n=("channel", "size"),
        misses=("missed_exceedance", "sum"),
        true_exceedances=("observed_exceedance", "sum"),
        worst_underprediction_pp=("underprediction_pp", "max"),
    ).to_csv(out / "protection_by_channel.csv")


def score(frame, stages, dataset):
    records = []
    for group, members in [("pooled", frame), *list(frame.groupby("Farm"))]:
        for level in ("turbines", "farm_condition_means"):
            data = members
            if level == "farm_condition_means":
                data = members.groupby(["Farm", "MetoceanCase", "StrategyTag"]).mean(
                    numeric_only=True
                )
            for stage in stages:
                for ch in CHANNELS:
                    y = data["actual_" + ch].to_numpy()
                    delta = data[stage + "_" + ch].to_numpy() - y
                    if not (len(y) and np.isfinite(delta).all() and (y > 0).all()):
                        raise ValueError("Incomplete DEL comparison")
                    rmse = np.sqrt(np.mean(delta**2))
                    records.append(
                        dict(
                            dataset=dataset,
                            subset=group,
                            level=level,
                            stage=stage,
                            channel=ch,
                            n=len(y),
                            MAE=np.abs(delta).mean(),
                            MARE_pct=100 * np.abs(delta / y).mean(),
                            RMSE=rmse,
                            NRMSE_pct=100 * rmse / y.mean(),
                            bias=delta.mean(),
                        )
                    )
    return pd.DataFrame(records)
