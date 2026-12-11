"""Job 674612 PyWake calculations, with independent layout and control inputs."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from . import joint_pywake as j
else:
    import joint_pywake as j

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = ROOT.parent / "results/joint_pywake_20261209_175459"
WAKE = (0.05991233239037365, 0.17184276599217135, 0.5985868834236187)
CRESPO = (3.875636525119591, 0.8325, 0.0325, -1.3364646022463642)


class SelectedPyWake:
    def __init__(self, repo=ROOT, run=DEFAULT_RUN):
        bundle = Path(repo) / "deployment/CURRENT/pywake"
        if run is None:
            self.selected = dict(model="candidate", wake_parameters=WAKE, crespo_c=CRESPO)
        else:
            self.selected = json.loads((Path(run) / "joint_result.json").read_text())["selected"]
        self.wake = self.selected["wake_parameters"]
        self.crespo = self.selected["crespo_c"]
        if (
            self.selected["model"] != "candidate"
            or tuple(self.wake) != WAKE
            or tuple(self.crespo) != CRESPO
        ):
            raise ValueError("Expected the selected candidate coefficients from job 674612")
        table = str(bundle / "pitch_ct_tilt_map.csv")
        turbine, _ = j.build_absolute_openfast_3d_turbine(
            bundle / "openfast_absolute_3d_pywake_table_TI6_PROJECTED_CT_BOUNDED.csv",
            diameter_m=240.0,
            hub_height_m=150.0,
        )
        old = j.c.build_pitch_table_model_cached(table, 240.0, 150.0, 1.225)
        self.composite = j.c.PitchTableModel(
            turbine=turbine,
            table=old.table,
            ws_grid=old.ws_grid,
            pitch_grid=old.pitch_grid,
            platform_pitch_table=old.platform_pitch_table,
        )
        self.spec = j.c.CandidateSpec(
            model="zong",
            rotor_model="gaussian_overlap",
            yaw_sign=1,
            tilt_mode="six_plus_csv",
            fixed_tilt_deg=6.0,
            tilt_iterations=2,
            diameter=240.0,
            hub_height=150.0,
            rho=1.225,
            pitch_table=table,
        )
        self.farms = json.loads((Path(repo) / "chapter4/farms.json").read_text())
        self._wake_model = lru_cache(maxsize=32)(self._build_wake_model)

    def _build_wake_model(self, ti_percent):
        return j.c.build_wfm(
            self.spec,
            j.c.UniformSite(p_wd=[1.0], ti=ti_percent / 100),
            self.wake,
            self.crespo[0],
            self.crespo[3],
            turbine=self.composite.turbine,
        )

    def simulate(self, x, y, *, ws, ti_percent, flow_to, yaw=None, pitch=None, return_sim=False):
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        yaw = np.zeros(x.size) if yaw is None else np.asarray(yaw, dtype=float)
        pitch = np.zeros(x.size) if pitch is None else np.asarray(pitch, dtype=float)
        if (
            x.ndim != 1
            or not x.size
            or any(v.shape != x.shape for v in (y, yaw, pitch))
            or not np.isfinite([x, y, yaw, pitch]).all()
            or not np.isfinite([ws, ti_percent, flow_to]).all()
            or ws <= 0
            or ti_percent <= 0
        ):
            raise ValueError("Invalid turbine vectors or ambient condition")
        model = self._wake_model(float(ti_percent))
        guess = np.full(x.size, ws)
        for _ in range(self.spec.tilt_iterations):
            tilt = j.c.compute_tilt(
                self.composite, guess, pitch, self.spec.tilt_mode, self.spec.fixed_tilt_deg
            )
            sim = model(
                x,
                y,
                ws=[ws],
                wd=[(270.0 - flow_to) % 360.0],
                yaw=yaw[:, None, None],
                tilt=tilt[:, None, None],
                pitch_offset_deg=pitch[:, None, None],
            )
            u = sim.WS_eff.values.ravel()
            guess = np.clip(u, self.composite.ws_grid[0], self.composite.ws_grid[-1])
        frame = pd.DataFrame(
            dict(
                turbine=np.arange(1, x.size + 1),
                x_m=x,
                y_m=y,
                yaw_deg=yaw,
                pitch_offset_deg=pitch,
                tilt_deg=tilt,
                ws_eff_mps=u,
                ti_eff_pct=100 * sim.TI_eff.values.ravel(),
                power_MW=sim.Power.values.ravel() / 1e6,
            )
        )
        if not np.isfinite(frame.to_numpy()).all():
            raise ValueError("Nonfinite selected PyWake output")
        return (frame, sim) if return_sim else frame

    def farm(self, name, *, flow_to=None, **kwargs):
        layout = self.farms[name]
        return self.simulate(
            layout["x_m"],
            layout["y_m"],
            flow_to=layout["flow_to_deg"] if flow_to is None else flow_to,
            **kwargs
        )
