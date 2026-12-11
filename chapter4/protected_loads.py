"""Evaluate candidates at a fixed reference sea with turbine-level load constraints."""

import joblib

if __package__:
    from .load_correction import (
        baseline,
        select_sources,
        apply_pairs,
        apply_farm,
        columns,
        turbine_constraints,
    )
    from .selected_pywake import ROOT
else:
    from load_correction import (
        baseline,
        select_sources,
        apply_pairs,
        apply_farm,
        columns,
        turbine_constraints,
    )
    from selected_pywake import ROOT


class ProtectedLoadCase:
    """One optimization condition. A constraint <= 0 is satisfied, for every turbine/channel."""

    def __init__(self, engine, correction_file, farm, *, ws, ti_percent, flow_to, load_wd, sea):
        self.engine = engine
        self.model = joblib.load(correction_file)
        if self.model.get("version") != 2:
            raise ValueError("Expected the reference-sea control-response correction")
        self.base = joblib.load(ROOT / "models/october_20261013/base.joblib")
        self.farm, self.ws, self.ti = farm, ws, ti_percent
        self.flow_to, self.load_wd = flow_to, load_wd
        self.hs = {"Mild": 2.0, "Normal": 6.0}[sea]
        self.greedy = self._evaluate_pair(None, None)
        self.greedy[columns("farm")] = self.greedy[columns("pair")].to_numpy()

    def _evaluate_pair(self, yaw, pitch):
        frame = self.engine.farm(
            self.farm, ws=self.ws, ti_percent=self.ti, flow_to=self.flow_to, yaw=yaw, pitch=pitch
        )
        frame["Farm"], frame["MetoceanCase"] = self.farm, 1
        frame["Turbine"] = frame.turbine
        frame["ambient_ws"], frame["deficit"] = self.ws, 1 - frame.ws_eff_mps / self.ws
        frame["load_wd"], frame["hs"] = self.load_wd, self.hs
        baseline(select_sources(frame, self.flow_to), self.base)
        return apply_pairs(frame, self.model["pair"], self.model["strength"])

    def evaluate(self, yaw, pitch, tau=1.025):
        candidate = self._evaluate_pair(yaw, pitch)
        apply_farm(candidate, self.model["farm"], neutral=self.greedy)
        limits = turbine_constraints(candidate[columns("farm")], self.greedy[columns("farm")], tau)
        return candidate, limits
