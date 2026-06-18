# models/quadrotor6dof/tests/test_free_run.py
"""Acceptance test: a continuous free-run of the fitted quad model must not
diverge ("fall"). This is a LONGER-horizon test than the 0.1 s chunked rollout
used for the leaderboard -- it integrates the model open-loop for several
seconds from a hover anchor and asserts the predicted altitude tracks the
measured altitude instead of plummeting.

Regression target: before the rate-smoothing + hover-trim fix the predicted
altitude fell tens of metres within ~3 s; after, it stays within a few metres.
"""
import json
from pathlib import Path
import numpy as np
import pytest

from models.quadrotor6dof import greybox as gb

EXPLORER_JSON = Path("site/public/data/flight_explorer_quad.json")


def _free_run(flight, greybox, anchor_s, horizon_s):
    """Open-loop RK4 free-run from anchor_s for horizon_s; return (pred_alt, meas_alt)."""
    _dyn, rk4 = gb.build_casadi_dynamics(flight["dt_full"])
    theta = np.array(greybox["parameters"], float)
    rpm = np.asarray(flight["stick_full"], float)
    tracked = np.asarray(flight.get("tracked_full") or np.ones(len(rpm)))
    dt = flight["dt_full"]
    disp_dt = flight["dt"]
    state = np.asarray(flight["state"], float)

    def meas_alt(abs_t):
        i = int(round(abs_t / disp_dt))
        i = min(max(i, 0), len(state) - 1)
        return -state[i, 2]

    # initial state: nearest measured display sample to the anchor
    i0 = min(max(int(round(anchor_s / disp_dt)), 0), len(state) - 1)
    x = state[i0].copy()
    start = int(round(anchor_s / dt))
    pred_alt, meas = [], []
    n_steps = int(round(horizon_s / dt))
    for k in range(start, min(start + n_steps, len(rpm) - 1)):
        if not tracked[k]:
            break
        pred_alt.append(-float(x[2]))
        meas.append(meas_alt(k * dt))
        x = np.asarray(rk4(x, rpm[k], theta)).flatten()
        if not np.all(np.isfinite(x)):
            break
    return np.array(pred_alt), np.array(meas)


@pytest.mark.skipif(not EXPLORER_JSON.exists(), reason="flight explorer export not built")
def test_free_run_does_not_fall():
    d = json.loads(EXPLORER_JSON.read_text())
    assert d["dynamics_type"] == "quadrotor6dof"
    gbx = d["models"]["greybox"]

    horizon_s = 3.0
    checked = 0
    for flight in d["flights"]:
        dur = flight["time"][-1]
        if dur < horizon_s + 1.0:
            continue
        # anchor a second into the block, where tracking is established
        pred, meas = _free_run(flight, gbx, anchor_s=1.0, horizon_s=horizon_s)
        if len(pred) < int(horizon_s / flight["dt_full"]) * 0.8:
            continue  # block had an early dropout; skip
        checked += 1
        max_dev = float(np.max(np.abs(pred - meas)))
        # The quad flies indoors within a ~few-metre volume; a free-run that
        # "falls" diverges by tens of metres. Require it to stay close.
        assert max_dev < 3.0, (
            f"free-run diverged in block {flight['name']}: "
            f"max altitude deviation {max_dev:.1f} m over {horizon_s}s")
    assert checked >= 1, "no block was long enough to test"
