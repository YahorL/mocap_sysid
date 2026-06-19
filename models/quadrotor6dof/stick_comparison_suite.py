# models/quadrotor6dof/stick_comparison_suite.py
"""Run the control-input (pilot RCIN command) quad methods on the
``quad_mocap_6_12_26_stick`` dataset.

Mirrors ``comparison_suite.py`` (the motor-RPM dataset) one-for-one, but every
method is driven by the pilot stick command and uses the stick control-effectiveness
model (``stick_greybox``). Same four-method progression so the leaderboard reads the
same way as the motor dataset:

  Quad-Stick-NominalGreyBox  - prior parameters, no fit
  Quad-Stick-EquationError-LS- equation-error least squares only
  Quad-Stick-GreyBox-OEM     - equation-error init then output-error (CasADi RK4) fit
  Quad-Stick-RidgeResidual   - OEM + a learned ridge residual on stick features

The generic evaluation / RMSE / leaderboard-row / trace writers are reused from
``comparison_suite`` (they only need a ``predict(x_seg, u_seg)`` callable).
"""
from __future__ import annotations
import argparse
import time
from pathlib import Path
import numpy as np

from . import stick_greybox as sgb
from .stick_model import StickQuadConfig, normalize_stick
from .stick_oem_fit import (
    fit_quad_stick, equation_error_init, THETA_BOUNDS_LO, THETA_BOUNDS_HI, MASS_INDEX,
)
from .greybox_oem_fit import _chunk_rollout
from .comparison_suite import (
    DYN_IDX, load_quad_split, evaluate, build_row, write_method_traces, _segment_names,
)
from models.aircraft6dof.comparison_suite import write_results

DATASET_ID = "quad_mocap_6_12_26_stick"
SCENARIO_TITLE = "Quadrotor motion-capture 6DOF dataset (pilot control input), 2026-06-12"
N_FREE_PARAMS = 8  # Ixx,Iyy,Izz,k_thrust,k_roll,k_pitch,k_yaw,lin_drag (mass fixed)


# --------------------------------------------------------------------------- #
# Learned ridge residual on the dynamic-state derivatives, stick features.
# --------------------------------------------------------------------------- #
def _stick_features(x, u):
    """Per-sample features (10): normalized sticks plus body vel / body rate."""
    s = normalize_stick(u)
    x = np.asarray(x, float)
    return np.concatenate([s, x[3:6], x[10:13]])


class StickRidgeResidual:
    """Standardized linear map from stick features to the 6 dynamic derivatives."""

    def __init__(self, W, mu, sd):   # W:(11,6)=bias+10feat, mu/sd:(10,)
        self.W, self.mu, self.sd = W, mu, sd

    @property
    def weight_count(self) -> int:
        return int(self.W.size)

    def predict(self, x, u):
        z = (_stick_features(x, u) - self.mu) / self.sd
        return np.concatenate([[1.0], z]) @ self.W


def fit_stick_ridge_residual(x, stick, dt, theta, lam=10.0) -> StickRidgeResidual:
    """Ridge-regress the equation-error residual (measured minus stick-physics RHS)
    of the dynamic-state derivatives onto standardized stick features."""
    dynamics, _ = sgb.build_casadi_dynamics(dt)
    feats = np.array([_stick_features(x[k], stick[k]) for k in range(len(x))])
    vdot = np.gradient(x[:, 3:6], dt, axis=0)
    wdot = np.gradient(x[:, 10:13], dt, axis=0)
    meas = np.column_stack([vdot, wdot])
    phys = np.array([np.asarray(dynamics(x[k], stick[k], theta)).flatten()[DYN_IDX]
                     for k in range(len(x))])
    target = meas - phys
    mu = feats.mean(0); sd = feats.std(0) + 1e-9
    Z = (feats - mu) / sd
    Zb = np.column_stack([np.ones(len(Z)), Z])
    A = Zb.T @ Zb + lam * np.eye(Zb.shape[1])
    A[0, 0] -= lam   # don't penalize the bias
    W = np.linalg.solve(A, Zb.T @ target)
    return StickRidgeResidual(W, mu, sd)


def make_stick_predictor(theta, residual, dt, stride=24):
    """``predict(x_seg, u_seg) -> ndarray[n, 13]`` rolling out the stick model
    (optionally residual-augmented) in stride-length chunks. ``u_seg`` is the pilot
    RCIN command (raw PWM)."""
    dynamics, rk4 = sgb.build_casadi_dynamics(dt)
    if residual is None:
        return lambda xs, us: _chunk_rollout(rk4, theta, xs, us, stride)

    def rhs(x, u):
        xd = np.asarray(dynamics(x, u, theta)).flatten()
        xd[DYN_IDX] = xd[DYN_IDX] + residual.predict(x, u)
        return xd

    def step(x, u):
        k1 = rhs(x, u); k2 = rhs(x + 0.5 * dt * k1, u)
        k3 = rhs(x + 0.5 * dt * k2, u); k4 = rhs(x + dt * k3, u)
        o = x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        o[6:10] = o[6:10] / np.linalg.norm(o[6:10])
        return o

    def predict(xs, us):
        n = len(xs)
        pred = np.array(xs, float).copy()
        for s in range(0, n - 1, stride):
            xk = xs[s].copy()
            for j in range(1, min(stride, n - s)):
                xk = step(xk, us[s + j - 1])
                pred[s + j] = xk
        return pred

    return predict


def _meta(name, description, notes, dvars):
    return {"name": name, "description": description, "notes": notes,
            "decision_variables": dvars, "input_channel": "stick_meas",
            "scenario": DATASET_ID, "scenario_title": SCENARIO_TITLE}


def run_comparison(train_path: Path, val_path: Path, mass: float, max_nfev: int,
                   results_dir: Path) -> list[dict]:
    """Fit the four stick methods, write the leaderboard CSV + trace JSON."""
    train = load_quad_split(train_path)     # control_meas == pilot RCIN command
    val = load_quad_split(val_path)
    val_names = _segment_names(val_path)
    dt = train["dt"]

    # output-error (OEM) fit
    t0, c0 = time.perf_counter(), time.process_time()
    oem = fit_quad_stick(train["x"], train["rpm"], dt, mass=mass, max_nfev=max_nfev)
    oem_elapsed_s = time.perf_counter() - t0
    oem_cpu_s = time.process_time() - c0
    theta_oem = oem["theta"]

    # nominal: stick config defaults at the mass anchor, no fit
    theta_nom = sgb.config_to_theta(StickQuadConfig(mass=mass))

    # equation-error only
    eq0, eqc0 = time.perf_counter(), time.process_time()
    theta_eq = np.clip(equation_error_init(train["x"], train["rpm"], dt),
                       THETA_BOUNDS_LO, THETA_BOUNDS_HI)
    theta_eq[MASS_INDEX] = mass
    eq_elapsed_s = time.perf_counter() - eq0
    eq_cpu_s = time.process_time() - eqc0

    # OEM + learned ridge residual on stick features
    rid0, ridc0 = time.perf_counter(), time.process_time()
    resid = fit_stick_ridge_residual(train["x"], train["rpm"], dt, theta_oem)
    ridge_elapsed_s = time.perf_counter() - rid0
    ridge_cpu_s = time.process_time() - ridc0

    methods = [
        {
            "meta": _meta(
                "Quad-Stick-NominalGreyBox",
                "Stick-input quad grey-box at the nominal prior parameters "
                "(control-effectiveness defaults, mass set to the anchor) with no "
                "fitting; baseline showing what identification buys.",
                "no parameters fitted; control-effectiveness model run at the prior, scored open-loop.",
                0),
            "theta": theta_nom, "residual": None,
            "train_elapsed_s": 0.0, "train_cpu_s": 0.0,
        },
        {
            "meta": _meta(
                "Quad-Stick-EquationError-LS",
                "Stick-input quad grey-box from equation-error least squares only "
                "(force/moment balance vs the pilot stick on differenced "
                "accelerations), mass-anchored, with no output-error refinement.",
                "linear-in-derivative fit; cheap one-shot estimate that precedes the OEM refinement.",
                N_FREE_PARAMS),
            "theta": theta_eq, "residual": None,
            "train_elapsed_s": eq_elapsed_s, "train_cpu_s": eq_cpu_s,
        },
        {
            "meta": _meta(
                "Quad-Stick-GreyBox-OEM",
                "Stick-input quad grey-box: control-effectiveness front-end "
                "(throttle->thrust, sticks->body moments) with equation-error "
                "initialization then output-error (CasADi RK4) fit; mass-anchored.",
                "the pilot command tracks the motion tightly in ACRO, so prediction is on par "
                "with the motor-RPM grey-box; the catch is identifiability, not accuracy -- the "
                "static stick->moment map absorbs the closed-loop rate controller, so the fitted "
                "'inertias' are effective constants (e.g. Izz ~8x physical), not airframe physics.",
                N_FREE_PARAMS),
            "theta": theta_oem, "residual": None,
            "train_elapsed_s": oem_elapsed_s, "train_cpu_s": oem_cpu_s,
        },
        {
            "meta": _meta(
                "Quad-Stick-RidgeResidual",
                "Stick-input OEM grey-box augmented with a learned linear (ridge) "
                "residual added to the body-velocity and body-rate derivatives "
                "(a UDE-style physics+ML hybrid on stick features).",
                "ridge residual learns the systematic equation-error left by the stick model on the dynamic states.",
                N_FREE_PARAMS + resid.weight_count),
            "theta": theta_oem, "residual": resid,
            "train_elapsed_s": oem_elapsed_s + ridge_elapsed_s,
            "train_cpu_s": oem_cpu_s + ridge_cpu_s,
        },
    ]

    rows, trace_methods = [], []
    for m in methods:
        predict = make_stick_predictor(m["theta"], m["residual"], dt)
        r0 = time.perf_counter()
        metrics = evaluate(val, predict)
        rollout_elapsed_s = time.perf_counter() - r0
        row = build_row(predict, val_split=val,
                        validation_score=metrics["nrmse_overall"],
                        train_elapsed_s=m["train_elapsed_s"], train_cpu_s=m["train_cpu_s"],
                        rollout_elapsed_s=rollout_elapsed_s,
                        train_samples=int(train["x"].shape[0]), meta=m["meta"])
        rows.append(row)
        trace_methods.append((m["meta"]["name"], predict))

    results_dir.mkdir(parents=True, exist_ok=True)
    write_results(rows, results_dir / f"{DATASET_ID}_method_comparison.csv")
    write_method_traces(val, trace_methods,
                        results_dir / f"{DATASET_ID}_method_traces.json",
                        segment_names=val_names, scenario=DATASET_ID)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", type=Path, default=Path("data/quad_mocap_6_12_26_stick_train.npz"))
    ap.add_argument("--validation", type=Path, default=Path("data/quad_mocap_6_12_26_stick_validation.npz"))
    ap.add_argument("--max-nfev", type=int, default=120)
    ap.add_argument("--mass", type=float, default=1.0,
                    help="assumed airframe mass (kg) anchoring the scale")
    ap.add_argument("--results-dir", type=Path, default=Path("results"))
    args = ap.parse_args()

    rows = run_comparison(args.train, args.validation, mass=args.mass,
                          max_nfev=args.max_nfev, results_dir=args.results_dir)

    print(f"wrote {args.results_dir / (DATASET_ID + '_method_comparison.csv')}")
    print(f"wrote {args.results_dir / (DATASET_ID + '_method_traces.json')}")
    print(f"Assumed mass anchor: {args.mass} kg")
    print(f"\n{'method':28s} {'val_score':>10s} {'rmse_pos_m':>11s} {'rmse_quat':>10s} {'dvars':>6s}")
    for row in rows:
        print(f"{row['method']:28s} {row['validation_score']:10.4f} "
              f"{row['rmse_position_m']:11.5f} {row['rmse_quaternion']:10.5f} "
              f"{row['decision_variables']:6d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
