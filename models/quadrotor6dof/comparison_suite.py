# models/quadrotor6dof/comparison_suite.py
"""Run the quad system-identification methods on the canonical quad dataset.

The suite is parameterized over a list of methods so the leaderboard shows a
progression: a no-fit nominal grey-box, an equation-error (least-squares) fit,
an output-error (CasADi RK4) fit, and a physics+learned-residual hybrid. Each
method is reduced to a ``predict(x_seg, u_seg) -> ndarray[n, 13]`` callable so
the evaluation / RMSE / trace code is shared.
"""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
import numpy as np

from . import greybox as gb
from .greybox_oem_fit import (
    fit_quad_greybox, equation_error_init, _chunk_rollout, _pose_residual,
    THETA_BOUNDS_LO, THETA_BOUNDS_HI, MASS_INDEX,
)
from .model import Quad6DOFConfig
from models.aircraft6dof.comparison_suite import (
    nrmse_score, write_results, quat_wxyz_from_rotation, NED_TO_ENU, WEB_TRACE_MAX_POINTS,
)
from models.aircraft6dof.model import rotation_body_to_inertial


# Dynamic-derivative indices the learned residual corrects: body velocity (3:6)
# and body rates (10:13). Position (0:3) and quaternion (6:10) are kinematic.
DYN_IDX = [3, 4, 5, 10, 11, 12]


def load_quad_split(path: Path) -> dict:
    data = np.load(path, allow_pickle=False)
    dt = float(data["sample_period_s"])
    x_segs, u_segs = [], []
    x_all = data["x_meas"]; u_all = data["control_meas"]; valid = data["valid_mask"]
    for s in range(x_all.shape[0]):
        m = valid[s]
        if m.sum() < 10:
            continue
        x_segs.append(x_all[s, m]); u_segs.append(u_all[s, m])
    return {"x": np.concatenate(x_segs), "rpm": np.concatenate(u_segs),
            "dt": dt, "x_segs": x_segs, "u_segs": u_segs}


# --------------------------------------------------------------------------- #
# Learned linear (ridge) residual on the dynamic-state derivatives (UDE-style).
# --------------------------------------------------------------------------- #
def _residual_features(x, u):
    """Per-sample feature vector (10): normalized rpm^2 plus body vel / body rate.

    x:(13,), u:(4,). rpm^2 is scaled by 1e8 to keep features O(1)."""
    r2 = (np.asarray(u, float) ** 2) / 1e8
    x = np.asarray(x, float)
    return np.concatenate([r2, x[3:6], x[10:13]])


class RidgeResidual:
    """Standardized linear map from features to the 6 dynamic-state derivatives."""

    def __init__(self, W, mu, sd):   # W:(11,6)=bias+10feat, mu/sd:(10,)
        self.W, self.mu, self.sd = W, mu, sd

    @property
    def weight_count(self) -> int:
        return int(self.W.size)

    def predict(self, x, u):
        z = (_residual_features(x, u) - self.mu) / self.sd
        return np.concatenate([[1.0], z]) @ self.W   # (6,) added to xdot[DYN_IDX]


def fit_ridge_residual(x, rpm, dt, theta, lam=10.0) -> RidgeResidual:
    """Ridge-regress the equation-error residual (measured minus physics RHS) of
    the dynamic-state derivatives onto standardized features; the bias term is
    not penalized."""
    dynamics, _ = gb.build_casadi_dynamics(dt)
    feats = np.array([_residual_features(x[k], rpm[k]) for k in range(len(x))])
    vdot = np.gradient(x[:, 3:6], dt, axis=0)
    wdot = np.gradient(x[:, 10:13], dt, axis=0)
    meas = np.column_stack([vdot, wdot])
    phys = np.array([np.asarray(dynamics(x[k], rpm[k], theta)).flatten()[DYN_IDX]
                     for k in range(len(x))])
    target = meas - phys
    mu = feats.mean(0); sd = feats.std(0) + 1e-9
    Z = (feats - mu) / sd
    Zb = np.column_stack([np.ones(len(Z)), Z])
    A = Zb.T @ Zb + lam * np.eye(Zb.shape[1])
    A[0, 0] -= lam   # don't penalize the bias
    W = np.linalg.solve(A, Zb.T @ target)
    return RidgeResidual(W, mu, sd)


def make_predictor(theta, residual, dt, stride=24):
    """Return a ``predict(x_seg, u_seg) -> ndarray[n, 13]`` callable that rolls
    out the (optionally residual-augmented) dynamics in stride-length chunks."""
    dynamics, rk4 = gb.build_casadi_dynamics(dt)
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


def _as_predictor(split, predict_or_theta, stride):
    """Accept either a predict callable or a raw theta vector (legacy callers)."""
    if callable(predict_or_theta):
        return predict_or_theta
    return make_predictor(np.asarray(predict_or_theta, float), None, split["dt"], stride=stride)


def evaluate(split: dict, predict, stride: int = 24) -> dict:
    """Per-state and overall NRMSE of stride-length chunk rollouts.

    ``predict`` is a ``predict(x_seg, u_seg) -> ndarray[n, 13]`` callable; a raw
    theta vector is also accepted for backward compatibility.
    """
    predict = _as_predictor(split, predict, stride)
    per_state = []
    for x_seg, u_seg in zip(split["x_segs"], split["u_segs"]):
        if len(x_seg) < stride + 2:
            continue
        pred = predict(x_seg, u_seg)
        per_state.append([nrmse_score(pred[:, i], x_seg[:, i]) for i in range(13)])
    arr = np.array(per_state)
    return {"nrmse_per_state": arr.mean(axis=0), "nrmse_overall": float(arr.mean())}


DATASET_ID = "quad_mocap_6_12_26"
METHOD_NAME = "Quad-GreyBox-OEM"
SCENARIO_TITLE = "Quadrotor motion-capture 6DOF dataset, 2026-06-12"
METHOD_DESCRIPTION = (
    "Quadrotor 6DOF grey-box: per-motor thrust k_T*rpm^2 with X-frame allocation; "
    "equation-error initialization then output-error (CasADi RK4) fit; mass-anchored "
    "scale (absolute mass/k_thrust not separately identifiable from rpm+pose)."
)
NOTES = (
    "mass held fixed as scale anchor; position/quaternion fit is excellent and the "
    "aggregate validation NRMSE is dominated by the weakly-identifiable yaw rate. The "
    "OEM fit deliberately trades a little of this chunk-NRMSE for a physically stable "
    "multi-second free-run (it is the model used in the flight explorer), so the cheaper "
    "equation-error fit can score lower on this metric while diverging open-loop."
)
N_FREE_PARAMS = 7  # Ixx,Iyy,Izz,arm_length,k_thrust,k_torque,lin_drag (mass fixed)


def group_rmses(split: dict, predict, stride: int = 24) -> dict:
    """RMSE of the open-loop validation rollout, grouped by state block.

    Groups of the 13-state [x_n,y_e,z_d, u,v,w, q_w..q_z, p,q,r]:
    position 0:3, velocity 3:6, quaternion 6:10 (sign-aligned), rates 10:13.

    ``predict`` is a ``predict(x_seg, u_seg) -> ndarray[n, 13]`` callable; a raw
    theta vector is also accepted for backward compatibility.
    """
    predict = _as_predictor(split, predict, stride)
    pos, vel, quat, rate = [], [], [], []
    for x_seg, u_seg in zip(split["x_segs"], split["u_segs"]):
        if len(x_seg) < stride + 2:
            continue
        pred = predict(x_seg, u_seg)
        qp = pred[:, 6:10].copy()
        flip = np.sum(qp * x_seg[:, 6:10], axis=1) < 0
        qp[flip] *= -1.0
        pos.append(pred[:, 0:3] - x_seg[:, 0:3])
        vel.append(pred[:, 3:6] - x_seg[:, 3:6])
        quat.append(qp - x_seg[:, 6:10])
        rate.append(pred[:, 10:13] - x_seg[:, 10:13])
    def rmse(blocks):
        d = np.concatenate(blocks)
        return float(np.sqrt(np.mean(d ** 2)))
    return {
        "rmse_position_m": rmse(pos),
        "rmse_velocity_mps": rmse(vel),
        "rmse_quaternion": rmse(quat),
        "rmse_rates_rad_s": rmse(rate),
    }


def build_row(predict, val_split: dict, validation_score: float,
              train_elapsed_s: float, train_cpu_s: float, rollout_elapsed_s: float,
              train_samples: int, stride: int = 24, meta: dict | None = None) -> dict:
    """Assemble one leaderboard row.

    ``predict`` is the method's predictor callable (a raw theta vector is also
    accepted for backward compatibility). ``meta`` carries the method identity
    with keys ``name, description, notes, decision_variables``; when omitted the
    module-level Quad-GreyBox-OEM identity is used (legacy callers).
    """
    if meta is None:
        meta = {"name": METHOD_NAME, "description": METHOD_DESCRIPTION,
                "notes": NOTES, "decision_variables": N_FREE_PARAMS}
    g = group_rmses(val_split, predict, stride=stride)
    scenario = meta.get("scenario", DATASET_ID)
    return {
        "method": meta["name"],
        "description": meta["description"],
        "implementation_status": "implemented",
        "diverged": False,
        "backend": meta.get("backend", "casadi-rk4"),
        "model_family": meta.get("model_family", "quadrotor6dof"),
        "input_channel": meta.get("input_channel", "control_meas"),
        "evaluation_mode": "open_loop",
        "training_scenario": scenario,
        "validation_scenario": scenario,
        "scenario": scenario,
        "scenario_title": meta.get("scenario_title", SCENARIO_TITLE),
        "validation_score": float(validation_score),
        "train_elapsed_s": float(train_elapsed_s),
        "train_cpu_s": float(train_cpu_s),
        "train_gpu_s": 0.0,
        "gpu_memory_mb": 0.0,
        "rollout_elapsed_s": float(rollout_elapsed_s),
        "total_elapsed_s": float(train_elapsed_s + rollout_elapsed_s),
        "train_loss_final": "",
        "decision_variables": int(meta["decision_variables"]),
        "train_samples": int(train_samples),
        "rmse_position_m": g["rmse_position_m"],
        "rmse_velocity_mps": g["rmse_velocity_mps"],
        "rmse_quaternion": g["rmse_quaternion"],
        "rmse_rates_rad_s": g["rmse_rates_rad_s"],
        "rmse_mocap_position_m": g["rmse_position_m"],
        "rmse_mocap_quaternion": g["rmse_quaternion"],
        "notes": meta["notes"],
    }


def quad_state_segment_to_web(t: np.ndarray, x: np.ndarray, rpm: np.ndarray, name: str) -> dict:
    """Convert a predicted NED state segment to an ENU pose dict for the viewer.

    Position NED [x_n,y_e,z_d] -> ENU [y_e, x_n, -z_d], then zeroed to the
    segment start so the trace is segment-relative (matching the truth track
    convention where each segment starts at [0,0,0]). Quaternion body->NED ->
    body->ENU. Strided to WEB_TRACE_MAX_POINTS so payloads stay small.
    """
    stride = max(1, int(np.ceil(len(t) / WEB_TRACE_MAX_POINTS)))
    t = t[::stride]; x = x[::stride]; rpm = rpm[::stride]
    position = np.column_stack([x[:, 1], x[:, 0], -x[:, 2]])
    position = position - position[0]
    quat = np.asarray([quat_wxyz_from_rotation(NED_TO_ENU @ rotation_body_to_inertial(q))
                       for q in x[:, 6:10]])
    return {
        "name": name,
        "time_s": np.round(t - t[0], 4).tolist(),
        "position_enu_m": np.round(position, 5).tolist(),
        "quaternion_wxyz": np.round(quat, 7).tolist(),
        "control_meas": np.round(rpm, 3).tolist(),
    }


def _method_trace(method_name: str, predict, val_split: dict, stride: int,
                  segment_names: list[str] | None, scenario: str = DATASET_ID) -> dict:
    dt = val_split["dt"]
    segments = []
    for index, (x_seg, u_seg) in enumerate(zip(val_split["x_segs"], val_split["u_segs"])):
        if len(x_seg) < stride + 2:
            continue
        pred = predict(x_seg, u_seg)
        t = np.arange(len(pred)) * dt
        name = segment_names[index] if segment_names and index < len(segment_names) else f"win_{index:03d}"
        segments.append(quad_state_segment_to_web(t, pred, u_seg, name))
    return {
        "method": method_name,
        "model_family": "quadrotor6dof",
        "scenario": scenario,
        "segments": segments,
    }


def write_method_traces(val_split: dict, methods, path: Path, stride: int = 24,
                        segment_names: list[str] | None = None,
                        scenario: str = DATASET_ID) -> None:
    """Write the overlay JSON with one trace per method.

    ``methods`` is a list of ``(method_name, predict)`` pairs, or
    ``(method_name, predict, method_split)`` triples when a method reads a
    different input channel than ``val_split`` (e.g. the stick method, whose
    ``method_split`` swaps ``u_segs`` for the RCIN command). Each method's rollout
    over every validation segment becomes one trace dict. A single ``(name?,
    theta)`` legacy form is also accepted: if ``methods`` is a raw theta vector it
    is wrapped as the Quad-GreyBox-OEM method.
    """
    if not (isinstance(methods, (list, tuple)) and methods and isinstance(methods[0], (list, tuple))):
        # legacy: a raw theta vector for the single OEM method
        theta = methods
        methods = [(METHOD_NAME, make_predictor(np.asarray(theta, float), None,
                                                 val_split["dt"], stride=stride))]
    traces = []
    for entry in methods:
        name, predict = entry[0], entry[1]
        method_split = entry[2] if len(entry) == 3 else val_split
        traces.append(_method_trace(name, predict, method_split, stride, segment_names, scenario))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"traces": traces}, indent=2, sort_keys=True) + "\n")


def _segment_names(path: Path) -> list[str]:
    data = np.load(path, allow_pickle=False)
    valid = data["valid_mask"]
    names = [str(n) for n in data["segment_names"]]
    # keep only segments load_quad_split keeps (>=10 valid samples), same order
    return [names[s] for s in range(valid.shape[0]) if valid[s].sum() >= 10]


def run_comparison(train_path: Path, val_path: Path, mass: float, max_nfev: int,
                   results_dir: Path) -> list[dict]:
    """Fit all four methods, write the leaderboard CSV + trace JSON, return rows.

    The Quad-GreyBox-OEM fit path is identical to the original suite so its
    leaderboard numbers are unchanged.
    """
    train = load_quad_split(train_path)
    val = load_quad_split(val_path)
    val_names = _segment_names(val_path)
    dt = train["dt"]

    # --- output-error (OEM) fit: kept byte-for-byte from the original suite ---
    t0, c0 = time.perf_counter(), time.process_time()
    oem = fit_quad_greybox(train["x"], train["rpm"], train["dt"],
                           mass=mass, max_nfev=max_nfev)
    oem_elapsed_s = time.perf_counter() - t0
    oem_cpu_s = time.process_time() - c0
    theta_oem = oem["theta"]

    # --- nominal grey-box: dataclass defaults with the mass anchor, no fit ---
    theta_nom = gb.config_to_theta(Quad6DOFConfig(mass=mass))

    # --- equation-error only: the OEM seed, clipped, mass anchored, NO OEM refine ---
    eq0, eqc0 = time.perf_counter(), time.process_time()
    theta_eq = equation_error_init(train["x"], train["rpm"], train["dt"])
    theta_eq = np.clip(theta_eq, THETA_BOUNDS_LO, THETA_BOUNDS_HI)
    theta_eq[MASS_INDEX] = mass
    eq_elapsed_s = time.perf_counter() - eq0
    eq_cpu_s = time.process_time() - eqc0

    # --- physics + learned ridge residual on the dynamic derivatives (UDE) ---
    rid0, ridc0 = time.perf_counter(), time.process_time()
    resid = fit_ridge_residual(train["x"], train["rpm"], train["dt"], theta_oem)
    ridge_fit_elapsed_s = time.perf_counter() - rid0
    ridge_fit_cpu_s = time.process_time() - ridc0
    ridge_dvars = 7 + resid.weight_count

    methods = [
        {
            "name": "Quad-NominalGreyBox",
            "theta": theta_nom,
            "residual": None,
            "decision_variables": 0,
            "description": (
                "Quadrotor 6DOF grey-box evaluated at the nominal prior parameters "
                "(dataclass defaults, mass set to the anchor) with no fitting; a "
                "baseline showing what identification buys."
            ),
            "notes": "no parameters fitted; identical physics model run at the prior, scored open-loop.",
            "train_elapsed_s": 0.0,
            "train_cpu_s": 0.0,
        },
        {
            "name": "Quad-EquationError-LS",
            "theta": theta_eq,
            "residual": None,
            "decision_variables": 7,
            "description": (
                "Quadrotor 6DOF grey-box from equation-error least squares only "
                "(force/moment balance on numerically differenced accelerations), "
                "mass-anchored, with no output-error refinement."
            ),
            "notes": "linear-in-derivative fit; cheap one-shot estimate that precedes the OEM refinement.",
            "train_elapsed_s": eq_elapsed_s,
            "train_cpu_s": eq_cpu_s,
        },
        {
            "name": METHOD_NAME,  # Quad-GreyBox-OEM
            "theta": theta_oem,
            "residual": None,
            "decision_variables": N_FREE_PARAMS,
            "description": METHOD_DESCRIPTION,
            "notes": NOTES,
            "train_elapsed_s": oem_elapsed_s,
            "train_cpu_s": oem_cpu_s,
        },
        {
            "name": "Quad-RidgeResidual",
            "theta": theta_oem,
            "residual": resid,
            "decision_variables": ridge_dvars,
            "description": (
                "Quadrotor OEM grey-box augmented with a learned linear (ridge) "
                "residual added to the body-velocity and body-rate derivatives "
                "(a UDE-style physics+ML hybrid)."
            ),
            "notes": "ridge residual learns the systematic equation-error left by the physics model on the dynamic states.",
            "train_elapsed_s": oem_elapsed_s + ridge_fit_elapsed_s,
            "train_cpu_s": oem_cpu_s + ridge_fit_cpu_s,
        },
    ]

    rows = []
    trace_methods = []
    for m in methods:
        predict = make_predictor(m["theta"], m["residual"], dt)
        r0 = time.perf_counter()
        metrics = evaluate(val, predict)
        rollout_elapsed_s = time.perf_counter() - r0
        meta = {"name": m["name"], "description": m["description"],
                "notes": m["notes"], "decision_variables": m["decision_variables"]}
        row = build_row(predict, val_split=val,
                        validation_score=metrics["nrmse_overall"],
                        train_elapsed_s=m["train_elapsed_s"], train_cpu_s=m["train_cpu_s"],
                        rollout_elapsed_s=rollout_elapsed_s,
                        train_samples=int(train["x"].shape[0]), meta=meta)
        rows.append(row)
        trace_methods.append((m["name"], predict))

    results_dir.mkdir(parents=True, exist_ok=True)
    write_results(rows, results_dir / f"{DATASET_ID}_method_comparison.csv")
    write_method_traces(val, trace_methods,
                        results_dir / f"{DATASET_ID}_method_traces.json",
                        segment_names=val_names)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", type=Path, default=Path("data/quad_mocap_6_12_26_train.npz"))
    ap.add_argument("--validation", type=Path, default=Path("data/quad_mocap_6_12_26_validation.npz"))
    ap.add_argument("--max-nfev", type=int, default=120)
    # Phase 8 finding: from RPM^2 input + pose-only output, absolute mass and
    # k_thrust are NOT separately identifiable (only ratios are). mass is held
    # fixed as the scale anchor. Pass the drone's weighed mass for absolute
    # coefficients; otherwise the default is a nominal prior and the reported
    # k_thrust/inertia/k_torque scale linearly with it.
    ap.add_argument("--mass", type=float, default=1.0,
                    help="assumed airframe mass (kg) anchoring the scale")
    ap.add_argument("--results-dir", type=Path, default=Path("results"),
                    help="write the leaderboard CSV and prediction traces here")
    args = ap.parse_args()

    rows = run_comparison(args.train, args.validation, mass=args.mass,
                          max_nfev=args.max_nfev, results_dir=args.results_dir)

    print(f"wrote {args.results_dir / (DATASET_ID + '_method_comparison.csv')}")
    print(f"wrote {args.results_dir / (DATASET_ID + '_method_traces.json')}")
    print(f"Assumed mass anchor: {args.mass} kg (pass --mass <weighed kg> for absolute scale)")
    print(f"\n{'method':24s} {'val_score':>10s} {'rmse_pos_m':>11s} {'rmse_quat':>10s} {'dvars':>6s}")
    for row in rows:
        print(f"{row['method']:24s} {row['validation_score']:10.4f} "
              f"{row['rmse_position_m']:11.5f} {row['rmse_quaternion']:10.5f} "
              f"{row['decision_variables']:6d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
