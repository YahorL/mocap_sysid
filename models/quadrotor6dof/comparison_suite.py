# models/quadrotor6dof/comparison_suite.py
"""Run the quad grey-box identification on the canonical quad dataset."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np

from . import greybox as gb
from .greybox_oem_fit import fit_quad_greybox, _chunk_rollout, _pose_residual
from models.aircraft6dof.comparison_suite import (
    nrmse_score, write_results, quat_wxyz_from_rotation, NED_TO_ENU, WEB_TRACE_MAX_POINTS,
)
from models.aircraft6dof.model import rotation_body_to_inertial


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


def evaluate(split: dict, theta: np.ndarray, stride: int = 24) -> dict:
    _dyn, rk4 = gb.build_casadi_dynamics(split["dt"])
    per_state = []
    for x_seg, u_seg in zip(split["x_segs"], split["u_segs"]):
        if len(x_seg) < stride + 2:
            continue
        pred = _chunk_rollout(rk4, theta, x_seg, u_seg, stride)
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
    "mass held fixed as scale anchor; aggregate validation NRMSE is dominated by the "
    "noisy body-rate channels, while position/quaternion fit is excellent."
)
N_FREE_PARAMS = 7  # Ixx,Iyy,Izz,arm_length,k_thrust,k_torque,lin_drag (mass fixed)


def group_rmses(split: dict, theta: np.ndarray, stride: int = 24) -> dict:
    """RMSE of the open-loop validation rollout, grouped by state block.

    Groups of the 13-state [x_n,y_e,z_d, u,v,w, q_w..q_z, p,q,r]:
    position 0:3, velocity 3:6, quaternion 6:10 (sign-aligned), rates 10:13.
    """
    _dyn, rk4 = gb.build_casadi_dynamics(split["dt"])
    pos, vel, quat, rate = [], [], [], []
    for x_seg, u_seg in zip(split["x_segs"], split["u_segs"]):
        if len(x_seg) < stride + 2:
            continue
        pred = _chunk_rollout(rk4, theta, x_seg, u_seg, stride)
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


def build_row(theta: np.ndarray, val_split: dict, validation_score: float,
              train_elapsed_s: float, train_cpu_s: float, rollout_elapsed_s: float,
              train_samples: int, stride: int = 24) -> dict:
    g = group_rmses(val_split, theta, stride=stride)
    return {
        "method": METHOD_NAME,
        "description": METHOD_DESCRIPTION,
        "implementation_status": "implemented",
        "diverged": False,
        "backend": "casadi-rk4",
        "model_family": "quadrotor6dof",
        "input_channel": "control_meas",
        "evaluation_mode": "open_loop",
        "training_scenario": DATASET_ID,
        "validation_scenario": DATASET_ID,
        "scenario": DATASET_ID,
        "scenario_title": SCENARIO_TITLE,
        "validation_score": float(validation_score),
        "train_elapsed_s": float(train_elapsed_s),
        "train_cpu_s": float(train_cpu_s),
        "train_gpu_s": 0.0,
        "gpu_memory_mb": 0.0,
        "rollout_elapsed_s": float(rollout_elapsed_s),
        "total_elapsed_s": float(train_elapsed_s + rollout_elapsed_s),
        "train_loss_final": "",
        "decision_variables": N_FREE_PARAMS,
        "train_samples": int(train_samples),
        "rmse_position_m": g["rmse_position_m"],
        "rmse_velocity_mps": g["rmse_velocity_mps"],
        "rmse_quaternion": g["rmse_quaternion"],
        "rmse_rates_rad_s": g["rmse_rates_rad_s"],
        "rmse_mocap_position_m": g["rmse_position_m"],
        "rmse_mocap_quaternion": g["rmse_quaternion"],
        "notes": NOTES,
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


def write_method_traces(val_split: dict, theta: np.ndarray, path: Path, stride: int = 24,
                        segment_names: list[str] | None = None) -> None:
    """Roll the fitted model over each validation segment and write the overlay JSON."""
    _dyn, rk4 = gb.build_casadi_dynamics(val_split["dt"])
    dt = val_split["dt"]
    segments = []
    for index, (x_seg, u_seg) in enumerate(zip(val_split["x_segs"], val_split["u_segs"])):
        if len(x_seg) < stride + 2:
            continue
        pred = _chunk_rollout(rk4, theta, x_seg, u_seg, stride)
        t = np.arange(len(pred)) * dt
        name = segment_names[index] if segment_names and index < len(segment_names) else f"win_{index:03d}"
        segments.append(quad_state_segment_to_web(t, pred, u_seg, name))
    trace = {
        "method": METHOD_NAME,
        "model_family": "quadrotor6dof",
        "scenario": DATASET_ID,
        "segments": segments,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"traces": [trace]}, indent=2, sort_keys=True) + "\n")


def _segment_names(path: Path) -> list[str]:
    data = np.load(path, allow_pickle=False)
    valid = data["valid_mask"]
    names = [str(n) for n in data["segment_names"]]
    # keep only segments load_quad_split keeps (>=10 valid samples), same order
    return [names[s] for s in range(valid.shape[0]) if valid[s].sum() >= 10]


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
    import time
    train = load_quad_split(args.train)
    val = load_quad_split(args.validation)
    t0, c0 = time.perf_counter(), time.process_time()
    result = fit_quad_greybox(train["x"], train["rpm"], train["dt"],
                              mass=args.mass, max_nfev=args.max_nfev)
    train_elapsed_s = time.perf_counter() - t0
    train_cpu_s = time.process_time() - c0
    cfg = gb.theta_to_config(result["theta"])
    r0 = time.perf_counter()
    metrics = evaluate(val, result["theta"])
    rollout_elapsed_s = time.perf_counter() - r0

    val_names = _segment_names(args.validation)
    row = build_row(result["theta"], val_split=val,
                    validation_score=metrics["nrmse_overall"],
                    train_elapsed_s=train_elapsed_s, train_cpu_s=train_cpu_s,
                    rollout_elapsed_s=rollout_elapsed_s,
                    train_samples=int(train["x"].shape[0]))
    args.results_dir.mkdir(parents=True, exist_ok=True)
    write_results([row], args.results_dir / f"{DATASET_ID}_method_comparison.csv")
    write_method_traces(val, result["theta"],
                        args.results_dir / f"{DATASET_ID}_method_traces.json",
                        segment_names=val_names)
    print(f"wrote {args.results_dir / (DATASET_ID + '_method_comparison.csv')}")
    print(f"wrote {args.results_dir / (DATASET_ID + '_method_traces.json')}")
    th = dict(zip(gb.THETA_NAMES, result["theta"]))
    print(f"Assumed mass anchor: {args.mass} kg (pass --mass <weighed kg> for absolute scale)")
    print("Identified quad parameters (k_thrust/k_torque/inertia are conditional on the mass anchor):")
    for name, value in zip(gb.THETA_NAMES, result["theta"]):
        tag = "  [assumed anchor]" if name == "mass" else ""
        print(f"  {name:12s} = {value:.6g}{tag}")
    print("Scale-invariant identifiable ratios (independent of the mass anchor):")
    print(f"  k_thrust/mass        = {th['k_thrust']/th['mass']:.6g}")
    print(f"  arm*k_thrust/Ixx     = {th['arm_length']*th['k_thrust']/th['Ixx']:.6g}")
    print(f"  arm*k_thrust/Iyy     = {th['arm_length']*th['k_thrust']/th['Iyy']:.6g}")
    print(f"  k_torque/Izz         = {th['k_torque']/th['Izz']:.6g}")
    print(f"train nrmse = {result['nrmse']:.4f}")
    print(f"validation overall nrmse (scale-invariant fit quality) = {metrics['nrmse_overall']:.4f}")
    print(f"validation per-state nrmse = {np.round(metrics['nrmse_per_state'], 3).tolist()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
