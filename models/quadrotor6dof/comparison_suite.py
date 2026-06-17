# models/quadrotor6dof/comparison_suite.py
"""Run the quad grey-box identification on the canonical quad dataset."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np

from . import greybox as gb
from .greybox_oem_fit import fit_quad_greybox, _chunk_rollout, _pose_residual
from models.aircraft6dof.comparison_suite import nrmse_score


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
    args = ap.parse_args()
    train = load_quad_split(args.train)
    val = load_quad_split(args.validation)
    result = fit_quad_greybox(train["x"], train["rpm"], train["dt"],
                              mass=args.mass, max_nfev=args.max_nfev)
    cfg = gb.theta_to_config(result["theta"])
    metrics = evaluate(val, result["theta"])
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
