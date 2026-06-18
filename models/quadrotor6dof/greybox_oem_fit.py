# models/quadrotor6dof/greybox_oem_fit.py
"""Equation-error initialization and output-error (OEM) fit for the quad model."""
from __future__ import annotations
import numpy as np
from scipy.optimize import least_squares

from . import greybox as gb
from .model import Quad6DOFConfig
from models.aircraft6dof.model import rotation_body_to_inertial


def _accel_body(x, dt):
    """Numerical body-frame specific accelerations and angular accelerations."""
    vel = x[:, 3:6]; rates = x[:, 10:13]
    vdot = np.gradient(vel, dt, axis=0)
    wdot = np.gradient(rates, dt, axis=0)
    return vdot, wdot


def equation_error_init(x: np.ndarray, rpm: np.ndarray, dt: float,
                        gravity: float = 9.81) -> np.ndarray:
    """Coarse parameter estimate from rigid-body force/moment balance.

    Vertical force balance (hover-ish): m*(vz_dot - g_body_z + coriolis_z) = -sum f_i
    with f_i = k_thrust*rpm_i^2. We regress total measured -z body force against
    sum(rpm^2) to get (k_thrust/m); fix m from a nominal prior to split them, then
    use torque balance for k_torque and inertia. A nominal config seeds unknowns.
    """
    cfg0 = Quad6DOFConfig()
    vdot, wdot = _accel_body(x, dt)
    rpm2 = rpm ** 2
    # body-frame net specific force along -z from kinematics: a_body + coriolis - g_body
    rates = x[:, 10:13]
    net_fz = np.zeros(len(x))
    for k in range(len(x)):
        R = rotation_body_to_inertial(x[k, 6:10])
        g_body = R.T @ np.array([0, 0, gravity])
        cor = np.cross(rates[k], x[k, 3:6])
        # m*(vdot + cor - g_body) = F_body ; we want F_z (= -sum f_i)
        net_fz[k] = (vdot[k, 2] + cor[2] - g_body[2])
    # net_fz * m = -sum f_i = -k_thrust * sum(rpm2)  => slope = -k_thrust/m
    s = rpm2.sum(axis=1)
    A = np.vstack([s]).T
    slope, *_ = np.linalg.lstsq(A, net_fz, rcond=None)
    k_over_m = -float(slope[0])
    m = cfg0.mass
    k_thrust = max(k_over_m * m, 1e-10)
    # torque balance for k_torque: Izz*wdot_z ≈ k_torque * sum(spin*rpm2)
    spin = np.array([1.0, 1.0, -1.0, -1.0])
    yaw_drive = (rpm2 * spin).sum(axis=1)
    izz = cfg0.inertia[2]
    num = float(np.dot(yaw_drive, izz * wdot[:, 2]))
    den = float(np.dot(yaw_drive, yaw_drive)) + 1e-12
    k_torque = max(num / den, 1e-12)
    # Steady trim torque: the mean body torque the symmetric allocation cannot
    # explain (CG offset / motor-prop asymmetry). Without it a free-run tumbles.
    ixx, iyy, izz = cfg0.inertia
    a = cfg0.arm_length / np.sqrt(2.0)
    thr = k_thrust * rpm2                                   # [n,4]
    tau_x_model = a * (-thr[:, 0] + thr[:, 1] + thr[:, 2] - thr[:, 3])
    tau_y_model = a * (thr[:, 0] - thr[:, 1] + thr[:, 2] - thr[:, 3])
    tau_z_model = k_torque * (rpm2 * spin).sum(axis=1)
    pr, qr, rr = rates[:, 0], rates[:, 1], rates[:, 2]
    # Median (not mean): brief aggressive flips / mocap glitches spike wdot to
    # thousands of rad/s^2 over a handful of samples and would bias a mean trim.
    bias_x = float(np.median(ixx * wdot[:, 0] + (izz - iyy) * qr * rr - tau_x_model))
    bias_y = float(np.median(iyy * wdot[:, 1] + (ixx - izz) * pr * rr - tau_y_model))
    bias_z = float(np.median(izz * wdot[:, 2] + (iyy - ixx) * pr * qr - tau_z_model))
    cfg = Quad6DOFConfig(mass=m, inertia=cfg0.inertia, arm_length=cfg0.arm_length,
                         k_thrust=k_thrust, k_torque=k_torque, lin_drag=cfg0.lin_drag,
                         torque_bias=(bias_x, bias_y, bias_z))
    return gb.config_to_theta(cfg)


# bounds for (mass, Ixx, Iyy, Izz, arm, kT, kQ, kD, tau_bx, tau_by, tau_bz)
THETA_BOUNDS_LO = np.array([0.1, 1e-3, 1e-3, 1e-3, 0.05, 1e-9, 1e-11, 0.0, -0.5, -0.5, -0.5])
THETA_BOUNDS_HI = np.array([5.0, 0.2, 0.2, 0.4, 0.6, 5e-7, 5e-8, 2.0, 0.5, 0.5, 0.5])


def _chunk_rollout(rk4, theta, x, rpm, stride):
    """Predict `stride`-step rollouts from each chunk start; return predicted states."""
    n = len(x)
    pred = np.array(x, dtype=float).copy()
    starts = range(0, n - 1, stride)
    for s in starts:
        xk = x[s].copy()
        for j in range(1, min(stride, n - s)):
            xk = np.asarray(rk4(xk, rpm[s + j - 1], theta)).flatten()
            pred[s + j] = xk
    return pred


def _pose_residual(pred, meas):
    """Residual over position (3) + quaternion (4, sign-aligned), flattened."""
    res = []
    for k in range(len(pred)):
        dp = pred[k, 0:3] - meas[k, 0:3]
        qp, qm_ = pred[k, 6:10], meas[k, 6:10]
        if np.dot(qp, qm_) < 0:
            qp = -qp
        res.append(np.concatenate([dp, qp - qm_]))
    return np.concatenate(res)


MASS_INDEX = gb.THETA_NAMES.index("mass")


def fit_quad_greybox(x: np.ndarray, rpm: np.ndarray, dt: float,
                     stride: int = 240, max_nfev: int = 100,
                     mass: float | None = None) -> dict:
    """Output-error grey-box fit: simulate stride-step rollouts from segment
    starts and minimise pose (position + sign-aligned quaternion) error over the
    parameter vector, seeded from the equation-error estimate.

    Rollout horizon (``stride``): a quadrotor is open-loop unstable in attitude,
    so a very short fit horizon (0.1 s) leaves the trim torque and inertias
    essentially unconstrained -- the optimiser drives them to non-physical
    bound-hitting values that score well on 0.1 s chunks yet make a multi-second
    free-run tumble and fall. Fitting at a 1 s horizon (stride 240 @ 240 Hz)
    constrains the parameters on the timescale the model is actually integrated
    for (the website free-run, longer-horizon prediction), yielding physical
    inertias and a trim that holds attitude. The leaderboard's reported NRMSE is
    still scored on 0.1 s chunks (a different, unchanged metric).

    Scale anchoring (important): with motor rpm^2 as the only input and pose as
    the only output, the rigid-body trajectory is *exactly* invariant under a
    joint rescaling of (mass, Ixx, Iyy, Izz, k_thrust, k_torque, lin_drag) by any
    factor -- a structural unidentifiability (verified empirically: the residual
    is bit-for-bit unchanged across scale factors 0.7..1.6). Only ratios
    (k_thrust/mass, arm*k_thrust/inertia, k_torque/inertia) are observable from
    flight data. We therefore hold ``mass`` fixed at its known (measured/weighed)
    value -- standard practice in real quad sysid -- which anchors the absolute
    scale and makes k_thrust, the inertias and the torque coefficient
    identifiable by output error. ``mass`` defaults to the equation-error /
    nominal prior when not supplied.
    """
    _dyn, rk4 = gb.build_casadi_dynamics(dt)
    theta0 = equation_error_init(x, rpm, dt)
    theta0 = np.clip(theta0, THETA_BOUNDS_LO, THETA_BOUNDS_HI)
    mass_fixed = float(theta0[MASS_INDEX] if mass is None else mass)
    theta0[MASS_INDEX] = mass_fixed

    free_idx = [i for i in range(len(gb.THETA_NAMES)) if i != MASS_INDEX]
    lo = THETA_BOUNDS_LO[free_idx]
    hi = THETA_BOUNDS_HI[free_idx]

    def expand(theta_free):
        theta = theta0.copy()
        theta[free_idx] = theta_free
        theta[MASS_INDEX] = mass_fixed
        return theta

    def residual(theta_free):
        pred = _chunk_rollout(rk4, expand(theta_free), x, rpm, stride)
        return _pose_residual(pred, x)

    sol = least_squares(residual, theta0[free_idx], bounds=(lo, hi),
                        max_nfev=max_nfev, method="trf", x_scale="jac")
    theta = expand(sol.x)
    pred = _chunk_rollout(rk4, theta, x, rpm, stride)
    nrmse = float(np.sqrt(np.mean(_pose_residual(pred, x) ** 2)) /
                  (np.std(x[:, 0:3]) + 1e-9))
    return {"theta": theta, "theta_names": gb.THETA_NAMES, "nrmse": nrmse,
            "success": bool(sol.success), "cost": float(sol.cost)}
