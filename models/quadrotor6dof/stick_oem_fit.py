# models/quadrotor6dof/stick_oem_fit.py
"""Equation-error init and output-error (OEM) fit for the stick-input quad model.

Same two-stage recipe as ``greybox_oem_fit.py`` (motor model): a coarse linear
equation-error estimate from force/moment balance, then a 1 s-horizon output-error
refinement that minimises the pose residual of open-loop rollouts. Reuses the
generic rollout / residual helpers from ``greybox_oem_fit`` (they only depend on
the CasADi ``rk4`` and an input array, not on which model produced it).
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import least_squares

from . import stick_greybox as sgb
from .stick_model import StickQuadConfig, normalize_stick
from .greybox_oem_fit import _accel_body, _chunk_rollout, _pose_residual
from models.aircraft6dof.model import rotation_body_to_inertial


def _robust_line(u_axis: np.ndarray, moment: np.ndarray) -> tuple[float, float]:
    """Least-squares slope/intercept of moment ~ slope*stick + intercept, with the
    top 2% |moment| samples dropped (aggressive flips / mocap glitches spike the
    differenced angular acceleration to thousands of rad/s^2 and would dominate)."""
    keep = np.abs(moment) <= np.quantile(np.abs(moment), 0.98)
    if keep.sum() < 3:
        keep = np.ones_like(moment, dtype=bool)
    slope, intercept = np.polyfit(u_axis[keep], moment[keep], 1)
    return float(slope), float(intercept)


def equation_error_init(x: np.ndarray, pwm: np.ndarray, dt: float,
                        gravity: float = 9.81) -> np.ndarray:
    """Coarse stick-effectiveness estimate from rigid-body force/moment balance.

    Thrust + drag from the body -z force balance (regress the kinematic net body
    -z force on [throttle, w]); roll/pitch/yaw gains and trim from a robust line
    of each measured body moment against its stick channel, using nominal inertia.
    """
    cfg0 = StickQuadConfig()
    vdot, wdot = _accel_body(x, dt)
    u = normalize_stick(pwm)
    ur, up, ut, uy = u[:, 0], u[:, 1], u[:, 2], u[:, 3]
    rates = x[:, 10:13]
    m = cfg0.mass

    # body -z force balance: m*(vdot_z + coriolis_z - g_body_z) = -kT*ut - kD*w
    net_fz = np.zeros(len(x))
    for k in range(len(x)):
        R = rotation_body_to_inertial(x[k, 6:10])
        g_body = R.T @ np.array([0.0, 0.0, gravity])
        cor = np.cross(rates[k], x[k, 3:6])
        net_fz[k] = vdot[k, 2] + cor[2] - g_body[2]
    A = np.column_stack([ut, x[:, 5]])           # regressors: throttle, w (body vz)
    coef, *_ = np.linalg.lstsq(A, m * net_fz, rcond=None)
    k_thrust = max(-float(coef[0]), 1.0)         # force = -kT*ut - kD*w
    lin_drag = max(-float(coef[1]), 0.0)

    # moment balance with nominal inertia: M = I*wdot + rates x (I*rates)
    ixx, iyy, izz = cfg0.inertia
    pr, qr, rr = rates[:, 0], rates[:, 1], rates[:, 2]
    Mx = ixx * wdot[:, 0] + (izz - iyy) * qr * rr
    My = iyy * wdot[:, 1] + (ixx - izz) * pr * rr
    Mz = izz * wdot[:, 2] + (iyy - ixx) * pr * qr
    k_roll, tau_bx = _robust_line(ur, Mx)
    k_pitch, tau_by = _robust_line(up, My)
    k_yaw, tau_bz = _robust_line(uy, Mz)

    cfg = StickQuadConfig(mass=m, inertia=cfg0.inertia, k_thrust=k_thrust,
                          k_roll=k_roll, k_pitch=k_pitch, k_yaw=k_yaw,
                          lin_drag=lin_drag, torque_bias=(tau_bx, tau_by, tau_bz))
    return sgb.config_to_theta(cfg)


# bounds for (mass, Ixx, Iyy, Izz, kT, kL, kM, kN, lin_drag, tau_bx, tau_by, tau_bz).
# Moment gains are signed (the stick->moment sign depends on RC/body conventions);
# thrust is positive. Mirrors the motor model's bound philosophy.
THETA_BOUNDS_LO = np.array([0.1, 1e-3, 1e-3, 1e-3,   1.0, -50.0, -50.0, -50.0, 0.0, -0.5, -0.5, -0.5])
THETA_BOUNDS_HI = np.array([5.0, 0.2,  0.2,  0.4,  200.0,  50.0,  50.0,  50.0, 2.0,  0.5,  0.5,  0.5])

MASS_INDEX = sgb.THETA_NAMES.index("mass")


def fit_quad_stick(x: np.ndarray, pwm: np.ndarray, dt: float,
                   stride: int = 240, max_nfev: int = 100,
                   mass: float | None = None) -> dict:
    """Output-error fit of the stick model: minimise the pose (position +
    sign-aligned quaternion) residual of stride-step open-loop rollouts over the
    free parameters, seeded from the equation-error estimate. ``mass`` is held
    fixed as the scale anchor (same structural unidentifiability as the motor
    model: only ratios kT/mass, kL/Ixx, kM/Iyy, kN/Izz are observable). The 1 s
    rollout horizon (stride 240 @ 240 Hz) matches the timescale the model is
    integrated for in the free-run.
    """
    _dyn, rk4 = sgb.build_casadi_dynamics(dt)
    theta0 = equation_error_init(x, pwm, dt)
    theta0 = np.clip(theta0, THETA_BOUNDS_LO, THETA_BOUNDS_HI)
    mass_fixed = float(theta0[MASS_INDEX] if mass is None else mass)
    theta0[MASS_INDEX] = mass_fixed

    free_idx = [i for i in range(len(sgb.THETA_NAMES)) if i != MASS_INDEX]
    lo = THETA_BOUNDS_LO[free_idx]
    hi = THETA_BOUNDS_HI[free_idx]

    def expand(theta_free):
        theta = theta0.copy()
        theta[free_idx] = theta_free
        theta[MASS_INDEX] = mass_fixed
        return theta

    def residual(theta_free):
        pred = _chunk_rollout(rk4, expand(theta_free), x, pwm, stride)
        return _pose_residual(pred, x)

    sol = least_squares(residual, theta0[free_idx], bounds=(lo, hi),
                        max_nfev=max_nfev, method="trf", x_scale="jac")
    theta = expand(sol.x)
    pred = _chunk_rollout(rk4, theta, x, pwm, stride)
    nrmse = float(np.sqrt(np.mean(_pose_residual(pred, x) ** 2)) /
                  (np.std(x[:, 0:3]) + 1e-9))
    return {"theta": theta, "theta_names": sgb.THETA_NAMES, "nrmse": nrmse,
            "success": bool(sol.success), "cost": float(sol.cost)}
