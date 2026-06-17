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
    cfg = Quad6DOFConfig(mass=m, inertia=cfg0.inertia, arm_length=cfg0.arm_length,
                         k_thrust=k_thrust, k_torque=k_torque, lin_drag=cfg0.lin_drag)
    return gb.config_to_theta(cfg)
