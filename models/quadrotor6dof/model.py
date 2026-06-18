# models/quadrotor6dof/model.py
"""Nonlinear 6DOF quadrotor benchmark dynamics (motor-RPM input)."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

from models.aircraft6dof.model import (
    STATE_NAMES, normalize_quaternion, rotation_body_to_inertial,
    quaternion_derivative,
)

INPUT_NAMES = ("motor1", "motor2", "motor3", "motor4")   # values = ESC RPM


@dataclass(frozen=True)
class Quad6DOFConfig:
    mass: float = 1.0
    gravity: float = 9.81
    inertia: tuple[float, float, float] = (0.011, 0.011, 0.021)   # Ixx,Iyy,Izz
    arm_length: float = 0.20                                       # m, hub to motor
    k_thrust: float = 4.0e-8       # f = k_thrust * rpm^2  (N per (rpm)^2)
    k_torque: float = 1.0e-9       # yaw torque = k_torque * rpm^2
    lin_drag: float = 0.10         # body linear drag coefficient (N per m/s)
    # Constant body-frame trim torque (N*m). A real quad hovers with asymmetric
    # motor RPMs to trim out CG offset / motor-prop variance; the symmetric thrust
    # allocation alone would read that as a persistent torque and make a free-run
    # tumble. This bias absorbs the steady trim so a trimmed hover nets ~zero.
    torque_bias: tuple[float, float, float] = (0.0, 0.0, 0.0)


# X-frame: motor positions in body FRD (x fwd, y right), and spin sign (+CCW).
def _geometry(cfg: Quad6DOFConfig):
    a = cfg.arm_length / np.sqrt(2.0)
    pos = np.array([
        [+a, +a, 0.0],     # M1 front-right
        [-a, -a, 0.0],     # M2 rear-left
        [+a, -a, 0.0],     # M3 front-left
        [-a, +a, 0.0],     # M4 rear-right
    ])
    spin = np.array([+1.0, +1.0, -1.0, -1.0])   # CCW, CCW, CW, CW
    return pos, spin


def forces_and_moments(x: np.ndarray, rpm: np.ndarray, cfg: Quad6DOFConfig):
    pos, spin = _geometry(cfg)
    rpm2 = np.asarray(rpm, dtype=float) ** 2
    thrust = cfg.k_thrust * rpm2                       # per-motor thrust magnitude
    # thrust acts along body -z (up in FRD)
    f_vec = np.array([0.0, 0.0, -1.0])
    force_body = f_vec * thrust.sum()
    moment_body = np.zeros(3)
    for i in range(4):
        moment_body += np.cross(pos[i], f_vec * thrust[i])      # roll/pitch
    moment_body[2] += np.sum(spin * cfg.k_torque * rpm2)        # yaw reaction
    moment_body += np.asarray(cfg.torque_bias, dtype=float)     # steady hover trim
    # simple linear body drag opposing body velocity
    force_body += -cfg.lin_drag * x[3:6]
    return force_body, moment_body


def _inertia_matrix(cfg: Quad6DOFConfig) -> np.ndarray:
    ixx, iyy, izz = cfg.inertia
    return np.diag([ixx, iyy, izz])


def rhs(x: np.ndarray, rpm: np.ndarray, cfg: Quad6DOFConfig) -> np.ndarray:
    x_eval = np.asarray(x, dtype=float).copy()
    x_eval[6:10] = normalize_quaternion(x_eval[6:10])
    vel_body = x_eval[3:6]; quat = x_eval[6:10]; rates = x_eval[10:13]
    R = rotation_body_to_inertial(quat)
    position_dot = R @ vel_body
    gravity_body = R.T @ np.array([0.0, 0.0, cfg.gravity])
    force_body, moment_body = forces_and_moments(x_eval, rpm, cfg)
    velocity_dot = force_body / cfg.mass + gravity_body - np.cross(rates, vel_body)
    inertia = _inertia_matrix(cfg)
    rates_dot = np.linalg.solve(inertia, moment_body - np.cross(rates, inertia @ rates))
    return np.concatenate((position_dot, velocity_dot,
                           quaternion_derivative(quat, rates), rates_dot))


def rk4_step(x: np.ndarray, rpm: np.ndarray, dt: float, cfg: Quad6DOFConfig) -> np.ndarray:
    k1 = rhs(x, rpm, cfg)
    k2 = rhs(x + 0.5 * dt * k1, rpm, cfg)
    k3 = rhs(x + 0.5 * dt * k2, rpm, cfg)
    k4 = rhs(x + dt * k3, rpm, cfg)
    out = x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    out[6:10] = normalize_quaternion(out[6:10])
    return out
