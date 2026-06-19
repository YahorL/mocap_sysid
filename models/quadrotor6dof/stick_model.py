# models/quadrotor6dof/stick_model.py
"""6DOF quad dynamics driven by PILOT STICK commands (RCIN) instead of motor RPM.

The rigid body is identical to ``model.py`` (Newton-Euler, quaternion kinematics,
RK4). The only change is the front-end that turns the input into a body force and
moments: instead of the X-frame ``k_thrust * rpm^2`` allocation over four motors,
the four normalized stick channels map *linearly* to total thrust and the three
body moments (a control-effectiveness map). This backs the
``quad_mocap_6_12_26_stick`` dataset and its ``Quad-Stick-*`` methods, which ask
how well the pilot's *command* -- rather than the realized motor RPM -- explains
the measured flight.

Because the dataset was flown in ACRO (manual rate + manual throttle), the sticks
are roughly rate / thrust demands; a static stick->moment map is therefore an
approximation (a rate controller sits between stick and moment), which is exactly
the contrast the method is meant to expose.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

from models.aircraft6dof.model import (
    normalize_quaternion, rotation_body_to_inertial, quaternion_derivative,
)

INPUT_NAMES = ("rcin_roll", "rcin_pitch", "rcin_thr", "rcin_yaw")   # raw PWM (us)

# Stick normalization (fixed, not fitted): roll/pitch/yaw are centered at 1500 us
# with +/-500 us half-range -> +/-1; throttle spans 1000..2000 us -> 0..1. The
# identified gains absorb the command-to-force scaling.
STICK_CENTER = np.array([1500.0, 1500.0, 1000.0, 1500.0])
STICK_SCALE = np.array([500.0, 500.0, 1000.0, 500.0])


def normalize_stick(pwm: np.ndarray) -> np.ndarray:
    """Map raw RCIN PWM (us) to normalized [roll, pitch, throttle, yaw]."""
    return (np.asarray(pwm, dtype=float) - STICK_CENTER) / STICK_SCALE


@dataclass(frozen=True)
class StickQuadConfig:
    mass: float = 1.0
    gravity: float = 9.81
    inertia: tuple[float, float, float] = (0.011, 0.011, 0.021)   # Ixx,Iyy,Izz
    k_thrust: float = 20.0      # body -z thrust per unit normalized throttle (N)
    k_roll: float = 1.0         # roll moment per unit roll stick (N*m)
    k_pitch: float = 1.0        # pitch moment per unit pitch stick (N*m)
    k_yaw: float = 0.2          # yaw moment per unit yaw stick (N*m)
    lin_drag: float = 0.10      # body linear drag coefficient (N per m/s)
    # Constant body-frame trim moment (N*m): the steady moment present at neutral
    # stick (CG offset / RC trim), mirroring the motor model's torque_bias.
    torque_bias: tuple[float, float, float] = (0.0, 0.0, 0.0)


def forces_and_moments(x: np.ndarray, pwm: np.ndarray, cfg: StickQuadConfig):
    ur, up, ut, uy = normalize_stick(pwm)
    thrust = cfg.k_thrust * ut                              # body -z (up in FRD)
    force_body = np.array([0.0, 0.0, -thrust])
    moment_body = np.array([
        cfg.k_roll * ur + cfg.torque_bias[0],
        cfg.k_pitch * up + cfg.torque_bias[1],
        cfg.k_yaw * uy + cfg.torque_bias[2],
    ])
    force_body += -cfg.lin_drag * x[3:6]                    # linear body drag
    return force_body, moment_body


def _inertia_matrix(cfg: StickQuadConfig) -> np.ndarray:
    return np.diag(list(cfg.inertia))


def rhs(x: np.ndarray, pwm: np.ndarray, cfg: StickQuadConfig) -> np.ndarray:
    x_eval = np.asarray(x, dtype=float).copy()
    x_eval[6:10] = normalize_quaternion(x_eval[6:10])
    vel_body = x_eval[3:6]; quat = x_eval[6:10]; rates = x_eval[10:13]
    R = rotation_body_to_inertial(quat)
    position_dot = R @ vel_body
    gravity_body = R.T @ np.array([0.0, 0.0, cfg.gravity])
    force_body, moment_body = forces_and_moments(x_eval, pwm, cfg)
    velocity_dot = force_body / cfg.mass + gravity_body - np.cross(rates, vel_body)
    inertia = _inertia_matrix(cfg)
    rates_dot = np.linalg.solve(inertia, moment_body - np.cross(rates, inertia @ rates))
    return np.concatenate((position_dot, velocity_dot,
                           quaternion_derivative(quat, rates), rates_dot))


def rk4_step(x: np.ndarray, pwm: np.ndarray, dt: float, cfg: StickQuadConfig) -> np.ndarray:
    k1 = rhs(x, pwm, cfg)
    k2 = rhs(x + 0.5 * dt * k1, pwm, cfg)
    k3 = rhs(x + 0.5 * dt * k2, pwm, cfg)
    k4 = rhs(x + dt * k3, pwm, cfg)
    out = x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    out[6:10] = normalize_quaternion(out[6:10])
    return out
