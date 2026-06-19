# models/quadrotor6dof/stick_greybox.py
"""CasADi grey-box for the stick-input quad model and parameter packing.

Mirrors ``greybox.py`` (motor model) but the input ``u`` is the four raw RCIN
PWM channels (roll, pitch, throttle, yaw); the thrust/moment front-end is the
linear control-effectiveness map from ``stick_model.py``. Everything downstream
(rotation, gravity, drag, Coriolis, quaternion kinematics, RK4) is identical to
the motor grey-box.
"""
from __future__ import annotations
import casadi as ca
import numpy as np

from .stick_model import StickQuadConfig, STICK_CENTER, STICK_SCALE

THETA_NAMES = ("mass", "Ixx", "Iyy", "Izz", "k_thrust", "k_roll", "k_pitch",
               "k_yaw", "lin_drag", "tau_bx", "tau_by", "tau_bz")


def config_to_theta(cfg: StickQuadConfig) -> np.ndarray:
    return np.array([cfg.mass, cfg.inertia[0], cfg.inertia[1], cfg.inertia[2],
                     cfg.k_thrust, cfg.k_roll, cfg.k_pitch, cfg.k_yaw, cfg.lin_drag,
                     cfg.torque_bias[0], cfg.torque_bias[1], cfg.torque_bias[2]], float)


def theta_to_config(theta: np.ndarray) -> StickQuadConfig:
    t = np.asarray(theta, float)
    return StickQuadConfig(mass=t[0], inertia=(t[1], t[2], t[3]), k_thrust=t[4],
                           k_roll=t[5], k_pitch=t[6], k_yaw=t[7], lin_drag=t[8],
                           torque_bias=(t[9], t[10], t[11]))


def build_casadi_dynamics(dt: float, gravity: float = 9.81):
    x = ca.SX.sym("x", 13)
    u = ca.SX.sym("u", 4)                 # raw RCIN PWM: roll, pitch, throttle, yaw
    p = ca.SX.sym("p", len(THETA_NAMES))
    m, Ixx, Iyy, Izz, kT, kL, kM, kN, kD = (p[i] for i in range(9))
    tau_bx, tau_by, tau_bz = p[9], p[10], p[11]   # constant body-frame trim moment

    # normalized sticks (constants match stick_model.normalize_stick)
    ur = (u[0] - STICK_CENTER[0]) / STICK_SCALE[0]
    up = (u[1] - STICK_CENTER[1]) / STICK_SCALE[1]
    ut = (u[2] - STICK_CENTER[2]) / STICK_SCALE[2]
    uy = (u[3] - STICK_CENTER[3]) / STICK_SCALE[3]

    vel = x[3:6]
    qw, qx, qy, qz = x[6], x[7], x[8], x[9]
    rates = x[10:13]
    pr, qr, rr = rates[0], rates[1], rates[2]

    Ftot = kT * ut                        # total thrust along body -z
    Mx = kL * ur + tau_bx
    My = kM * up + tau_by
    Mz = kN * uy + tau_bz

    R = ca.vertcat(
        ca.horzcat(1-2*(qy*qy+qz*qz), 2*(qx*qy-qw*qz),   2*(qx*qz+qw*qy)),
        ca.horzcat(2*(qx*qy+qw*qz),   1-2*(qx*qx+qz*qz), 2*(qy*qz-qw*qx)),
        ca.horzcat(2*(qx*qz-qw*qy),   2*(qy*qz+qw*qx),   1-2*(qx*qx+qy*qy)),
    )
    pos_dot = R @ vel
    g_body = R.T @ ca.vertcat(0, 0, gravity)
    f_body = ca.vertcat(-kD*vel[0], -kD*vel[1], -Ftot - kD*vel[2])
    vel_dot = f_body / m + g_body - ca.cross(rates, vel)
    rates_dot = ca.vertcat(
        (Mx - (Izz - Iyy)*qr*rr) / Ixx,
        (My - (Ixx - Izz)*pr*rr) / Iyy,
        (Mz - (Iyy - Ixx)*pr*qr) / Izz,
    )
    q_dot = 0.5 * ca.vertcat(
        -qx*pr - qy*qr - qz*rr,
         qw*pr + qy*rr - qz*qr,
         qw*qr - qx*rr + qz*pr,
         qw*rr + qx*qr - qy*pr,
    )
    xdot = ca.vertcat(pos_dot, vel_dot, q_dot, rates_dot)
    dynamics = ca.Function("quad_stick_rhs", [x, u, p], [xdot], ["x", "u", "p"], ["xdot"])

    k1 = dynamics(x, u, p)
    k2 = dynamics(x + 0.5*dt*k1, u, p)
    k3 = dynamics(x + 0.5*dt*k2, u, p)
    k4 = dynamics(x + dt*k3, u, p)
    xn = x + (dt/6.0)*(k1 + 2*k2 + 2*k3 + k4)
    qn = xn[6:10] / ca.norm_2(xn[6:10])
    xn = ca.vertcat(xn[0:6], qn, xn[10:13])
    rk4 = ca.Function("quad_stick_rk4", [x, u, p], [xn], ["x", "u", "p"], ["x_next"])
    return dynamics, rk4
