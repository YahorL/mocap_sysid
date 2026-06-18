# models/quadrotor6dof/greybox.py
"""CasADi grey-box quad dynamics and parameter packing."""
from __future__ import annotations
import casadi as ca
import numpy as np
from .model import Quad6DOFConfig

THETA_NAMES = ("mass", "Ixx", "Iyy", "Izz", "arm_length", "k_thrust", "k_torque",
               "lin_drag", "tau_bx", "tau_by", "tau_bz")


def config_to_theta(cfg: Quad6DOFConfig) -> np.ndarray:
    return np.array([cfg.mass, cfg.inertia[0], cfg.inertia[1], cfg.inertia[2],
                     cfg.arm_length, cfg.k_thrust, cfg.k_torque, cfg.lin_drag,
                     cfg.torque_bias[0], cfg.torque_bias[1], cfg.torque_bias[2]], float)


def theta_to_config(theta: np.ndarray) -> Quad6DOFConfig:
    t = np.asarray(theta, float)
    return Quad6DOFConfig(mass=t[0], inertia=(t[1], t[2], t[3]), arm_length=t[4],
                          k_thrust=t[5], k_torque=t[6], lin_drag=t[7],
                          torque_bias=(t[8], t[9], t[10]))


def build_casadi_dynamics(dt: float, gravity: float = 9.81):
    x = ca.SX.sym("x", 13)
    u = ca.SX.sym("u", 4)              # rpm
    p = ca.SX.sym("p", len(THETA_NAMES))
    m, Ixx, Iyy, Izz, L, kT, kQ, kD = (p[i] for i in range(8))
    tau_bx, tau_by, tau_bz = p[8], p[9], p[10]   # constant body-frame trim torque

    vel = x[3:6]
    qw, qx, qy, qz = x[6], x[7], x[8], x[9]
    rates = x[10:13]
    pr, qr, rr = rates[0], rates[1], rates[2]

    a = L / ca.sqrt(2.0)
    rpm2 = u * u
    thrust = kT * rpm2
    Ftot = thrust[0] + thrust[1] + thrust[2] + thrust[3]
    # positions (x,y): M1(+a,+a) M2(-a,-a) M3(+a,-a) M4(-a,+a); per-motor F=(0,0,-f)
    # cross(r,F) = (-py*f, px*f, 0): tau_x = -py*f; tau_y = px*f
    tau_x = (+a)*(-thrust[0]) + (-a)*(-thrust[1]) + (-a)*(-thrust[2]) + (+a)*(-thrust[3])
    tau_y = (+a)*(thrust[0]) + (-a)*(thrust[1]) + (+a)*(thrust[2]) + (-a)*(thrust[3])
    spin = [1.0, 1.0, -1.0, -1.0]
    tau_z = kQ*(spin[0]*rpm2[0] + spin[1]*rpm2[1] + spin[2]*rpm2[2] + spin[3]*rpm2[3])

    # rotation body->inertial (NED) from quaternion
    R = ca.vertcat(
        ca.horzcat(1-2*(qy*qy+qz*qz), 2*(qx*qy-qw*qz),   2*(qx*qz+qw*qy)),
        ca.horzcat(2*(qx*qy+qw*qz),   1-2*(qx*qx+qz*qz), 2*(qy*qz-qw*qx)),
        ca.horzcat(2*(qx*qz-qw*qy),   2*(qy*qz+qw*qx),   1-2*(qx*qx+qy*qy)),
    )
    pos_dot = R @ vel
    g_body = R.T @ ca.vertcat(0, 0, gravity)
    f_body = ca.vertcat(-kD*vel[0], -kD*vel[1], -Ftot - kD*vel[2])   # thrust along -z
    vel_dot = f_body / m + g_body - ca.cross(rates, vel)
    rates_dot = ca.vertcat(
        (tau_x + tau_bx - (Izz - Iyy)*qr*rr) / Ixx,
        (tau_y + tau_by - (Ixx - Izz)*pr*rr) / Iyy,
        (tau_z + tau_bz - (Iyy - Ixx)*pr*qr) / Izz,
    )
    q_dot = 0.5 * ca.vertcat(
        -qx*pr - qy*qr - qz*rr,
         qw*pr + qy*rr - qz*qr,
         qw*qr - qx*rr + qz*pr,
         qw*rr + qx*qr - qy*pr,
    )
    xdot = ca.vertcat(pos_dot, vel_dot, q_dot, rates_dot)
    dynamics = ca.Function("quad_rhs", [x, u, p], [xdot], ["x", "u", "p"], ["xdot"])

    k1 = dynamics(x, u, p)
    k2 = dynamics(x + 0.5*dt*k1, u, p)
    k3 = dynamics(x + 0.5*dt*k2, u, p)
    k4 = dynamics(x + dt*k3, u, p)
    xn = x + (dt/6.0)*(k1 + 2*k2 + 2*k3 + k4)
    qn = xn[6:10] / ca.norm_2(xn[6:10])
    xn = ca.vertcat(xn[0:6], qn, xn[10:13])
    rk4 = ca.Function("quad_rk4", [x, u, p], [xn], ["x", "u", "p"], ["x_next"])
    return dynamics, rk4
