# models/quadrotor6dof/tests/test_model.py
import numpy as np
from models.quadrotor6dof import model as qm

def test_hover_equilibrium():
    cfg = qm.Quad6DOFConfig()
    # rpm where 4*k_T*rpm^2 == m*g
    rpm_hover = np.sqrt(cfg.mass * cfg.gravity / (4.0 * cfg.k_thrust))
    rpm = np.full(4, rpm_hover)
    x = np.zeros(13); x[6] = 1.0          # level, at rest
    xdot = qm.rhs(x, rpm, cfg)
    # near-zero translational and rotational acceleration at hover
    assert np.allclose(xdot[3:6], 0.0, atol=1e-6)
    assert np.allclose(xdot[10:13], 0.0, atol=1e-6)

def test_differential_thrust_makes_roll_or_pitch():
    cfg = qm.Quad6DOFConfig()
    rpm_h = np.sqrt(cfg.mass * cfg.gravity / (4.0 * cfg.k_thrust))
    rpm = np.full(4, rpm_h); rpm[0] += 500   # spin up M1 (front-right)
    x = np.zeros(13); x[6] = 1.0
    xdot = qm.rhs(x, rpm, cfg)
    assert not np.allclose(xdot[10:12], 0.0, atol=1e-3)   # roll/pitch accel appears

def test_yaw_from_spin_imbalance():
    cfg = qm.Quad6DOFConfig()
    rpm_h = np.sqrt(cfg.mass * cfg.gravity / (4.0 * cfg.k_thrust))
    rpm = np.full(4, rpm_h)
    rpm[0] += 300; rpm[1] += 300            # both CCW motors up -> net yaw torque
    x = np.zeros(13); x[6] = 1.0
    xdot = qm.rhs(x, rpm, cfg)
    assert abs(xdot[12]) > 1e-3
