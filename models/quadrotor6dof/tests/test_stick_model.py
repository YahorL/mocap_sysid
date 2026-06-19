# models/quadrotor6dof/tests/test_stick_model.py
"""Tests for the stick-input (RCIN command) quad model and its fit."""
from pathlib import Path
import numpy as np

from models.quadrotor6dof import stick_model as sm
from models.quadrotor6dof import stick_greybox as sgb
from models.quadrotor6dof.stick_oem_fit import equation_error_init


def test_normalize_stick_neutral_and_throttle():
    # neutral roll/pitch/yaw -> 0; throttle 1000->0, 2000->1; mid throttle -> 0.5
    u = sm.normalize_stick([1500, 1500, 1500, 1500])
    assert np.allclose(u, [0.0, 0.0, 0.5, 0.0])
    assert np.isclose(sm.normalize_stick([1500, 1500, 1000, 1500])[2], 0.0)
    assert np.isclose(sm.normalize_stick([1500, 1500, 2000, 1500])[2], 1.0)


def test_forces_and_moments_effectiveness_map():
    cfg = sm.StickQuadConfig(k_thrust=20.0, k_roll=1.3, k_pitch=-1.1, k_yaw=0.25,
                             torque_bias=(0.01, -0.02, 0.03), lin_drag=0.0)
    x = np.zeros(13); x[6] = 1.0
    # full positive roll, half throttle, neutral pitch/yaw
    pwm = [2000, 1500, 1500, 1500]   # ur=+1, up=0, ut=0.5, uy=0
    f, m = sm.forces_and_moments(x, pwm, cfg)
    assert np.allclose(f, [0.0, 0.0, -20.0 * 0.5])           # thrust along -z
    assert np.isclose(m[0], 1.3 * 1.0 + 0.01)                # roll = kL*ur + bias
    assert np.isclose(m[1], 0.0 + (-0.02))                   # pitch = bias only
    assert np.isclose(m[2], 0.0 + 0.03)                      # yaw   = bias only


def test_hover_throttle_zero_vertical_accel():
    # level, still, throttle giving thrust == m*g => net vertical accel ~ 0
    cfg = sm.StickQuadConfig(mass=1.0, k_thrust=20.0, lin_drag=0.0)
    ut = cfg.mass * cfg.gravity / cfg.k_thrust
    pwm = [1500, 1500, 1000 + ut * 1000, 1500]
    x = np.zeros(13); x[6] = 1.0
    xdot = sm.rhs(x, pwm, cfg)
    assert abs(xdot[5]) < 1e-9                                # w_dot (body vertical) ~ 0
    assert np.allclose(xdot[3:6], 0.0, atol=1e-9)


def test_numpy_and_casadi_steppers_agree():
    # the numpy rk4 (stick_model) and CasADi rk4 (stick_greybox) must match.
    dt = 1.0 / 240
    theta = np.array([1.0, 0.011, 0.0103, 0.034, 22.0, 1.3, -1.1, 0.25, 0.6, 0.01, -0.02, 0.03])
    cfg = sgb.theta_to_config(theta)
    _dyn, rk4 = sgb.build_casadi_dynamics(dt)
    rng = np.random.default_rng(3)
    worst = 0.0
    for _ in range(25):
        x = np.zeros(13)
        x[0:6] = rng.standard_normal(6) * 0.5
        q = rng.standard_normal(4); x[6:10] = q / np.linalg.norm(q)
        x[10:13] = rng.standard_normal(3) * 0.3
        pwm = np.array([1500, 1500, 1000 + rng.random() * 1000, 1500]) + \
            np.array([rng.standard_normal() * 120, rng.standard_normal() * 120, 0, rng.standard_normal() * 120])
        a = sm.rk4_step(x, pwm, dt, cfg)
        b = np.asarray(rk4(x, pwm, theta)).flatten()
        worst = max(worst, float(np.max(np.abs(a - b))))
    assert worst < 1e-9, f"numpy vs casadi stick rk4 disagree: {worst}"


def test_theta_config_roundtrip():
    theta = np.array([0.9, 0.012, 0.010, 0.030, 21.0, 1.2, -1.0, 0.2, 0.5, 0.01, 0.02, -0.03])
    assert np.allclose(sgb.config_to_theta(sgb.theta_to_config(theta)), theta)


def test_equation_error_init_in_bounds_on_real_data():
    # the stick dataset's control channel IS the pilot RCIN command
    d = np.load(Path("data/quad_mocap_6_12_26_stick_train.npz"), allow_pickle=False)
    x_all, s_all, valid = d["x_meas"], d["control_meas"], d["valid_mask"]
    xs, us = [], []
    for s in range(x_all.shape[0]):
        m = valid[s]
        if m.sum() >= 10:
            xs.append(x_all[s, m]); us.append(s_all[s, m])
    x = np.concatenate(xs); u = np.concatenate(us)
    theta = equation_error_init(x, u, float(d["sample_period_s"]))
    assert theta.shape == (12,)
    assert np.all(np.isfinite(theta))
    assert theta[4] > 0.0                                     # k_thrust positive
    assert theta[0] == 1.0                                    # mass anchor untouched by init
