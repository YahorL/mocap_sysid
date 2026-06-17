import numpy as np
from models.quadrotor6dof import model as qm, greybox as gb
from models.quadrotor6dof import greybox_oem_fit as fit


def _sim(cfg, n=2400, dt=1/240.):
    rng = np.random.default_rng(0)
    x = np.zeros(13); x[6] = 1.0
    rpm_h = np.sqrt(cfg.mass*cfg.gravity/(4*cfg.k_thrust))
    xs, us = [], []
    for k in range(n):
        rpm = rpm_h + 400*np.sin(2*np.pi*np.array([0.5,0.7,0.9,1.1])*k*dt) + rng.normal(0,30,4)
        xs.append(x.copy()); us.append(rpm)
        x = qm.rk4_step(x, rpm, dt, cfg)
    return np.array(xs), np.array(us)


def test_equation_error_recovers_thrust_coeff():
    cfg = qm.Quad6DOFConfig()
    x, rpm = _sim(cfg)
    theta0 = fit.equation_error_init(x, rpm, 1/240.)
    cfg0 = gb.theta_to_config(theta0)
    # k_thrust within 25% from equation error (coarse init is fine)
    assert abs(cfg0.k_thrust - cfg.k_thrust) / cfg.k_thrust < 0.25
