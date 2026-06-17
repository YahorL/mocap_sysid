import numpy as np
from models.quadrotor6dof import model as qm, greybox as gb


def test_casadi_matches_numpy_step():
    cfg = qm.Quad6DOFConfig()
    theta = gb.config_to_theta(cfg)
    dt = 1.0 / 240.0
    _dyn, rk4 = gb.build_casadi_dynamics(dt)
    x = np.zeros(13); x[6] = 1.0; x[3] = 0.5
    rpm = np.array([9000., 9100., 8900., 9050.])
    x_np = qm.rk4_step(x, rpm, dt, cfg)
    x_ca = np.asarray(rk4(x, rpm, theta)).flatten()
    assert np.allclose(x_np, x_ca, atol=1e-7)
