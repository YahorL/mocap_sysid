import numpy as np
from models.quadrotor6dof import model as qm, greybox as gb
from models.quadrotor6dof import greybox_oem_fit as fit
from models.quadrotor6dof.tests.test_equation_error import _sim


def test_oem_recovers_parameters():
    # With rpm^2 as the only input and pose as the only output, the absolute
    # mass/inertia scale is structurally unidentifiable: the trajectory is exactly
    # invariant under a joint rescaling of (mass, Ixx, Iyy, Izz, k_thrust,
    # k_torque, lin_drag). Only ratios are observable. Real quad sysid resolves
    # this by supplying the measured (weighed) mass, which anchors the scale and
    # makes k_thrust et al. identifiable by output error. We pass the known mass.
    true = qm.Quad6DOFConfig(mass=1.2, inertia=(0.012,0.013,0.024),
                             k_thrust=4.5e-8, k_torque=1.1e-9, lin_drag=0.15)
    x, rpm = _sim(true)
    result = fit.fit_quad_greybox(x, rpm, 1/240., max_nfev=80, mass=true.mass)
    cfg = gb.theta_to_config(result["theta"])
    # mass is the supplied anchor (held fixed) -> reproduced exactly
    assert abs(cfg.mass - true.mass)/true.mass < 0.15
    # k_thrust is identified by output error given the known mass
    assert abs(cfg.k_thrust - true.k_thrust)/true.k_thrust < 0.15
    assert result["nrmse"] < 0.05
