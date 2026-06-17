# dataset_tools/quad_mocap_6_12_26/tests/test_align_rates.py
import numpy as np
from dataset_tools.quad_mocap_6_12_26 import align

def _quat_from_rate(t, omega_body):
    # integrate a constant body-rate to a quaternion stream
    q = np.zeros((len(t), 4)); q[0] = [1, 0, 0, 0]
    for k in range(1, len(t)):
        dt = t[k] - t[k-1]
        w = omega_body
        om = np.array([[0,-w[0],-w[1],-w[2]],
                       [w[0],0,w[2],-w[1]],
                       [w[1],-w[2],0,w[0]],
                       [w[2],w[1],-w[0],0]])
        q[k] = q[k-1] + 0.5 * dt * om @ q[k-1]
        q[k] /= np.linalg.norm(q[k])
    return q

def test_body_rates_recover_constant_rate():
    t = np.linspace(0, 5, 2000)
    omega = np.array([0.3, -0.2, 0.5])
    q = _quat_from_rate(t, omega)
    pqr = align.body_rates_from_quat(t, q)
    # interior estimates should recover the constant body rate
    mid = slice(50, -50)
    assert np.allclose(pqr[mid].mean(axis=0), omega, atol=2e-2)
