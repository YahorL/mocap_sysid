# dataset_tools/quad_mocap_6_12_26/tests/test_derive_state.py
import numpy as np
from dataset_tools.quad_mocap_6_12_26 import transforms as tf

def test_derive_body_velocity_level_flight():
    # Level, yaw=0: body x == north. Constant north velocity 2 m/s.
    fs = 240.0
    t = np.arange(0, 4, 1/fs)
    pos_ned = np.stack([2.0 * t, np.zeros_like(t), np.zeros_like(t)], axis=1)
    quat = np.tile([1.0, 0, 0, 0], (len(t), 1))    # identity (body==NED)
    state = tf.derive_state(t, pos_ned, quat)
    mid = slice(20, -20)
    # u (body x velocity) ~ 2.0, v,w ~ 0
    assert np.allclose(state[mid, 3], 2.0, atol=1e-2)
    assert np.allclose(state[mid, 4:6], 0.0, atol=1e-2)
    # position columns echo input
    assert np.allclose(state[:, 0], pos_ned[:, 0])
