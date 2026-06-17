# dataset_tools/quad_mocap_6_12_26/tests/test_transforms.py
import numpy as np
from dataset_tools.quad_mocap_6_12_26 import transforms as tf

def test_enu_to_ned_position():
    enu = np.array([[1.0, 2.0, 3.0]])     # east, north, up
    ned = tf.enu_to_ned_position(enu)
    assert np.allclose(ned[0], [2.0, 1.0, -3.0])   # north, east, down

def test_identity_quaternion_rotation():
    R = tf.quat_to_rotation(np.array([1.0, 0, 0, 0]))
    assert np.allclose(R, np.eye(3))

def test_rotation_round_trip():
    q = np.array([0.9239, 0.0, 0.3827, 0.0])      # 45 deg about y
    q /= np.linalg.norm(q)
    R = tf.quat_to_rotation(q)
    q2 = tf.quat_from_rotation(R)
    q2 *= np.sign(q2[0] * q[0])
    assert np.allclose(q2, q, atol=1e-4)
