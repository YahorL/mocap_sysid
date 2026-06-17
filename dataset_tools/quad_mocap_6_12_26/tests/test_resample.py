# dataset_tools/quad_mocap_6_12_26/tests/test_resample.py
import numpy as np
from dataset_tools.quad_mocap_6_12_26 import convert


def test_slerp_and_gap_mask():
    # mocap with a 0.5 s hole in the middle
    t = np.concatenate([np.arange(0, 1, 1/240.), np.arange(1.5, 2.5, 1/240.)])
    quat = np.tile([1.0, 0, 0, 0], (len(t), 1))
    grid = np.arange(0, 2.5, 1/240.)
    q_out, valid = convert.resample_quaternion(grid, t, quat, max_gap_s=0.06)
    assert q_out.shape == (len(grid), 4)
    # samples inside the 1.0–1.5 s hole are invalid
    hole = (grid > 1.05) & (grid < 1.45)
    assert not valid[hole].any()
    # samples well inside measured spans are valid
    assert valid[grid < 0.9].all()
