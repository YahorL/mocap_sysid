# dataset_tools/quad_mocap_6_12_26/tests/test_align_offset.py
import numpy as np
from dataset_tools.quad_mocap_6_12_26 import align

def test_recovers_known_offset():
    fs = 200.0
    t = np.arange(0, 60, 1/fs)
    sig = (np.sin(2*np.pi*0.7*t) + 0.5*np.sin(2*np.pi*1.9*t + 0.3))
    true_offset = 12.34                         # bin_time = ros_time - offset
    t_ref = t                                   # mocap rate-magnitude timeline (s)
    t_bin = t - true_offset                     # bin gyro timeline (s)
    off, quality = align.estimate_time_offset(t_ref, sig, t_bin, sig)
    assert abs(off - true_offset) < 0.05
    assert quality > 0.5                        # strong normalized correlation
