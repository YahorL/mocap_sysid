# dataset_tools/quad_mocap_6_12_26/tests/test_raw_io_bag.py
from pathlib import Path
import numpy as np
import pytest
from dataset_tools.quad_mocap_6_12_26 import raw_io

BAG = Path("QuadData/rosbag2_2026_06_12-16_41_31")

pytestmark = pytest.mark.skipif(
    not BAG.exists(), reason="raw QuadData logs removed after conversion"
)

def test_read_bag_shapes_and_quat_norm():
    bag = raw_io.read_bag(BAG)
    n = bag["t"].shape[0]
    assert n > 20000                     # ~24950 messages
    assert bag["pos"].shape == (n, 3)
    assert bag["quat"].shape == (n, 4)   # w,x,y,z
    # time strictly increasing after dedup
    assert np.all(np.diff(bag["t"]) > 0)
    # quaternions normalized
    norms = np.linalg.norm(bag["quat"], axis=1)
    assert np.allclose(norms, 1.0, atol=1e-3)
    # epoch seconds in 2026
    assert 1.7e9 < bag["t"][0] < 1.9e9
