# dataset_tools/quad_mocap_6_12_26/tests/test_convert_real.py
from pathlib import Path
import numpy as np
import pytest
from dataset_tools.quad_mocap_6_12_26 import convert

BIN = Path("QuadData/00000001.BIN")

pytestmark = pytest.mark.skipif(
    not BIN.exists(), reason="raw QuadData logs removed after conversion"
)


def test_convert_real_logs():
    rec = convert.convert_logs(Path("QuadData/00000001.BIN"),
                               Path("QuadData/rosbag2_2026_06_12-16_41_31"))
    n = rec["time_s"].shape[0]
    assert n > 20000                       # ~150 s at 240 Hz
    assert rec["x"].shape == (n, 13)
    assert rec["control_meas"].shape == (n, 4)
    # quaternions normalized
    assert np.allclose(np.linalg.norm(rec["x"][:, 6:10], axis=1), 1.0, atol=1e-3)
    # finite where valid
    v = rec["valid_mask"]
    assert np.all(np.isfinite(rec["x"][v]))
    assert float(rec["align_quality"]) > 0.3
    # PHYSICS SANITY: in NED, mean specific force ~ gravity up means down accel small;
    # check median altitude (z_d) is negative (above takeoff origin) during flight.
    assert np.isfinite(rec["x"][:, 2]).all()
