# dataset_tools/quad_mocap_6_12_26/tests/test_raw_io_bin.py
from pathlib import Path
import numpy as np
import pytest
from dataset_tools.quad_mocap_6_12_26 import raw_io

BIN = Path("QuadData/00000001.BIN")

pytestmark = pytest.mark.skipif(
    not BIN.exists(), reason="raw QuadData logs removed after conversion"
)

def test_read_bin_motors_and_gyro():
    log = raw_io.read_bin(BIN)
    esc = log["esc"]            # dict with 't' and 'rpm' [n,4]
    assert esc["rpm"].shape[1] == 4
    assert esc["rpm"].max() > 10000        # spun up
    assert np.all(np.diff(esc["t"]) >= 0)
    gyro = log["gyro"]          # dict 't' [m], 'pqr' [m,3] rad/s
    assert gyro["pqr"].shape[1] == 3
    assert gyro["t"].shape[0] == gyro["pqr"].shape[0]
    # armed window present and within the flight
    aw = log["armed_window_us"]
    assert aw[0] < aw[1]
    assert 150e6 < aw[0] < 330e6
    # frame params dict has the quad frame class
    assert "FRAME_CLASS" in log["params"]
