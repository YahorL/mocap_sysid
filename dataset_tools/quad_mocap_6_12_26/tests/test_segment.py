# dataset_tools/quad_mocap_6_12_26/tests/test_segment.py
import numpy as np
from dataset_tools.quad_mocap_6_12_26 import segment


def _fake_record(n=6000):
    t = np.arange(n) / 240.0
    rec = {
        "time_s": t, "valid_mask": np.ones(n, bool),
        "x": np.tile(np.array([0,0,0, 0,0,0, 1,0,0,0, 0,0,0], float), (n, 1)),
        "mocap": np.tile(np.array([0,0,0,1,0,0,0], float), (n, 1)),
        "pose": np.tile(np.array([0,0,0,1,0,0,0], float), (n, 1)),
        "control_meas": np.full((n, 4), 9000.0),
        "euler": np.zeros((n, 3)),
        "name": "flight1",
    }
    return rec


def test_window_and_split_shapes():
    splits = segment.build_splits(_fake_record(), window_s=2.0, val_fraction=0.34)
    train, val = splits["train"], splits["validation"]
    # 6000 samples / (2s*240) = ~12 windows of 480 samples
    assert train["control_meas"].shape[1:] == (480, 4)
    assert list(train["control_names"]) == ["motor1", "motor2", "motor3", "motor4"]
    assert int(train["system_dof"]) == 6
    assert str(train["format_version"]) == "sysid.timeseries.ragged.v1"
    assert train["control_meas"].shape[0] + val["control_meas"].shape[0] >= 10
    assert val["control_meas"].shape[0] >= 1
