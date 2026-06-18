# models/quadrotor6dof/tests/test_flight_explorer_export.py
import json
from pathlib import Path
import numpy as np
from models.quadrotor6dof import flight_explorer_export as fee


def test_export_quad_flight_explorer(tmp_path):
    out = tmp_path / "flight_explorer_quad.json"
    fee.export(bin_path=Path("QuadData/00000001.BIN"),
               bag_dir=Path("QuadData/rosbag2_2026_06_12-16_41_31"),
               output=out, mass=1.0, max_nfev=20)
    d = json.loads(out.read_text())
    assert d["dataset"] == "quad_mocap_6_12_26"
    assert d["dynamics_type"] == "quadrotor6dof"
    assert d["control_labels"] == ["Motor 1", "Motor 2", "Motor 3", "Motor 4"]
    assert d["control_signed"] == [False, False, False, False]
    assert d["methods"] == ["Quad-GreyBox-OEM"]
    gb = d["models"]["greybox"]
    assert gb["parameter_names"][0] == "mass" and len(gb["parameters"]) == 8
    assert len(d["flights"]) == 1
    f = d["flights"][0]
    n = len(f["time"])
    assert len(f["state"]) == n and len(f["state"][0]) == 13
    assert len(f["pos"]) == n and len(f["quat"]) == n
    nf = len(f["stick_full"])
    assert len(f["stick_full"][0]) == 4 and len(f["tracked_full"]) == nf
    assert f["segments"], "expected train/validation window segments"
    seg = f["segments"][0]
    assert seg["kind"] == "window" and seg["split"] in ("train", "validation")
    assert "Quad-GreyBox-OEM" in seg["scores"]
