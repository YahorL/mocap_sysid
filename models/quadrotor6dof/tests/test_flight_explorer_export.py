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
    assert d["methods"] == [
        "Quad-NominalGreyBox", "Quad-EquationError-LS",
        "Quad-GreyBox-OEM", "Quad-RidgeResidual",
    ]
    # each method carries its own parameter vector; the residual hybrid also a W/mu/sd
    mm = d["models"]["methods"]
    assert set(mm) == set(d["methods"])
    assert all(len(mm[m]["parameters"]) == 11 and mm[m]["kind"] == "motor" for m in mm)
    assert mm["Quad-GreyBox-OEM"]["parameters"] == d["models"]["greybox"]["parameters"]
    assert mm["Quad-RidgeResidual"]["residual"] is not None
    assert mm["Quad-NominalGreyBox"]["residual"] is None
    gb = d["models"]["greybox"]
    # 8 physical params + 3 constant body trim torques (tau_bx/by/bz).
    assert gb["parameter_names"][0] == "mass" and len(gb["parameters"]) == 11
    assert gb["parameter_names"][-3:] == ["tau_bx", "tau_by", "tau_bz"]
    # The flight is split into multiple clean tracking blocks (not one gappy flight).
    assert len(d["flights"]) > 1, "flight should be split into multiple tracking blocks"
    total_segs = 0
    all_tracked = []
    for f in d["flights"]:
        n = len(f["time"])
        assert n > 0
        assert abs(f["time"][0]) < 1e-9, "each block is re-based to t=0"
        assert f["time"][-1] >= 1.5 - 1e-6, "blocks are at least min-block length"
        assert float(np.mean(f["tracked_full"])) >= 0.5, "each block is mostly tracked"
        assert len(f["segments"]) >= 1, "every block has at least one usable window"
        assert len(f["state"]) == n and len(f["state"][0]) == 13
        assert len(f["pos"]) == n and len(f["quat"]) == n
        nf = len(f["stick_full"])
        assert len(f["stick_full"][0]) == 4 and len(f["tracked_full"]) == nf
        dur = f["time"][-1]
        for seg in f["segments"]:
            assert seg["kind"] == "window" and seg["split"] in ("train", "validation")
            assert 0.0 <= seg["start_s"] <= seg["stop_s"] <= dur + 1e-6, "segment re-based within block"
            assert "Quad-GreyBox-OEM" in seg["scores"]
        total_segs += len(f["segments"])
        all_tracked.extend(f["tracked_full"])
    # Every window lands in exactly one block (the committed dataset has 27).
    assert total_segs == 27, f"all windows distributed across blocks, got {total_segs}"
    # Blocks exclude the long dead stretches, so they are cleaner than the 56% whole flight.
    assert float(np.mean(all_tracked)) >= 0.65, "blocks are mostly tracked"
