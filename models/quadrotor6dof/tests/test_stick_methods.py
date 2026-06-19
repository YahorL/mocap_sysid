# models/quadrotor6dof/tests/test_stick_methods.py
"""The stick (control-input) dataset's four-method leaderboard + explorer export."""
import json
from pathlib import Path
import numpy as np

from models.quadrotor6dof import stick_comparison_suite as scs
from models.quadrotor6dof import flight_explorer_export as fee

EXPECTED = {
    "Quad-Stick-NominalGreyBox",
    "Quad-Stick-EquationError-LS",
    "Quad-Stick-GreyBox-OEM",
    "Quad-Stick-RidgeResidual",
}


def test_stick_four_methods(tmp_path):
    rows = scs.run_comparison(
        Path("data/quad_mocap_6_12_26_stick_train.npz"),
        Path("data/quad_mocap_6_12_26_stick_validation.npz"),
        mass=1.0, max_nfev=12, results_dir=tmp_path,
    )
    assert len(rows) == 4
    assert {r["method"] for r in rows} == EXPECTED
    by = {r["method"]: r for r in rows}
    for r in rows:
        # every method on this dataset reads the control command, tagged to its scenario
        assert r["input_channel"] == "stick_meas"
        assert r["scenario"] == "quad_mocap_6_12_26_stick"
        for key in ("validation_score", "rmse_position_m", "rmse_quaternion"):
            assert np.isfinite(r[key]) and r[key] >= 0.0
    # fitting helps over the un-fit nominal baseline
    assert (by["Quad-Stick-NominalGreyBox"]["validation_score"]
            >= by["Quad-Stick-GreyBox-OEM"]["validation_score"])
    # the ridge hybrid declares more decision variables than the bare OEM
    assert (by["Quad-Stick-RidgeResidual"]["decision_variables"]
            > by["Quad-Stick-GreyBox-OEM"]["decision_variables"])

    traces = json.loads((tmp_path / "quad_mocap_6_12_26_stick_method_traces.json").read_text())
    assert {t["method"] for t in traces["traces"]} == EXPECTED
    assert all(t["scenario"] == "quad_mocap_6_12_26_stick" for t in traces["traces"])


def test_stick_flight_explorer_export(tmp_path):
    out = tmp_path / "flight_explorer_quad_stick.json"
    fee.export_stick(bin_path=Path("QuadData/00000001.BIN"),
                     bag_dir=Path("QuadData/rosbag2_2026_06_12-16_41_31"),
                     output=out, mass=1.0, max_nfev=12)
    d = json.loads(out.read_text())
    assert d["dataset"] == "quad_mocap_6_12_26_stick"
    assert d["control_labels"] == ["Roll", "Pitch", "Throttle", "Yaw"]
    assert d["control_signed"] == [True, True, False, True]
    assert set(d["methods"]) == EXPECTED and len(d["methods"]) == 4
    mm = d["models"]["methods"]
    assert set(mm) == EXPECTED
    # every method is the stick control-effectiveness model with its own 12 params
    assert all(mm[m]["kind"] == "stick" and len(mm[m]["parameters"]) == 12 for m in mm)
    assert mm["Quad-Stick-RidgeResidual"]["residual"] is not None
    assert mm["Quad-Stick-NominalGreyBox"]["residual"] is None
    assert d["models"]["greybox"]["parameter_names"][4:8] == ["k_thrust", "k_roll", "k_pitch", "k_yaw"]
    # the control channel stored for the free-run is the RCIN command (~PWM 1000-2000)
    f0 = d["flights"][0]
    assert len(f0["stick_full"][0]) == 4
    chan = np.asarray(f0["stick_full"])
    assert 900 < float(np.median(chan)) < 2100
