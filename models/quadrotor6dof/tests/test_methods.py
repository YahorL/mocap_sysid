from pathlib import Path
import numpy as np
from models.quadrotor6dof import comparison_suite as cs

EXPECTED = {
    "Quad-NominalGreyBox",
    "Quad-EquationError-LS",
    "Quad-GreyBox-OEM",
    "Quad-RidgeResidual",
}


def test_four_methods_progression(tmp_path):
    rows = cs.run_comparison(
        Path("data/quad_mocap_6_12_26_train.npz"),
        Path("data/quad_mocap_6_12_26_validation.npz"),
        mass=1.0,
        max_nfev=15,  # small for test speed
        results_dir=tmp_path,
    )

    assert len(rows) == 4
    names = {r["method"] for r in rows}
    assert names == EXPECTED

    by_name = {r["method"]: r for r in rows}
    for r in rows:
        for key in ("validation_score", "rmse_position_m", "rmse_quaternion"):
            v = r[key]
            assert np.isfinite(v) and v >= 0.0, f"{r['method']} {key} = {v}"

    # Fitting must help versus the un-fit nominal baseline.
    assert (by_name["Quad-NominalGreyBox"]["validation_score"]
            > by_name["Quad-GreyBox-OEM"]["validation_score"])
    assert by_name["Quad-GreyBox-OEM"]["input_channel"] == "control_meas"

    # The CSV + trace JSON were written.
    assert (tmp_path / "quad_mocap_6_12_26_method_comparison.csv").exists()
    assert (tmp_path / "quad_mocap_6_12_26_method_traces.json").exists()
