import csv
from pathlib import Path
import numpy as np
from models.quadrotor6dof import comparison_suite as cs
from models.quadrotor6dof import greybox as gb
from models.quadrotor6dof import model as qm

REQUIRED_COLUMNS = {
    "method", "description", "implementation_status", "diverged", "backend",
    "model_family", "input_channel", "evaluation_mode", "training_scenario",
    "validation_scenario", "scenario", "scenario_title", "validation_score",
    "train_elapsed_s", "train_cpu_s", "train_gpu_s", "gpu_memory_mb",
    "rollout_elapsed_s", "total_elapsed_s", "train_loss_final", "decision_variables",
    "train_samples", "rmse_position_m", "rmse_velocity_mps", "rmse_quaternion",
    "rmse_rates_rad_s", "rmse_mocap_position_m", "rmse_mocap_quaternion", "notes",
}


def _tiny_split(n_seg=2, n=60):
    cfg = qm.Quad6DOFConfig()
    rpm_h = float(np.sqrt(cfg.mass * cfg.gravity / (4.0 * cfg.k_thrust)))
    dt = 1.0 / 240.0
    x_segs, u_segs = [], []
    for s in range(n_seg):
        x = np.zeros(13); x[6] = 1.0
        xs, us = [], []
        for k in range(n):
            rpm = np.full(4, rpm_h) + 50.0 * np.sin(0.1 * k + s)
            xs.append(x.copy()); us.append(rpm)
            x = qm.rk4_step(x, rpm, dt, cfg)
        x_segs.append(np.array(xs)); u_segs.append(np.array(us))
    return {"x": np.concatenate(x_segs), "rpm": np.concatenate(u_segs),
            "dt": dt, "x_segs": x_segs, "u_segs": u_segs}


def test_group_rmses_shape_and_finiteness():
    split = _tiny_split()
    theta = gb.config_to_theta(qm.Quad6DOFConfig())
    g = cs.group_rmses(split, theta, stride=12)
    for key in ("rmse_position_m", "rmse_velocity_mps", "rmse_quaternion", "rmse_rates_rad_s"):
        assert np.isfinite(g[key]) and g[key] >= 0.0


def test_build_row_has_columns(tmp_path):
    split = _tiny_split()
    theta = gb.config_to_theta(qm.Quad6DOFConfig())
    row = cs.build_row(theta, val_split=split, validation_score=0.5,
                       train_elapsed_s=1.0, train_cpu_s=1.0, rollout_elapsed_s=0.1,
                       train_samples=1000, stride=12)
    assert set(row.keys()) == REQUIRED_COLUMNS
    assert row["scenario"] == "quad_mocap_6_12_26"
    assert row["model_family"] == "quadrotor6dof"
    assert row["method"] == "Quad-GreyBox-OEM"
    out = tmp_path / "quad_mocap_6_12_26_method_comparison.csv"
    cs.write_results([row], out)
    with out.open() as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1
    assert rows[0]["scenario"] == "quad_mocap_6_12_26"
