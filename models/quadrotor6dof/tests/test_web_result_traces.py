import json
from pathlib import Path
import numpy as np
from models.quadrotor6dof import comparison_suite as cs
from models.quadrotor6dof import greybox as gb
from models.quadrotor6dof import model as qm
from models.quadrotor6dof.tests.test_web_result_csv import _tiny_split


def test_trace_segment_enu_first_pose_matches_state():
    # A predicted NED state segment converts to ENU; first ENU position must be
    # the NED->ENU of the first state's [x_n,y_e,z_d] = [y_e, x_n, -z_d].
    t = np.arange(40) / 240.0
    x = np.zeros((40, 13)); x[:, 6] = 1.0
    x[:, 0] = 1.0; x[:, 1] = 2.0; x[:, 2] = -3.0   # x_n, y_e, z_d
    rpm = np.full((40, 4), 9000.0)
    seg = cs.quad_state_segment_to_web(t, x, rpm, "win_000")
    pos0 = seg["position_enu_m"][0]
    assert np.allclose(pos0, [2.0, 1.0, 3.0], atol=1e-6)   # [y_e, x_n, -z_d]
    q = np.asarray(seg["quaternion_wxyz"])
    assert np.allclose(np.linalg.norm(q, axis=1), 1.0, atol=1e-5)
    assert len(seg["time_s"]) == len(seg["position_enu_m"]) == len(seg["quaternion_wxyz"])
    assert np.asarray(seg["control_meas"]).shape[1] == 4


def test_write_method_traces(tmp_path):
    split = _tiny_split()
    theta = gb.config_to_theta(qm.Quad6DOFConfig())
    out = tmp_path / "quad_mocap_6_12_26_method_traces.json"
    cs.write_method_traces(split, theta, out, stride=12,
                           segment_names=["winA", "winB"])
    payload = json.loads(out.read_text())
    assert len(payload["traces"]) == 1
    tr = payload["traces"][0]
    assert tr["method"] == "Quad-GreyBox-OEM"
    assert tr["model_family"] == "quadrotor6dof"
    assert tr["scenario"] == "quad_mocap_6_12_26"
    assert len(tr["segments"]) == 2
    assert tr["segments"][0]["name"] == "winA"
