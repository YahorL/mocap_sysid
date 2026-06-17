import json
from pathlib import Path
import numpy as np
from models.quadrotor6dof import comparison_suite as cs
from models.quadrotor6dof import greybox as gb
from models.quadrotor6dof import model as qm
from models.quadrotor6dof.tests.test_web_result_csv import _tiny_split


def test_trace_segment_enu_first_pose_matches_state():
    # Segment-relative ENU: the trace is zeroed to the first sample so it overlays
    # the truth track (which also starts each segment at [0,0,0]).
    # Build a segment with a linearly VARYING NED position so the relative check
    # is non-trivial: x_n=k, y_e=2k, z_d=-3k for k in 0..39.
    k = np.arange(40, dtype=float)
    t = k / 240.0
    x = np.zeros((40, 13)); x[:, 6] = 1.0  # unit quaternion w=1
    x[:, 0] = k          # x_n
    x[:, 1] = 2.0 * k    # y_e
    x[:, 2] = -3.0 * k   # z_d
    rpm = np.full((40, 4), 9000.0)
    seg = cs.quad_state_segment_to_web(t, x, rpm, "win_000")
    pos = np.asarray(seg["position_enu_m"])

    # First ENU position must be [0,0,0] (segment-relative)
    assert np.allclose(pos[0], [0.0, 0.0, 0.0], atol=1e-5), \
        f"expected first ENU position [0,0,0], got {pos[0]}"

    # Later sample ENU displacement must equal NED->ENU of NED displacement.
    # At sample i the NED displacement is [dx_n, dy_e, dz_d] = [i, 2i, -3i]
    # (before any striding). After striding stride=max(1, ceil(40/WEB_TRACE_MAX_POINTS)),
    # just check the last available sample directly from the output array.
    # NED->ENU: [dy_e, dx_n, -dz_d]  ->  [2*i_raw, i_raw, 3*i_raw]
    # We reconstruct the raw index from time_s.
    t_out = np.asarray(seg["time_s"])
    stride = max(1, int(np.ceil(40 / cs.WEB_TRACE_MAX_POINTS)))
    # Check the last output sample (guaranteed non-zero for a 40-sample segment)
    last_i = t_out[-1]  # time in seconds; raw index = last_i * 240
    raw_idx = round(last_i * 240)
    expected_enu = np.array([2.0 * raw_idx, float(raw_idx), 3.0 * raw_idx])
    assert np.allclose(pos[-1], expected_enu, atol=1e-3), \
        f"ENU displacement mismatch at raw_idx={raw_idx}: got {pos[-1]}, expected {expected_enu}"

    # Quaternion rows must remain unit-length (orientation is NOT zeroed)
    q = np.asarray(seg["quaternion_wxyz"])
    assert np.allclose(np.linalg.norm(q, axis=1), 1.0, atol=1e-5)

    # Length consistency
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
