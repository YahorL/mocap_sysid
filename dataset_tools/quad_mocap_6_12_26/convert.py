# dataset_tools/quad_mocap_6_12_26/convert.py
"""Convert QuadData raw logs into a canonical ragged record (240 Hz, NED)."""
from __future__ import annotations
from pathlib import Path
import numpy as np

from . import raw_io, align, transforms as tf

DATASET_ID = "quad_mocap_6_12_26"
STICK_DATASET_ID = "quad_mocap_6_12_26_stick"   # same flight, control command as input
SAMPLE_RATE_HZ = 240.0
STATE_NAMES = ("x_n", "y_e", "z_d", "u", "v", "w", "q_w", "q_x", "q_y", "q_z", "p", "q", "r")
CONTROL_NAMES = ("motor1", "motor2", "motor3", "motor4")     # values = ESC RPM
STICK_NAMES = ("rcin_roll", "rcin_pitch", "rcin_thr", "rcin_yaw")   # values = RCIN PWM (us)
MOCAP_NAMES = ("x_n", "y_e", "z_d", "q_w", "q_x", "q_y", "q_z")
POSE_NAMES = ("x_e", "y_n", "z_u", "q_w", "q_x", "q_y", "q_z")
EULER_NAMES = ("phi", "theta", "psi")
MAX_GAP_S = 0.06
# Extra margin trimmed around detected mocap gaps. The primary `nearest <= MAX_GAP_S`
# check already invalidates samples that interpolate across a gap, so this dilation is
# only edge margin; kept small so a 0.5 s hole still leaves immediately-adjacent
# measured spans valid (see tests/test_resample.py::test_slerp_and_gap_mask).
GAP_DILATION_S = 0.05


def _gap_mask(grid, t_src, max_gap_s, dilation_s):
    """True where grid is within max_gap_s of a measured sample (minus dilation)."""
    idx = np.searchsorted(t_src, grid)
    idx = np.clip(idx, 1, len(t_src) - 1)
    nearest = np.minimum(np.abs(grid - t_src[idx]), np.abs(grid - t_src[idx - 1]))
    valid = nearest <= max_gap_s
    # also invalidate within a gap region by dilation
    big = np.where(np.diff(t_src) > max_gap_s)[0]
    for i in big:
        lo, hi = t_src[i] - dilation_s, t_src[i + 1] + dilation_s
        valid &= ~((grid > lo) & (grid < hi))
    return valid


def resample_quaternion(grid, t_src, quat, max_gap_s=MAX_GAP_S, dilation_s=GAP_DILATION_S):
    """Slerp a quaternion stream onto grid; return (quat_out[n,4], valid[n])."""
    out = np.zeros((len(grid), 4))
    j = np.clip(np.searchsorted(t_src, grid) - 1, 0, len(t_src) - 2)
    for k, g in enumerate(grid):
        i = j[k]
        t0, t1 = t_src[i], t_src[i + 1]
        a = 0.0 if t1 == t0 else np.clip((g - t0) / (t1 - t0), 0.0, 1.0)
        out[k] = _slerp(quat[i], quat[i + 1], a)
    valid = _gap_mask(grid, t_src, max_gap_s, dilation_s)
    return out, valid


def _slerp(q0, q1, a):
    q0 = q0 / np.linalg.norm(q0); q1 = q1 / np.linalg.norm(q1)
    d = np.dot(q0, q1)
    if d < 0:
        q1 = -q1; d = -d
    if d > 0.9995:
        q = q0 + a * (q1 - q0)
        return q / np.linalg.norm(q)
    th0 = np.arccos(np.clip(d, -1, 1)); th = th0 * a
    q2 = q1 - q0 * d; q2 /= np.linalg.norm(q2)
    return q0 * np.cos(th) + q2 * np.sin(th)


def resample_linear(grid, t_src, values):
    cols = values.reshape(len(t_src), -1)
    return np.stack([np.interp(grid, t_src, cols[:, c]) for c in range(cols.shape[1])], axis=1)


def convert_logs(bin_path: Path, bag_dir: Path) -> dict[str, np.ndarray]:
    """Read both logs, align clocks, resample to 240 Hz NED, derive state.

    Returns a single-run record dict (canonical arrays for one continuous flight).
    """
    bag = raw_io.read_bag(bag_dir)
    log = raw_io.read_bin(bin_path)

    # --- clock alignment: map BIN seconds -> bag-relative seconds ---
    # IMPORTANT (Phase 2 finding): rate-MAGNITUDE alignment fails on this data
    # (quality ~0.22, wrong peak) because near-duplicate ROS stamps spike the
    # quaternion finite-difference. Use the proven signed-yaw-rate pipeline
    # (resample quaternion to a uniform grid BEFORE differencing, take yaw rate
    # with FLU->FRD => negate z, low-pass at 1 Hz). It lives in
    # align.compute_clock_offset and gives offset=-167.44 s, quality=0.946 on the
    # real logs; diagnose_alignment.diagnose() calls the same helper (DRY).
    bag_t0 = bag["t"][0]
    t_ref = bag["t"] - bag_t0
    offset, quality = align.compute_clock_offset(bag, log)
    if quality < 0.3:
        raise RuntimeError(f"weak clock alignment (quality={quality:.2f}); refusing to convert")

    def bin_to_ref(t_us):                       # BIN microseconds -> bag-relative seconds
        return t_us / 1e6 + offset

    # --- common grid over armed-flight ∩ mocap coverage ---
    aw0, aw1 = log["armed_window_us"]
    lo = max(0.0, bin_to_ref(aw0))
    hi = min(t_ref[-1], bin_to_ref(aw1))
    grid = np.arange(lo, hi, 1.0 / SAMPLE_RATE_HZ)

    # --- mocap pose on grid (Qualisys frame) ---
    pos_enu = resample_linear(grid, t_ref, bag["pos"])
    quat_enu, valid = resample_quaternion(grid, t_ref, bag["quat"])

    # --- frames: ENU->NED position, body(FLU)->NED quaternion ---
    pos_ned = tf.enu_to_ned_position(pos_enu)
    quat_ned = tf.quat_body_enu_to_body_ned(quat_enu)

    # --- motor RPM on grid (BIN -> ref time) ---
    esc_t_ref = bin_to_ref(log["esc"]["t"])
    rpm = resample_linear(grid, esc_t_ref, log["esc"]["rpm"])

    # --- pilot stick command (RCIN PWM) on grid (BIN -> ref time) ---
    # Held alongside the motor RPM so the stick-input identification method has a
    # self-contained input in the NPZ (no raw log needed); it is NOT used by the
    # motor methods.
    rcin_t_ref = bin_to_ref(log["rcin"]["t"])
    stick = resample_linear(grid, rcin_t_ref, log["rcin"]["pwm"])

    # --- derive 13-state + euler ---
    state = tf.derive_state(grid, pos_ned, quat_ned, valid=valid)
    euler = np.stack([_euler_from_quat(q) for q in quat_ned], axis=0)

    pose = np.concatenate([pos_enu, quat_enu], axis=1)       # x_e,y_n,z_u, q (ENU)
    mocap = np.concatenate([pos_ned, quat_ned], axis=1)      # x_n,y_e,z_d, q (NED)

    return {
        "time_s": grid - grid[0],
        "valid_mask": valid,
        "x": state,
        "mocap": mocap,
        "pose": pose,
        "control_meas": rpm,
        "stick_meas": stick,
        "euler": euler,
        "name": "flight1",
        "align_offset_s": np.array(offset),
        "align_quality": np.array(quality),
    }


def _euler_from_quat(q):
    w, x, y, z = q
    roll = np.arctan2(2*(w*x + y*z), 1 - 2*(x*x + y*y))
    pitch = np.arcsin(np.clip(2*(w*y - z*x), -1, 1))
    yaw = np.arctan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))
    return np.array([roll, pitch, yaw])
