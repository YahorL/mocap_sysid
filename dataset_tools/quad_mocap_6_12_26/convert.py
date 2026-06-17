# dataset_tools/quad_mocap_6_12_26/convert.py
"""Convert QuadData raw logs into a canonical ragged record (240 Hz, NED)."""
from __future__ import annotations
from pathlib import Path
import numpy as np

from . import raw_io, align, transforms as tf

DATASET_ID = "quad_mocap_6_12_26"
SAMPLE_RATE_HZ = 240.0
STATE_NAMES = ("x_n", "y_e", "z_d", "u", "v", "w", "q_w", "q_x", "q_y", "q_z", "p", "q", "r")
CONTROL_NAMES = ("motor1", "motor2", "motor3", "motor4")     # values = ESC RPM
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
