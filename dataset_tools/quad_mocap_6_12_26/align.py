# dataset_tools/quad_mocap_6_12_26/align.py
"""Clock alignment between the mocap bag and the ArduPilot BIN."""
from __future__ import annotations
import numpy as np


def _quat_conj(q):
    out = q.copy(); out[..., 1:] *= -1.0; return out


def _quat_mul(a, b):
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack([
        aw*bw - ax*bx - ay*by - az*bz,
        aw*bx + ax*bw + ay*bz - az*by,
        aw*by - ax*bz + ay*bw + az*bx,
        aw*bz + ax*by - ay*bx + az*bw,
    ], axis=-1)


def body_rates_from_quat(t: np.ndarray, quat: np.ndarray) -> np.ndarray:
    """Finite-difference body angular rates [n,3] (rad/s) from a quaternion stream.

    Uses dq = q_k^-1 * q_{k+1}; omega_body = 2 * vec(dq) / dt. Endpoints repeat.
    """
    n = len(t)
    pqr = np.zeros((n, 3))
    dq = _quat_mul(_quat_conj(quat[:-1]), quat[1:])
    dq *= np.sign(dq[:, :1] + 1e-12)            # keep scalar part positive
    dt = np.diff(t)[:, None]
    pqr[:-1] = 2.0 * dq[:, 1:] / np.maximum(dt, 1e-9)
    pqr[-1] = pqr[-2]
    return pqr


def estimate_time_offset(t_ref, sig_ref, t_bin, sig_bin, grid_hz=100.0):
    """Return (offset_seconds, quality) such that t_bin + offset ≈ t_ref.

    Resamples both signals onto a common uniform grid over their overlap,
    z-scores them, and cross-correlates. quality is the peak normalized
    correlation in [0,1]; values < ~0.3 mean alignment is unreliable.
    """
    lo = max(t_ref[0], t_bin[0]); hi = min(t_ref[-1], t_bin[-1])
    # Search lag over the full possible range; build padded grids over each span.
    def grid(t, s):
        g = np.arange(t[0], t[-1], 1.0 / grid_hz)
        v = np.interp(g, t, s)
        v = (v - v.mean()) / (v.std() + 1e-12)
        return g, v
    g_ref, v_ref = grid(t_ref, sig_ref)
    g_bin, v_bin = grid(t_bin, sig_bin)
    corr = np.correlate(v_ref, v_bin, mode="full")
    lags = (np.arange(corr.size) - (len(v_bin) - 1)) / grid_hz
    # offset that maps bin->ref timeline: t_ref ≈ t_bin + (g_ref[0]-g_bin[0]) + lag
    base = g_ref[0] - g_bin[0]
    k = int(np.argmax(corr))
    offset = base + lags[k]
    quality = float(corr[k] / (np.linalg.norm(v_ref) * np.linalg.norm(v_bin) + 1e-12))
    return offset, quality
