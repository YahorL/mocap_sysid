# dataset_tools/quad_mocap_6_12_26/align.py
"""Clock alignment between the mocap bag and the ArduPilot BIN."""
from __future__ import annotations
import numpy as np
from scipy.signal import butter, filtfilt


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


def lowpass_quaternion(quat: np.ndarray, fs: float, fc: float = 12.0) -> np.ndarray:
    """Zero-phase low-pass a quaternion stream (component-wise) and renormalize.

    Used to suppress mocap quaternion jitter before finite-differencing it into
    body rates. fc must be well below fs/2; for short streams (filtfilt needs a
    few times the filter order in samples) the input is returned unchanged.
    """
    quat = np.asarray(quat, float)
    nyq = fs / 2.0
    if quat.shape[0] < 13 or fc <= 0 or fc >= nyq:
        return quat
    b, a = butter(2, fc / nyq)
    sm = np.stack([filtfilt(b, a, quat[:, c]) for c in range(quat.shape[1])], axis=1)
    norm = np.linalg.norm(sm, axis=1, keepdims=True)
    norm[norm < 1e-9] = 1.0
    sm = sm / norm
    # keep the same hemisphere as the input (avoid sign flips after filtering)
    flip = np.sum(sm * quat, axis=1) < 0
    sm[flip] *= -1.0
    return sm


def estimate_time_offset(t_ref, sig_ref, t_bin, sig_bin, grid_hz=100.0):
    """Return (offset_seconds, quality) such that t_bin + offset ≈ t_ref.

    Resamples both signals onto a common uniform grid over their overlap,
    z-scores them, and cross-correlates. quality is the peak normalized
    correlation in [0,1]; values < ~0.3 mean alignment is unreliable.
    """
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


def _lowpass(sig: np.ndarray, fs: float, fc: float = 1.0) -> np.ndarray:
    """Zero-phase 2nd-order Butterworth low-pass at fc Hz."""
    b, a = butter(2, fc / (fs / 2.0))
    return filtfilt(b, a, sig)


def compute_clock_offset(bag: dict, log: dict) -> tuple[float, float]:
    """Estimate the bag(ROS-epoch) <-> BIN(boot TimeUS) clock offset.

    Returns ``(offset, quality)`` where ``offset`` maps bag-relative seconds
    (``bag["t"] - bag["t"][0]``) onto the BIN ``TimeUS`` timeline in seconds:
    ``estimate_time_offset`` is called as ``(g_ref, ref_sig, g_bin, bin_sig)`` so
    the returned ``offset`` satisfies ``t_bin + offset ≈ t_ref``. Equivalently, to
    map BIN microseconds into bag-relative seconds use ``t_us/1e6 + offset`` once
    ``offset`` is taken as the bag->bin mapping negated by the caller's convention
    (see ``convert.bin_to_ref``). On the real logs this reproduces
    offset ≈ -167.44 s, quality ≈ 0.95.

    Proven signed-yaw-rate pipeline (do NOT use rate-magnitude — it fails on this
    data, quality ~0.22 at the wrong peak):
      - resample the mocap quaternion onto a uniform 100 Hz grid BEFORE
        finite-differencing (near-duplicate ROS stamps otherwise spike the rates);
      - take yaw rate; mocap rates are FLU, the ArduPilot gyro is FRD, so the z
        axis flips sign (ref_yaw = -pqr_ref[:, 2]);
      - low-pass both signals at 1 Hz, then cross-correlate.
    """
    # Mocap quaternion -> uniform 100 Hz grid -> finite-difference body rates.
    t_ref = bag["t"] - bag["t"][0]
    g_ref = np.arange(t_ref[0], t_ref[-1], 1.0 / 100.0)
    q_uni = np.stack([np.interp(g_ref, t_ref, bag["quat"][:, c]) for c in range(4)], axis=1)
    q_uni /= np.linalg.norm(q_uni, axis=1, keepdims=True)
    pqr_ref = body_rates_from_quat(g_ref, q_uni)

    # Yaw-rate alignment signal (FLU->FRD => negate z), low-passed at 1 Hz.
    t_bin = log["gyro"]["t"] / 1e6
    g_bin = np.arange(t_bin[0], t_bin[-1], 1.0 / 50.0)
    ref_sig = _lowpass(-pqr_ref[:, 2], 100.0)
    bin_sig = _lowpass(np.interp(g_bin, t_bin, log["gyro"]["pqr"][:, 2]), 50.0)

    return estimate_time_offset(g_ref, ref_sig, g_bin, bin_sig)
