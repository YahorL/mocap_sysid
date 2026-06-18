# dataset_tools/quad_mocap_6_12_26/transforms.py
"""Frame conversions and state derivation for quad_mocap_6_12_26."""
from __future__ import annotations
import numpy as np

ENU_TO_NED = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
FLU_TO_FRD = np.diag([1.0, -1.0, -1.0])


def enu_to_ned_position(pos_enu: np.ndarray) -> np.ndarray:
    return pos_enu @ ENU_TO_NED.T


def quat_to_rotation(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / (np.linalg.norm(q) + 1e-12)
    return np.array([
        [1 - 2*(y*y+z*z), 2*(x*y - w*z),   2*(x*z + w*y)],
        [2*(x*y + w*z),   1 - 2*(x*x+z*z), 2*(y*z - w*x)],
        [2*(x*z - w*y),   2*(y*z + w*x),   1 - 2*(x*x+y*y)],
    ])


def quat_from_rotation(R: np.ndarray) -> np.ndarray:
    tr = np.trace(R)
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    else:
        i = int(np.argmax(np.diag(R)))
        if i == 0:
            s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
            w = (R[2, 1] - R[1, 2]) / s; x = 0.25 * s
            y = (R[0, 1] + R[1, 0]) / s; z = (R[0, 2] + R[2, 0]) / s
        elif i == 1:
            s = np.sqrt(1.0 - R[0, 0] + R[1, 1] - R[2, 2]) * 2
            w = (R[0, 2] - R[2, 0]) / s; x = (R[0, 1] + R[1, 0]) / s
            y = 0.25 * s; z = (R[1, 2] + R[2, 1]) / s
        else:
            s = np.sqrt(1.0 - R[0, 0] - R[1, 1] + R[2, 2]) * 2
            w = (R[1, 0] - R[0, 1]) / s; x = (R[0, 2] + R[2, 0]) / s
            y = (R[1, 2] + R[2, 1]) / s; z = 0.25 * s
    q = np.array([w, x, y, z])
    return q / (np.linalg.norm(q) + 1e-12)


def quat_body_enu_to_body_ned(quat_wxyz: np.ndarray) -> np.ndarray:
    """Convert a body(FLU)->ENU quaternion stream to body(FRD)->NED quaternions."""
    out = np.zeros_like(quat_wxyz)
    for k, q in enumerate(quat_wxyz):
        R_enu = quat_to_rotation(q)                       # body_FLU -> ENU
        R_ned = ENU_TO_NED @ R_enu @ FLU_TO_FRD.T         # body_FRD -> NED
        out[k] = quat_from_rotation(R_ned)
    out *= np.sign(out[:, :1] + 1e-12)
    return out


def _moving_average(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return values
    kernel = np.ones(window) / window
    pad = window // 2
    padded = np.pad(values, ((pad, pad), (0, 0)), mode="edge")
    return np.stack([np.convolve(padded[:, c], kernel, mode="valid")[: len(values)]
                     for c in range(values.shape[1])], axis=1)


def derive_state(t: np.ndarray, pos_ned: np.ndarray, quat_ned: np.ndarray,
                 smooth_window: int = 7, rate_cutoff_hz: float = 12.0,
                 valid: np.ndarray | None = None) -> np.ndarray:
    """Build the 13-state [pos, body vel, quat, body rates] from NED pose.

    Velocities come from differentiating smoothed NED position, then rotating
    into the body frame. Body rates come from a *low-passed* quaternion stream.

    Rate smoothing (important): a raw finite-difference of the mocap quaternion
    at the 240 Hz grid amplifies quaternion jitter by 1/dt, producing body rates
    whose RMS is ~5x the true attitude rotation rate (peaks of tens of rad/s of
    pure noise). Integrating those noisy rates makes an open-loop free-run of the
    identified model tumble and fall, and it corrupts the equation-error inertia
    estimate. We therefore low-pass the quaternion (zero-phase, ~12 Hz -- well
    above a quad's real attitude bandwidth, below the noise floor) before
    differencing. The attitude stored in the state is the measured quaternion;
    only the derived rate channels are filtered.
    """
    from .align import body_rates_from_quat, lowpass_quaternion

    n = len(t)
    pos_s = _moving_average(pos_ned, smooth_window)
    vel_ned = np.gradient(pos_s, t, axis=0)
    fs = (n - 1) / (t[-1] - t[0]) if (n > 1 and t[-1] > t[0]) else 240.0
    # Low-pass the quaternion before differencing, but per contiguous valid run:
    # filtering across a slerp-filled mocap gap makes the zero-phase Butterworth
    # ring at the discontinuity and inject spurious rate spikes into otherwise
    # clean windows. Outside the valid runs the rates are unused (gap = invalid).
    quat_lp = quat_ned.copy()
    if valid is None:
        quat_lp = lowpass_quaternion(quat_ned, fs, rate_cutoff_hz)
    else:
        valid = np.asarray(valid, bool)
        edges = np.flatnonzero(np.diff(np.concatenate(([0], valid.view(np.int8), [0]))))
        for s, e in zip(edges[0::2], edges[1::2]):       # [s, e) contiguous valid runs
            quat_lp[s:e] = lowpass_quaternion(quat_ned[s:e], fs, rate_cutoff_hz)
    pqr = body_rates_from_quat(t, quat_lp)
    state = np.zeros((n, 13))
    state[:, 0:3] = pos_ned
    for k in range(n):
        R = quat_to_rotation(quat_ned[k])             # body -> NED
        state[k, 3:6] = R.T @ vel_ned[k]              # NED vel -> body vel
    state[:, 6:10] = quat_ned
    state[:, 10:13] = pqr
    return state
