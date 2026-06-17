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
