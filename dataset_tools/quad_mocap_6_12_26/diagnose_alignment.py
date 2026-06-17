#!/usr/bin/env python3
"""Real-data clock-alignment diagnostic for quad_mocap_6_12_26 (Phase 2, Task 2.2 Step 5).

Run with ROS sourced:
    source /opt/ros/lyrical/setup.bash
    python -m dataset_tools.quad_mocap_6_12_26.diagnose_alignment

Recovers the bag(ROS-epoch) <-> BIN(boot TimeUS) clock offset by cross-correlating
angular rate against the ArduPilot gyro, and prints the offset and a normalized
correlation `quality`. The acceptance bar is quality > 0.3.

ALIGNMENT-SIGNAL NOTE (why this differs from the naive rate-magnitude approach):
  - The raw ROS bag timeline has ~18% of samples with dt < 1 ms (near-duplicate
    stamps). Finite-differencing the quaternion on that ragged grid produces
    100s-of-rad/s rate spikes that swamp the cross-correlation, giving a spurious
    out-of-armed-window peak (quality ~0.22). Fix: resample the quaternion onto a
    uniform 100 Hz grid BEFORE finite-differencing.
  - Rate MAGNITUDE is dominated by translation-induced quaternion noise; its best
    (correct) peak only reaches quality ~0.29 (under the 0.3 bar, ambiguous), and
    over-smoothing it produces a spurious 0.33 peak in the WRONG window.
  - Aligning on YAW RATE (single axis) is decisive. Mocap reports body rates in
    FLU; the ArduPilot gyro is FRD, so the yaw (z) axis flips sign:
    ref_yaw = -pqr[:, 2]. Low-passed at 1 Hz this gives quality 0.95 at a sharp,
    unambiguous offset that places the bag inside the BIN armed window.
"""
from __future__ import annotations
from pathlib import Path

import numpy as np
from scipy.signal import butter, filtfilt

from . import raw_io, align

BAG = Path("QuadData/rosbag2_2026_06_12-16_41_31")
BIN = Path("QuadData/00000001.BIN")


def _lp(sig: np.ndarray, fs: float, fc: float = 1.0) -> np.ndarray:
    b, a = butter(2, fc / (fs / 2.0))
    return filtfilt(b, a, sig)


def diagnose(bag_dir: Path = BAG, bin_path: Path = BIN) -> tuple[float, float]:
    bag = raw_io.read_bag(bag_dir)
    log = raw_io.read_bin(bin_path)

    # Mocap quaternion -> uniform 100 Hz grid -> finite-difference body rates.
    t_ref = bag["t"] - bag["t"][0]
    g_ref = np.arange(t_ref[0], t_ref[-1], 1.0 / 100.0)
    q_uni = np.stack([np.interp(g_ref, t_ref, bag["quat"][:, c]) for c in range(4)], axis=1)
    q_uni /= np.linalg.norm(q_uni, axis=1, keepdims=True)
    pqr_ref = align.body_rates_from_quat(g_ref, q_uni)

    # Yaw-rate alignment signal (FLU->FRD => negate z), low-passed at 1 Hz.
    t_bin = log["gyro"]["t"] / 1e6
    g_bin = np.arange(t_bin[0], t_bin[-1], 1.0 / 50.0)
    ref_sig = _lp(-pqr_ref[:, 2], 100.0)
    bin_sig = _lp(np.interp(g_bin, t_bin, log["gyro"]["pqr"][:, 2]), 50.0)

    offset, quality = align.estimate_time_offset(g_ref, ref_sig, g_bin, bin_sig)

    aw0, aw1 = log["armed_window_us"][0] / 1e6, log["armed_window_us"][1] / 1e6
    bag_lo, bag_hi = g_ref[0] - offset, g_ref[-1] - offset
    print(f"offset(ros0->bin) = {offset:.3f}s  quality = {quality:.3f}")
    print(f"bag window mapped into BIN time: {bag_lo:.1f} .. {bag_hi:.1f} s")
    print(f"BIN armed window:                {aw0:.1f} .. {aw1:.1f} s")
    print(f"bag inside armed window: {bag_lo >= aw0 - 5 and bag_hi <= aw1 + 5}")
    return offset, quality


def main() -> int:
    _, quality = diagnose()
    if quality <= 0.3:
        print("alignment correlation too weak — investigate before continuing")
        return 1
    print("DIAGNOSTIC OK (quality > 0.3)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
