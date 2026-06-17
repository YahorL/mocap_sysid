# dataset_tools/quad_mocap_6_12_26/segment.py
"""Segment the quad flight record into canonical train/validation NPZ splits."""
from __future__ import annotations
from pathlib import Path
import numpy as np

from .convert import (
    DATASET_ID, SAMPLE_RATE_HZ, STATE_NAMES, CONTROL_NAMES,
    MOCAP_NAMES, POSE_NAMES, EULER_NAMES, convert_logs,
)

DATA_DIR = Path("data")


def _valid_windows(valid: np.ndarray, win: int) -> list[tuple[int, int]]:
    """Fixed-length windows packed INSIDE each contiguous run of valid samples.

    The real mocap is ~56% valid in ~61 fragments (median run ~0.49 s), so fixed-grid
    tiling of the whole timeline wastes most usable data. Instead, walk each contiguous
    valid run and chop it into back-to-back `win`-length windows; runs shorter than
    `win` contribute nothing. Every returned window is therefore fully valid.
    """
    out: list[tuple[int, int]] = []
    n = len(valid)
    s = 0
    while s < n:
        if not valid[s]:
            s += 1
            continue
        e = s
        while e < n and valid[e]:
            e += 1
        k = s
        while k + win <= e:
            out.append((k, k + win))
            k += win
        s = e
    return out


def build_splits(record: dict, window_s: float = 2.0, val_fraction: float = 0.3) -> dict:
    win = int(round(window_s * SAMPLE_RATE_HZ))
    x, ctrl = record["x"], record["control_meas"]
    mocap, pose, euler = record["mocap"], record["pose"], record["euler"]
    valid, t = record["valid_mask"], record["time_s"]

    segs = []
    for s, e in _valid_windows(valid, win):
        if not np.isfinite(x[s:e]).all():
            continue
        segs.append((s, e))

    # round-robin: every Nth window to validation
    stride = max(2, int(round(1.0 / val_fraction)))
    split_idx = {"train": [], "validation": []}
    for i, se in enumerate(segs):
        split_idx["validation" if i % stride == 0 else "train"].append(se)

    out = {}
    for split_name, idxs in split_idx.items():
        out[split_name] = _pack(record, idxs, win, split_name)
    return out


def _pack(record: dict, idxs: list[tuple[int, int]], win: int, split_name: str) -> dict:
    ns = len(idxs)
    def stack(key, width):
        arr = np.zeros((ns, win, width))
        for k, (s, e) in enumerate(idxs):
            arr[k] = record[key][s:e]
        return arr
    time_s = np.zeros((ns, win))
    valid = np.zeros((ns, win), bool)
    names = []
    for k, (s, e) in enumerate(idxs):
        time_s[k] = record["time_s"][s:e] - record["time_s"][s]
        valid[k] = record["valid_mask"][s:e]
        names.append(f"{record['name']}__win_{k:03d}")
    return {
        "time_s": time_s,
        "valid_mask": valid,
        "x_meas": stack("x", 13),
        "direct_state_meas": stack("x", 13),
        "mocap_meas": stack("mocap", 7),
        "pose_meas": stack("pose", 7),
        "control_meas": stack("control_meas", 4),
        "euler_meas": stack("euler", 3),
        "segment_names": np.asarray(names if names else [""], dtype=str),
        "state_names": np.asarray(STATE_NAMES),
        "direct_state_names": np.asarray(STATE_NAMES),
        "control_names": np.asarray(CONTROL_NAMES),
        "mocap_names": np.asarray(MOCAP_NAMES),
        "pose_names": np.asarray(POSE_NAMES),
        "euler_names": np.asarray(EULER_NAMES),
        "system_dof": np.array(6),
        "truth_available": np.array(False),
        "dataset_id": np.asarray(DATASET_ID),
        "split_name": np.asarray(split_name),
        "sample_period_s": np.array(1.0 / SAMPLE_RATE_HZ),
        "format_version": np.asarray("sysid.timeseries.ragged.v1"),
    }


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bin", type=Path, default=Path("QuadData/00000001.BIN"))
    ap.add_argument("--bag", type=Path, default=Path("QuadData/rosbag2_2026_06_12-16_41_31"))
    ap.add_argument("--output", type=Path, default=DATA_DIR)
    args = ap.parse_args()
    record = convert_logs(args.bin, args.bag)
    splits = build_splits(record)
    args.output.mkdir(parents=True, exist_ok=True)
    for split_name, payload in splits.items():
        path = args.output / f"{DATASET_ID}_{split_name}.npz"
        np.savez_compressed(path, **payload)
        print(f"wrote {path}: {payload['control_meas'].shape[0]} segments")
    print(f"align offset={float(record['align_offset_s']):.3f}s quality={float(record['align_quality']):.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
