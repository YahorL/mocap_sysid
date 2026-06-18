#!/usr/bin/env python3
"""Export the continuous quad flight + train/validation windows for the website explorer.

This rebuilds the single continuous quad flight from the raw logs, fits the
grey-box quad model once on the training windows, scores every valid 2-second
window by its open-loop NRMSE, and writes a payload the browser uses to:

- animate the measured flight (ENU pose at display rate, motor RPM at full
  rate) as a first-class playback track;
- show the train/validation window segmentation with per-window scores in the
  Data Splits view;
- free-run the identified quad model in-browser from any clicked sample (the
  greybox parameters + config travel in ``models.greybox``).

The windows and their train/validation split MATCH the committed
``quad_mocap_6_12_26`` dataset exactly: the same ``_valid_windows`` packing and
the same round-robin ``val_fraction=0.3`` stride as
``dataset_tools.quad_mocap_6_12_26.segment.build_splits``.

Output: ``site/public/data/flight_explorer_quad.json``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from benchmark.paths import ROOT
from dataset_tools.quad_mocap_6_12_26.convert import SAMPLE_RATE_HZ, convert_logs
from dataset_tools.quad_mocap_6_12_26.segment import _valid_windows
from models.aircraft6dof.comparison_suite import (
    NED_TO_ENU,
    quat_wxyz_from_rotation,
)
from models.aircraft6dof.model import rotation_body_to_inertial

from .comparison_suite import DATASET_ID, METHOD_NAME, evaluate
from .greybox import THETA_NAMES
from .greybox_oem_fit import fit_quad_greybox

OUTPUT_DEFAULT = ROOT / "site" / "public" / "data" / "flight_explorer_quad.json"

BIN_DEFAULT = Path("QuadData/00000001.BIN")
BAG_DEFAULT = Path("QuadData/rosbag2_2026_06_12-16_41_31")

WINDOW_S = 2.0
VAL_FRACTION = 0.3
DISPLAY_DT_S = 0.04
CONTROL_MAX_RPM = 18000
GRAVITY = 9.81
CONTROL_LABELS = ["Motor 1", "Motor 2", "Motor 3", "Motor 4"]


def ned_to_enu_pos(pos_ned: np.ndarray) -> np.ndarray:
    """NED position [x_n,y_e,z_d] -> ENU [y_e, x_n, -z_d]."""
    return np.column_stack([pos_ned[:, 1], pos_ned[:, 0], -pos_ned[:, 2]])


def quat_body_to_enu(quat_ned: np.ndarray) -> np.ndarray:
    """body->NED quaternion (wxyz) -> body->ENU quaternion (wxyz)."""
    return np.asarray(
        [quat_wxyz_from_rotation(NED_TO_ENU @ rotation_body_to_inertial(q)) for q in quat_ned]
    )


def build_window_split(valid: np.ndarray, x: np.ndarray) -> list[tuple[int, int, str]]:
    """Valid 2-second windows + round-robin train/validation, matching build_splits.

    Mirrors ``segment.build_splits``: pack windows inside each valid run, drop any
    window whose state is not finite, then hold out every ``stride``-th window for
    validation. Returns ``(start, stop, split)`` triples in dataset order.
    """
    win = int(round(WINDOW_S * SAMPLE_RATE_HZ))
    segs = [(s, e) for s, e in _valid_windows(valid, win) if np.isfinite(x[s:e]).all()]
    stride = max(2, int(round(1.0 / VAL_FRACTION)))
    return [
        (s, e, "validation" if i % stride == 0 else "train")
        for i, (s, e) in enumerate(segs)
    ]


def export(
    bin_path: Path,
    bag_dir: Path,
    output: Path,
    mass: float = 1.0,
    max_nfev: int = 120,
) -> dict:
    """Build ``flight_explorer_quad.json`` from the raw quad logs."""
    record = convert_logs(bin_path, bag_dir)
    dt_full = 1.0 / SAMPLE_RATE_HZ
    x = np.asarray(record["x"], dtype=float)
    rpm = np.asarray(record["control_meas"], dtype=float)
    valid = np.asarray(record["valid_mask"], dtype=bool)

    windows = build_window_split(valid, x)
    train_windows = [(s, e) for s, e, split in windows if split == "train"]
    if not train_windows:
        raise RuntimeError("no training windows; cannot fit the quad model")

    # Fit once on the concatenated train windows (the committed dataset's train
    # split), mass-anchored exactly as comparison_suite does.
    x_train = np.concatenate([x[s:e] for s, e in train_windows])
    rpm_train = np.concatenate([rpm[s:e] for s, e in train_windows])
    fit = fit_quad_greybox(x_train, rpm_train, dt_full, mass=mass, max_nfev=max_nfev)
    theta = fit["theta"]
    th = dict(zip(THETA_NAMES, theta))
    ratios = {
        "k_thrust/mass": th["k_thrust"] / th["mass"],
        "arm*k_thrust/Ixx": th["arm_length"] * th["k_thrust"] / th["Ixx"],
        "arm*k_thrust/Iyy": th["arm_length"] * th["k_thrust"] / th["Iyy"],
        "k_torque/Izz": th["k_torque"] / th["Izz"],
    }

    # Per-window open-loop NRMSE of the fitted model (same evaluate() used by the
    # benchmark), computed on a one-window split.
    segment_rows = []
    for s, e, split in windows:
        metrics = evaluate({"x_segs": [x[s:e]], "u_segs": [rpm[s:e]], "dt": dt_full}, theta)
        segment_rows.append(
            {
                "kind": "window",
                "start_s": round(s * dt_full, 2),
                "stop_s": round(e * dt_full, 2),
                "split": split,
                "scores": {METHOD_NAME: round(float(metrics["nrmse_overall"]), 4)},
            }
        )

    n_val = sum(1 for _, _, split in windows if split == "validation")
    print(
        f"flight samples: {len(x)} | windows: {len(windows)} "
        f"(train {len(train_windows)}, validation {n_val}) | "
        f"train nrmse {fit['nrmse']:.4f}",
        flush=True,
    )

    # Display arrays at ~0.04 s; sticks/tracked stay at full rate for the rollout.
    stride = max(1, int(round(DISPLAY_DT_S / dt_full)))
    ds = slice(None, None, stride)
    time_full = np.asarray(record["time_s"], dtype=float)
    euler = np.asarray(record["euler"], dtype=float)
    tracked = valid.astype(int)

    flight = {
        "name": record["name"],
        "dt": dt_full * stride,
        "dt_full": dt_full,
        "time": np.round(time_full[ds], 4).tolist(),
        "state": np.round(x[ds], 6).tolist(),
        "pos": np.round(ned_to_enu_pos(x[ds, 0:3]), 5).tolist(),
        "quat": np.round(quat_body_to_enu(x[ds, 6:10]), 7).tolist(),
        "euler": np.round(euler[ds], 5).tolist(),
        "stick_full": np.round(rpm, 1).tolist(),
        "tracked_full": tracked.tolist(),
        "tracked": tracked[ds].tolist(),
        "segments": segment_rows,
    }

    payload = {
        "dataset": DATASET_ID,
        "dynamics_type": "quadrotor6dof",
        "control_labels": list(CONTROL_LABELS),
        "control_signed": [False, False, False, False],
        "control_max_rpm": CONTROL_MAX_RPM,
        "methods": [METHOD_NAME],
        "models": {
            "greybox": {
                "parameter_names": list(THETA_NAMES),
                "parameters": np.round(theta, 10).tolist(),
                "ratios": {k: float(v) for k, v in ratios.items()},
                "config": {"gravity": GRAVITY},
            },
        },
        "flights": [flight],
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    import json

    output.write_text(json.dumps(payload, indent=2))
    print(f"wrote {output} ({output.stat().st_size / 1e6:.1f} MB)")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", type=Path, default=BIN_DEFAULT)
    parser.add_argument("--bag", type=Path, default=BAG_DEFAULT)
    parser.add_argument("--output", type=Path, default=OUTPUT_DEFAULT)
    parser.add_argument(
        "--mass",
        type=float,
        default=1.0,
        help="assumed airframe mass (kg) anchoring the scale",
    )
    parser.add_argument("--max-nfev", type=int, default=120)
    args = parser.parse_args()
    export(
        bin_path=args.bin,
        bag_dir=args.bag,
        output=args.output,
        mass=args.mass,
        max_nfev=args.max_nfev,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
