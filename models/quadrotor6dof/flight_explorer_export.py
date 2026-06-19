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

from .comparison_suite import (
    DATASET_ID,
    METHOD_NAME,
    evaluate,
    fit_ridge_residual,
    make_predictor,
)
from .greybox import THETA_NAMES, config_to_theta
from .greybox_oem_fit import (
    THETA_BOUNDS_HI,
    THETA_BOUNDS_LO,
    MASS_INDEX,
    equation_error_init,
    fit_quad_greybox,
)
from .model import Quad6DOFConfig
from . import stick_greybox as sgb
from .stick_model import StickQuadConfig
from .stick_oem_fit import (
    fit_quad_stick,
    equation_error_init as stick_equation_error_init,
    THETA_BOUNDS_HI as STICK_BOUNDS_HI,
    THETA_BOUNDS_LO as STICK_BOUNDS_LO,
    MASS_INDEX as STICK_MASS_INDEX,
)
from .stick_comparison_suite import (
    make_stick_predictor,
    fit_stick_ridge_residual,
    DATASET_ID as STICK_DATASET_ID,
)

OUTPUT_DEFAULT = ROOT / "site" / "public" / "data" / "flight_explorer_quad.json"
STICK_OUTPUT_DEFAULT = ROOT / "site" / "public" / "data" / "flight_explorer_quad_stick.json"
STICK_CONTROL_LABELS = ["Roll", "Pitch", "Throttle", "Yaw"]   # pilot RCIN command
STICK_CONTROL_MAX_PWM = 2000

BIN_DEFAULT = Path("QuadData/00000001.BIN")
BAG_DEFAULT = Path("QuadData/rosbag2_2026_06_12-16_41_31")

WINDOW_S = 2.0
VAL_FRACTION = 0.3
DISPLAY_DT_S = 0.04
# The mocap loses tracking often; rather than one continuous flight that is only
# ~56% tracked, the explorer shows clean time blocks. A block ends when tracking
# is lost continuously for more than GAP_SPLIT_S; blocks shorter than MIN_BLOCK_S
# are dropped. Small sub-GAP_SPLIT_S gaps may remain inside a block (marked gray;
# the free-run resets across them).
GAP_SPLIT_S = 1.0
MIN_BLOCK_S = 1.5
# Drop a block if less than this fraction of it is actually tracked (repeated
# sub-GAP_SPLIT_S dropouts can otherwise form a block that is mostly missing).
MIN_TRACKED_FRAC = 0.5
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


def tracking_blocks(
    tracked: np.ndarray,
    dt_full: float,
    gap_split_s: float = GAP_SPLIT_S,
    min_block_s: float = MIN_BLOCK_S,
    min_tracked_frac: float = MIN_TRACKED_FRAC,
) -> list[tuple[int, int]]:
    """Split the flight into contiguous-tracking blocks.

    Open a block at the first tracked sample; close it once tracking has been
    lost continuously for more than ``gap_split_s``. Drop blocks shorter than
    ``min_block_s``. Returns ``(b_start, b_end)`` full-rate index ranges, where
    ``b_end`` is exclusive (last tracked sample + 1), so a block neither starts
    nor ends on a dropout.
    """
    n = len(tracked)
    gap_n = int(round(gap_split_s / dt_full))
    min_n = int(round(min_block_s / dt_full))
    blocks: list[tuple[int, int]] = []
    start: int | None = None
    last_tracked = 0
    gap = 0
    for i in range(n):
        if tracked[i]:
            if start is None:
                start = i
            last_tracked = i
            gap = 0
        elif start is not None:
            gap += 1
            if gap > gap_n:
                blocks.append((start, last_tracked + 1))
                start = None
                gap = 0
    if start is not None:
        blocks.append((start, last_tracked + 1))
    return [
        (s, e)
        for s, e in blocks
        if (e - s) >= min_n and float(np.mean(tracked[s:e])) >= min_tracked_frac
    ]


def build_block_flight(
    index: int,
    b0: int,
    b1: int,
    *,
    x: np.ndarray,
    rpm: np.ndarray,
    tracked: np.ndarray,
    time_full: np.ndarray,
    euler: np.ndarray,
    dt_full: float,
    stride: int,
    window_rows: list[tuple[int, int, str, dict]],
) -> dict:
    """One re-based tracking block as an explorer flight."""
    ds = slice(b0, b1, stride)
    t0 = float(time_full[b0])
    segments = [
        {
            "kind": "window",
            "start_s": round((s - b0) * dt_full, 2),
            "stop_s": round((e - b0) * dt_full, 2),
            "split": split,
            "scores": scores,
        }
        for s, e, split, scores in window_rows
        if b0 <= s and e <= b1
    ]
    return {
        "name": f"block_{index + 1:02d} [{t0:.0f}-{float(time_full[b1 - 1]):.0f}s]",
        "dt": dt_full * stride,
        "dt_full": dt_full,
        "time": np.round(time_full[ds] - t0, 4).tolist(),
        "state": np.round(x[ds], 6).tolist(),
        "pos": np.round(ned_to_enu_pos(x[ds, 0:3]), 5).tolist(),
        "quat": np.round(quat_body_to_enu(x[ds, 6:10]), 7).tolist(),
        "euler": np.round(euler[ds], 5).tolist(),
        "stick_full": np.round(rpm[b0:b1], 1).tolist(),
        "tracked_full": tracked[b0:b1].astype(int).tolist(),
        "tracked": tracked[b0:b1:stride].astype(int).tolist(),
        "segments": segments,
    }


def export(
    bin_path: Path,
    bag_dir: Path,
    output: Path,
    mass: float = 1.0,
    max_nfev: int = 120,
    gap_split_s: float = GAP_SPLIT_S,
    min_block_s: float = MIN_BLOCK_S,
    min_tracked_frac: float = MIN_TRACKED_FRAC,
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

    # Companion parameter vectors / residual sharing the exact same train windows
    # as the OEM fit (the concatenated x_train/rpm_train above). These add the
    # other three leaderboard methods to the explorer's free-run picker; the OEM
    # ``models.greybox`` block below is left untouched.
    theta_nom = config_to_theta(Quad6DOFConfig(mass=mass))
    theta_eq = np.clip(
        equation_error_init(x_train, rpm_train, dt_full), THETA_BOUNDS_LO, THETA_BOUNDS_HI
    )
    theta_eq[MASS_INDEX] = mass
    resid = fit_ridge_residual(x_train, rpm_train, dt_full, theta)

    method_specs = [
        ("Quad-NominalGreyBox", theta_nom, None),
        ("Quad-EquationError-LS", theta_eq, None),
        ("Quad-GreyBox-OEM", theta, None),
        ("Quad-RidgeResidual", theta, resid),
    ]

    # Per-window open-loop NRMSE for EVERY method (same evaluate() used by the
    # benchmark), computed on a one-window split with each method's predictor.
    predictors = {name: make_predictor(th, r, dt_full) for name, th, r in method_specs}
    window_rows: list[tuple[int, int, str, dict]] = []
    for s, e, split in windows:
        scores = {
            name: round(
                float(
                    evaluate(
                        {"x_segs": [x[s:e]], "u_segs": [rpm[s:e]], "dt": dt_full},
                        predictors[name],
                    )["nrmse_overall"]
                ),
                4,
            )
            for name, _, _ in method_specs
        }
        window_rows.append((s, e, split, scores))

    n_val = sum(1 for _, _, split in windows if split == "validation")
    print(
        f"flight samples: {len(x)} | windows: {len(windows)} "
        f"(train {len(train_windows)}, validation {n_val}) | "
        f"train nrmse {fit['nrmse']:.4f}",
        flush=True,
    )

    # Display arrays at ~0.04 s; sticks/tracked stay at full rate for the rollout.
    stride = max(1, int(round(DISPLAY_DT_S / dt_full)))
    time_full = np.asarray(record["time_s"], dtype=float)
    euler = np.asarray(record["euler"], dtype=float)

    # Split the gappy flight into clean tracking blocks; each becomes a flight.
    blocks = tracking_blocks(valid, dt_full, gap_split_s, min_block_s, min_tracked_frac)
    # Keep only blocks that contain at least one clean train/validation window.
    # A block with no window has no continuous usable data (too short/fragmented
    # to fit a 2 s window) and renders empty (e.g. flat/zero motor channels).
    blocks = [
        (b0, b1)
        for b0, b1 in blocks
        if any(b0 <= s and e <= b1 for s, e, *_ in window_rows)
    ]
    if not blocks:
        raise RuntimeError("no tracking blocks with usable windows")
    flights = [
        build_block_flight(
            i, b0, b1,
            x=x, rpm=rpm, tracked=valid, time_full=time_full, euler=euler,
            dt_full=dt_full, stride=stride, window_rows=window_rows,
        )
        for i, (b0, b1) in enumerate(blocks)
    ]
    durs = [round((b1 - b0) * dt_full, 1) for b0, b1 in blocks]
    print(f"tracking blocks: {len(flights)} (durations s: {durs})", flush=True)

    payload = {
        "dataset": DATASET_ID,
        "dynamics_type": "quadrotor6dof",
        "control_labels": list(CONTROL_LABELS),
        "control_signed": [False, False, False, False],
        "control_max_rpm": CONTROL_MAX_RPM,
        "methods": [name for name, _, _ in method_specs],
        "models": {
            "greybox": {
                "parameter_names": list(THETA_NAMES),
                "parameters": np.round(theta, 10).tolist(),
                "ratios": {k: float(v) for k, v in ratios.items()},
                "config": {"gravity": GRAVITY},
            },
            # Per-method parameter vectors (and optional learned residual) sharing
            # the parameter_names above; "kind": "motor" selects the RPM grey-box
            # stepper in the browser. The JS picks the spec by method name.
            "methods": {
                name: {
                    "kind": "motor",
                    "parameter_names": list(THETA_NAMES),
                    "parameters": np.round(th, 10).tolist(),
                    "residual": (
                        None
                        if r is None
                        else {"W": r.W.tolist(), "mu": r.mu.tolist(), "sd": r.sd.tolist()}
                    ),
                }
                for name, th, r in method_specs
            },
        },
        "flights": flights,
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    import json

    output.write_text(json.dumps(payload, indent=2))
    print(f"wrote {output} ({output.stat().st_size / 1e6:.1f} MB)")
    return payload


def export_stick(
    bin_path: Path,
    bag_dir: Path,
    output: Path,
    mass: float = 1.0,
    max_nfev: int = 120,
    gap_split_s: float = GAP_SPLIT_S,
    min_block_s: float = MIN_BLOCK_S,
    min_tracked_frac: float = MIN_TRACKED_FRAC,
) -> dict:
    """Build ``flight_explorer_quad_stick.json``: the same flight blocks as the
    motor explorer, but the control channel shown / free-run is the pilot RCIN
    command and every method is the stick control-effectiveness model."""
    record = convert_logs(bin_path, bag_dir)
    dt_full = 1.0 / SAMPLE_RATE_HZ
    x = np.asarray(record["x"], dtype=float)
    rcin = np.asarray(record["stick_meas"], dtype=float)   # control channel = RCIN
    valid = np.asarray(record["valid_mask"], dtype=bool)

    windows = build_window_split(valid, x)
    train_windows = [(s, e) for s, e, split in windows if split == "train"]
    if not train_windows:
        raise RuntimeError("no training windows; cannot fit the stick model")

    x_train = np.concatenate([x[s:e] for s, e in train_windows])
    rcin_train = np.concatenate([rcin[s:e] for s, e in train_windows])
    fit = fit_quad_stick(x_train, rcin_train, dt_full, mass=mass, max_nfev=max_nfev)
    theta = fit["theta"]
    th = dict(zip(sgb.THETA_NAMES, theta))
    ratios = {
        "k_thrust/mass": th["k_thrust"] / th["mass"],
        "k_roll/Ixx": th["k_roll"] / th["Ixx"],
        "k_pitch/Iyy": th["k_pitch"] / th["Iyy"],
        "k_yaw/Izz": th["k_yaw"] / th["Izz"],
    }

    theta_nom = sgb.config_to_theta(StickQuadConfig(mass=mass))
    theta_eq = np.clip(
        stick_equation_error_init(x_train, rcin_train, dt_full), STICK_BOUNDS_LO, STICK_BOUNDS_HI
    )
    theta_eq[STICK_MASS_INDEX] = mass
    resid = fit_stick_ridge_residual(x_train, rcin_train, dt_full, theta)

    method_specs = [
        ("Quad-Stick-NominalGreyBox", theta_nom, None),
        ("Quad-Stick-EquationError-LS", theta_eq, None),
        ("Quad-Stick-GreyBox-OEM", theta, None),
        ("Quad-Stick-RidgeResidual", theta, resid),
    ]

    predictors = {name: make_stick_predictor(th_, r, dt_full) for name, th_, r in method_specs}
    window_rows: list[tuple[int, int, str, dict]] = []
    for s, e, split in windows:
        scores = {
            name: round(
                float(
                    evaluate(
                        {"x_segs": [x[s:e]], "u_segs": [rcin[s:e]], "dt": dt_full},
                        predictors[name],
                    )["nrmse_overall"]
                ),
                4,
            )
            for name, _, _ in method_specs
        }
        window_rows.append((s, e, split, scores))

    n_val = sum(1 for _, _, split in windows if split == "validation")
    print(
        f"flight samples: {len(x)} | windows: {len(windows)} "
        f"(train {len(train_windows)}, validation {n_val}) | "
        f"train nrmse {fit['nrmse']:.4f}",
        flush=True,
    )

    stride = max(1, int(round(DISPLAY_DT_S / dt_full)))
    time_full = np.asarray(record["time_s"], dtype=float)
    euler = np.asarray(record["euler"], dtype=float)

    blocks = tracking_blocks(valid, dt_full, gap_split_s, min_block_s, min_tracked_frac)
    blocks = [
        (b0, b1)
        for b0, b1 in blocks
        if any(b0 <= s and e <= b1 for s, e, *_ in window_rows)
    ]
    if not blocks:
        raise RuntimeError("no tracking blocks with usable windows")
    # build_block_flight stores its `rpm` argument as the block's control channel
    # ("stick_full"); for this dataset that channel is the RCIN command.
    flights = [
        build_block_flight(
            i, b0, b1,
            x=x, rpm=rcin, tracked=valid, time_full=time_full, euler=euler,
            dt_full=dt_full, stride=stride, window_rows=window_rows,
        )
        for i, (b0, b1) in enumerate(blocks)
    ]
    durs = [round((b1 - b0) * dt_full, 1) for b0, b1 in blocks]
    print(f"tracking blocks: {len(flights)} (durations s: {durs})", flush=True)

    payload = {
        "dataset": STICK_DATASET_ID,
        "dynamics_type": "quadrotor6dof",
        "control_labels": list(STICK_CONTROL_LABELS),
        "control_signed": [True, True, False, True],   # roll/pitch/yaw bipolar, throttle unipolar
        "control_max_rpm": STICK_CONTROL_MAX_PWM,
        "methods": [name for name, _, _ in method_specs],
        "models": {
            "greybox": {
                "parameter_names": list(sgb.THETA_NAMES),
                "parameters": np.round(theta, 10).tolist(),
                "ratios": {k: float(v) for k, v in ratios.items()},
                "config": {"gravity": GRAVITY},
            },
            # Every method is the stick control-effectiveness model ("kind": "stick"),
            # with its own parameter_names; the JS runs makeQuadStickStepper on the
            # control channel (the RCIN command stored in stick_full).
            "methods": {
                name: {
                    "kind": "stick",
                    "parameter_names": list(sgb.THETA_NAMES),
                    "parameters": np.round(th_, 10).tolist(),
                    "residual": (
                        None
                        if r is None
                        else {"W": r.W.tolist(), "mu": r.mu.tolist(), "sd": r.sd.tolist()}
                    ),
                }
                for name, th_, r in method_specs
            },
        },
        "flights": flights,
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    import json

    output.write_text(json.dumps(payload, indent=2))
    print(f"wrote {output} ({output.stat().st_size / 1e6:.1f} MB)")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=["motor", "stick"], default="motor",
                        help="motor (RPM input) or stick (pilot RCIN command input)")
    parser.add_argument("--bin", type=Path, default=BIN_DEFAULT)
    parser.add_argument("--bag", type=Path, default=BAG_DEFAULT)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--mass",
        type=float,
        default=1.0,
        help="assumed airframe mass (kg) anchoring the scale",
    )
    parser.add_argument("--max-nfev", type=int, default=120)
    parser.add_argument("--gap-split-s", type=float, default=GAP_SPLIT_S,
                        help="end a tracking block after this many seconds of lost tracking")
    parser.add_argument("--min-block-s", type=float, default=MIN_BLOCK_S,
                        help="drop tracking blocks shorter than this")
    parser.add_argument("--min-tracked-frac", type=float, default=MIN_TRACKED_FRAC,
                        help="drop tracking blocks less tracked than this fraction")
    args = parser.parse_args()
    exporter = export_stick if args.variant == "stick" else export
    output = args.output or (STICK_OUTPUT_DEFAULT if args.variant == "stick" else OUTPUT_DEFAULT)
    exporter(
        bin_path=args.bin,
        bag_dir=args.bag,
        output=output,
        mass=args.mass,
        max_nfev=args.max_nfev,
        gap_split_s=args.gap_split_s,
        min_block_s=args.min_block_s,
        min_tracked_frac=args.min_tracked_frac,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
