# Quadrotor Benchmark Result on the Website — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the quad grey-box result appear on the benchmark website — a leaderboard row, a cost-vs-error point, and a model-prediction overlay on the existing 3D flight playback.

**Architecture:** Extend `models/quadrotor6dof/comparison_suite.py` to write the two `results/` files the website export already discovers — `quad_mocap_6_12_26_method_comparison.csv` (leaderboard row) and `quad_mocap_6_12_26_method_traces.json` (NED→ENU prediction overlay). Then re-export with `results.py web-data`. No frontend changes; the export and site are fully data-driven.

**Tech Stack:** Python, numpy, the existing CasADi quad model, the aircraft suite's reusable writers (`write_results`, `quat_wxyz_from_rotation`, `NED_TO_ENU`, `WEB_TRACE_MAX_POINTS`).

---

## Conventions

- Work from `/home/nyx-ai/Projects/SysID`, git branch `quadrotor-sysid` (stay on it).
- **PYBIN = `/home/nyx-ai/Projects/SysID/.venv/bin/python`**. No ROS needed for any of this (it reads committed NPZs).
- All code changes are in `models/quadrotor6dof/comparison_suite.py`; tests in `models/quadrotor6dof/tests/`.
- Reused from `models/aircraft6dof/comparison_suite.py`: `write_results`, `quat_wxyz_from_rotation`, `NED_TO_ENU`, `WEB_TRACE_MAX_POINTS`. Reused from `models/aircraft6dof/model.py`: `rotation_body_to_inertial`, `normalize_quaternion`.
- Existing quad suite already has: `load_quad_split(path)`, `evaluate(split, theta, stride=24)`, and imports `fit_quad_greybox`, `_chunk_rollout` from `.greybox_oem_fit`, `gb` (= `. import greybox`).
- The unit tests must be FAST: they exercise the writer/row/trace helpers with a tiny synthetic split + a nominal `theta`, NOT the multi-minute real fit. The real fit happens once in Task 3 (the publish step).

---

## Task 1: Per-group validation RMSEs + leaderboard CSV row

**Files:**
- Modify: `models/quadrotor6dof/comparison_suite.py`
- Test: `models/quadrotor6dof/tests/test_web_result_csv.py`

- [ ] **Step 1: Write the failing test**

```python
# models/quadrotor6dof/tests/test_web_result_csv.py
import csv
from pathlib import Path
import numpy as np
from models.quadrotor6dof import comparison_suite as cs
from models.quadrotor6dof import greybox as gb
from models.quadrotor6dof import model as qm

REQUIRED_COLUMNS = {
    "method", "description", "implementation_status", "diverged", "backend",
    "model_family", "input_channel", "evaluation_mode", "training_scenario",
    "validation_scenario", "scenario", "scenario_title", "validation_score",
    "train_elapsed_s", "train_cpu_s", "train_gpu_s", "gpu_memory_mb",
    "rollout_elapsed_s", "total_elapsed_s", "train_loss_final", "decision_variables",
    "train_samples", "rmse_position_m", "rmse_velocity_mps", "rmse_quaternion",
    "rmse_rates_rad_s", "rmse_mocap_position_m", "rmse_mocap_quaternion", "notes",
}


def _tiny_split(n_seg=2, n=60):
    cfg = qm.Quad6DOFConfig()
    rpm_h = float(np.sqrt(cfg.mass * cfg.gravity / (4.0 * cfg.k_thrust)))
    dt = 1.0 / 240.0
    x_segs, u_segs = [], []
    for s in range(n_seg):
        x = np.zeros(13); x[6] = 1.0
        xs, us = [], []
        for k in range(n):
            rpm = np.full(4, rpm_h) + 50.0 * np.sin(0.1 * k + s)
            xs.append(x.copy()); us.append(rpm)
            x = qm.rk4_step(x, rpm, dt, cfg)
        x_segs.append(np.array(xs)); u_segs.append(np.array(us))
    return {"x": np.concatenate(x_segs), "rpm": np.concatenate(u_segs),
            "dt": dt, "x_segs": x_segs, "u_segs": u_segs}


def test_group_rmses_shape_and_finiteness():
    split = _tiny_split()
    theta = gb.config_to_theta(qm.Quad6DOFConfig())
    g = cs.group_rmses(split, theta, stride=12)
    for key in ("rmse_position_m", "rmse_velocity_mps", "rmse_quaternion", "rmse_rates_rad_s"):
        assert np.isfinite(g[key]) and g[key] >= 0.0


def test_build_row_has_columns(tmp_path):
    split = _tiny_split()
    theta = gb.config_to_theta(qm.Quad6DOFConfig())
    row = cs.build_row(theta, val_split=split, validation_score=0.5,
                       train_elapsed_s=1.0, train_cpu_s=1.0, rollout_elapsed_s=0.1,
                       train_samples=1000, stride=12)
    assert set(row.keys()) == REQUIRED_COLUMNS
    assert row["scenario"] == "quad_mocap_6_12_26"
    assert row["model_family"] == "quadrotor6dof"
    assert row["method"] == "Quad-GreyBox-OEM"
    out = tmp_path / "quad_mocap_6_12_26_method_comparison.csv"
    cs.write_results([row], out)
    with out.open() as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1
    assert rows[0]["scenario"] == "quad_mocap_6_12_26"
```

- [ ] **Step 2: Run to verify it fails**

Run: `$PYBIN -m pytest models/quadrotor6dof/tests/test_web_result_csv.py -v`
Expected: FAIL (`group_rmses` / `build_row` not defined).

- [ ] **Step 3: Implement `group_rmses`, `build_row`, and reuse `write_results`**

Add to the imports at the top of `models/quadrotor6dof/comparison_suite.py`:

```python
from models.aircraft6dof.comparison_suite import nrmse_score, write_results
```

Add these functions (after `evaluate`):

```python
DATASET_ID = "quad_mocap_6_12_26"
METHOD_NAME = "Quad-GreyBox-OEM"
SCENARIO_TITLE = "Quadrotor motion-capture 6DOF dataset, 2026-06-12"
METHOD_DESCRIPTION = (
    "Quadrotor 6DOF grey-box: per-motor thrust k_T*rpm^2 with X-frame allocation; "
    "equation-error initialization then output-error (CasADi RK4) fit; mass-anchored "
    "scale (absolute mass/k_thrust not separately identifiable from rpm+pose)."
)
NOTES = (
    "mass held fixed as scale anchor; aggregate validation NRMSE is dominated by the "
    "noisy body-rate channels, while position/quaternion fit is excellent."
)
N_FREE_PARAMS = 7  # Ixx,Iyy,Izz,arm_length,k_thrust,k_torque,lin_drag (mass fixed)


def group_rmses(split: dict, theta: np.ndarray, stride: int = 24) -> dict:
    """RMSE of the open-loop validation rollout, grouped by state block.

    Groups of the 13-state [x_n,y_e,z_d, u,v,w, q_w..q_z, p,q,r]:
    position 0:3, velocity 3:6, quaternion 6:10 (sign-aligned), rates 10:13.
    """
    _dyn, rk4 = gb.build_casadi_dynamics(split["dt"])
    pos, vel, quat, rate = [], [], [], []
    for x_seg, u_seg in zip(split["x_segs"], split["u_segs"]):
        if len(x_seg) < stride + 2:
            continue
        pred = _chunk_rollout(rk4, theta, x_seg, u_seg, stride)
        qp = pred[:, 6:10].copy()
        flip = np.sum(qp * x_seg[:, 6:10], axis=1) < 0
        qp[flip] *= -1.0
        pos.append(pred[:, 0:3] - x_seg[:, 0:3])
        vel.append(pred[:, 3:6] - x_seg[:, 3:6])
        quat.append(qp - x_seg[:, 6:10])
        rate.append(pred[:, 10:13] - x_seg[:, 10:13])
    def rmse(blocks):
        d = np.concatenate(blocks)
        return float(np.sqrt(np.mean(d ** 2)))
    return {
        "rmse_position_m": rmse(pos),
        "rmse_velocity_mps": rmse(vel),
        "rmse_quaternion": rmse(quat),
        "rmse_rates_rad_s": rmse(rate),
    }


def build_row(theta: np.ndarray, val_split: dict, validation_score: float,
              train_elapsed_s: float, train_cpu_s: float, rollout_elapsed_s: float,
              train_samples: int, stride: int = 24) -> dict:
    g = group_rmses(val_split, theta, stride=stride)
    return {
        "method": METHOD_NAME,
        "description": METHOD_DESCRIPTION,
        "implementation_status": "implemented",
        "diverged": False,
        "backend": "casadi-rk4",
        "model_family": "quadrotor6dof",
        "input_channel": "control_meas",
        "evaluation_mode": "open_loop",
        "training_scenario": DATASET_ID,
        "validation_scenario": DATASET_ID,
        "scenario": DATASET_ID,
        "scenario_title": SCENARIO_TITLE,
        "validation_score": float(validation_score),
        "train_elapsed_s": float(train_elapsed_s),
        "train_cpu_s": float(train_cpu_s),
        "train_gpu_s": 0.0,
        "gpu_memory_mb": 0.0,
        "rollout_elapsed_s": float(rollout_elapsed_s),
        "total_elapsed_s": float(train_elapsed_s + rollout_elapsed_s),
        "train_loss_final": "",
        "decision_variables": N_FREE_PARAMS,
        "train_samples": int(train_samples),
        "rmse_position_m": g["rmse_position_m"],
        "rmse_velocity_mps": g["rmse_velocity_mps"],
        "rmse_quaternion": g["rmse_quaternion"],
        "rmse_rates_rad_s": g["rmse_rates_rad_s"],
        "rmse_mocap_position_m": g["rmse_position_m"],
        "rmse_mocap_quaternion": g["rmse_quaternion"],
        "notes": NOTES,
    }
```

- [ ] **Step 4: Run to verify it passes**

Run: `$PYBIN -m pytest models/quadrotor6dof/tests/test_web_result_csv.py -v`
Expected: PASS (2 tests)

- [ ] **Step 5: Commit**

```bash
git add models/quadrotor6dof/comparison_suite.py models/quadrotor6dof/tests/test_web_result_csv.py
git commit -m "feat(quad-web): per-group RMSEs and leaderboard CSV row"
```

## Task 2: Prediction-trace JSON (NED→ENU overlay)

**Files:**
- Modify: `models/quadrotor6dof/comparison_suite.py`
- Test: `models/quadrotor6dof/tests/test_web_result_traces.py`

- [ ] **Step 1: Write the failing test**

```python
# models/quadrotor6dof/tests/test_web_result_traces.py
import json
from pathlib import Path
import numpy as np
from models.quadrotor6dof import comparison_suite as cs
from models.quadrotor6dof import greybox as gb
from models.quadrotor6dof import model as qm
from models.quadrotor6dof.tests.test_web_result_csv import _tiny_split


def test_trace_segment_enu_first_pose_matches_state():
    # A predicted NED state segment converts to ENU; first ENU position must be
    # the NED->ENU of the first state's [x_n,y_e,z_d] = [y_e, x_n, -z_d].
    t = np.arange(40) / 240.0
    x = np.zeros((40, 13)); x[:, 6] = 1.0
    x[:, 0] = 1.0; x[:, 1] = 2.0; x[:, 2] = -3.0   # x_n, y_e, z_d
    rpm = np.full((40, 4), 9000.0)
    seg = cs.quad_state_segment_to_web(t, x, rpm, "win_000")
    pos0 = seg["position_enu_m"][0]
    assert np.allclose(pos0, [2.0, 1.0, 3.0], atol=1e-6)   # [y_e, x_n, -z_d]
    q = np.asarray(seg["quaternion_wxyz"])
    assert np.allclose(np.linalg.norm(q, axis=1), 1.0, atol=1e-5)
    assert len(seg["time_s"]) == len(seg["position_enu_m"]) == len(seg["quaternion_wxyz"])
    assert np.asarray(seg["control_meas"]).shape[1] == 4


def test_write_method_traces(tmp_path):
    split = _tiny_split()
    theta = gb.config_to_theta(qm.Quad6DOFConfig())
    out = tmp_path / "quad_mocap_6_12_26_method_traces.json"
    cs.write_method_traces(split, theta, out, stride=12,
                           segment_names=["winA", "winB"])
    payload = json.loads(out.read_text())
    assert len(payload["traces"]) == 1
    tr = payload["traces"][0]
    assert tr["method"] == "Quad-GreyBox-OEM"
    assert tr["model_family"] == "quadrotor6dof"
    assert tr["scenario"] == "quad_mocap_6_12_26"
    assert len(tr["segments"]) == 2
    assert tr["segments"][0]["name"] == "winA"
```

- [ ] **Step 2: Run to verify it fails**

Run: `$PYBIN -m pytest models/quadrotor6dof/tests/test_web_result_traces.py -v`
Expected: FAIL (`quad_state_segment_to_web` / `write_method_traces` not defined).

- [ ] **Step 3: Implement the trace helpers**

Extend the imports at the top of `models/quadrotor6dof/comparison_suite.py`:

```python
import json
from models.aircraft6dof.comparison_suite import (
    nrmse_score, write_results, quat_wxyz_from_rotation, NED_TO_ENU, WEB_TRACE_MAX_POINTS,
)
from models.aircraft6dof.model import rotation_body_to_inertial
```

Add (after `build_row`):

```python
def quad_state_segment_to_web(t: np.ndarray, x: np.ndarray, rpm: np.ndarray, name: str) -> dict:
    """Convert a predicted NED state segment to an ENU pose dict for the viewer.

    Position NED [x_n,y_e,z_d] -> ENU [y_e, x_n, -z_d] (absolute, so it aligns
    with the truth pose track). Quaternion body->NED -> body->ENU. Strided to
    WEB_TRACE_MAX_POINTS so payloads stay small.
    """
    stride = max(1, int(np.ceil(len(t) / WEB_TRACE_MAX_POINTS)))
    t = t[::stride]; x = x[::stride]; rpm = rpm[::stride]
    position = np.column_stack([x[:, 1], x[:, 0], -x[:, 2]])
    quat = np.asarray([quat_wxyz_from_rotation(NED_TO_ENU @ rotation_body_to_inertial(q))
                       for q in x[:, 6:10]])
    return {
        "name": name,
        "time_s": np.round(t - t[0], 4).tolist(),
        "position_enu_m": np.round(position, 5).tolist(),
        "quaternion_wxyz": np.round(quat, 7).tolist(),
        "control_meas": np.round(rpm, 3).tolist(),
    }


def write_method_traces(val_split: dict, theta: np.ndarray, path: Path, stride: int = 24,
                        segment_names: list[str] | None = None) -> None:
    """Roll the fitted model over each validation segment and write the overlay JSON."""
    _dyn, rk4 = gb.build_casadi_dynamics(val_split["dt"])
    dt = val_split["dt"]
    segments = []
    for index, (x_seg, u_seg) in enumerate(zip(val_split["x_segs"], val_split["u_segs"])):
        if len(x_seg) < stride + 2:
            continue
        pred = _chunk_rollout(rk4, theta, x_seg, u_seg, stride)
        t = np.arange(len(pred)) * dt
        name = segment_names[index] if segment_names and index < len(segment_names) else f"win_{index:03d}"
        segments.append(quad_state_segment_to_web(t, pred, u_seg, name))
    trace = {
        "method": METHOD_NAME,
        "model_family": "quadrotor6dof",
        "scenario": DATASET_ID,
        "segments": segments,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"traces": [trace]}, indent=2, sort_keys=True) + "\n")
```

- [ ] **Step 4: Run to verify it passes**

Run: `$PYBIN -m pytest models/quadrotor6dof/tests/test_web_result_traces.py -v`
Expected: PASS (2 tests)

- [ ] **Step 5: Commit**

```bash
git add models/quadrotor6dof/comparison_suite.py models/quadrotor6dof/tests/test_web_result_traces.py
git commit -m "feat(quad-web): NED->ENU prediction-trace overlay JSON"
```

## Task 3: Wire `main()` to write both files, then publish

**Files:**
- Modify: `models/quadrotor6dof/comparison_suite.py` (`main`)

- [ ] **Step 1: Add `--results-dir` and write both files in `main()`**

In `main()`, after `args = ap.parse_args()`, add the argument (near the other `add_argument` calls):

```python
    ap.add_argument("--results-dir", type=Path, default=Path("results"),
                    help="write the leaderboard CSV and prediction traces here")
```

Replace the timing-free fit/evaluate block. Currently:
```python
    train = load_quad_split(args.train)
    val = load_quad_split(args.validation)
    result = fit_quad_greybox(train["x"], train["rpm"], train["dt"],
                              mass=args.mass, max_nfev=args.max_nfev)
    cfg = gb.theta_to_config(result["theta"])
    metrics = evaluate(val, result["theta"])
```
with a timed version plus the file writes:
```python
    import time
    train = load_quad_split(args.train)
    val = load_quad_split(args.validation)
    t0, c0 = time.perf_counter(), time.process_time()
    result = fit_quad_greybox(train["x"], train["rpm"], train["dt"],
                              mass=args.mass, max_nfev=args.max_nfev)
    train_elapsed_s = time.perf_counter() - t0
    train_cpu_s = time.process_time() - c0
    cfg = gb.theta_to_config(result["theta"])
    r0 = time.perf_counter()
    metrics = evaluate(val, result["theta"])
    rollout_elapsed_s = time.perf_counter() - r0

    val_names = _segment_names(args.validation)
    row = build_row(result["theta"], val_split=val,
                    validation_score=metrics["nrmse_overall"],
                    train_elapsed_s=train_elapsed_s, train_cpu_s=train_cpu_s,
                    rollout_elapsed_s=rollout_elapsed_s,
                    train_samples=int(train["x"].shape[0]))
    args.results_dir.mkdir(parents=True, exist_ok=True)
    write_results([row], args.results_dir / f"{DATASET_ID}_method_comparison.csv")
    write_method_traces(val, result["theta"],
                        args.results_dir / f"{DATASET_ID}_method_traces.json",
                        segment_names=val_names)
    print(f"wrote {args.results_dir / (DATASET_ID + '_method_comparison.csv')}")
    print(f"wrote {args.results_dir / (DATASET_ID + '_method_traces.json')}")
```

Add a small helper near `load_quad_split` to recover the segment names (so traces are labeled by the real window names, matching how the playback labels segments):
```python
def _segment_names(path: Path) -> list[str]:
    data = np.load(path, allow_pickle=False)
    valid = data["valid_mask"]
    names = [str(n) for n in data["segment_names"]]
    # keep only segments load_quad_split keeps (>=10 valid samples), same order
    return [names[s] for s in range(valid.shape[0]) if valid[s].sum() >= 10]
```

(The existing print block that reports parameters and ratios stays as-is below this.)

- [ ] **Step 2: Smoke-test `main` writes files (fast, with low max-nfev)**

Run:
```bash
$PYBIN -m models.quadrotor6dof.comparison_suite --results-dir /tmp/quadres --max-nfev 2
ls -la /tmp/quadres/
$PYBIN -c "import csv,json; r=list(csv.DictReader(open('/tmp/quadres/quad_mocap_6_12_26_method_comparison.csv'))); print('csv rows', len(r), r[0]['scenario']); t=json.load(open('/tmp/quadres/quad_mocap_6_12_26_method_traces.json')); print('traces', len(t['traces']), 'segments', len(t['traces'][0]['segments']))"
```
Expected: both files exist; csv has 1 row with `scenario=quad_mocap_6_12_26`; one trace with several segments. (max-nfev 2 makes the fit quick; the published run in Step 4 uses the full fit.)

- [ ] **Step 3: Commit the wiring**

```bash
git add models/quadrotor6dof/comparison_suite.py
git commit -m "feat(quad-web): main writes leaderboard CSV + traces to results/"
```

- [ ] **Step 4: Publish — full fit, write results, re-export, verify**

```bash
cd /home/nyx-ai/Projects/SysID
# Full identification (uses the committed dataset; ~2-4 min)
.venv/bin/python -m models.quadrotor6dof.comparison_suite --results-dir results
# Regenerate the website JSON from results/
.venv/bin/python results.py web-data
# Verify the quad now has a method result
.venv/bin/python -c "import json; m=json.load(open('site/public/data/manifest.json')); s=[x for x in m['scenarios'] if x['id']=='quad_mocap_6_12_26'][0]; print('quad method_result_count =', s['method_result_count']); assert s['method_result_count']==1"
.venv/bin/python -c "import json; r=json.load(open('site/public/data/method_results.json')); q=[x for x in (r if isinstance(r,list) else r) if x.get('scenario')=='quad_mocap_6_12_26']; print('quad leaderboard rows:', [x['method'] for x in q]); assert q"
.venv/bin/python -c "import json; t=json.load(open('site/public/data/method_traces.json')); q=[x for x in t['traces'] if x.get('scenario')=='quad_mocap_6_12_26']; print('quad traces:', len(q), 'segments', len(q[0]['segments']) if q else 0); assert q"
```
Expected: `quad method_result_count = 1`; a `Quad-GreyBox-OEM` leaderboard row; at least one quad trace with segments.

- [ ] **Step 5: Run the full quad test suite (no regressions) and confirm check-data still passes**

```bash
.venv/bin/python -m pytest models/quadrotor6dof/tests/ -q
.venv/bin/python results.py check-data quad_mocap_6_12_26
```
Expected: all pass (raw-log tests skip), dataset still OK.

- [ ] **Step 6: Commit the results + regenerated site JSON**

```bash
git add results/quad_mocap_6_12_26_method_comparison.csv results/quad_mocap_6_12_26_method_traces.json site/public/data/
git commit -m "data(quad-web): publish quad benchmark result and site JSON"
```

- [ ] **Step 7 (optional manual check): serve and look**

```bash
.venv/bin/python results.py serve-site
```
Open the printed URL, select the `quad_mocap_6_12_26` scenario, and confirm: a `Quad-GreyBox-OEM` leaderboard row, a cost-error point, and the prediction overlay on the 3D playback.

---

## Self-Review

**Spec coverage:**
- §1 per-group RMSEs → Task 1 (`group_rmses`). ✓
- §2 leaderboard CSV row with the exact column set → Task 1 (`build_row` + reused `write_results`); column set asserted by the test. ✓
- §3 prediction-trace JSON, NED→ENU, strided → Task 2 (`quad_state_segment_to_web`, `write_method_traces`). ✓
- §4 CLI `--results-dir`, timed fit, write both files → Task 3. ✓
- Re-export + verify `method_result_count == 1` → Task 3 Step 4. ✓
- Commit results + site JSON → Task 3 Step 6. ✓
- Testing (CSV columns, trace consistency, ENU first pose) → Task 1 + Task 2 tests. ✓

**Placeholder scan:** none — all code is concrete.

**Type/name consistency:** `DATASET_ID`, `METHOD_NAME`, `build_row`, `group_rmses`, `quad_state_segment_to_web`, `write_method_traces`, `_segment_names` are defined in Task 1/2/3 and used consistently. `write_results`, `quat_wxyz_from_rotation`, `NED_TO_ENU`, `WEB_TRACE_MAX_POINTS`, `rotation_body_to_inertial` are imported from the aircraft modules (verified to exist at the cited locations). `build_row` signature matches its call in `main()` (Task 3).

**Note:** `validation_score` is intentionally the rate-dominated aggregate (~0.895) for cross-row metric consistency; the per-group RMSEs in the same row expose the excellent pose fit, and `notes` explains it.
