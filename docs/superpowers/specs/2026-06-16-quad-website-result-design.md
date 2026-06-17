# Quadrotor Benchmark Result on the Website — Design

Date: 2026-06-16
Status: Approved (pending spec review)

## Goal

Surface the quadrotor grey-box identification result on the static benchmark
website: a **leaderboard row**, a **cost-vs-error point**, and a **model-prediction
overlay** on the existing 3D flight playback for `quad_mocap_6_12_26`.

## Background (current state)

The website export (`benchmark/export.py::export_web_data`) is fully data-driven and
already auto-discovers the quad:

- `quad_mocap_6_12_26` appears as a **scenario** (from its `dataset.json` manifest) with
  `method_result_count: 0`.
- It already renders in **3D playback** (`playback.json` is built from the validation
  NPZ `pose_meas`, which is ENU).
- It has **no method result**, so no leaderboard row, no cost-error point, no prediction
  overlay. The quad `comparison_suite` currently only prints; it writes nothing to
  `results/`.

The export reads, for each real dataset:
- `results/<id>_method_comparison.csv` → leaderboard rows (one per method).
- `results/<id>*method_traces*.json` → prediction overlays on the 3D viewer.

So the entire integration is: make the quad suite **write those two files**, then
re-export. No site/frontend code changes (the site renders any scenario/method/trace
present in the JSON).

## Scope

In scope:
- Quad suite writes `results/quad_mocap_6_12_26_method_comparison.csv` (leaderboard row).
- Quad suite writes `results/quad_mocap_6_12_26_method_traces.json` (prediction overlay).
- Re-export site JSON; commit the two `results/` files and regenerated `site/public/data/*.json`.

Out of scope (YAGNI):
- No method-registry entry (the leaderboard is driven by the CSV, not the registry).
- No quad flight-explorer rebuild (`flight_explorer.json` is aircraft-coupled, ~700 lines).
- No frontend changes.

## Components (all in `models/quadrotor6dof/comparison_suite.py`)

### 1. Per-group validation RMSEs

Extend `evaluate(split, theta, stride)` (or add a helper) to also compute, on the
validation rollout, the RMSE for each state group, mirroring the aircraft suite's
grouping of the 13-state vector:
- `rmse_position_m`   = RMSE over states 0:3 (`x_n,y_e,z_d`)
- `rmse_velocity_mps` = RMSE over states 3:6 (`u,v,w`)
- `rmse_quaternion`   = RMSE over states 6:10 (`q_w..q_z`), sign-aligned
- `rmse_rates_rad_s`  = RMSE over states 10:13 (`p,q,r`)

`validation_score` = mean per-state NRMSE over all 13 states (the existing
`evaluate` `nrmse_overall`) — identical metric definition to the aircraft rows.

### 2. Leaderboard CSV row

Add `result_to_row(...)` + `write_results(rows, path)` mirroring
`models/aircraft6dof/comparison_suite.py` (`result_to_row` ~1784, `write_results`
~1818). Emit one row to `results/quad_mocap_6_12_26_method_comparison.csv` with the
columns the export consumes (the union read by `benchmark/export.py`):

```
method, description, implementation_status, diverged, backend, model_family,
input_channel, evaluation_mode, training_scenario, validation_scenario, scenario,
scenario_title, validation_score, train_elapsed_s, train_cpu_s, train_gpu_s,
gpu_memory_mb, rollout_elapsed_s, total_elapsed_s, train_loss_final,
decision_variables, train_samples, rmse_position_m, rmse_velocity_mps,
rmse_quaternion, rmse_rates_rad_s, rmse_mocap_position_m, rmse_mocap_quaternion, notes
```

Values:
- `method` = `Quad-GreyBox-OEM`
- `description` = quad grey-box summary (thrust=k_T·rpm², X-frame allocation,
  equation-error init + output-error CasADi fit, mass-anchored)
- `implementation_status` = `implemented`, `diverged` = `False`
- `backend` = `casadi-rk4`, `model_family` = `quadrotor6dof`,
  `input_channel` = `control_meas`, `evaluation_mode` = `open_loop`
- `training_scenario` = `validation_scenario` = `scenario` = `quad_mocap_6_12_26`
- `scenario_title` = manifest title (`registry.load_manifest("quad_mocap_6_12_26")["title"]`)
- `validation_score` = mean validation NRMSE
- `train_elapsed_s` / `train_cpu_s` = timed fit (wall / CPU); `train_gpu_s` = `gpu_memory_mb` = 0
- `rollout_elapsed_s` = timed validation rollout; `total_elapsed_s` = train + rollout
- `train_loss_final` = "" ; `decision_variables` = 7 (free params; mass is the fixed anchor)
- `train_samples` = total valid training samples
- `rmse_position_m`/`rmse_velocity_mps`/`rmse_quaternion`/`rmse_rates_rad_s` from §1
- `rmse_mocap_position_m` = `rmse_position_m`, `rmse_mocap_quaternion` = `rmse_quaternion`
  (truth IS mocap pose)
- `notes` = mass-anchor caveat + that the aggregate NRMSE is rate-dominated while the
  pose fit is excellent

### 3. Prediction-trace JSON

Add `web_segment(state_seg_ned, rpm_seg, t_seg)` converting a predicted NED state
segment to an ENU pose dict, and `write_method_traces(...)` writing
`results/quad_mocap_6_12_26_method_traces.json`.

- Roll the fitted model over each validation segment (reuse `_chunk_rollout` with the
  same stride as `evaluate`) to get predicted states.
- Convert NED→ENU (mirror `models/aircraft6dof/comparison_suite.py::state_segment_to_web`
  ~1888): position `[x_n,y_e,z_d]`→`[y_e,x_n,-z_d]` (ENU `x_e,y_n,z_u`), quaternion
  body→NED → body→ENU.
- Stride to ≤ `WEB_TRACE_MAX_POINTS` (100).
- Schema:
  ```json
  {"traces": [{"method": "Quad-GreyBox-OEM", "model_family": "quadrotor6dof",
    "scenario": "quad_mocap_6_12_26",
    "segments": [{"name": "...", "time_s": [...], "position_enu_m": [[...]],
                  "quaternion_wxyz": [[...]], "control_meas": [[...]]}]}]}
  ```

### 4. CLI / orchestration

`main()` gains `--results-dir` (default `results`); writes the CSV and traces there in
addition to the existing console report. The fit/rollout are timed for the CSV.

Workflow to publish:
```bash
.venv/bin/python -m models.quadrotor6dof.comparison_suite --results-dir results
.venv/bin/python results.py web-data
```

## Data flow

```
quad comparison_suite (fit + evaluate + timing)
  ├─ results/quad_mocap_6_12_26_method_comparison.csv   (leaderboard row)
  └─ results/quad_mocap_6_12_26_method_traces.json       (prediction overlay)
            │
   results.py web-data → export_web_data
            │
   site/public/data/{method_results,manifest,method_traces,...}.json
            │
   static site: leaderboard row + cost-error point + playback overlay
```

## Testing

- Unit: running the suite with `--results-dir <tmp>` writes a CSV containing all the
  required columns and exactly one row with `scenario == quad_mocap_6_12_26`,
  `model_family == quadrotor6dof`, finite `validation_score`, and positive group RMSEs.
- Unit: the method-traces JSON parses, has one trace for the quad method/scenario, and
  its segment `position_enu_m`/`quaternion_wxyz` have consistent lengths with `time_s`
  and normalized quaternions.
- Integration: after `web-data`, `manifest.json` shows `quad_mocap_6_12_26` with
  `method_result_count == 1`, and `method_results.json` contains the quad row.

## Verification

After re-export, serve the site (`results.py serve-site`) and confirm the quad scenario
shows a leaderboard row, a cost-error point, and a prediction overlay on the 3D playback.
(Manual visual check; the automated gate is the manifest `method_result_count == 1`.)

## Risks

- **Frame mismatch on the overlay.** The trace must be ENU to match the playback truth.
  Mitigated by mirroring the existing aircraft `state_segment_to_web` conversion and a
  test asserting the predicted segment starts near the truth's first ENU pose.
- **CSV column drift.** If a required column is missing the export coerces it to null or
  the leaderboard detail is blank. Mitigated by mirroring the aircraft column set exactly
  and the unit test checking the column set.
