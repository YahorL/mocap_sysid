# Quadrotor Flight Explorer with Live Free-Run — Design

Date: 2026-06-17
Status: Approved (pending spec review)

## Goal

Give the quadrotor the same deep-dive **flight explorer** the Sport Cub has: a
continuous flight with **motor-output channels** (not aileron/elevator/rudder),
**train/validation window segmentation** with per-window scores, a **model-parameter
inspector**, and — the signature feature — a **live in-browser free-run** where the
identified quad model integrates forward from any scrub point against the mocap truth.

## Approach

**Generalize** the existing explorer to handle the quad alongside the plane (one view,
data-driven by `model_family` / `dynamics_type`) rather than forking a separate page.
The explorer's generic machinery (3D playback, scrubbing, segmentation/splits renderer,
flight picker) is reused; the quad-specific work is a new Python export, a JavaScript
port of the quad dynamics for the free-run, and metadata-driven control channels.

## Prerequisite

Raw logs restored at `QuadData/00000001.BIN` and `QuadData/rosbag2_2026_06_12-16_41_31/`
(done). Reading the bag needs ROS sourced (`source /opt/ros/lyrical/setup.bash`).
`.venv/bin/python` has the toolchain.

## Part A — Python export: `models/quadrotor6dof/flight_explorer_export.py`

Mirrors `models/aircraft6dof/flight_explorer_export.py` structure, quad-shaped.

Steps:
1. **Rebuild the continuous flight** from the raw logs via
   `dataset_tools.quad_mocap_6_12_26.convert.convert_logs` → the full ~151 s, 240 Hz
   record: NED 13-state, motor RPM, ENU pose, quaternion, euler, `valid_mask`.
2. **Windows + splits**: reuse `dataset_tools.quad_mocap_6_12_26.segment._valid_windows`
   and the same round-robin assignment as `build_splits` so the explorer's train/val
   windows **match the committed dataset** exactly. Record each window's absolute
   `[start_s, stop_s]` and split.
3. **Fit the quad grey-box** (`fit_quad_greybox`, default `--mass 1.0`) and compute
   **per-window validation NRMSE** (reuse `comparison_suite.evaluate`/`group_rmses`).
4. **Write** `site/public/data/flight_explorer_quad.json`:

```json
{
  "dataset": "quad_mocap_6_12_26",
  "dynamics_type": "quadrotor6dof",
  "control_labels": ["Motor 1", "Motor 2", "Motor 3", "Motor 4"],
  "control_signed": [false, false, false, false],
  "control_max_rpm": 18000,
  "methods": ["Quad-GreyBox-OEM"],
  "models": {
    "greybox": {
      "parameter_names": ["mass","Ixx","Iyy","Izz","arm_length","k_thrust","k_torque","lin_drag"],
      "parameters": [1.0, 0.0138, 0.0135, 0.0258, 0.162, 1.417e-8, 1.325e-9, 0.275],
      "ratios": {"k_thrust_over_mass": ..., "arm_kT_over_Ixx": ..., "k_torque_over_Izz": ...},
      "mass_is_anchor": true,
      "config": {"gravity": 9.81}
    }
  },
  "flights": [
    {
      "name": "flight1",
      "dt": 0.04, "dt_full": 0.0041667,
      "time": [...],                 // display-rate seconds
      "state": [[13-state NED], ...],// display rate
      "pos": [[x_e,y_n,z_u], ...],   // ENU, display rate (segment-relative per the viewer convention)
      "quat": [[w,x,y,z], ...],      // body->ENU, display rate
      "euler": [[roll,pitch,yaw], ...],
      "stick_full": [[m1,m2,m3,m4 RPM], ...],  // FULL rate, motor RPM (the free-run input)
      "tracked_full": [0|1, ...],    // full-rate valid_mask (free-run resets across gaps)
      "tracked": [0|1, ...],         // display rate
      "segments": [
        {"kind": "window", "start_s": .., "stop_s": .., "split": "train"|"validation",
         "scores": {"Quad-GreyBox-OEM": <nrmse>}}
      ]
    }
  ]
}
```

Notes:
- `state` is the NED 13-state (the free-run integrates in NED, matching the Python model,
  then converts to ENU for drawing). `pos`/`quat` are the ENU display copies.
- Only one continuous flight (the recording is a single armed flight).

Wire-up: register the export in `results.py` (a `flight-explorer-quad` style hook or fold
into the quad publish workflow), and add the data file to the website export's awareness
if needed (the file is read directly by the frontend via `DATA_URLS`, so no `export.py`
change is strictly required).

## Part B — Frontend: in-browser quad free-run (`site/src/explorer.js`)

1. **Register** the data file:
   ```js
   const DATA_URLS = {
     "sportcub_mocap_5_22_26": "./public/data/flight_explorer.json",
     "sportcub_mocap_4_17_26": "./public/data/flight_explorer_4_17.json",
     "quad_mocap_6_12_26": "./public/data/flight_explorer_quad.json",
   };
   ```
2. **Port the quad dynamics to JS** — `makeQuadGreyboxStepper(greybox, dt)`:
   - parse params `[mass, Ixx, Iyy, Izz, arm_length, k_thrust, k_torque, lin_drag]`, `gravity`
   - per step `(x_ned, rpm)`: `thrust_i = k_thrust*rpm_i²`; X-frame allocation (motor positions
     `±arm/√2`, spin signs `[+,+,−,−]`) → body force (`-Σthrust` along body z-up, minus
     `lin_drag*v`) and moments; gravity in body; quaternion kinematics; **RK4**; renormalize
     quaternion. Returns next NED 13-state. This mirrors `models/quadrotor6dof/model.py`
     and `greybox.build_casadi_dynamics` exactly.
3. **Dispatch on `dynamics_type`** in the rollout (`rolloutFrom` / `makeStepper`): when
   `quadrotor6dof`, use the quad stepper and **skip** the plane's ground/SAFE/manual
   branches — the loop is simply `x = quadStep(x, rpm)`, reading `stick_full` (motor RPM),
   resetting the rollout when `tracked_full` flips to 0 (mocap gap). Output ENU pos/quat
   via the same NED→ENU conversion used by the trace overlay.
4. **JS↔Python equivalence**: a node-run check that `makeQuadGreyboxStepper` reproduces
   Python `model.rk4_step` for the identified params to ~1e-6 over several random states.

## Part C — Frontend: motor channels, splits, inspector

1. **Control HUD** (`site/src/app.js`, `site/index.html`):
   - Drive the four channel **labels** from `control_labels` and **bar style** from
     `control_signed` (read off the active explorer/playback metadata), defaulting to the
     plane's `["thrust","aileron","elevator","rudder"]` + signed style when absent (no
     regression). The four `#control-*` DOM slots are reused; only their label text and
     bar rendering (unsigned 0–100% for the quad, normalized by `control_max_rpm`, raw RPM
     in the numeric readout) change.
2. **Segmentation / splits**: reuse the generic renderer; quad segments are the
   train/validation **windows** with per-window NRMSE (no manual/SAFE/ground phase colors).
3. **Model inspector**: add a `quadrotor6dof` branch rendering the identified parameters
   (k_T, k_Q, inertia, arm, drag) plus the scale-invariant ratios and the "mass = assumed
   anchor" note; the plane's aero/SAFE/ground panels are skipped for the quad.

## Data flow

```
QuadData raw logs ─► flight_explorer_export.py (convert + fit + window scores)
                         └─► site/public/data/flight_explorer_quad.json
                                   │ (read directly by the frontend)
site/src/explorer.js: load via DATA_URLS ─► render explorer
   ├─ control HUD: motor labels (control_labels / control_signed)
   ├─ segmentation/splits: train/val windows + per-window NRMSE
   ├─ model inspector: quad params + ratios
   └─ live free-run: makeQuadGreyboxStepper integrates NED 13-state from any scrub point
```

## Testing

- **Python** (`models/quadrotor6dof/tests/`): the export produces JSON with the quad
  schema — one continuous flight, `control_labels` = motors, `dynamics_type` =
  quadrotor6dof, window segments each carrying a `Quad-GreyBox-OEM` score, greybox params
  present. (Run with ROS sourced; reads the raw logs.)
- **JS** (a node-run test, e.g. `site/src/quad_dynamics.test.mjs` or a `check_site.py`
  hook): `makeQuadGreyboxStepper` matches Python `rk4_step` to ~1e-6 for the identified
  params over several random `(state, rpm)` inputs. This guards the dynamics port.
- **Manual**: serve the site, open the quad scenario's explorer, confirm Motor 1–4
  channels, the live free-run tracking the flight (and resetting across mocap gaps),
  train/val window splits with scores, and the parameter inspector.

## Risks

- **JS dynamics port drift** — the browser model must match the Python model, or the
  free-run lies. Mitigated by the explicit JS↔Python equivalence test (the gate).
- **Frame consistency** — free-run integrates in NED and draws in ENU; reuse the proven
  NED→ENU mapping and the segment-relative position convention from the existing playback,
  with a check that the rollout's first pose matches the truth at the scrub point.
- **Control HUD regression** — the label/bar change must not break the plane. Mitigated by
  defaulting to the plane's labels/style when metadata is absent, plus a manual check of a
  Sport Cub scenario after the change.

## Non-goals

- One identified model (Quad-GreyBox-OEM) in the free-run; the linear/ridge baselines can
  be added later if multi-method comparison is wanted.
- No new 3D quad mesh; reuse the existing procedural/aircraft model articulation.
- No raw-log re-deletion handled here (the logs stay for this build; cleanup can follow
  separately, mirroring the dataset build).
