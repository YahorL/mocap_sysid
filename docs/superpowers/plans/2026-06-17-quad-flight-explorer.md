# Quadrotor Flight Explorer with Live Free-Run — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give the quad the website flight-explorer deep dive — continuous flight, motor-output channels, train/validation window segmentation + scores, a parameter inspector, and a live in-browser free-run of the identified quad model.

**Architecture:** A new Python export rebuilds the continuous flight and writes `flight_explorer_quad.json`. The quad 6DOF dynamics are ported into a pure, node-testable ES module (`site/src/quad_dynamics.js`) that the explorer imports for the in-browser free-run. The existing explorer is generalized (data-driven by `dynamics_type`) to add a quad rollout branch, motor-channel labels, and a quad model inspector — no separate page.

**Tech Stack:** Python (numpy, casadi, the existing quad model + converter), ES-module JavaScript (no framework), Node 22 for the JS dynamics test, ROS 2 (to read the bag during export).

---

## Conventions

- Work from `/home/nyx-ai/Projects/SysID`, branch `quadrotor-sysid`. PYBIN = `.venv/bin/python`.
- The Python export reads the raw logs → **needs ROS sourced**: `source /opt/ros/lyrical/setup.bash`. Raw logs are at `QuadData/00000001.BIN` and `QuadData/rosbag2_2026_06_12-16_41_31/`.
- JS is plain ES modules served statically; Node (`node`) runs the dynamics test. `site/src/explorer.js` has no top-level DOM access, so pure helpers can live in an importable module.
- The quad model is NED 13-state `[x_n,y_e,z_d, u,v,w, q_w,q_x,q_y,q_z, p,q,r]`; the free-run integrates in NED and draws ENU (`pos_enu = [y_e, x_n, -z_d]`, quat via the explorer's `Q_NED_TO_ENU` multiply).
- Reference Python: `models/quadrotor6dof/model.py` (`Quad6DOFConfig`, `rk4_step`, `_geometry`) and `models/quadrotor6dof/greybox.py` (`THETA_NAMES`, `build_casadi_dynamics`). The JS port must match `rk4_step`.

---

## Phase 1 — JS quad dynamics module (the correctness gate)

Port the quad dynamics to a pure ES module and prove it matches Python before any UI work depends on it.

### Task 1.1: `site/src/quad_dynamics.js`

**Files:**
- Create: `site/src/quad_dynamics.js`
- Test: `site/src/quad_dynamics.test.mjs`

- [ ] **Step 1: Write the failing test** (node; compares to a Python-generated reference)

First generate a reference vector from the Python model so the JS is checked against ground truth:
```bash
source /opt/ros/lyrical/setup.bash
.venv/bin/python - <<'PY' > /tmp/quad_ref.json
import json, numpy as np
from models.quadrotor6dof import model as qm
cfg = qm.Quad6DOFConfig(mass=1.2, inertia=(0.0138,0.0135,0.0258), arm_length=0.162,
                        k_thrust=1.417e-8, k_torque=1.325e-9, lin_drag=0.275)
dt = 1.0/240.0
cases = []
rng = np.random.default_rng(0)
for _ in range(5):
    x = np.zeros(13); x[6]=1.0
    x[0:3]=rng.normal(0,1,3); x[3:6]=rng.normal(0,2,3); x[10:13]=rng.normal(0,1,3)
    qd = rng.normal(0,0.2,4); qd[0]+=1; qd/=np.linalg.norm(qd); x[6:10]=qd
    rpm = 9000 + rng.normal(0,800,4)
    xn = qm.rk4_step(x, rpm, dt, cfg)
    cases.append({"x":x.tolist(),"rpm":rpm.tolist(),"x_next":xn.tolist()})
print(json.dumps({"dt":dt,
  "params":{"mass":1.2,"Ixx":0.0138,"Iyy":0.0135,"Izz":0.0258,"arm_length":0.162,
            "k_thrust":1.417e-8,"k_torque":1.325e-9,"lin_drag":0.275,"gravity":9.81},
  "cases":cases}))
PY
```
Then the test:
```javascript
// site/src/quad_dynamics.test.mjs
import { readFileSync } from "node:fs";
import { makeQuadGreyboxStepper } from "./quad_dynamics.js";

const ref = JSON.parse(readFileSync("/tmp/quad_ref.json", "utf8"));
const greybox = {
  parameter_names: ["mass","Ixx","Iyy","Izz","arm_length","k_thrust","k_torque","lin_drag"],
  parameters: ["mass","Ixx","Iyy","Izz","arm_length","k_thrust","k_torque","lin_drag"].map((k) => ref.params[k]),
  config: { gravity: ref.params.gravity },
};
const step = makeQuadGreyboxStepper(greybox, ref.dt);
let maxErr = 0;
for (const c of ref.cases) {
  const got = step(c.x, c.rpm);
  for (let i = 0; i < 13; i++) maxErr = Math.max(maxErr, Math.abs(got[i] - c.x_next[i]));
}
console.log("max abs error vs python:", maxErr);
if (!(maxErr < 1e-6)) { console.error("FAIL: JS dynamics diverge from python"); process.exit(1); }
console.log("PASS");
```

- [ ] **Step 2: Run to verify it fails**

Run: `node site/src/quad_dynamics.test.mjs`
Expected: FAIL (module/function missing).

- [ ] **Step 3: Implement `site/src/quad_dynamics.js`**

```javascript
// site/src/quad_dynamics.js
// Pure quad 6DOF dynamics ported from models/quadrotor6dof/model.py +
// greybox.build_casadi_dynamics. NED 13-state, motor-RPM input. No DOM access,
// so this module is importable under node for the equivalence test.

function normQuat(q) {
  const n = Math.hypot(q[0], q[1], q[2], q[3]) || 1;
  return [q[0] / n, q[1] / n, q[2] / n, q[3] / n];
}

function rotationBodyToInertial(q) {
  const [w, x, y, z] = q;
  return [
    [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
    [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
    [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
  ];
}
function matVec(m, v) { return [m[0][0]*v[0]+m[0][1]*v[1]+m[0][2]*v[2], m[1][0]*v[0]+m[1][1]*v[1]+m[1][2]*v[2], m[2][0]*v[0]+m[2][1]*v[1]+m[2][2]*v[2]]; }
function matTVec(m, v) { return [m[0][0]*v[0]+m[1][0]*v[1]+m[2][0]*v[2], m[0][1]*v[0]+m[1][1]*v[1]+m[2][1]*v[2], m[0][2]*v[0]+m[1][2]*v[1]+m[2][2]*v[2]]; }

// Continuous-time RHS. p = {mass,Ixx,Iyy,Izz,arm_length,k_thrust,k_torque,lin_drag,gravity}
export function quadRhs(x, rpm, p) {
  const vel = [x[3], x[4], x[5]];
  const quat = normQuat([x[6], x[7], x[8], x[9]]);
  const rates = [x[10], x[11], x[12]];
  const a = p.arm_length / Math.SQRT2;
  const r2 = [rpm[0]*rpm[0], rpm[1]*rpm[1], rpm[2]*rpm[2], rpm[3]*rpm[3]];
  const th = [p.k_thrust*r2[0], p.k_thrust*r2[1], p.k_thrust*r2[2], p.k_thrust*r2[3]];
  const Ftot = th[0] + th[1] + th[2] + th[3];
  // Match models/quadrotor6dof/greybox.build_casadi_dynamics (positions M1(+a,+a) M2(-a,-a) M3(+a,-a) M4(-a,+a), F=(0,0,-f)):
  const tauX = (+a)*(-th[0]) + (-a)*(-th[1]) + (-a)*(-th[2]) + (+a)*(-th[3]);
  const tauY = (+a)*(th[0]) + (-a)*(th[1]) + (+a)*(th[2]) + (-a)*(th[3]);
  const spin = [1, 1, -1, -1];
  const tauZ = p.k_torque*(spin[0]*r2[0] + spin[1]*r2[1] + spin[2]*r2[2] + spin[3]*r2[3]);
  const rot = rotationBodyToInertial(quat);
  const posDot = matVec(rot, vel);
  const gBody = matTVec(rot, [0, 0, p.gravity]);
  const fBody = [-p.lin_drag*vel[0], -p.lin_drag*vel[1], -Ftot - p.lin_drag*vel[2]];
  const velDot = [
    fBody[0]/p.mass + gBody[0] - (rates[1]*vel[2] - rates[2]*vel[1]),
    fBody[1]/p.mass + gBody[1] - (rates[2]*vel[0] - rates[0]*vel[2]),
    fBody[2]/p.mass + gBody[2] - (rates[0]*vel[1] - rates[1]*vel[0]),
  ];
  const ratesDot = [
    (tauX - (p.Izz - p.Iyy)*rates[1]*rates[2]) / p.Ixx,
    (tauY - (p.Ixx - p.Izz)*rates[0]*rates[2]) / p.Iyy,
    (tauZ - (p.Iyy - p.Ixx)*rates[0]*rates[1]) / p.Izz,
  ];
  const [q0, q1, q2, q3] = quat;
  const [pp, qq, rr] = rates;
  const quatDot = [
    0.5*(-q1*pp - q2*qq - q3*rr),
    0.5*( q0*pp + q2*rr - q3*qq),
    0.5*( q0*qq - q1*rr + q3*pp),
    0.5*( q0*rr + q1*qq - q2*pp),
  ];
  return [...posDot, ...velDot, ...quatDot, ...ratesDot];
}

// greybox = { parameter_names:[...], parameters:[...], config:{gravity} }
export function makeQuadGreyboxStepper(greybox, dt) {
  const p = {};
  greybox.parameter_names.forEach((name, i) => { p[name] = greybox.parameters[i]; });
  p.gravity = (greybox.config && greybox.config.gravity) || 9.81;
  return (x, rpm) => {
    const k1 = quadRhs(x, rpm, p);
    const k2 = quadRhs(x.map((v, i) => v + 0.5*dt*k1[i]), rpm, p);
    const k3 = quadRhs(x.map((v, i) => v + 0.5*dt*k2[i]), rpm, p);
    const k4 = quadRhs(x.map((v, i) => v + dt*k3[i]), rpm, p);
    const out = x.map((v, i) => v + (dt/6)*(k1[i] + 2*k2[i] + 2*k3[i] + k4[i]));
    const q = normQuat([out[6], out[7], out[8], out[9]]);
    out[6] = q[0]; out[7] = q[1]; out[8] = q[2]; out[9] = q[3];
    return out;
  };
}
```

- [ ] **Step 4: Run to verify it passes**

Run: `node site/src/quad_dynamics.test.mjs`
Expected: `PASS` with `max abs error vs python: <1e-6`.

- [ ] **Step 5: Commit**

```bash
git add site/src/quad_dynamics.js site/src/quad_dynamics.test.mjs
git commit -m "feat(quad-explorer): node-tested JS quad dynamics matching python model"
```

---

## Phase 2 — Python export

### Task 2.1: `models/quadrotor6dof/flight_explorer_export.py`

**Files:**
- Create: `models/quadrotor6dof/flight_explorer_export.py`
- Test: `models/quadrotor6dof/tests/test_flight_explorer_export.py`

Mirror the *structure* of `models/aircraft6dof/flight_explorer_export.py` (read its `main()` and JSON assembly for the pattern), but quad-shaped. Reuse:
- `dataset_tools.quad_mocap_6_12_26.convert.convert_logs(bin, bag)` → continuous record (`time_s`, `x` NED-13, `mocap`, `pose` ENU, `control_meas` RPM, `euler`, `valid_mask`).
- `dataset_tools.quad_mocap_6_12_26.segment._valid_windows(valid, win)` and the same `val_fraction`/stride round-robin as `build_splits` → window `[start,end]` indices + train/validation split (so explorer windows match the committed dataset).
- `models.quadrotor6dof.greybox_oem_fit.fit_quad_greybox`, `models.quadrotor6dof.comparison_suite.evaluate`/`group_rmses`, `models.quadrotor6dof.greybox.THETA_NAMES`, `theta_to_config`.

- [ ] **Step 1: Write the failing test** (needs ROS; reads raw logs)

```python
# models/quadrotor6dof/tests/test_flight_explorer_export.py
import json
from pathlib import Path
import numpy as np
from models.quadrotor6dof import flight_explorer_export as fee

def test_export_quad_flight_explorer(tmp_path):
    out = tmp_path / "flight_explorer_quad.json"
    fee.export(bin_path=Path("QuadData/00000001.BIN"),
               bag_dir=Path("QuadData/rosbag2_2026_06_12-16_41_31"),
               output=out, mass=1.0, max_nfev=20)
    d = json.loads(out.read_text())
    assert d["dataset"] == "quad_mocap_6_12_26"
    assert d["dynamics_type"] == "quadrotor6dof"
    assert d["control_labels"] == ["Motor 1", "Motor 2", "Motor 3", "Motor 4"]
    assert d["control_signed"] == [False, False, False, False]
    assert d["methods"] == ["Quad-GreyBox-OEM"]
    gb = d["models"]["greybox"]
    assert gb["parameter_names"][0] == "mass" and len(gb["parameters"]) == 8
    assert len(d["flights"]) == 1
    f = d["flights"][0]
    n = len(f["time"])
    assert len(f["state"]) == n and len(f["state"][0]) == 13
    assert len(f["pos"]) == n and len(f["quat"]) == n
    nf = len(f["stick_full"])
    assert len(f["stick_full"][0]) == 4 and len(f["tracked_full"]) == nf
    assert f["segments"], "expected train/validation window segments"
    seg = f["segments"][0]
    assert seg["kind"] == "window" and seg["split"] in ("train", "validation")
    assert "Quad-GreyBox-OEM" in seg["scores"]
```

- [ ] **Step 2: Run to verify it fails**

Run: `source /opt/ros/lyrical/setup.bash && .venv/bin/python -m pytest models/quadrotor6dof/tests/test_flight_explorer_export.py -v`
Expected: FAIL (module missing).

- [ ] **Step 3: Implement `flight_explorer_export.py`**

Implement `export(bin_path, bag_dir, output, mass=1.0, max_nfev=120)` and a `main()` (argparse with `--bin`, `--bag`, `--output` default `site/public/data/flight_explorer_quad.json`, `--mass`, `--max-nfev`). It must:
1. `record = convert_logs(bin_path, bag_dir)`.
2. Build windows via `_valid_windows(record["valid_mask"], win=int(round(2.0*240)))`; assign train/validation by the same round-robin stride as `segment.build_splits` (`stride = max(2, round(1/0.3))`); for each window compute the per-window NRMSE with `evaluate` on a one-window split dict (`{"x_segs":[x[s:e]], "u_segs":[rpm[s:e]], "dt":dt}`).
3. Fit once on the train windows (concatenated) via `fit_quad_greybox(..., mass=mass, max_nfev=max_nfev)`; embed `theta` as `models.greybox.parameters` with `parameter_names=list(THETA_NAMES)`, plus `ratios` and `config={"gravity":9.81}`.
4. Downsample display arrays to `dt≈0.04` (stride `int(round(0.04/dt_full))`); keep `stick_full`/`tracked_full` at full rate.
5. Assemble and write the JSON exactly per the schema in the spec (`dataset, dynamics_type, control_labels, control_signed, control_max_rpm=18000, methods, models, flights:[{name:"flight1", dt, dt_full, time, state(NED13), pos(ENU=[y_e,x_n,-z_d]), quat(body->ENU via the same NED->ENU used elsewhere), euler, stick_full(RPM), tracked_full, tracked, segments:[{kind:"window",start_s,stop_s,split,scores:{"Quad-GreyBox-OEM":nrmse}}]}]`). Use `json.dumps(payload, indent=2)`; round arrays to keep the file small (pos 5dp, quat 7dp, stick 1dp).

Reuse the NED→ENU quaternion conversion from `models/aircraft6dof/comparison_suite.py` (`quat_wxyz_from_rotation`, `NED_TO_ENU`, `rotation_body_to_inertial`) for `quat`.

- [ ] **Step 4: Run to verify it passes**

Run: `source /opt/ros/lyrical/setup.bash && .venv/bin/python -m pytest models/quadrotor6dof/tests/test_flight_explorer_export.py -v`
Expected: PASS

- [ ] **Step 5: Wire into results.py**

Add a `flight-explorer-quad` subcommand mirroring the existing `web-data` wiring (a `def flight_explorer_quad(args)` that calls `models.quadrotor6dof.flight_explorer_export.main` equivalent, writing to `site/public/data/flight_explorer_quad.json`). Follow the existing `sub.add_parser(...)/set_defaults(func=...)` pattern in `results.py:parse_args`. Confirm `.venv/bin/python results.py --help` lists it.

- [ ] **Step 6: Commit**

```bash
git add models/quadrotor6dof/flight_explorer_export.py models/quadrotor6dof/tests/test_flight_explorer_export.py results.py
git commit -m "feat(quad-explorer): python export building flight_explorer_quad.json"
```

---

## Phase 3 — Explorer rollout + playback track (quad branch)

### Task 3.1: Register data + quad rollout branch

**Files:**
- Modify: `site/src/explorer.js`

- [ ] **Step 1: Add the data URL.** In `DATA_URLS` (top of `explorer.js`), add:
```javascript
  "quad_mocap_6_12_26": "./public/data/flight_explorer_quad.json",
```

- [ ] **Step 2: Import the quad stepper.** Add at the top of `explorer.js` (after the file header comment, with the other module-level code):
```javascript
import { makeQuadGreyboxStepper } from "./quad_dynamics.js";
```

- [ ] **Step 3: Add a quad branch at the very top of `rolloutFrom`** (in `site/src/explorer.js`, `function rolloutFrom(flight, models, method, timeS)`). Immediately after `const dt = flight.dt_full;` and `const startIdx = ...`, insert — before the aircraft ground/SAFE logic:
```javascript
  if (ex.data.dynamics_type === "quadrotor6dof") {
    const stepper = makeQuadGreyboxStepper(models.greybox, dt);
    const rpms = flight.stick_full;                 // [m1,m2,m3,m4] RPM
    const tracked = flight.tracked_full || rpms.map(() => 1);
    const stride = Math.max(1, Math.round(0.1 / dt));
    let x = estimateInitialState(flight, timeS);
    const times = [], altitude = [], pitch = [], posEnu = [], quatEnu = [];
    for (let k = startIdx; k < rpms.length - 1; k++) {
      if (!tracked[k]) break;                       // stop the free-run at a mocap gap
      if ((k - startIdx) % stride === 0) {
        times.push(k * dt);
        altitude.push(-x[2]);
        pitch.push(eulerFromQuat([x[6], x[7], x[8], x[9]])[1]);
        posEnu.push([x[1], x[0], -x[2]]);
        quatEnu.push(quatMul(Q_NED_TO_ENU, normQuat([x[6], x[7], x[8], x[9]])));
      }
      x = stepper(x, rpms[k]);
      if (!x.every(Number.isFinite)) break;
    }
    return { times, altitude, pitch, posEnu, quatEnu };
  }
```
(Everything below this branch is the unchanged aircraft path.)

- [ ] **Step 4: Verify the rollout branch loads** (syntax + import): `node --check site/src/explorer.js` (Expected: no output / exit 0). Then `node site/src/quad_dynamics.test.mjs` still PASS.

- [ ] **Step 5: Commit**

```bash
git add site/src/explorer.js
git commit -m "feat(quad-explorer): quad free-run rollout branch + data URL"
```

### Task 3.2: Quad playback track (model family + motor channels)

**Files:**
- Modify: `site/src/explorer.js` (`buildPlaybackTrack`)

- [ ] **Step 1: Make `buildPlaybackTrack` quad-aware.** It currently hardcodes `model_family: "aircraft6dof"` and reorders control as `[u[0], u[2], u[1], u[3]]`. Change it to branch on `ex.data.dynamics_type`:
```javascript
function buildPlaybackTrack() {
  const isQuad = ex.data.dynamics_type === "quadrotor6dof";
  const five22 = ex.data.dataset === "sportcub_mocap_5_22_26";
  const downStride = (f) => Math.max(1, Math.round(0.1 / f.dt_full));
  return {
    id: `explorer_${ex.data.dataset}`,
    model_family: isQuad ? "quadrotor6dof" : "aircraft6dof",
    source: isQuad ? "mocap full record" : (five22 ? "mocap full record" : "mocap maneuver windows"),
    title: isQuad ? "Quadrotor flight (2026-06-12)" : (five22 ? "Sport Cub full flights (2026-05-22)" : "Sport Cub maneuver windows (2026-04-17)"),
    control_labels: ex.data.control_labels || null,
    control_signed: ex.data.control_signed || null,
    control_max: isQuad ? (ex.data.control_max_rpm || 18000) : 1,
    segments: ex.data.flights.map((f) => ({
      name: f.name,
      time_s: f.time,
      position_enu_m: f.pos.map((p) => [p[0] - f.pos[0][0], p[1] - f.pos[0][1], p[2] - f.pos[0][2]]),
      quaternion_wxyz: f.quat,
      labels: f.labels || null,
      tracked: f.tracked,
      mode: f.mode || null,
      control_meas: f.stick_full
        .filter((_, index) => index % downStride(f) === 0)
        .map((u) => (isQuad ? [u[0], u[1], u[2], u[3]] : [u[0], u[2], u[1], u[3]])),
    })),
  };
}
```

- [ ] **Step 2: Verify** `node --check site/src/explorer.js` (exit 0).

- [ ] **Step 3: Commit**

```bash
git add site/src/explorer.js
git commit -m "feat(quad-explorer): quad playback track with motor channels + metadata"
```

---

## Phase 4 — Control HUD: motor labels

### Task 4.1: Metadata-driven control channels

**Files:**
- Modify: `site/index.html` (control HUD, lines ~55-59)
- Modify: `site/src/app.js` (`updateControlHud`, ~1314-1353; and where the active track is known so labels/signedness can be read)

- [ ] **Step 1: Add ids to the HUD label spans and a data attribute for signedness.** Replace the control-HUD block in `site/index.html` (the `<div class="control-hud">` rows for Thrust/Aileron/Elevator/Rudder) so each channel's label span and bar are addressable:
```html
            <div class="control-hud" aria-label="Control inputs">
              <div><span>Mode</span><b id="control-mode-value">--</b></div>
              <div><span id="control-0-label">Thrust</span><span class="control-bar thrust" id="control-0-bar"><span id="control-0" class="control-fill"></span></span><b id="control-0-value">0.00</b></div>
              <div><span id="control-1-label">Aileron</span><span class="control-bar signed" id="control-1-bar"><span id="control-1" class="control-fill"></span></span><b id="control-1-value">0.00</b></div>
              <div><span id="control-2-label">Elevator</span><span class="control-bar signed" id="control-2-bar"><span id="control-2" class="control-fill"></span></span><b id="control-2-value">0.00</b></div>
              <div><span id="control-3-label">Rudder</span><span class="control-bar signed" id="control-3-bar"><span id="control-3" class="control-fill"></span></span><b id="control-3-value">0.00</b></div>
            </div>
```
(Channels are now indexed 0-3 with stable ids; default text stays the aircraft labels.)

- [ ] **Step 2: Rewrite `updateControlHud` to be metadata-driven.** Replace the body of `updateControlHud(controls, mode = null)` in `app.js`. It must accept optional channel metadata (labels, signed flags, max). Read the active track's `control_labels`/`control_signed`/`control_max` (the function is called from the playback render loop — pass them through, or read them from the same module state that holds the current track; locate that by reading how `updateControlHud` is currently called and what holds the active playback track). Behavior:
```javascript
function updateControlHud(controls, mode = null, meta = null) {
  const modeLabel = document.querySelector("#control-mode-value");
  if (modeLabel) {
    if (mode === 1) { modeLabel.textContent = "SAFE"; modeLabel.style.color = "#5c7cfa"; }
    else if (mode === 0) { modeLabel.textContent = "Manual"; modeLabel.style.color = "#f08c00"; }
    else { modeLabel.textContent = "--"; modeLabel.style.color = ""; }
  }
  const labels = (meta && meta.labels) || ["Thrust", "Aileron", "Elevator", "Rudder"];
  const signed = (meta && meta.signed) || [false, true, true, true];
  const max = (meta && meta.max) || 1;
  for (let i = 0; i < 4; i++) {
    const labelSpan = document.querySelector(`#control-${i}-label`);
    const fill = document.querySelector(`#control-${i}`);
    const bar = document.querySelector(`#control-${i}-bar`);
    const value = document.querySelector(`#control-${i}-value`);
    if (labelSpan) labelSpan.textContent = labels[i];
    const raw = controls[i] ?? 0;
    if (bar) bar.classList.toggle("signed", signed[i]);
    if (fill) {
      if (!signed[i]) {
        const norm = clamp(raw / max, 0, 1);
        fill.style.left = "0";
        fill.style.width = `${100 * norm}%`;
        fill.classList.remove("negative");
      } else {
        const v = clamp(raw, -1, 1);
        const magnitude = 50 * Math.abs(v);
        fill.style.left = v < 0 ? `${50 - magnitude}%` : "50%";
        fill.style.width = `${magnitude}%`;
        fill.classList.toggle("negative", v < 0);
      }
    }
    if (value) value.textContent = signed[i] ? (controls[i] ?? 0).toFixed(2) : Math.round(raw).toString();
  }
}
```
Then update the call site(s) of `updateControlHud(...)` to pass `meta = { labels: track.control_labels, signed: track.control_signed, max: track.control_max }` from the active playback track (aircraft tracks have these null → defaults apply, so the plane is unchanged).

- [ ] **Step 3: Verify no syntax break** `node --check site/src/app.js` (exit 0).

- [ ] **Step 4: Manual regression check (plane unchanged).** `\.venv/bin/python results.py serve-site`, open a Sport Cub scenario's Animation view, confirm the HUD still shows Thrust/Aileron/Elevator/Rudder with signed bars (defaults path). Stop the server.

- [ ] **Step 5: Commit**

```bash
git add site/index.html site/src/app.js
git commit -m "feat(quad-explorer): metadata-driven control HUD (motor labels for quad)"
```

---

## Phase 5 — Model inspector + dataset wiring

### Task 5.1: Quad model inspector + explorer init

**Files:**
- Modify: `site/src/explorer.js` (`renderModelInspector`, ~709-814; `initExplorer`, ~1052-1069)

- [ ] **Step 1: Add a quad branch to `renderModelInspector`.** Read the current function; at its top, if `ex.data.dynamics_type === "quadrotor6dof"`, render the quad greybox params and ratios instead of the aircraft aero/SAFE/ground panels:
```javascript
  if (ex.data.dynamics_type === "quadrotor6dof") {
    const gb = ex.data.models.greybox;
    const rows = gb.parameter_names.map((n, i) => `<tr><td>${n}${n === "mass" ? " (anchor)" : ""}</td><td>${Number(gb.parameters[i]).toPrecision(4)}</td></tr>`).join("");
    const ratios = gb.ratios ? Object.entries(gb.ratios).map(([k, v]) => `<tr><td>${k}</td><td>${Number(v).toPrecision(4)}</td></tr>`).join("") : "";
    host.innerHTML = `<h4>Quad grey-box (Quad-GreyBox-OEM)</h4>
      <p>mass is an assumed scale anchor; k_thrust/inertia/k_torque are conditional on it. The ratios below are identified from data.</p>
      <table class="model-table"><tbody>${rows}</tbody></table>
      <h5>Scale-invariant ratios</h5><table class="model-table"><tbody>${ratios}</tbody></table>`;
    return;
  }
```
(Use whatever the function's existing host element / table CSS classes are — read the current body to match; the key requirement is a quad branch that returns early.)

- [ ] **Step 2: Make `initExplorer` not force the aircraft preferred flight for the quad.** The line `const preferred = ex.data.flights.findIndex((f) => f.name.startsWith("elev3211_2026_05"));` is aircraft-specific; guard it so a non-match (quad) just keeps index 0 (it already does, since `findIndex` returns -1 and the `if (preferred >= 0)` guards it — verify this and leave index 0 for the quad). No change needed if the guard already handles -1; confirm by reading.

- [ ] **Step 3: Confirm the dataset-switch path loads the quad.** Read how the explorer reloads when the scenario changes (the handler that calls `loadExplorerDataset(scenario)` / checks `DATA_URLS[scenario]`). Confirm selecting the `quad_mocap_6_12_26` scenario triggers `loadExplorerDataset("quad_mocap_6_12_26")` (now in `DATA_URLS`) and re-runs `bind()/renderAll()/renderModelInspector()`. If the switch is hardcoded to the two Sport Cub ids anywhere, generalize it to any id present in `DATA_URLS`. Note any change made.

- [ ] **Step 4: Verify** `node --check site/src/explorer.js` (exit 0).

- [ ] **Step 5: Commit**

```bash
git add site/src/explorer.js
git commit -m "feat(quad-explorer): quad model inspector + dataset-switch wiring"
```

---

## Phase 6 — Publish & verify

### Task 6.1: Generate, validate, and manually verify

**Files:** generated `site/public/data/flight_explorer_quad.json`

- [ ] **Step 1: Generate the explorer payload (full fit).**
```bash
source /opt/ros/lyrical/setup.bash
.venv/bin/python results.py flight-explorer-quad   # or: python -m models.quadrotor6dof.flight_explorer_export
ls -la site/public/data/flight_explorer_quad.json
```
Expected: file written (a few MB).

- [ ] **Step 2: Validate the payload structure.**
```bash
.venv/bin/python - <<'PY'
import json
d = json.load(open("site/public/data/flight_explorer_quad.json"))
assert d["dynamics_type"] == "quadrotor6dof"
assert d["control_labels"] == ["Motor 1","Motor 2","Motor 3","Motor 4"]
f = d["flights"][0]
assert len(f["state"][0]) == 13 and len(f["stick_full"][0]) == 4
assert any(s["split"]=="validation" for s in f["segments"])
print("flight samples:", len(f["time"]), "windows:", len(f["segments"]),
      "val:", sum(s["split"]=="validation" for s in f["segments"]))
print("OK")
PY
```
Expected: `OK` with sensible window counts.

- [ ] **Step 3: Re-run the JS dynamics test and site check.**
```bash
node site/src/quad_dynamics.test.mjs            # PASS
.venv/bin/python site/check_site.py             # site bundle still valid (if it validates data files)
```

- [ ] **Step 4: Manual verification (the real acceptance).** `.venv/bin/python results.py serve-site`, open the printed URL, select the **quad_mocap_6_12_26** scenario, open the **flight explorer** (Models / Data Splits / Animation as relevant). Confirm:
  - control HUD shows **Motor 1–4** (unsigned bars, RPM readouts),
  - clicking/scrubbing anchors a **live free-run** that integrates forward and tracks the mocap truth, resetting across dropouts,
  - **Data Splits** shows train/validation windows with per-window scores,
  - **Models** inspector shows the quad parameters + ratios,
  - a Sport Cub scenario still shows aileron/elevator/rudder correctly (no regression).
  Stop the server.

- [ ] **Step 5: Commit the generated payload.**
```bash
git add site/public/data/flight_explorer_quad.json
git commit -m "data(quad-explorer): publish quad flight explorer payload"
```

---

## Self-Review

**Spec coverage:**
- Part A export (continuous flight, windows+splits+scores, greybox params, motor labels) → Phase 2. ✓
- Part B in-browser free-run (JS quad dynamics, dynamics_type dispatch, gap reset) → Phase 1 (dynamics+test) + Phase 3 (rollout branch). ✓
- Part C motor channels / splits / inspector → Phase 4 (HUD) + Phase 3 (playback track) + Phase 5 (inspector) ; splits reuse the generic renderer. ✓
- JS↔Python equivalence gate → Phase 1 Task 1.1 node test. ✓
- Frame convention (NED integrate, ENU draw) → rollout branch uses `[x[1],x[0],-x[2]]` + `Q_NED_TO_ENU` (matches the aircraft path). ✓
- No plane regression → HUD defaults + manual Sport Cub check (Phase 4 Step 4, Phase 6 Step 4). ✓

**Placeholder scan:** the inspector/dataset-switch steps (5.1) intentionally instruct reading the current function bodies for UI glue and provide the exact quad branch to insert; all correctness-critical units (dynamics, export schema, rollout branch, HUD logic) have complete code.

**Type/name consistency:** `makeQuadGreyboxStepper(greybox, dt)` signature matches its import and call in `rolloutFrom`; `greybox.parameter_names/parameters/config` shape is produced by the export (Phase 2 Step 3) and consumed by the JS (Phase 1) and inspector (Phase 5) identically; `dynamics_type`, `control_labels`, `control_signed`, `control_max_rpm`, `stick_full`, `tracked_full` keys are produced by the export and read by the frontend with matching names.

**Risk note:** the JS dynamics port is the only correctness-critical new logic and is gated by the node equivalence test against the Python model (Phase 1). Everything else is data plumbing or UI, verified by the structure checks and the manual pass.
