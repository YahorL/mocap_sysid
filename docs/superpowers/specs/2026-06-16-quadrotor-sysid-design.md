# Quadrotor System Identification — Design

Date: 2026-06-16
Status: Approved (pending spec review)

## Goal

Replicate the project's Sport Cub (fixed-wing) system-identification pipeline for
a quadrotor, using the flight logs in `QuadData/`. Deliver two things:

1. A new real motion-capture **dataset** `quad_mocap_6_12_26` converted into the
   project's canonical `sysid.timeseries.ragged.v1` NPZ format and registered like
   the existing Sport Cub datasets, validating cleanly with `./results.py check-data`.
2. A new **quadrotor 6DOF dynamics model** (`models/quadrotor6dof/`) plus a
   grey-box identification routine so the benchmark can actually identify physical
   parameters from the flight data — the multirotor analog of `models/aircraft6dof/`.

After conversion is validated, the raw logs in `QuadData/` are deleted (user request).

## Raw Data (input)

Located in `QuadData/`:

- `00000001.BIN` — ArduPilot dataflash log, ~352 s, no GPS fix.
  - **ESC telemetry (the motor input)**: 4 instances (8,9,10,11), **RPM up to
    ~18000**, ~200 Hz each. This is the control signal used everywhere downstream.
  - `RCOU` motor PWM (C9–C12) exists but is logged at only ~5 Hz — **too coarse to
    use, and dropped.** RPM is the actuator signal we keep.
  - **IMU**: gyro + accel, ~26 Hz. **ATT**: roll/pitch/yaw (EKF), ~5 Hz.
  - Armed-flight window: BIN `TimeUS` ≈ 156.1 s … 320.3 s (disarm at 320.4 s).
  - Frame geometry, motor mapping, spin directions readable from `PARM` messages
    (`FRAME_CLASS`, `FRAME_TYPE`, `SERVOn_FUNCTION`, `MOT_*`).
- `rosbag2_2026_06_12-16_41_31.zip` — ROS 2 MCAP bag, single topic
  `/drone1/odom` (`nav_msgs/msg/Odometry`), frame `qualisys` → child `drone1`,
  24950 msgs, 151 s, ~250 Hz with dropouts (max gap 3.4 s).
  - `pose.pose.position` + `pose.pose.orientation` (quaternion wxyz) **populated**.
  - `twist` (linear + angular velocity) is **all zeros** → velocities must be
    derived by differentiating pose.

Key constraints driving the design:

- **Two unrelated clocks.** ROS-epoch bag time vs. BIN boot-relative `TimeUS`,
  with no GPS fix to bridge them → requires signal-based clock alignment.
- **Pose-only mocap.** No velocities/rates from the bag → derive by differentiation
  (same as the Sport Cub pipeline).
- **Motors split from mocap.** The bag has no motor data; motors come from the BIN.

## Canonical format (target)

Reuse `sysid.timeseries.ragged.v1` (see `docs/DATASET_CONTRACT.md`). The 13-element
state and 7-element pose are a **generic 6DOF rigid body** and are unchanged from
the plane:

- `state_names` = `[x_n, y_e, z_d, u, v, w, q_w, q_x, q_y, q_z, p, q, r]`
- `pose_names`  = `[x_e, y_n, z_u, q_w, q_x, q_y, q_z]` (ENU position + quaternion)
- `mocap_names` = `[x_n, y_e, z_d, q_w, q_x, q_y, q_z]` (NED)

The only schema differences from the plane:

- `control_names` = `[motor1, motor2, motor3, motor4]`, replacing
  `[thrust, aileron, elevator, rudder]`. **Values are ESC RPM (rev/min)** — a
  physical unit, which the contract prefers over normalized when available. The model
  consumes these directly as `thrust ∝ rpm²`. (Motor PWM command is dropped: too
  low-rate, ~5 Hz.)
- `system_dof = 6`, `truth_available = False`, `sample_period_s = 1/240`.

`control_meas` keeps the required `[seg, t, 4]` shape, so the existing validator and
data-loading tooling accept the dataset unchanged.

## Part A — Dataset package `dataset_tools/quad_mocap_6_12_26/`

Mirrors the Sport Cub `5_22_26` layout.

### `dataset.json` (manifest)

Required fields (per `dataset_tools/registry.py`): `id`, `title`, `status`,
`model_family`, `source_type`, `observation_type`, `sample_rate_hz`, `inputs`,
`outputs`. Concretely:

```json
{
  "id": "quad_mocap_6_12_26",
  "title": "Quadrotor motion-capture 6DOF dataset, 2026-06-12",
  "status": "provisional",
  "model_family": "quadrotor6dof",
  "source_type": "real_mocap",
  "observation_type": "mocap_position_attitude",
  "sample_rate_hz": 240,
  "collection_date": "2026-06-12",
  "airframe": "quadrotor (X-frame, ArduPilot)",
  "inputs": ["motor1", "motor2", "motor3", "motor4"],
  "input_units": "rpm",
  "outputs": ["position_enu", "quaternion_wxyz"],
  "local_data_dir": "data",
  "local_data_files": {
    "train": "data/quad_mocap_6_12_26_train.npz",
    "validation": "data/quad_mocap_6_12_26_validation.npz"
  }
}
```

### `convert.py` — raw logs → canonical ragged NPZ

1. **`read_bag(mcap_path)`** — via `rosbag2_py` + `nav_msgs/Odometry`: arrays of
   ROS-epoch time, position (x,y,z), quaternion (w,x,y,z). Drop duplicate stamps.
2. **`read_bin(bin_path)`** — via `pymavlink.DFReader`: `ESC` RPM per instance (the
   motor input), `IMU` gyro/accel (for clock alignment), `ATT` euler, `ARM`/`MODE`
   (armed-flight window), `PARM` (frame geometry, motor mapping). All on BIN `TimeUS`.
   RCOU PWM is intentionally not read.
3. **`align_clocks(bag, bin)`** — derive body angular rates from the mocap quaternion
   stream; resample both the mocap rates and the BIN gyro onto a common temporary grid
   over their overlap; **cross-correlate** to estimate the lag that maps
   `TimeUS → ROS-epoch`. Report the estimated offset and the normalized correlation
   peak; fail loudly if the peak is weak (ambiguous alignment).
4. **Resample** all channels onto one fixed **240 Hz** grid spanning the armed-flight
   overlap: linear interp for position, slerp for quaternion, linear for RPM/IMU.
5. **`valid_mask`** — mark mocap dropouts (gap > 0.06 s) invalid, with dilation
   (≈0.3 s) so no model trains across a bridged gap. No silent interpolation across gaps.
6. **Frame conversions** — Qualisys → NED inertial, body FLU → FRD. Verify against
   physics: hover attitude ≈ level, gravity ≈ +Z down in NED, thrust ≈ body up.
7. **Derive state** — smooth pose, differentiate position → body velocity `u,v,w`;
   differentiate quaternion → body rates `p,q,r`.
8. **Assemble** canonical arrays (state, pose, mocap, control=RPM, euler, valid_mask,
   time, names, scalars) and the per-run intermediate NPZ.

### `segment.py` — split into train/validation

Cut the armed-flight window into segments (fixed-length windows, breaking at timing
discontinuities / mocap dropouts), apply a quality gate (finite, plausible
speed/rates), and assign a **round-robin train/validation** split (~70/30) so both
splits span the flight. Writes:

- `data/quad_mocap_6_12_26_train.npz`
- `data/quad_mocap_6_12_26_validation.npz`

## Part B — Model `models/quadrotor6dof/`

### `model.py` — 6DOF multirotor dynamics

Same 13-state vector as the plane. Right-hand side:

- **Forces (body FRD):** gravity rotated into body frame; total rotor thrust
  `F = Σ f_i` along body up-axis with `f_i = k_T · rpm_i²`; linear body drag `−D·v`.
- **Moments (body FRD):** X-frame allocation — roll/pitch from thrust differential
  across the arm (`± f_i · L`), yaw from reaction torque `Σ k_Q · rpm_i² · spin_i`.
- **Kinematics:** quaternion propagation, NED position from body velocity.
- Implemented with **CasADi** symbolic + RK4 integrator (matches the plane's
  `model.py` structure), so the same expressions serve simulation and optimization.

Motor geometry (arm positions, spin directions, motor→channel mapping) is read from
the BIN `PARM` frame parameters.

### `greybox.py` — grey-box identification spec

Unknowns identified **from the flight data**: mass `m`, inertia `Ixx, Iyy, Izz`,
thrust coeff `k_T`, torque coeff `k_Q`, arm length `L`, linear drag `D`. Each with a
physically-motivated bound and initial guess.

**Two-stage identification:**

1. **Equation-error (linear LS) initialization** — using measured states and their
   derivatives plus `rpm²`, solve the Newton-Euler residuals
   (`m·a = R·F + mg`, `I·ω̇ + ω×Iω = M`) by least squares for an initial parameter set.
   Fast, no integration, robust enough to seed the next stage.
2. **Output-error refinement (OEM)** — CasADi: simulate the model over each training
   segment from its initial state, minimize NRMSE between simulated and measured
   pose/state, optimizing the parameters. This is the plane's primary baseline,
   adapted to multirotor controls.

### `comparison_suite.py`

Runnable as `python -m models.quadrotor6dof.comparison_suite`, consuming the
`quad_mocap_6_12_26` splits and reporting per-state validation NRMSE, training time,
validation rollout time, and the identified parameter values — the same metric shape
the plane suite emits.

## Part C — Wiring, environment, validation, cleanup

- **`results.py`** — extend `process-dataset` / `canonicalize-dataset` dispatch to
  recognize `quad_mocap_6_12_26` (call `convert.py` then `segment.py`).
- **`pyproject.toml`** — add the `quad_mocap_6_12_26` and `models.quadrotor6dof`
  packages to the package list; add `pymavlink` as a dependency for raw conversion.
- **Environment** — a project venv with numpy, scipy, casadi, pandas, matplotlib,
  pymavlink (no torch). Reading the bag additionally requires ROS 2 sourced
  (`/opt/ros/.../setup.bash`) so `rosbag2_py`/`nav_msgs` are importable. Documented
  in the dataset README.
- **Validation** —
  - `./results.py check-data quad_mocap_6_12_26` passes.
  - Run the identification end-to-end; report identified parameters and fit quality
    as a sanity check that the model is physically sensible (positive `k_T`, plausible
    mass/inertia, validation NRMSE that beats a trivial baseline).
- **Cleanup** — only after the NPZ is produced and `check-data` passes, **delete the
  raw logs** (`QuadData/00000001.BIN`, the zip, and the extracted bag directory).

## Non-goals (this pass)

- No new identification *methods* beyond the grey-box OEM baseline (no EKF/UDE/NN
  ports). The model + grey-box is the multirotor analog of the plane's primary baseline.
- No website / LaTeX artifact regeneration (can follow once results are trusted).
- No durable dataset archiving (manifest stays `provisional`; raw stays out of git).
- **No ESC/motor actuator dynamics.** RPM is taken as the model input, so the fast
  ESC closed loop (PWM command → RPM) is out of scope; we identify the rigid-body
  dynamics and thrust/torque map that turn RPM into motion.

## Open risks

- **Clock alignment** is the highest-risk step. Mitigation: cross-correlation on
  angular rates over 150 s of varied maneuvers, with a reported correlation-peak
  quality gate and a visual/diagnostic check before committing the conversion.
- **Frame conventions** of the Qualisys lab frame must be verified empirically
  (hover attitude, gravity direction) rather than assumed.
- **Differentiation noise** in derived velocities/rates; mitigated by smoothing and by
  using output-error (which integrates) as the primary fit rather than pure
  equation-error.
