# Quadrotor 6DOF Grey-Box Model

A nonlinear 6DOF quadrotor benchmark and grey-box system-identification pipeline
for the real `quad_mocap_6_12_26` flight dataset (Qualisys mocap pose + ArduPilot
ESC RPM, canonicalized to a 240 Hz NED grid).

## Model

State is the standard 13-element rigid-body vector
`[x_n, y_e, z_d, u, v, w, q_w, q_x, q_y, q_z, p, q, r]` in NED / FRD (body
x-forward, y-right, z-down). Input is the four ESC motor speeds in RPM (ESC/motor
dynamics are out of scope — RPM is the model input).

- **Forces/moments** (`model.py`): per-motor thrust `f_i = k_thrust * rpm_i^2`
  acting along body `-z` (up). An **X-frame allocation** with motor positions
  at arm distance `arm_length/sqrt(2)`:
  - M1 front-right `(+a,+a)`, M2 rear-left `(-a,-a)`, M3 front-left `(+a,-a)`,
    M4 rear-right `(-a,+a)`.
  - Roll/pitch torques from the thrust-position cross product.
  - Yaw torque `tau_z = k_torque * sum(spin_i * rpm_i^2)` with spin signs
    `[+1, +1, -1, -1]` (CCW, CCW, CW, CW).
  - A constant **body-frame trim torque** `(tau_bx, tau_by, tau_bz)` added to the
    moments. A real quad hovers with asymmetric motor RPMs to trim out CG offset
    and motor/prop variance; without this term the symmetric thrust allocation
    reads that steady asymmetry as a persistent torque and an open-loop free-run
    tumbles and falls.
  - A simple linear body drag `-lin_drag * v_body`.
- **Dynamics**: rigid-body Newton-Euler with gravity rotated into the body frame,
  Coriolis terms, and quaternion kinematics. Integrated with RK4 (`rk4_step`).
- **CasADi grey-box** (`greybox.py`): the same dynamics as a differentiable
  CasADi `Function` plus an RK4 step `build_casadi_dynamics(dt)`, parameterized by
  `theta = (mass, Ixx, Iyy, Izz, arm_length, k_thrust, k_torque, lin_drag,
  tau_bx, tau_by, tau_bz)` (11 parameters).

## Identification pipeline

0. **Clean body rates** (dataset, `dataset_tools/.../transforms.py`): the state's
   `(p, q, r)` are a finite-difference of the mocap quaternion. A raw 240 Hz diff
   amplifies quaternion jitter by `1/dt` (RMS ~6 rad/s, ~5x the true rotation
   rate), which poisons both the equation-error init and any free-run. The
   quaternion is therefore low-passed (zero-phase, 12 Hz, **per contiguous valid
   run** so the filter never rings across a slerp-filled gap) before differencing;
   the stored attitude is still the raw measured quaternion. Rate RMS drops to
   ~1.4 rad/s.
1. **Equation-error initialization** (`greybox_oem_fit.equation_error_init`):
   coarse `k_thrust/mass` from a vertical force balance regressed on `sum(rpm^2)`,
   `k_torque` from a yaw-torque balance, and the trim torque from the **median**
   (robust to brief flip/glitch spikes) of the body torque the symmetric
   allocation cannot explain.
2. **Output-error (OEM) fit** (`fit_quad_greybox`): `least_squares` (TRF) over the
   free parameters, minimizing the **pose residual** (position + sign-aligned
   quaternion) of **stride-240 (1 s)** open-loop rollouts. A quadrotor is open-loop
   unstable in attitude, so a 0.1 s fit horizon leaves the trim and inertias
   unconstrained — the optimiser drives them to bound-hitting values that score
   well on 0.1 s chunks yet make a multi-second free-run tumble. Fitting at the
   timescale the model is integrated for (the website free-run) yields physical
   inertias and a trim that holds attitude.
3. **Comparison suite** (`comparison_suite.py`): loads the canonical train/validation
   splits (concatenating valid segments), fits on train, and evaluates per-state
   rollout NRMSE on the held-out validation flight (scored on 0.1 s chunks — a
   separate metric from the fit horizon).

## Identified results (this run)

Run on the committed `quad_mocap_6_12_26` splits with the default nominal mass
anchor (`--mass 1.0`):

```
Assumed mass anchor: 1.0 kg (pass --mass <weighed kg> for absolute scale)
Identified quad parameters (k_thrust/k_torque/inertia are conditional on the mass anchor):
  mass         = 1  [assumed anchor]
  Ixx          = 0.0108306
  Iyy          = 0.010325
  Izz          = 0.0338675
  arm_length   = 0.144752
  k_thrust     = 1.52e-08
  k_torque     = 1.95e-08
  lin_drag     = 0.643335
  tau_bx       = 0.00707115
  tau_by       = 0.0690833
  tau_bz       = -0.0399995
Scale-invariant identifiable ratios (independent of the mass anchor):
  k_thrust/mass        = 1.517e-08
  arm*k_thrust/Ixx     = 2.02752e-07
  arm*k_thrust/Iyy     = 2.12681e-07
  k_torque/Izz         = 5.74548e-07
train nrmse = 0.0769
validation overall nrmse (scale-invariant fit quality) = 0.2339
validation per-state nrmse = [0.006, 0.01, 0.005, 0.286, 0.22, 0.129, 0.014, 0.01, 0.011, 0.017, 0.457, 0.42, 1.457]
```

Per-state NRMSE maps to
`[x_n, y_e, z_d, u, v, w, q_w, q_x, q_y, q_z, p, q, r]`:

- **Position** `(x_n, y_e, z_d)`: 0.006 / 0.01 / 0.005 — excellent.
- **Attitude quaternion** `(q_w..q_z)`: 0.014 / 0.01 / 0.011 / 0.017 — excellent.
- Body velocity `(u, v, w)`: 0.29 / 0.22 / 0.13 — good.
- Body rates `(p, q, r)`: 0.46 / 0.42 / 1.46 — roll/pitch fair, yaw rate poor.

The model is **identified and judged on pose (position + attitude)** and predicts
held-out flight on those channels very well. With the clean (low-passed) rates and
the trim torque, the roll/pitch-rate NRMSE dropped from ~4.5 to ~0.45; yaw rate
(`r`, 1.46) stays poor — yaw is weakly excited and barely identifiable from
pose, but it does not affect the altitude/attitude hold.

**Free-run quality (the website "Predict here").** A continuous open-loop RK4
free-run, driven by the recorded motor RPM from an arbitrary in-flight anchor,
now tracks well at short horizon — median horizontal error **~0.7 m at 1 s** —
and then drifts (~3.7 m median, ~6.5 m worst at 3 s). This is a fundamental
property, not a fit defect: **a quadrotor is open-loop unstable in attitude.**
Torque integrates to body rate integrates to attitude with no restoring moment,
so without the real flight controller's high-rate feedback any small torque/trim
error compounds and the predicted rates eventually run away (the aerodynamically
stable fixed-wing, by contrast, can be free-run for many seconds). Before this
fix the prediction diverged catastrophically within ~1 s (rates starting from
~9 rad/s of pure quaternion noise, plus a ~6 rad/s² untrimmed hover torque); now
it is accurate over the horizon where an open-loop quad model *can* be accurate.
`tests/test_free_run.py` asserts the altitude divergence stays bounded over 3 s.
All identified parameters are positive, finite, and physically plausible for a
~1 kg quad (inertias ~0.010–0.034 kg·m², arm ~0.14 m), interior to their bounds.

## Companion dataset: `quad_mocap_6_12_26_stick` (control-input)

The **same flight is also published as a separate dataset whose system input is
the pilot's control command (`RCIN`)** — roll/pitch/throttle/yaw, PWM µs — instead
of the realized motor RPM, asking whether the command *upstream* of the flight
controller explains the motion as well as the actuation downstream of it. It
carries the identical 13-state and the identical train/validation windows; only
the input channel differs. The flight was flown in **ACRO** (manual rate +
throttle), so the sticks are roughly rate/thrust demands.

- **Model** (`stick_model.py` / `stick_greybox.py`): the X-frame `k_thrust*rpm^2`
  allocation is replaced by a **linear control-effectiveness front-end** on the
  normalized sticks — `thrust = k_thrust*throttle`, `M_{x,y,z} = k_{roll,pitch,yaw}
  * stick + trim`. The rigid body (Newton-Euler, quaternion kinematics, RK4) is
  byte-identical to the motor model. Parameters (12):
  `(mass, Ixx, Iyy, Izz, k_thrust, k_roll, k_pitch, k_yaw, lin_drag, tau_bx, tau_by,
  tau_bz)`, mass held as the scale anchor exactly as the motor model.
- **Methods** (`stick_comparison_suite.py`): the same four-method progression as
  the motor dataset, all driven by the control command — `Quad-Stick-NominalGreyBox`
  (no fit), `Quad-Stick-EquationError-LS`, `Quad-Stick-GreyBox-OEM` (equation-error
  init → 1 s-horizon output-error fit), `Quad-Stick-RidgeResidual` (OEM + a learned
  ridge residual on stick features). Its own leaderboard, 3D trajectory overlays,
  and flight-explorer free-run (control channels shown as Roll/Pitch/Throttle/Yaw).

**Finding — good predictor, non-physical parameters.** Because the Acro sticks
track the motion tightly, the command predicts the held-out flight *on par with
the motor RPM*: comparable validation chunk-NRMSE and a free-run that is
near-identical short-horizon (median horizontal error ~0.23 m at 0.5 s, ~0.75 m
at 1 s for both inputs; both diverge by ~2 s as the open-loop attitude
instability dominates). The catch is **identifiability, not accuracy**: the static
stick→force/moment map silently absorbs the closed-loop rate controller that sits
between stick and moment, so the fitted "inertias" are effective fitting
constants, not airframe physics — `Izz` comes out ~0.26 kg·m² (≈8× the physical
~0.034 of the motor fit), `Iyy` ~0.0026 (≈4× too small). The lesson: from a
pose-only output, a flexible enough input→force map reproduces the trajectory
regardless of whether the input is the physical actuation or the upstream command,
but only the physical-input (RPM) model recovers physically meaningful parameters.

## Reproduce

From the repository root, with the project venv:

```bash
# motor-RPM dataset (quad_mocap_6_12_26)
.venv/bin/python -m models.quadrotor6dof.comparison_suite
# control-input dataset (quad_mocap_6_12_26_stick)
.venv/bin/python -m models.quadrotor6dof.stick_comparison_suite
```

Each dataset is self-contained in its `data/<id>_{train,validation}.npz` (no ROS or
raw logs needed); both are rebuilt together from the raw logs by
`python -m dataset_tools.quad_mocap_6_12_26.segment` (one conversion, four NPZs).
The flight-explorer payloads are rebuilt with
`python -m models.quadrotor6dof.flight_explorer_export --variant {motor,stick}`.
To anchor absolute coefficients to a weighed mass, pass it explicitly, e.g.
`--mass 0.92`.

## Identifiability

From an `rpm^2` input and a pose-only output, the rigid-body trajectory is
**exactly invariant** under a joint rescaling of
`(mass, Ixx, Iyy, Izz, k_thrust, k_torque, lin_drag, tau_bx, tau_by, tau_bz)` by any common factor
(verified empirically: the residual is bit-for-bit unchanged across scale factors
0.7–1.6). Consequently:

- **Absolute `mass` and `k_thrust` (and the inertias / `k_torque`) are NOT
  separately identifiable from flight data alone.** They require an external
  scale anchor — the drone's **weighed mass**. Pass it with `--mass <kg>`; the
  reported `k_thrust`, inertias, and `k_torque` then scale linearly with that
  value. With the default `--mass 1.0` they are reported *conditional on a
  nominal 1 kg anchor*, not measured.
- **The truly identified quantities are the scale-invariant ratios**:
  `k_thrust/mass`, `arm*k_thrust/Ixx`, `arm*k_thrust/Iyy`, `k_torque/Izz`. These
  are independent of the mass anchor and are the meaningful deliverables together
  with the validation NRMSE.
- **Fit quality (validation NRMSE) is fully identified** and is the headline:
  it measures how well the identified dynamics predict the held-out flight, and
  is unaffected by the scale ambiguity.

`fit_quad_greybox` therefore holds `mass` fixed (standard practice in real quad
sysid) and identifies everything else by output error against that anchor.
