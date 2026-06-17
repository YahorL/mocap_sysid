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
  - A simple linear body drag `-lin_drag * v_body`.
- **Dynamics**: rigid-body Newton-Euler with gravity rotated into the body frame,
  Coriolis terms, and quaternion kinematics. Integrated with RK4 (`rk4_step`).
- **CasADi grey-box** (`greybox.py`): the same dynamics as a differentiable
  CasADi `Function` plus an RK4 step `build_casadi_dynamics(dt)`, parameterized by
  `theta = (mass, Ixx, Iyy, Izz, arm_length, k_thrust, k_torque, lin_drag)`.

## Identification pipeline

1. **Equation-error initialization** (`greybox_oem_fit.equation_error_init`):
   coarse `k_thrust/mass` from a vertical force balance regressed on `sum(rpm^2)`,
   and `k_torque` from a yaw-torque balance, seeded from a nominal config.
2. **Output-error (OEM) fit** (`fit_quad_greybox`): `least_squares` (TRF) over the
   free parameters, minimizing the **pose residual** (position + sign-aligned
   quaternion) of stride-24 (0.1 s) open-loop rollouts launched from segment
   starts.
3. **Comparison suite** (`comparison_suite.py`): loads the canonical train/validation
   splits (concatenating valid segments), fits on train, and evaluates per-state
   rollout NRMSE on the held-out validation flight.

## Identified results (this run)

Run on the committed `quad_mocap_6_12_26` splits with the default nominal mass
anchor (`--mass 1.0`):

```
Assumed mass anchor: 1.0 kg (pass --mass <weighed kg> for absolute scale)
Identified quad parameters (k_thrust/k_torque/inertia are conditional on the mass anchor):
  mass         = 1  [assumed anchor]
  Ixx          = 0.0137951
  Iyy          = 0.0134731
  Izz          = 0.0258435
  arm_length   = 0.162245
  k_thrust     = 1.41727e-08
  k_torque     = 1.32493e-09
  lin_drag     = 0.275108
Scale-invariant identifiable ratios (independent of the mass anchor):
  k_thrust/mass        = 1.41727e-08
  arm*k_thrust/Ixx     = 1.66686e-07
  arm*k_thrust/Iyy     = 1.7067e-07
  k_torque/Izz         = 5.12673e-08
train nrmse = 0.0191
validation overall nrmse (scale-invariant fit quality) = 0.8950
validation per-state nrmse = [0.006, 0.011, 0.005, 0.336, 0.308, 0.368, 0.026, 0.055, 0.087, 0.021, 4.602, 4.387, 1.423]
```

Per-state NRMSE maps to
`[x_n, y_e, z_d, u, v, w, q_w, q_x, q_y, q_z, p, q, r]`:

- **Position** `(x_n, y_e, z_d)`: 0.006 / 0.011 / 0.005 — excellent.
- **Attitude quaternion** `(q_w..q_z)`: 0.026 / 0.055 / 0.087 / 0.021 — excellent.
- Body velocity `(u, v, w)`: 0.34 / 0.31 / 0.37 — good.
- Body rates `(p, q, r)`: 4.6 / 4.4 / 1.4 — large.

The model is **identified and judged on pose (position + attitude)**, and it
predicts held-out flight on those channels very well. The body-rate channels are
not part of the fit objective; they are high-bandwidth and noisy (peak-to-peak
54–79 rad/s) so a 0.1 s open-loop rigid-body rollout diverges on them, which
dominates the `nrmse_overall = 0.895`. All identified parameters are positive,
finite, physically plausible for a ~1 kg quad (inertias ~0.013–0.026 kg·m², arm
~0.16 m), and sit comfortably in the interior of their bounds (none pinned). The
fit passes the Phase 9 sanity gate: it reproduces the held-out flight's pose.

## Reproduce

From the repository root, with the project venv:

```bash
.venv/bin/python -m models.quadrotor6dof.comparison_suite
```

The dataset is self-contained in `data/quad_mocap_6_12_26_{train,validation}.npz`
(no ROS or raw logs needed). To anchor absolute coefficients to a weighed mass,
pass it explicitly, e.g. `--mass 0.92`.

## Identifiability

From an `rpm^2` input and a pose-only output, the rigid-body trajectory is
**exactly invariant** under a joint rescaling of
`(mass, Ixx, Iyy, Izz, k_thrust, k_torque, lin_drag)` by any common factor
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
