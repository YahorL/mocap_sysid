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

// Learned ridge-residual correction added to the CONTINUOUS RHS, mirroring
// comparison_suite.RidgeResidual.predict: features = [rpm^2/1e8 (4), body vel
// (3), body rates (3)] standardized by (f-mu)/sd, prepended with a bias 1, then
// matmul with W (11x6). Returns the 6-vector [vdot(3), wdot(3)] correction.
export function quadResidualCorrection(x, rpm, residual) {
  const f = [
    (rpm[0] * rpm[0]) / 1e8, (rpm[1] * rpm[1]) / 1e8,
    (rpm[2] * rpm[2]) / 1e8, (rpm[3] * rpm[3]) / 1e8,
    x[3], x[4], x[5], x[10], x[11], x[12],
  ];
  const zb = [1];
  for (let i = 0; i < 10; i++) zb.push((f[i] - residual.mu[i]) / residual.sd[i]);
  const corr = new Array(6).fill(0);
  for (let r = 0; r < zb.length; r++) {
    const row = residual.W[r];
    for (let c = 0; c < 6; c++) corr[c] += zb[r] * row[c];
  }
  return corr;
}

// Continuous-time RHS. p = {mass,Ixx,Iyy,Izz,arm_length,k_thrust,k_torque,lin_drag,
//   tau_bx,tau_by,tau_bz,gravity}. tau_b* (constant body trim torque) default 0.
// residual (optional): a RidgeResidual spec {W,mu,sd}; when present its learned
// correction is added to the body-velocity (3,4,5) and body-rate (10,11,12)
// derivatives, matching make_predictor() in comparison_suite.py.
export function quadRhs(x, rpm, p, residual = null) {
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
  const tbx = p.tau_bx || 0, tby = p.tau_by || 0, tbz = p.tau_bz || 0;
  const ratesDot = [
    (tauX + tbx - (p.Izz - p.Iyy)*rates[1]*rates[2]) / p.Ixx,
    (tauY + tby - (p.Ixx - p.Izz)*rates[0]*rates[2]) / p.Iyy,
    (tauZ + tbz - (p.Iyy - p.Ixx)*rates[0]*rates[1]) / p.Izz,
  ];
  const [q0, q1, q2, q3] = quat;
  const [pp, qq, rr] = rates;
  const quatDot = [
    0.5*(-q1*pp - q2*qq - q3*rr),
    0.5*( q0*pp + q2*rr - q3*qq),
    0.5*( q0*qq - q1*rr + q3*pp),
    0.5*( q0*rr + q1*qq - q2*pp),
  ];
  const out = [...posDot, ...velDot, ...quatDot, ...ratesDot];
  if (residual) {
    const c = quadResidualCorrection(x, rpm, residual);
    out[3] += c[0]; out[4] += c[1]; out[5] += c[2];
    out[10] += c[3]; out[11] += c[4]; out[12] += c[5];
  }
  return out;
}

// --- Stick-input model (RCIN command instead of motor RPM) --------------------
// Mirrors models/quadrotor6dof/stick_greybox.build_casadi_dynamics: the four raw
// RCIN PWM channels (roll, pitch, throttle, yaw) are normalized and mapped by a
// linear control-effectiveness front-end to total thrust + body moments; the rest
// of the rigid body (rotation, gravity, drag, Coriolis, quaternion kinematics) is
// identical to quadRhs. p = {mass,Ixx,Iyy,Izz,k_thrust,k_roll,k_pitch,k_yaw,
//   lin_drag,tau_bx,tau_by,tau_bz,gravity}.
const STICK_CENTER = [1500.0, 1500.0, 1000.0, 1500.0];
const STICK_SCALE = [500.0, 500.0, 1000.0, 500.0];

// Learned ridge-residual correction for the stick model, mirroring
// stick_comparison_suite._stick_features / StickRidgeResidual.predict: features =
// [normalized sticks (4), body vel (3), body rates (3)] standardized by (f-mu)/sd,
// prepended with a bias 1, then matmul with W (11x6) -> 6-vector [vdot(3), wdot(3)].
export function quadStickResidualCorrection(x, pwm, residual) {
  const f = [
    (pwm[0] - STICK_CENTER[0]) / STICK_SCALE[0],
    (pwm[1] - STICK_CENTER[1]) / STICK_SCALE[1],
    (pwm[2] - STICK_CENTER[2]) / STICK_SCALE[2],
    (pwm[3] - STICK_CENTER[3]) / STICK_SCALE[3],
    x[3], x[4], x[5], x[10], x[11], x[12],
  ];
  const zb = [1];
  for (let i = 0; i < 10; i++) zb.push((f[i] - residual.mu[i]) / residual.sd[i]);
  const corr = new Array(6).fill(0);
  for (let r = 0; r < zb.length; r++) {
    const row = residual.W[r];
    for (let c = 0; c < 6; c++) corr[c] += zb[r] * row[c];
  }
  return corr;
}

export function quadStickRhs(x, pwm, p, residual = null) {
  const vel = [x[3], x[4], x[5]];
  const quat = normQuat([x[6], x[7], x[8], x[9]]);
  const rates = [x[10], x[11], x[12]];
  const ur = (pwm[0] - STICK_CENTER[0]) / STICK_SCALE[0];
  const up = (pwm[1] - STICK_CENTER[1]) / STICK_SCALE[1];
  const ut = (pwm[2] - STICK_CENTER[2]) / STICK_SCALE[2];
  const uy = (pwm[3] - STICK_CENTER[3]) / STICK_SCALE[3];
  const Ftot = p.k_thrust * ut;
  const Mx = p.k_roll * ur + (p.tau_bx || 0);
  const My = p.k_pitch * up + (p.tau_by || 0);
  const Mz = p.k_yaw * uy + (p.tau_bz || 0);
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
    (Mx - (p.Izz - p.Iyy)*rates[1]*rates[2]) / p.Ixx,
    (My - (p.Ixx - p.Izz)*rates[0]*rates[2]) / p.Iyy,
    (Mz - (p.Iyy - p.Ixx)*rates[0]*rates[1]) / p.Izz,
  ];
  const [q0, q1, q2, q3] = quat;
  const [pp, qq, rr] = rates;
  const quatDot = [
    0.5*(-q1*pp - q2*qq - q3*rr),
    0.5*( q0*pp + q2*rr - q3*qq),
    0.5*( q0*qq - q1*rr + q3*pp),
    0.5*( q0*rr + q1*qq - q2*pp),
  ];
  const out = [...posDot, ...velDot, ...quatDot, ...ratesDot];
  if (residual) {
    const c = quadStickResidualCorrection(x, pwm, residual);
    out[3] += c[0]; out[4] += c[1]; out[5] += c[2];
    out[10] += c[3]; out[11] += c[4]; out[12] += c[5];
  }
  return out;
}

// greybox = { parameter_names:[...], parameters:[...], config:{gravity} } with the
// stick THETA_NAMES. Input to the returned stepper is the RCIN PWM 4-vector.
// residual (optional): a StickRidgeResidual spec {W,mu,sd}; null keeps the plain
// stick RK4 byte-for-byte identical.
export function makeQuadStickStepper(greybox, dt, residual = null) {
  const p = {};
  greybox.parameter_names.forEach((name, i) => { p[name] = greybox.parameters[i]; });
  p.gravity = (greybox.config && greybox.config.gravity) || 9.81;
  return (x, pwm) => {
    const k1 = quadStickRhs(x, pwm, p, residual);
    const k2 = quadStickRhs(x.map((v, i) => v + 0.5*dt*k1[i]), pwm, p, residual);
    const k3 = quadStickRhs(x.map((v, i) => v + 0.5*dt*k2[i]), pwm, p, residual);
    const k4 = quadStickRhs(x.map((v, i) => v + dt*k3[i]), pwm, p, residual);
    const out = x.map((v, i) => v + (dt/6)*(k1[i] + 2*k2[i] + 2*k3[i] + k4[i]));
    const q = normQuat([out[6], out[7], out[8], out[9]]);
    out[6] = q[0]; out[7] = q[1]; out[8] = q[2]; out[9] = q[3];
    return out;
  };
}

// greybox = { parameter_names:[...], parameters:[...], config:{gravity} }
// residual (optional): a RidgeResidual spec {W,mu,sd}; null/undefined keeps the
// plain grey-box RK4 byte-for-byte identical to the pre-residual code path.
export function makeQuadGreyboxStepper(greybox, dt, residual = null) {
  const p = {};
  greybox.parameter_names.forEach((name, i) => { p[name] = greybox.parameters[i]; });
  p.gravity = (greybox.config && greybox.config.gravity) || 9.81;
  return (x, rpm) => {
    const k1 = quadRhs(x, rpm, p, residual);
    const k2 = quadRhs(x.map((v, i) => v + 0.5*dt*k1[i]), rpm, p, residual);
    const k3 = quadRhs(x.map((v, i) => v + 0.5*dt*k2[i]), rpm, p, residual);
    const k4 = quadRhs(x.map((v, i) => v + dt*k3[i]), rpm, p, residual);
    const out = x.map((v, i) => v + (dt/6)*(k1[i] + 2*k2[i] + 2*k3[i] + k4[i]));
    const q = normQuat([out[6], out[7], out[8], out[9]]);
    out[6] = q[0]; out[7] = q[1]; out[8] = q[2]; out[9] = q[3];
    return out;
  };
}
