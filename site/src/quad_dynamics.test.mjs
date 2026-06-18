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
