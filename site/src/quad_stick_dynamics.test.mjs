// site/src/quad_stick_dynamics.test.mjs
// Equivalence harness for the stick-input quad stepper, mirroring
// quad_dynamics.test.mjs. Generate the reference with the Python CasADi rk4:
//
//   .venv/bin/python - <<'PY'
//   import numpy as np, json
//   from models.quadrotor6dof import stick_greybox as sgb
//   dt = 1/240
//   theta = np.array([1.0,0.011,0.0103,0.034,22.0,1.3,-1.1,0.25,0.6,0.01,-0.02,0.03])
//   _dyn, rk4 = sgb.build_casadi_dynamics(dt)
//   import numpy as np; np.random.seed(7)
//   cases=[]
//   for _ in range(40):
//       x=np.zeros(13); x[0:6]=np.random.randn(6)*0.5
//       q=np.random.randn(4); q/=np.linalg.norm(q); x[6:10]=q
//       x[10:13]=np.random.randn(3)*0.3
//       pwm=1500+np.random.randn(4)*120; pwm[2]=1000+np.random.rand()*1000
//       cases.append({"x":x.tolist(),"pwm":pwm.tolist(),"x_next":np.asarray(rk4(x,pwm,theta)).flatten().tolist()})
//   json.dump({"dt":dt,"params":dict(zip(sgb.THETA_NAMES,theta.tolist())),
//              "param_names":list(sgb.THETA_NAMES),"cases":cases}, open("/tmp/quad_stick_ref.json","w"))
//   PY
//
// then: node site/src/quad_stick_dynamics.test.mjs
import { readFileSync } from "node:fs";
import { makeQuadStickStepper } from "./quad_dynamics.js";

const ref = JSON.parse(readFileSync("/tmp/quad_stick_ref.json", "utf8"));
const greybox = {
  parameter_names: ref.param_names,
  parameters: ref.param_names.map((k) => ref.params[k]),
  config: { gravity: 9.81 },
};
const step = makeQuadStickStepper(greybox, ref.dt);
let maxErr = 0;
for (const c of ref.cases) {
  const got = step(c.x, c.pwm);
  for (let i = 0; i < 13; i++) maxErr = Math.max(maxErr, Math.abs(got[i] - c.x_next[i]));
}
console.log("max abs error vs python:", maxErr);
if (!(maxErr < 1e-6)) { console.error("FAIL: JS stick dynamics diverge from python"); process.exit(1); }
console.log("PASS");
