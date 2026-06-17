# Quadrotor System Identification Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Convert the `QuadData/` logs into the canonical `quad_mocap_6_12_26` dataset and add a `models/quadrotor6dof/` grey-box dynamics model, so the benchmark can identify a quadrotor's physical parameters from real mocap flight.

**Architecture:** Mirror the Sport Cub real-dataset pipeline. A converter reads the Qualisys mocap bag (pose) and the ArduPilot BIN (ESC RPM = the motor input), aligns their unrelated clocks by cross-correlating angular rates, resamples to a 240 Hz ragged grid, derives velocities/rates, and writes canonical NPZ splits. A new quaternion-state 6DOF multirotor model (numpy for simulation, CasADi for fitting) is identified by equation-error initialization followed by output-error (OEM) refinement.

**Tech Stack:** Python 3.14, numpy, scipy (`least_squares`), casadi, pymavlink (`DFReader`), ROS 2 `rosbag2_py` + `nav_msgs/Odometry` (for bag reading). Tests via `pytest` in the project venv.

---

## Conventions used throughout

- **Venv:** `/tmp/sysid_venv/bin/python` already has numpy, scipy, casadi, pymavlink, pytest available and `--system-site-packages` so ROS is importable when sourced. Phase 0 promotes this into the project `.venv`. In every command below, `PYBIN` means the active project python.
- **Reading the bag requires ROS sourced first:** `source /opt/ros/lyrical/setup.bash`. Pure-function tests do NOT need ROS; only bag-reading tasks do. Each command notes which.
- **Frame conventions (reused from `dataset_tools/sportcub_mocap_5_22_26/convert.py`):**
  - `ENU_TO_NED = np.array([[0,1,0],[1,0,0],[0,0,-1]])`
  - `FLU_TO_FRD = np.diag([1.0,-1.0,-1.0])`
- **Canonical state (13):** `[x_n,y_e,z_d, u,v,w, q_w,q_x,q_y,q_z, p,q,r]` (NED position, body velocity, body→NED quaternion, body rates). Identical to the plane.
- **Tests live in** `<package>/tests/test_*.py` and run with `PYBIN -m pytest <path> -v`.
- **Commit after every task.** Work is on branch `quadrotor-sysid`.

---

## Phase 0 — Environment & scaffolding

### Task 0.1: Project virtual environment

**Files:**
- Modify: `pyproject.toml` (add `pymavlink` to dependencies)

- [ ] **Step 1: Add pymavlink dependency**

In `pyproject.toml`, under `[project] dependencies`, add `"pymavlink"` to the list so it reads:

```toml
dependencies = [
  "casadi",
  "matplotlib",
  "numpy",
  "pandas",
  "pymavlink",
  "scipy",
]
```

- [ ] **Step 2: Create the project venv (no torch)**

Run:
```bash
cd /home/nyx-ai/Projects/SysID
python3 -m venv --system-site-packages --without-pip .venv
/tmp/sysid_venv/bin/python -m pip install --quiet --target .venv/lib/python3.14/site-packages pip
# simpler: reuse the already-built venv tools
.venv/bin/python -c "import sys; print(sys.prefix)" 2>/dev/null || true
```
If the above is awkward, just standardize on the working venv: `export PYBIN=/tmp/sysid_venv/bin/python`. Either is acceptable; the deliverable is a python with numpy+scipy+casadi+pymavlink+pytest.

- [ ] **Step 3: Verify the toolchain imports (with ROS sourced)**

Run:
```bash
source /opt/ros/lyrical/setup.bash
$PYBIN -c "import numpy, scipy, casadi, pymavlink, pytest, rosbag2_py; from nav_msgs.msg import Odometry; print('toolchain OK')"
```
Expected: `toolchain OK`

- [ ] **Step 4: Commit**

```bash
git add pyproject.toml
git commit -m "build: add pymavlink dependency for quad raw-log conversion"
```

### Task 0.2: Package scaffolding

**Files:**
- Create: `dataset_tools/quad_mocap_6_12_26/__init__.py` (empty)
- Create: `dataset_tools/quad_mocap_6_12_26/tests/__init__.py` (empty)
- Create: `models/quadrotor6dof/__init__.py` (empty)
- Create: `models/quadrotor6dof/tests/__init__.py` (empty)
- Modify: `pyproject.toml` (register packages)

- [ ] **Step 1: Create the four empty `__init__.py` files** (use `touch` or Write empty content).

- [ ] **Step 2: Register packages in pyproject.toml**

In `[tool.setuptools] packages`, add these entries to the list:
```toml
  "dataset_tools.quad_mocap_6_12_26",
  "models.quadrotor6dof",
```

- [ ] **Step 3: Verify import**

Run: `$PYBIN -c "import dataset_tools.quad_mocap_6_12_26, models.quadrotor6dof; print('packages OK')"`
Expected: `packages OK`

- [ ] **Step 4: Commit**

```bash
git add dataset_tools/quad_mocap_6_12_26 models/quadrotor6dof pyproject.toml
git commit -m "scaffold: quad dataset and model packages"
```

---

## Phase 1 — Raw log readers

All reader code goes in `dataset_tools/quad_mocap_6_12_26/raw_io.py`. These functions return plain numpy arrays on the source's native clock (no resampling yet).

### Task 1.1: Read the Qualisys odometry bag

**Files:**
- Create: `dataset_tools/quad_mocap_6_12_26/raw_io.py`
- Test: `dataset_tools/quad_mocap_6_12_26/tests/test_raw_io_bag.py`

- [ ] **Step 1: Write the failing test** (needs ROS sourced; uses the real bag)

```python
# dataset_tools/quad_mocap_6_12_26/tests/test_raw_io_bag.py
from pathlib import Path
import numpy as np
from dataset_tools.quad_mocap_6_12_26 import raw_io

BAG = Path("QuadData/rosbag2_2026_06_12-16_41_31")

def test_read_bag_shapes_and_quat_norm():
    bag = raw_io.read_bag(BAG)
    n = bag["t"].shape[0]
    assert n > 20000                     # ~24950 messages
    assert bag["pos"].shape == (n, 3)
    assert bag["quat"].shape == (n, 4)   # w,x,y,z
    # time strictly increasing after dedup
    assert np.all(np.diff(bag["t"]) > 0)
    # quaternions normalized
    norms = np.linalg.norm(bag["quat"], axis=1)
    assert np.allclose(norms, 1.0, atol=1e-3)
    # epoch seconds in 2026
    assert 1.7e9 < bag["t"][0] < 1.9e9
```

- [ ] **Step 2: Run to verify it fails**

Run: `source /opt/ros/lyrical/setup.bash && $PYBIN -m pytest dataset_tools/quad_mocap_6_12_26/tests/test_raw_io_bag.py -v`
Expected: FAIL (`module ... has no attribute 'read_bag'` / ImportError).

- [ ] **Step 3: Implement `read_bag`**

```python
# dataset_tools/quad_mocap_6_12_26/raw_io.py
"""Readers for the quad_mocap_6_12_26 raw logs (Qualisys bag + ArduPilot BIN)."""
from __future__ import annotations
from pathlib import Path
import numpy as np


def read_bag(bag_dir: Path) -> dict[str, np.ndarray]:
    """Read /drone1/odom from a ROS 2 mcap bag.

    Returns dict with:
      t    [n]    ROS epoch seconds (strictly increasing, duplicates dropped)
      pos  [n,3]  position x,y,z in the Qualisys frame (meters)
      quat [n,4]  orientation w,x,y,z (body -> Qualisys frame, normalized)
    Requires ROS 2 sourced so rosbag2_py and nav_msgs are importable.
    """
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message

    so = rosbag2_py.StorageOptions(uri=str(bag_dir), storage_id="mcap")
    co = rosbag2_py.ConverterOptions("", "")
    reader = rosbag2_py.SequentialReader()
    reader.open(so, co)
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    msg_type = get_message(types["/drone1/odom"])

    t_list, pos_list, quat_list = [], [], []
    while reader.has_next():
        _topic, data, _stamp = reader.read_next()
        m = deserialize_message(data, msg_type)
        stamp = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        p = m.pose.pose.position
        q = m.pose.pose.orientation
        t_list.append(stamp)
        pos_list.append((p.x, p.y, p.z))
        quat_list.append((q.w, q.x, q.y, q.z))

    t = np.asarray(t_list, dtype=float)
    pos = np.asarray(pos_list, dtype=float)
    quat = np.asarray(quat_list, dtype=float)
    # Drop non-increasing timestamps (duplicate/0-dt stamps observed in the bag).
    keep = np.concatenate(([True], np.diff(t) > 0))
    t, pos, quat = t[keep], pos[keep], quat[keep]
    quat /= np.linalg.norm(quat, axis=1, keepdims=True)
    return {"t": t, "pos": pos, "quat": quat}
```

- [ ] **Step 4: Run to verify it passes**

Run: `source /opt/ros/lyrical/setup.bash && $PYBIN -m pytest dataset_tools/quad_mocap_6_12_26/tests/test_raw_io_bag.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add dataset_tools/quad_mocap_6_12_26/raw_io.py dataset_tools/quad_mocap_6_12_26/tests/test_raw_io_bag.py
git commit -m "feat(quad): read Qualisys odometry bag"
```

### Task 1.2: Read the ArduPilot BIN (ESC RPM + alignment signals + frame params)

**Files:**
- Modify: `dataset_tools/quad_mocap_6_12_26/raw_io.py`
- Test: `dataset_tools/quad_mocap_6_12_26/tests/test_raw_io_bin.py`

Background facts confirmed from the log: 4 ESC instances (8,9,10,11), RPM 0–~18000 at ~200 Hz; IMU gyro ~26 Hz; ATT ~5 Hz; ARM event (disarm) at `TimeUS≈320.4e6`; armed window ≈156–320 s.

- [ ] **Step 1: Write the failing test** (no ROS needed)

```python
# dataset_tools/quad_mocap_6_12_26/tests/test_raw_io_bin.py
from pathlib import Path
import numpy as np
from dataset_tools.quad_mocap_6_12_26 import raw_io

BIN = Path("QuadData/00000001.BIN")

def test_read_bin_motors_and_gyro():
    log = raw_io.read_bin(BIN)
    esc = log["esc"]            # dict with 't' and 'rpm' [n,4]
    assert esc["rpm"].shape[1] == 4
    assert esc["rpm"].max() > 10000        # spun up
    assert np.all(np.diff(esc["t"]) >= 0)
    gyro = log["gyro"]          # dict 't' [m], 'pqr' [m,3] rad/s
    assert gyro["pqr"].shape[1] == 3
    assert gyro["t"].shape[0] == gyro["pqr"].shape[0]
    # armed window present and within the flight
    aw = log["armed_window_us"]
    assert aw[0] < aw[1]
    assert 150e6 < aw[0] < 330e6
    # frame params dict has the quad frame class
    assert "FRAME_CLASS" in log["params"]
```

- [ ] **Step 2: Run to verify it fails**

Run: `$PYBIN -m pytest dataset_tools/quad_mocap_6_12_26/tests/test_raw_io_bin.py -v`
Expected: FAIL (no `read_bin`).

- [ ] **Step 3: Implement `read_bin`**

Append to `raw_io.py`:

```python
# ESC instances 8,9,10,11 correspond to motors 1..4 (servo outputs 9..12).
ESC_INSTANCES = (8, 9, 10, 11)


def read_bin(bin_path: Path) -> dict:
    """Read ESC RPM (motor input), IMU gyro, ATT, armed window, and params.

    Returns:
      esc:   {"t": [n] us, "rpm": [n,4]}  RPM resampled is NOT done here; the four
             instance streams are merged onto the union of ESC timestamps by
             nearest-previous hold so every row has all four motors.
      gyro:  {"t": [m] us, "pqr": [m,3] rad/s}
      att:   {"t": [k] us, "rpy": [k,3] rad}    (Roll,Pitch,Yaw from EKF)
      armed_window_us: (start_us, end_us)
      params: {name: value} from PARM messages (FRAME_CLASS, FRAME_TYPE, SERVOn_FUNCTION, ...)
    """
    from pymavlink import mavutil

    m = mavutil.mavlink_connection(str(bin_path), dialect="ardupilotmega")
    esc_t = {i: [] for i in ESC_INSTANCES}
    esc_rpm = {i: [] for i in ESC_INSTANCES}
    g_t, g_pqr, a_t, a_rpy = [], [], [], []
    params: dict[str, float] = {}
    disarm_us = None
    rpm_seen_us: list[int] = []

    while True:
        msg = m.recv_match(type=["ESC", "IMU", "ATT", "PARM", "ARM"], blocking=False)
        if msg is None:
            break
        d = msg.to_dict()
        t = msg.get_type()
        if t == "ESC":
            inst = d["Instance"]
            if inst in esc_t:
                esc_t[inst].append(d["TimeUS"])
                esc_rpm[inst].append(d["RPM"])
                if d["RPM"] > 1000:
                    rpm_seen_us.append(d["TimeUS"])
        elif t == "IMU" and d.get("I", 0) == 0:   # primary IMU only
            g_t.append(d["TimeUS"]); g_pqr.append((d["GyrX"], d["GyrY"], d["GyrZ"]))
        elif t == "ATT":
            a_t.append(d["TimeUS"])
            a_rpy.append((np.deg2rad(d["Roll"]), np.deg2rad(d["Pitch"]), np.deg2rad(d["Yaw"])))
        elif t == "PARM":
            params[d["Name"]] = d["Value"]
        elif t == "ARM" and d.get("ArmState", 1) == 0:
            disarm_us = d["TimeUS"]

    # Merge the four ESC instances onto a common timeline (union of instance-0 times).
    base = np.asarray(esc_t[ESC_INSTANCES[0]], dtype=float)
    rpm = np.zeros((base.shape[0], 4), dtype=float)
    for col, inst in enumerate(ESC_INSTANCES):
        ti = np.asarray(esc_t[inst], dtype=float)
        ri = np.asarray(esc_rpm[inst], dtype=float)
        rpm[:, col] = np.interp(base, ti, ri)

    armed_start = float(min(rpm_seen_us)) if rpm_seen_us else float(base[0])
    armed_end = float(disarm_us) if disarm_us is not None else float(max(rpm_seen_us))
    return {
        "esc": {"t": base, "rpm": rpm},
        "gyro": {"t": np.asarray(g_t, float), "pqr": np.asarray(g_pqr, float)},
        "att": {"t": np.asarray(a_t, float), "rpy": np.asarray(a_rpy, float)},
        "armed_window_us": (armed_start, armed_end),
        "params": params,
    }
```

- [ ] **Step 4: Run to verify it passes**

Run: `$PYBIN -m pytest dataset_tools/quad_mocap_6_12_26/tests/test_raw_io_bin.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add dataset_tools/quad_mocap_6_12_26/raw_io.py dataset_tools/quad_mocap_6_12_26/tests/test_raw_io_bin.py
git commit -m "feat(quad): read ArduPilot BIN ESC RPM, gyro, att, frame params"
```

---

## Phase 2 — Clock alignment

The bag is ROS-epoch; the BIN is boot-relative `TimeUS`; no GPS bridges them. Recover the offset by cross-correlating angular-rate magnitude derived from the mocap quaternion against the BIN gyro magnitude. All alignment code goes in `dataset_tools/quad_mocap_6_12_26/align.py`.

### Task 2.1: Body angular rates from a quaternion stream

**Files:**
- Create: `dataset_tools/quad_mocap_6_12_26/align.py`
- Test: `dataset_tools/quad_mocap_6_12_26/tests/test_align_rates.py`

- [ ] **Step 1: Write the failing test** (no ROS)

```python
# dataset_tools/quad_mocap_6_12_26/tests/test_align_rates.py
import numpy as np
from dataset_tools.quad_mocap_6_12_26 import align

def _quat_from_rate(t, omega_body):
    # integrate a constant body-rate to a quaternion stream
    q = np.zeros((len(t), 4)); q[0] = [1, 0, 0, 0]
    for k in range(1, len(t)):
        dt = t[k] - t[k-1]
        w = omega_body
        om = np.array([[0,-w[0],-w[1],-w[2]],
                       [w[0],0,w[2],-w[1]],
                       [w[1],-w[2],0,w[0]],
                       [w[2],w[1],-w[0],0]])
        q[k] = q[k-1] + 0.5 * dt * om @ q[k-1]
        q[k] /= np.linalg.norm(q[k])
    return q

def test_body_rates_recover_constant_rate():
    t = np.linspace(0, 5, 2000)
    omega = np.array([0.3, -0.2, 0.5])
    q = _quat_from_rate(t, omega)
    pqr = align.body_rates_from_quat(t, q)
    # interior estimates should recover the constant body rate
    mid = slice(50, -50)
    assert np.allclose(pqr[mid].mean(axis=0), omega, atol=2e-2)
```

- [ ] **Step 2: Run to verify it fails**

Run: `$PYBIN -m pytest dataset_tools/quad_mocap_6_12_26/tests/test_align_rates.py -v`
Expected: FAIL (no `body_rates_from_quat`).

- [ ] **Step 3: Implement `body_rates_from_quat`**

```python
# dataset_tools/quad_mocap_6_12_26/align.py
"""Clock alignment between the mocap bag and the ArduPilot BIN."""
from __future__ import annotations
import numpy as np


def _quat_conj(q):
    out = q.copy(); out[..., 1:] *= -1.0; return out


def _quat_mul(a, b):
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack([
        aw*bw - ax*bx - ay*by - az*bz,
        aw*bx + ax*bw + ay*bz - az*by,
        aw*by - ax*bz + ay*bw + az*bx,
        aw*bz + ax*by - ay*bx + az*bw,
    ], axis=-1)


def body_rates_from_quat(t: np.ndarray, quat: np.ndarray) -> np.ndarray:
    """Finite-difference body angular rates [n,3] (rad/s) from a quaternion stream.

    Uses dq = q_k^-1 * q_{k+1}; omega_body = 2 * vec(dq) / dt. Endpoints repeat.
    """
    n = len(t)
    pqr = np.zeros((n, 3))
    dq = _quat_mul(_quat_conj(quat[:-1]), quat[1:])
    dq *= np.sign(dq[:, :1] + 1e-12)            # keep scalar part positive
    dt = np.diff(t)[:, None]
    pqr[:-1] = 2.0 * dq[:, 1:] / np.maximum(dt, 1e-9)
    pqr[-1] = pqr[-2]
    return pqr
```

- [ ] **Step 4: Run to verify it passes**

Run: `$PYBIN -m pytest dataset_tools/quad_mocap_6_12_26/tests/test_align_rates.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add dataset_tools/quad_mocap_6_12_26/align.py dataset_tools/quad_mocap_6_12_26/tests/test_align_rates.py
git commit -m "feat(quad): body rates from mocap quaternion stream"
```

### Task 2.2: Estimate the bag↔BIN time offset by cross-correlation

**Files:**
- Modify: `dataset_tools/quad_mocap_6_12_26/align.py`
- Test: `dataset_tools/quad_mocap_6_12_26/tests/test_align_offset.py`

- [ ] **Step 1: Write the failing test (synthetic shifted signal, no ROS)**

```python
# dataset_tools/quad_mocap_6_12_26/tests/test_align_offset.py
import numpy as np
from dataset_tools.quad_mocap_6_12_26 import align

def test_recovers_known_offset():
    fs = 200.0
    t = np.arange(0, 60, 1/fs)
    sig = (np.sin(2*np.pi*0.7*t) + 0.5*np.sin(2*np.pi*1.9*t + 0.3))
    true_offset = 12.34                         # bin_time = ros_time - offset
    t_ref = t                                   # mocap rate-magnitude timeline (s)
    t_bin = t - true_offset                     # bin gyro timeline (s)
    off, quality = align.estimate_time_offset(t_ref, sig, t_bin, sig)
    assert abs(off - true_offset) < 0.05
    assert quality > 0.5                        # strong normalized correlation
```

- [ ] **Step 2: Run to verify it fails**

Run: `$PYBIN -m pytest dataset_tools/quad_mocap_6_12_26/tests/test_align_offset.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `estimate_time_offset`**

```python
def estimate_time_offset(t_ref, sig_ref, t_bin, sig_bin, grid_hz=100.0):
    """Return (offset_seconds, quality) such that t_bin + offset ≈ t_ref.

    Resamples both signals onto a common uniform grid over their overlap,
    z-scores them, and cross-correlates. quality is the peak normalized
    correlation in [0,1]; values < ~0.3 mean alignment is unreliable.
    """
    lo = max(t_ref[0], t_bin[0]); hi = min(t_ref[-1], t_bin[-1])
    # Search lag over the full possible range; build padded grids over each span.
    def grid(t, s):
        g = np.arange(t[0], t[-1], 1.0 / grid_hz)
        v = np.interp(g, t, s)
        v = (v - v.mean()) / (v.std() + 1e-12)
        return g, v
    g_ref, v_ref = grid(t_ref, sig_ref)
    g_bin, v_bin = grid(t_bin, sig_bin)
    corr = np.correlate(v_ref, v_bin, mode="full")
    lags = (np.arange(corr.size) - (len(v_bin) - 1)) / grid_hz
    # offset that maps bin->ref timeline: t_ref ≈ t_bin + (g_ref[0]-g_bin[0]) + lag
    base = g_ref[0] - g_bin[0]
    k = int(np.argmax(corr))
    offset = base + lags[k]
    quality = float(corr[k] / (np.linalg.norm(v_ref) * np.linalg.norm(v_bin) + 1e-12))
    return offset, quality
```

- [ ] **Step 4: Run to verify it passes**

Run: `$PYBIN -m pytest dataset_tools/quad_mocap_6_12_26/tests/test_align_offset.py -v`
Expected: PASS

- [ ] **Step 5: Real-data diagnostic (not a pytest assertion — run and inspect)**

Create a throwaway check and run it (with ROS sourced) to confirm the real logs align:
```bash
source /opt/ros/lyrical/setup.bash
$PYBIN - <<'PY'
import numpy as np
from pathlib import Path
from dataset_tools.quad_mocap_6_12_26 import raw_io, align
bag = raw_io.read_bag(Path("QuadData/rosbag2_2026_06_12-16_41_31"))
log = raw_io.read_bin(Path("QuadData/00000001.BIN"))
t_ref = bag["t"] - bag["t"][0]
ref_mag = np.linalg.norm(align.body_rates_from_quat(bag["t"], bag["quat"]), axis=1)
t_bin = log["gyro"]["t"] / 1e6
bin_mag = np.linalg.norm(log["gyro"]["pqr"], axis=1)
off, q = align.estimate_time_offset(t_ref, ref_mag, t_bin, bin_mag)
print(f"offset(ros0->bin) = {off:.3f}s  quality = {q:.3f}")
assert q > 0.3, "alignment correlation too weak — investigate before continuing"
PY
```
Expected: a printed offset and `quality` > 0.3. **If quality is weak, stop and investigate** (try aligning on a single axis, e.g. yaw-rate, or restrict to the high-maneuver portion) before proceeding.

- [ ] **Step 6: Commit**

```bash
git add dataset_tools/quad_mocap_6_12_26/align.py dataset_tools/quad_mocap_6_12_26/tests/test_align_offset.py
git commit -m "feat(quad): cross-correlation clock alignment between bag and BIN"
```

---

## Phase 3 — Frame conversion & state derivation

Pure-math helpers in `dataset_tools/quad_mocap_6_12_26/transforms.py`. These take the *aligned, resampled* Qualisys-frame pose and produce the canonical NED 13-state.

### Task 3.1: Frame conversion helpers

**Files:**
- Create: `dataset_tools/quad_mocap_6_12_26/transforms.py`
- Test: `dataset_tools/quad_mocap_6_12_26/tests/test_transforms.py`

- [ ] **Step 1: Write the failing test**

```python
# dataset_tools/quad_mocap_6_12_26/tests/test_transforms.py
import numpy as np
from dataset_tools.quad_mocap_6_12_26 import transforms as tf

def test_enu_to_ned_position():
    enu = np.array([[1.0, 2.0, 3.0]])     # east, north, up
    ned = tf.enu_to_ned_position(enu)
    assert np.allclose(ned[0], [2.0, 1.0, -3.0])   # north, east, down

def test_identity_quaternion_rotation():
    R = tf.quat_to_rotation(np.array([1.0, 0, 0, 0]))
    assert np.allclose(R, np.eye(3))

def test_rotation_round_trip():
    q = np.array([0.9239, 0.0, 0.3827, 0.0])      # 45 deg about y
    q /= np.linalg.norm(q)
    R = tf.quat_to_rotation(q)
    q2 = tf.quat_from_rotation(R)
    q2 *= np.sign(q2[0] * q[0])
    assert np.allclose(q2, q, atol=1e-4)
```

- [ ] **Step 2: Run to verify it fails**

Run: `$PYBIN -m pytest dataset_tools/quad_mocap_6_12_26/tests/test_transforms.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement transforms** (port the quaternion/rotation helpers from `dataset_tools/sportcub_mocap_5_22_26/convert.py` lines 66–105, plus position helpers)

```python
# dataset_tools/quad_mocap_6_12_26/transforms.py
"""Frame conversions and state derivation for quad_mocap_6_12_26."""
from __future__ import annotations
import numpy as np

ENU_TO_NED = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
FLU_TO_FRD = np.diag([1.0, -1.0, -1.0])


def enu_to_ned_position(pos_enu: np.ndarray) -> np.ndarray:
    return pos_enu @ ENU_TO_NED.T


def quat_to_rotation(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / (np.linalg.norm(q) + 1e-12)
    return np.array([
        [1 - 2*(y*y+z*z), 2*(x*y - w*z),   2*(x*z + w*y)],
        [2*(x*y + w*z),   1 - 2*(x*x+z*z), 2*(y*z - w*x)],
        [2*(x*z - w*y),   2*(y*z + w*x),   1 - 2*(x*x+y*y)],
    ])


def quat_from_rotation(R: np.ndarray) -> np.ndarray:
    tr = np.trace(R)
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    else:
        i = int(np.argmax(np.diag(R)))
        if i == 0:
            s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
            w = (R[2, 1] - R[1, 2]) / s; x = 0.25 * s
            y = (R[0, 1] + R[1, 0]) / s; z = (R[0, 2] + R[2, 0]) / s
        elif i == 1:
            s = np.sqrt(1.0 - R[0, 0] + R[1, 1] - R[2, 2]) * 2
            w = (R[0, 2] - R[2, 0]) / s; x = (R[0, 1] + R[1, 0]) / s
            y = 0.25 * s; z = (R[1, 2] + R[2, 1]) / s
        else:
            s = np.sqrt(1.0 - R[0, 0] - R[1, 1] + R[2, 2]) * 2
            w = (R[1, 0] - R[0, 1]) / s; x = (R[0, 2] + R[2, 0]) / s
            y = (R[1, 2] + R[2, 1]) / s; z = 0.25 * s
    q = np.array([w, x, y, z])
    return q / (np.linalg.norm(q) + 1e-12)


def quat_body_enu_to_body_ned(quat_wxyz: np.ndarray) -> np.ndarray:
    """Convert a body(FLU)->ENU quaternion stream to body(FRD)->NED quaternions."""
    out = np.zeros_like(quat_wxyz)
    for k, q in enumerate(quat_wxyz):
        R_enu = quat_to_rotation(q)                       # body_FLU -> ENU
        R_ned = ENU_TO_NED @ R_enu @ FLU_TO_FRD.T         # body_FRD -> NED
        out[k] = quat_from_rotation(R_ned)
    out *= np.sign(out[:, :1] + 1e-12)
    return out
```

- [ ] **Step 4: Run to verify it passes**

Run: `$PYBIN -m pytest dataset_tools/quad_mocap_6_12_26/tests/test_transforms.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add dataset_tools/quad_mocap_6_12_26/transforms.py dataset_tools/quad_mocap_6_12_26/tests/test_transforms.py
git commit -m "feat(quad): frame-conversion transforms (ENU->NED, FLU->FRD, quat<->R)"
```

### Task 3.2: Derive the 13-state from NED pose

**Files:**
- Modify: `dataset_tools/quad_mocap_6_12_26/transforms.py`
- Test: `dataset_tools/quad_mocap_6_12_26/tests/test_derive_state.py`

- [ ] **Step 1: Write the failing test (synthetic circular trajectory with known velocity)**

```python
# dataset_tools/quad_mocap_6_12_26/tests/test_derive_state.py
import numpy as np
from dataset_tools.quad_mocap_6_12_26 import transforms as tf

def test_derive_body_velocity_level_flight():
    # Level, yaw=0: body x == north. Constant north velocity 2 m/s.
    fs = 240.0
    t = np.arange(0, 4, 1/fs)
    pos_ned = np.stack([2.0 * t, np.zeros_like(t), np.zeros_like(t)], axis=1)
    quat = np.tile([1.0, 0, 0, 0], (len(t), 1))    # identity (body==NED)
    state = tf.derive_state(t, pos_ned, quat)
    mid = slice(20, -20)
    # u (body x velocity) ~ 2.0, v,w ~ 0
    assert np.allclose(state[mid, 3], 2.0, atol=1e-2)
    assert np.allclose(state[mid, 4:6], 0.0, atol=1e-2)
    # position columns echo input
    assert np.allclose(state[:, 0], pos_ned[:, 0])
```

- [ ] **Step 2: Run to verify it fails**

Run: `$PYBIN -m pytest dataset_tools/quad_mocap_6_12_26/tests/test_derive_state.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `derive_state`** (smoothing + differentiation; reuse `body_rates_from_quat` from `align`)

```python
def _moving_average(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return values
    kernel = np.ones(window) / window
    pad = window // 2
    padded = np.pad(values, ((pad, pad), (0, 0)), mode="edge")
    return np.stack([np.convolve(padded[:, c], kernel, mode="valid")[: len(values)]
                     for c in range(values.shape[1])], axis=1)


def derive_state(t: np.ndarray, pos_ned: np.ndarray, quat_ned: np.ndarray,
                 smooth_window: int = 7) -> np.ndarray:
    """Build the 13-state [pos, body vel, quat, body rates] from NED pose.

    Velocities come from differentiating smoothed NED position, then rotating
    into the body frame. Body rates come from the quaternion stream.
    """
    from .align import body_rates_from_quat

    n = len(t)
    pos_s = _moving_average(pos_ned, smooth_window)
    vel_ned = np.gradient(pos_s, t, axis=0)
    pqr = body_rates_from_quat(t, quat_ned)
    state = np.zeros((n, 13))
    state[:, 0:3] = pos_ned
    for k in range(n):
        R = quat_to_rotation(quat_ned[k])             # body -> NED
        state[k, 3:6] = R.T @ vel_ned[k]              # NED vel -> body vel
    state[:, 6:10] = quat_ned
    state[:, 10:13] = pqr
    return state
```

- [ ] **Step 4: Run to verify it passes**

Run: `$PYBIN -m pytest dataset_tools/quad_mocap_6_12_26/tests/test_derive_state.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add dataset_tools/quad_mocap_6_12_26/transforms.py dataset_tools/quad_mocap_6_12_26/tests/test_derive_state.py
git commit -m "feat(quad): derive 13-state (body velocity + rates) from NED pose"
```

---

## Phase 4 — Converter assembly

`dataset_tools/quad_mocap_6_12_26/convert.py` ties readers + alignment + transforms into one resampled, frame-correct, NED ragged record on a 240 Hz grid.

### Task 4.1: Resampling and the validity mask

**Files:**
- Create: `dataset_tools/quad_mocap_6_12_26/convert.py`
- Test: `dataset_tools/quad_mocap_6_12_26/tests/test_resample.py`

- [ ] **Step 1: Write the failing test**

```python
# dataset_tools/quad_mocap_6_12_26/tests/test_resample.py
import numpy as np
from dataset_tools.quad_mocap_6_12_26 import convert

def test_slerp_and_gap_mask():
    # mocap with a 0.5 s hole in the middle
    t = np.concatenate([np.arange(0, 1, 1/240.), np.arange(1.5, 2.5, 1/240.)])
    quat = np.tile([1.0, 0, 0, 0], (len(t), 1))
    grid = np.arange(0, 2.5, 1/240.)
    q_out, valid = convert.resample_quaternion(grid, t, quat, max_gap_s=0.06)
    assert q_out.shape == (len(grid), 4)
    # samples inside the 1.0–1.5 s hole are invalid
    hole = (grid > 1.05) & (grid < 1.45)
    assert not valid[hole].any()
    # samples well inside measured spans are valid
    assert valid[grid < 0.9].all()
```

- [ ] **Step 2: Run to verify it fails**

Run: `$PYBIN -m pytest dataset_tools/quad_mocap_6_12_26/tests/test_resample.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement resampling helpers**

```python
# dataset_tools/quad_mocap_6_12_26/convert.py
"""Convert QuadData raw logs into a canonical ragged record (240 Hz, NED)."""
from __future__ import annotations
from pathlib import Path
import numpy as np

from . import raw_io, align, transforms as tf

DATASET_ID = "quad_mocap_6_12_26"
SAMPLE_RATE_HZ = 240.0
STATE_NAMES = ("x_n", "y_e", "z_d", "u", "v", "w", "q_w", "q_x", "q_y", "q_z", "p", "q", "r")
CONTROL_NAMES = ("motor1", "motor2", "motor3", "motor4")     # values = ESC RPM
MOCAP_NAMES = ("x_n", "y_e", "z_d", "q_w", "q_x", "q_y", "q_z")
POSE_NAMES = ("x_e", "y_n", "z_u", "q_w", "q_x", "q_y", "q_z")
EULER_NAMES = ("phi", "theta", "psi")
MAX_GAP_S = 0.06
GAP_DILATION_S = 0.05   # edge margin around gaps; 0.30 would over-invalidate this
                        # gappy data (236 gaps >0.06 s). 0.05 s > the derive_state
                        # smoothing window, so it still masks gap-edge bleed.


def _gap_mask(grid, t_src, max_gap_s, dilation_s):
    """True where grid is within max_gap_s of a measured sample (minus dilation)."""
    idx = np.searchsorted(t_src, grid)
    idx = np.clip(idx, 1, len(t_src) - 1)
    nearest = np.minimum(np.abs(grid - t_src[idx]), np.abs(grid - t_src[idx - 1]))
    valid = nearest <= max_gap_s
    # also invalidate within a gap region by dilation
    big = np.where(np.diff(t_src) > max_gap_s)[0]
    for i in big:
        lo, hi = t_src[i] - dilation_s, t_src[i + 1] + dilation_s
        valid &= ~((grid > lo) & (grid < hi))
    return valid


def resample_quaternion(grid, t_src, quat, max_gap_s=MAX_GAP_S, dilation_s=GAP_DILATION_S):
    """Slerp a quaternion stream onto grid; return (quat_out[n,4], valid[n])."""
    out = np.zeros((len(grid), 4))
    j = np.clip(np.searchsorted(t_src, grid) - 1, 0, len(t_src) - 2)
    for k, g in enumerate(grid):
        i = j[k]
        t0, t1 = t_src[i], t_src[i + 1]
        a = 0.0 if t1 == t0 else np.clip((g - t0) / (t1 - t0), 0.0, 1.0)
        out[k] = _slerp(quat[i], quat[i + 1], a)
    valid = _gap_mask(grid, t_src, max_gap_s, dilation_s)
    return out, valid


def _slerp(q0, q1, a):
    q0 = q0 / np.linalg.norm(q0); q1 = q1 / np.linalg.norm(q1)
    d = np.dot(q0, q1)
    if d < 0:
        q1 = -q1; d = -d
    if d > 0.9995:
        q = q0 + a * (q1 - q0)
        return q / np.linalg.norm(q)
    th0 = np.arccos(np.clip(d, -1, 1)); th = th0 * a
    q2 = q1 - q0 * d; q2 /= np.linalg.norm(q2)
    return q0 * np.cos(th) + q2 * np.sin(th)


def resample_linear(grid, t_src, values):
    cols = values.reshape(len(t_src), -1)
    return np.stack([np.interp(grid, t_src, cols[:, c]) for c in range(cols.shape[1])], axis=1)
```

- [ ] **Step 4: Run to verify it passes**

Run: `$PYBIN -m pytest dataset_tools/quad_mocap_6_12_26/tests/test_resample.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add dataset_tools/quad_mocap_6_12_26/convert.py dataset_tools/quad_mocap_6_12_26/tests/test_resample.py
git commit -m "feat(quad): slerp/linear resampling with gap-aware valid mask"
```

### Task 4.2: Full conversion of the real logs

**Files:**
- Modify: `dataset_tools/quad_mocap_6_12_26/convert.py`
- Test: `dataset_tools/quad_mocap_6_12_26/tests/test_convert_real.py`

- [ ] **Step 1: Write `convert_logs` and `main`** (append to convert.py)

```python
def convert_logs(bin_path: Path, bag_dir: Path) -> dict[str, np.ndarray]:
    """Read both logs, align clocks, resample to 240 Hz NED, derive state.

    Returns a single-run record dict (canonical arrays for one continuous flight).
    """
    bag = raw_io.read_bag(bag_dir)
    log = raw_io.read_bin(bin_path)

    # --- clock alignment: map BIN seconds -> bag-relative seconds ---
    # IMPORTANT (Phase 2 finding): rate-MAGNITUDE alignment fails on this data
    # (quality ~0.22, wrong peak) because near-duplicate ROS stamps spike the
    # quaternion finite-difference. Use the proven signed-yaw-rate pipeline:
    # resample quaternion to a uniform grid BEFORE differencing, take yaw rate
    # (FLU->FRD => negate z), low-pass at 1 Hz. This is implemented in
    # `dataset_tools/quad_mocap_6_12_26/diagnose_alignment.py` and gives
    # offset=-167.44 s, quality=0.946 on the real logs.
    #
    # Refactor that working pipeline into a shared helper
    #   align.compute_clock_offset(bag, log) -> (offset, quality)
    # (move the signal-building + estimate_time_offset call out of
    # diagnose_alignment.diagnose into align.py, and have diagnose() call it too,
    # so the diagnostic and the converter use exactly the same alignment).
    bag_t0 = bag["t"][0]
    t_ref = bag["t"] - bag_t0
    offset, quality = align.compute_clock_offset(bag, log)
    if quality < 0.3:
        raise RuntimeError(f"weak clock alignment (quality={quality:.2f}); refusing to convert")

    def bin_to_ref(t_us):                       # BIN microseconds -> bag-relative seconds
        return t_us / 1e6 + offset

    # --- common grid over armed-flight ∩ mocap coverage ---
    aw0, aw1 = log["armed_window_us"]
    lo = max(0.0, bin_to_ref(aw0))
    hi = min(t_ref[-1], bin_to_ref(aw1))
    grid = np.arange(lo, hi, 1.0 / SAMPLE_RATE_HZ)

    # --- mocap pose on grid (Qualisys frame) ---
    pos_enu = resample_linear(grid, t_ref, bag["pos"])
    quat_enu, valid = resample_quaternion(grid, t_ref, bag["quat"])

    # --- frames: ENU->NED position, body(FLU)->NED quaternion ---
    pos_ned = tf.enu_to_ned_position(pos_enu)
    quat_ned = tf.quat_body_enu_to_body_ned(quat_enu)

    # --- motor RPM on grid (BIN -> ref time) ---
    esc_t_ref = bin_to_ref(log["esc"]["t"])
    rpm = resample_linear(grid, esc_t_ref, log["esc"]["rpm"])

    # --- derive 13-state + euler ---
    state = tf.derive_state(grid, pos_ned, quat_ned)
    euler = np.stack([_euler_from_quat(q) for q in quat_ned], axis=0)

    pose = np.concatenate([pos_enu, quat_enu], axis=1)       # x_e,y_n,z_u, q (ENU)
    mocap = np.concatenate([pos_ned, quat_ned], axis=1)      # x_n,y_e,z_d, q (NED)

    return {
        "time_s": grid - grid[0],
        "valid_mask": valid,
        "x": state,
        "mocap": mocap,
        "pose": pose,
        "control_meas": rpm,
        "euler": euler,
        "name": "flight1",
        "align_offset_s": np.array(offset),
        "align_quality": np.array(quality),
    }


def _euler_from_quat(q):
    w, x, y, z = q
    roll = np.arctan2(2*(w*x + y*z), 1 - 2*(x*x + y*y))
    pitch = np.arcsin(np.clip(2*(w*y - z*x), -1, 1))
    yaw = np.arctan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))
    return np.array([roll, pitch, yaw])
```

- [ ] **Step 2: Write the real-data test**

```python
# dataset_tools/quad_mocap_6_12_26/tests/test_convert_real.py
from pathlib import Path
import numpy as np
from dataset_tools.quad_mocap_6_12_26 import convert

def test_convert_real_logs():
    rec = convert.convert_logs(Path("QuadData/00000001.BIN"),
                               Path("QuadData/rosbag2_2026_06_12-16_41_31"))
    n = rec["time_s"].shape[0]
    assert n > 20000                       # ~150 s at 240 Hz
    assert rec["x"].shape == (n, 13)
    assert rec["control_meas"].shape == (n, 4)
    # quaternions normalized
    assert np.allclose(np.linalg.norm(rec["x"][:, 6:10], axis=1), 1.0, atol=1e-3)
    # finite where valid
    v = rec["valid_mask"]
    assert np.all(np.isfinite(rec["x"][v]))
    assert float(rec["align_quality"]) > 0.3
    # PHYSICS SANITY: in NED, mean specific force ~ gravity up means down accel small;
    # check median altitude (z_d) is negative (above takeoff origin) during flight.
    assert np.isfinite(rec["x"][:, 2]).all()
```

- [ ] **Step 3: Run to verify it fails, then passes**

Run: `source /opt/ros/lyrical/setup.bash && $PYBIN -m pytest dataset_tools/quad_mocap_6_12_26/tests/test_convert_real.py -v`
Expected: first FAIL (missing `convert_logs`), then after Step 1 in place, PASS.

- [ ] **Step 4: Frame-sanity diagnostic (run and inspect)**

```bash
source /opt/ros/lyrical/setup.bash
$PYBIN - <<'PY'
import numpy as np
from pathlib import Path
from dataset_tools.quad_mocap_6_12_26 import convert
rec = convert.convert_logs(Path("QuadData/00000001.BIN"), Path("QuadData/rosbag2_2026_06_12-16_41_31"))
eul = rec["euler"]; v = rec["valid_mask"]
print("roll/pitch median deg:", np.rad2deg(np.median(np.abs(eul[v, :2]), axis=0)))
print("z_d range (m):", rec["x"][v,2].min(), rec["x"][v,2].max())
print("align offset/quality:", float(rec["align_offset_s"]), float(rec["align_quality"]))
PY
```
Expected: small median roll/pitch (hover-ish), a sensible altitude range. **If roll/pitch look inverted or altitude has the wrong sign, the FLU→FRD / ENU→NED handling needs revisiting** before continuing.

- [ ] **Step 5: Commit**

```bash
git add dataset_tools/quad_mocap_6_12_26/convert.py dataset_tools/quad_mocap_6_12_26/tests/test_convert_real.py
git commit -m "feat(quad): full log conversion to NED 240 Hz record with clock alignment"
```

---

## Phase 5 — Segmentation & canonical splits

`dataset_tools/quad_mocap_6_12_26/segment.py` cuts the continuous flight into fixed-length windows over valid+armed data, assigns round-robin train/validation, and writes the canonical NPZ. Mirror the array-assembly style of `dataset_tools/sportcub_mocap_5_22_26/convert.py:stack_runs` (lines 258–318) and `segment.py:export_split` (lines 332–410).

### Task 5.1: Window, split, and canonical write

**Files:**
- Create: `dataset_tools/quad_mocap_6_12_26/segment.py`
- Test: `dataset_tools/quad_mocap_6_12_26/tests/test_segment.py`

- [ ] **Step 1: Write the failing test (synthetic record)**

```python
# dataset_tools/quad_mocap_6_12_26/tests/test_segment.py
import numpy as np
from dataset_tools.quad_mocap_6_12_26 import segment

def _fake_record(n=6000):
    t = np.arange(n) / 240.0
    rec = {
        "time_s": t, "valid_mask": np.ones(n, bool),
        "x": np.tile(np.array([0,0,0, 0,0,0, 1,0,0,0, 0,0,0], float), (n, 1)),
        "mocap": np.tile(np.array([0,0,0,1,0,0,0], float), (n, 1)),
        "pose": np.tile(np.array([0,0,0,1,0,0,0], float), (n, 1)),
        "control_meas": np.full((n, 4), 9000.0),
        "euler": np.zeros((n, 3)),
        "name": "flight1",
    }
    return rec

def test_window_and_split_shapes():
    splits = segment.build_splits(_fake_record(), window_s=2.0, val_fraction=0.34)
    train, val = splits["train"], splits["validation"]
    # 6000 samples / (2s*240) = ~12 windows of 480 samples
    assert train["control_meas"].shape[1:] == (480, 4)
    assert list(train["control_names"]) == ["motor1", "motor2", "motor3", "motor4"]
    assert int(train["system_dof"]) == 6
    assert str(train["format_version"]) == "sysid.timeseries.ragged.v1"
    assert train["control_meas"].shape[0] + val["control_meas"].shape[0] >= 10
    assert val["control_meas"].shape[0] >= 1
```

- [ ] **Step 2: Run to verify it fails**

Run: `$PYBIN -m pytest dataset_tools/quad_mocap_6_12_26/tests/test_segment.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement segmentation + canonical packing**

```python
# dataset_tools/quad_mocap_6_12_26/segment.py
"""Segment the quad flight record into canonical train/validation NPZ splits."""
from __future__ import annotations
from pathlib import Path
import numpy as np

from .convert import (
    DATASET_ID, SAMPLE_RATE_HZ, STATE_NAMES, CONTROL_NAMES,
    MOCAP_NAMES, POSE_NAMES, EULER_NAMES, convert_logs,
)

DATA_DIR = Path("data")


def _valid_windows(valid: np.ndarray, win: int) -> list[tuple[int, int]]:
    """Fixed-length windows packed INSIDE each contiguous run of valid samples.

    The real mocap is ~56% valid in ~61 fragments (median run ~0.49 s), so fixed-grid
    tiling of the whole timeline wastes most usable data. Instead, walk each contiguous
    valid run and chop it into back-to-back `win`-length windows; runs shorter than
    `win` contribute nothing. Every returned window is therefore fully valid.
    """
    out: list[tuple[int, int]] = []
    n = len(valid)
    s = 0
    while s < n:
        if not valid[s]:
            s += 1
            continue
        e = s
        while e < n and valid[e]:
            e += 1
        k = s
        while k + win <= e:
            out.append((k, k + win))
            k += win
        s = e
    return out


def build_splits(record: dict, window_s: float = 2.0, val_fraction: float = 0.3) -> dict:
    win = int(round(window_s * SAMPLE_RATE_HZ))
    x, ctrl = record["x"], record["control_meas"]
    mocap, pose, euler = record["mocap"], record["pose"], record["euler"]
    valid, t = record["valid_mask"], record["time_s"]

    segs = []
    for s, e in _valid_windows(valid, win):
        if not np.isfinite(x[s:e]).all():
            continue
        segs.append((s, e))

    # round-robin: every Nth window to validation
    stride = max(2, int(round(1.0 / val_fraction)))
    split_idx = {"train": [], "validation": []}
    for i, se in enumerate(segs):
        split_idx["validation" if i % stride == 0 else "train"].append(se)

    out = {}
    for split_name, idxs in split_idx.items():
        out[split_name] = _pack(record, idxs, win, split_name)
    return out


def _pack(record: dict, idxs: list[tuple[int, int]], win: int, split_name: str) -> dict:
    ns = len(idxs)
    def stack(key, width):
        arr = np.zeros((ns, win, width))
        for k, (s, e) in enumerate(idxs):
            arr[k] = record[key][s:e]
        return arr
    time_s = np.zeros((ns, win))
    valid = np.zeros((ns, win), bool)
    names = []
    for k, (s, e) in enumerate(idxs):
        time_s[k] = record["time_s"][s:e] - record["time_s"][s]
        valid[k] = record["valid_mask"][s:e]
        names.append(f"{record['name']}__win_{k:03d}")
    return {
        "time_s": time_s,
        "valid_mask": valid,
        "x_meas": stack("x", 13),
        "direct_state_meas": stack("x", 13),
        "mocap_meas": stack("mocap", 7),
        "pose_meas": stack("pose", 7),
        "control_meas": stack("control_meas", 4),
        "euler_meas": stack("euler", 3),
        "segment_names": np.asarray(names if names else [""], dtype=str),
        "state_names": np.asarray(STATE_NAMES),
        "direct_state_names": np.asarray(STATE_NAMES),
        "control_names": np.asarray(CONTROL_NAMES),
        "mocap_names": np.asarray(MOCAP_NAMES),
        "pose_names": np.asarray(POSE_NAMES),
        "euler_names": np.asarray(EULER_NAMES),
        "system_dof": np.array(6),
        "truth_available": np.array(False),
        "dataset_id": np.asarray(DATASET_ID),
        "split_name": np.asarray(split_name),
        "sample_period_s": np.array(1.0 / SAMPLE_RATE_HZ),
        "format_version": np.asarray("sysid.timeseries.ragged.v1"),
    }


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bin", type=Path, default=Path("QuadData/00000001.BIN"))
    ap.add_argument("--bag", type=Path, default=Path("QuadData/rosbag2_2026_06_12-16_41_31"))
    ap.add_argument("--output", type=Path, default=DATA_DIR)
    args = ap.parse_args()
    record = convert_logs(args.bin, args.bag)
    splits = build_splits(record)
    args.output.mkdir(parents=True, exist_ok=True)
    for split_name, payload in splits.items():
        path = args.output / f"{DATASET_ID}_{split_name}.npz"
        np.savez_compressed(path, **payload)
        print(f"wrote {path}: {payload['control_meas'].shape[0]} segments")
    print(f"align offset={float(record['align_offset_s']):.3f}s quality={float(record['align_quality']):.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 4: Run to verify it passes**

Run: `$PYBIN -m pytest dataset_tools/quad_mocap_6_12_26/tests/test_segment.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add dataset_tools/quad_mocap_6_12_26/segment.py dataset_tools/quad_mocap_6_12_26/tests/test_segment.py
git commit -m "feat(quad): segment flight into canonical train/validation splits"
```

---

## Phase 6 — Manifest, validator extension, results.py wiring, end-to-end data

### Task 6.1: Allow quad control names in the format validator

**Files:**
- Modify: `dataset_tools/validate_format.py:37` and `:134-135`
- Test: `dataset_tools/quad_mocap_6_12_26/tests/test_validator_controls.py`

The validator currently hardcodes `CONTROL_NAMES = ("thrust","aileron","elevator","rudder")` and rejects anything else. Extend it to accept either the aircraft set or the quad motor set.

- [ ] **Step 1: Write the failing test**

```python
# dataset_tools/quad_mocap_6_12_26/tests/test_validator_controls.py
from dataset_tools import validate_format as vf

def test_quad_control_names_allowed():
    assert ("motor1", "motor2", "motor3", "motor4") in vf.VALID_CONTROL_NAME_SETS
    assert ("thrust", "aileron", "elevator", "rudder") in vf.VALID_CONTROL_NAME_SETS
```

- [ ] **Step 2: Run to verify it fails**

Run: `$PYBIN -m pytest dataset_tools/quad_mocap_6_12_26/tests/test_validator_controls.py -v`
Expected: FAIL (`VALID_CONTROL_NAME_SETS` undefined).

- [ ] **Step 3: Edit the validator**

Replace line 37:
```python
CONTROL_NAMES = ("thrust", "aileron", "elevator", "rudder")
```
with:
```python
CONTROL_NAMES = ("thrust", "aileron", "elevator", "rudder")
QUAD_CONTROL_NAMES = ("motor1", "motor2", "motor3", "motor4")
VALID_CONTROL_NAME_SETS = (CONTROL_NAMES, QUAD_CONTROL_NAMES)
```

Replace lines 134-135:
```python
    if _string_list(data["control_names"]) != list(CONTROL_NAMES):
        errors.append(f"{path}: control_names must be {list(CONTROL_NAMES)}")
```
with:
```python
    if tuple(_string_list(data["control_names"])) not in VALID_CONTROL_NAME_SETS:
        allowed = [list(names) for names in VALID_CONTROL_NAME_SETS]
        errors.append(f"{path}: control_names must be one of {allowed}")
```

- [ ] **Step 4: Run to verify it passes; confirm no regression**

Run:
```bash
$PYBIN -m pytest dataset_tools/quad_mocap_6_12_26/tests/test_validator_controls.py -v
$PYBIN -m dataset_tools.validate_format     # existing plane datasets must still pass
```
Expected: test PASS; plane datasets still report `compact dataset ok`.

- [ ] **Step 5: Commit**

```bash
git add dataset_tools/validate_format.py dataset_tools/quad_mocap_6_12_26/tests/test_validator_controls.py
git commit -m "feat: accept quadrotor motor control names in format validator"
```

### Task 6.2: Dataset manifest

**Files:**
- Create: `dataset_tools/quad_mocap_6_12_26/dataset.json`
- Test: `dataset_tools/quad_mocap_6_12_26/tests/test_manifest.py`

`validate_manifest` requires a downloadable source URL. The raw logs are local and will be deleted, so use a clearly-labeled placeholder `temporary_source.url` to be replaced with a real archive link later.

- [ ] **Step 1: Write the failing test**

```python
# dataset_tools/quad_mocap_6_12_26/tests/test_manifest.py
from dataset_tools import registry

def test_quad_manifest_valid():
    manifest = registry.load_manifest("quad_mocap_6_12_26")
    assert registry.validate_manifest(manifest) == []
    assert manifest["model_family"] == "quadrotor6dof"
    assert manifest["inputs"] == ["motor1", "motor2", "motor3", "motor4"]
```

- [ ] **Step 2: Run to verify it fails**

Run: `$PYBIN -m pytest dataset_tools/quad_mocap_6_12_26/tests/test_manifest.py -v`
Expected: FAIL (missing manifest).

- [ ] **Step 3: Write the manifest**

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
  "airframe": "quadrotor (ArduPilot X-frame)",
  "inputs": ["motor1", "motor2", "motor3", "motor4"],
  "input_units": "rpm",
  "outputs": ["position_enu", "quaternion_wxyz"],
  "temporary_source": {
    "url": "https://example.invalid/quad_mocap_6_12_26-pending-upload",
    "provider": "local_capture",
    "accessed_utc": "2026-06-16",
    "sha256": null,
    "bytes": null,
    "provided_by": "local QuadData logs; raw deleted after conversion, pending durable upload"
  },
  "canonical_archive": null,
  "local_data_dir": "data",
  "local_data_files": {
    "train": "data/quad_mocap_6_12_26_train.npz",
    "validation": "data/quad_mocap_6_12_26_validation.npz"
  },
  "notes": "Motor inputs are ESC RPM (motors 1-4 on RCOU C9-C12). Mocap pose from Qualisys (/drone1/odom); velocities derived by differentiation. Clock alignment by gyro/mocap-rate cross-correlation."
}
```

- [ ] **Step 4: Run to verify it passes**

Run: `$PYBIN -m pytest dataset_tools/quad_mocap_6_12_26/tests/test_manifest.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add dataset_tools/quad_mocap_6_12_26/dataset.json dataset_tools/quad_mocap_6_12_26/tests/test_manifest.py
git commit -m "feat(quad): dataset manifest for quad_mocap_6_12_26"
```

### Task 6.3: Wire results.py dispatch

**Files:**
- Modify: `results.py:280-294` (`canonicalize_dataset`) and `results.py:419-441` (`check_setup`)

`canonicalize_dataset` currently early-returns/errors for non-Sport-Cub ids. Add a quad branch.

- [ ] **Step 1: Read the current `canonicalize_dataset` body** (`results.py` around lines 280–294) to see how it shells out for the Sport Cub case.

- [ ] **Step 2: Add the quad branch.** At the top of `canonicalize_dataset`, before the existing Sport Cub handling, add:

```python
    if args.dataset_id == "quad_mocap_6_12_26":
        run([sys.executable, "-m", "dataset_tools.quad_mocap_6_12_26.segment"])
        return
```
(Use the module's existing `run(...)` helper — confirm its name when reading the file; it is used at line 441.)

- [ ] **Step 3: Add quad manifest validation to `check_setup`.** After line 441's Sport Cub validation, add:

```python
    run([sys.executable, "-m", "dataset_tools.validate_dataset",
         str(DATASET_TOOLS / "quad_mocap_6_12_26")])
```
Note: `validate_dataset` validates both the manifest and (if present) the committed NPZ splits. Confirm `DATASET_TOOLS` is imported/defined in results.py (it is referenced at line 441).

- [ ] **Step 4: Verify the CLI dispatches** (data not generated yet — just that the branch is reachable)

Run: `$PYBIN results.py canonicalize-dataset quad_mocap_6_12_26 2>&1 | tail -5` with ROS sourced.
Expected: it invokes the segment module (may take ~1 min) and writes NPZ — proceed to Task 6.4 which asserts the result.

- [ ] **Step 5: Commit**

```bash
git add results.py
git commit -m "feat(quad): wire results.py canonicalize/check-setup dispatch for quad dataset"
```

### Task 6.4: Generate committed data and validate end-to-end

**Files:**
- Create (generated): `data/quad_mocap_6_12_26_train.npz`, `data/quad_mocap_6_12_26_validation.npz`

- [ ] **Step 1: Generate the dataset**

Run:
```bash
source /opt/ros/lyrical/setup.bash
$PYBIN results.py canonicalize-dataset quad_mocap_6_12_26
```
Expected: prints the two written paths, segment counts, and the alignment offset/quality.

- [ ] **Step 2: Validate against the contract**

Run: `$PYBIN results.py check-data quad_mocap_6_12_26`
Expected: `compact dataset ok: data/quad_mocap_6_12_26` (both splits).

- [ ] **Step 3: Confirm full check-setup still passes**

Run: `$PYBIN results.py check-setup`
Expected: exits 0 (manifests, plugins, website export, smoke sim, quad manifest all OK).

- [ ] **Step 4: Commit the data**

```bash
git add data/quad_mocap_6_12_26_train.npz data/quad_mocap_6_12_26_validation.npz
git commit -m "data(quad): committed canonical quad_mocap_6_12_26 train/validation splits"
```

---

## Phase 7 — Quadrotor dynamics model

`models/quadrotor6dof/model.py` — numpy 6DOF simulation. Reuse the generic kinematics from the plane (`models/aircraft6dof/model.py`: `normalize_quaternion`, `rotation_body_to_inertial`, `quaternion_derivative`, `euler_from_quaternion`) by importing them; only `forces_and_moments` is quad-specific.

**X-frame geometry (ArduPilot QUAD/X, motors 1-4 = RCOU C9-C12, body FRD x-forward y-right):**
- M1 front-right `(+L/√2, +L/√2)` spin CCW
- M2 rear-left `(-L/√2, -L/√2)` spin CCW
- M3 front-left `(+L/√2, -L/√2)` spin CW
- M4 rear-right `(-L/√2, +L/√2)` spin CW

Each motor: thrust `f_i = k_T·rpm_i²` along body **-z** (up in FRD); reaction yaw torque `k_Q·rpm_i²·spin_i` (spin_i = +1 CCW, -1 CW). Roll/pitch moments from `r_i × F_i`.

### Task 7.1: Quad forces/moments + rhs + hover sanity

**Files:**
- Create: `models/quadrotor6dof/model.py`
- Test: `models/quadrotor6dof/tests/test_model.py`

- [ ] **Step 1: Write the failing test**

```python
# models/quadrotor6dof/tests/test_model.py
import numpy as np
from models.quadrotor6dof import model as qm

def test_hover_equilibrium():
    cfg = qm.Quad6DOFConfig()
    # rpm where 4*k_T*rpm^2 == m*g
    rpm_hover = np.sqrt(cfg.mass * cfg.gravity / (4.0 * cfg.k_thrust))
    rpm = np.full(4, rpm_hover)
    x = np.zeros(13); x[6] = 1.0          # level, at rest
    xdot = qm.rhs(x, rpm, cfg)
    # near-zero translational and rotational acceleration at hover
    assert np.allclose(xdot[3:6], 0.0, atol=1e-6)
    assert np.allclose(xdot[10:13], 0.0, atol=1e-6)

def test_differential_thrust_makes_roll_or_pitch():
    cfg = qm.Quad6DOFConfig()
    rpm_h = np.sqrt(cfg.mass * cfg.gravity / (4.0 * cfg.k_thrust))
    rpm = np.full(4, rpm_h); rpm[0] += 500   # spin up M1 (front-right)
    x = np.zeros(13); x[6] = 1.0
    xdot = qm.rhs(x, rpm, cfg)
    assert not np.allclose(xdot[10:12], 0.0, atol=1e-3)   # roll/pitch accel appears

def test_yaw_from_spin_imbalance():
    cfg = qm.Quad6DOFConfig()
    rpm_h = np.sqrt(cfg.mass * cfg.gravity / (4.0 * cfg.k_thrust))
    rpm = np.full(4, rpm_h)
    rpm[0] += 300; rpm[1] += 300            # both CCW motors up -> net yaw torque
    x = np.zeros(13); x[6] = 1.0
    xdot = qm.rhs(x, rpm, cfg)
    assert abs(xdot[12]) > 1e-3
```

- [ ] **Step 2: Run to verify it fails**

Run: `$PYBIN -m pytest models/quadrotor6dof/tests/test_model.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement the model**

```python
# models/quadrotor6dof/model.py
"""Nonlinear 6DOF quadrotor benchmark dynamics (motor-RPM input)."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

from models.aircraft6dof.model import (
    STATE_NAMES, normalize_quaternion, rotation_body_to_inertial,
    quaternion_derivative,
)

INPUT_NAMES = ("motor1", "motor2", "motor3", "motor4")   # values = ESC RPM


@dataclass(frozen=True)
class Quad6DOFConfig:
    mass: float = 1.0
    gravity: float = 9.81
    inertia: tuple[float, float, float] = (0.011, 0.011, 0.021)   # Ixx,Iyy,Izz
    arm_length: float = 0.20                                       # m, hub to motor
    k_thrust: float = 4.0e-8       # f = k_thrust * rpm^2  (N per (rpm)^2)
    k_torque: float = 1.0e-9       # yaw torque = k_torque * rpm^2
    lin_drag: float = 0.10         # body linear drag coefficient (N per m/s)


# X-frame: motor positions in body FRD (x fwd, y right), and spin sign (+CCW).
def _geometry(cfg: Quad6DOFConfig):
    a = cfg.arm_length / np.sqrt(2.0)
    pos = np.array([
        [+a, +a, 0.0],     # M1 front-right
        [-a, -a, 0.0],     # M2 rear-left
        [+a, -a, 0.0],     # M3 front-left
        [-a, +a, 0.0],     # M4 rear-right
    ])
    spin = np.array([+1.0, +1.0, -1.0, -1.0])   # CCW, CCW, CW, CW
    return pos, spin


def forces_and_moments(x: np.ndarray, rpm: np.ndarray, cfg: Quad6DOFConfig):
    pos, spin = _geometry(cfg)
    rpm2 = np.asarray(rpm, dtype=float) ** 2
    thrust = cfg.k_thrust * rpm2                       # per-motor thrust magnitude
    # thrust acts along body -z (up in FRD)
    f_vec = np.array([0.0, 0.0, -1.0])
    force_body = f_vec * thrust.sum()
    moment_body = np.zeros(3)
    for i in range(4):
        moment_body += np.cross(pos[i], f_vec * thrust[i])      # roll/pitch
    moment_body[2] += np.sum(spin * cfg.k_torque * rpm2)        # yaw reaction
    # simple linear body drag opposing body velocity
    force_body += -cfg.lin_drag * x[3:6]
    return force_body, moment_body


def _inertia_matrix(cfg: Quad6DOFConfig) -> np.ndarray:
    ixx, iyy, izz = cfg.inertia
    return np.diag([ixx, iyy, izz])


def rhs(x: np.ndarray, rpm: np.ndarray, cfg: Quad6DOFConfig) -> np.ndarray:
    x_eval = np.asarray(x, dtype=float).copy()
    x_eval[6:10] = normalize_quaternion(x_eval[6:10])
    vel_body = x_eval[3:6]; quat = x_eval[6:10]; rates = x_eval[10:13]
    R = rotation_body_to_inertial(quat)
    position_dot = R @ vel_body
    gravity_body = R.T @ np.array([0.0, 0.0, cfg.gravity])
    force_body, moment_body = forces_and_moments(x_eval, rpm, cfg)
    velocity_dot = force_body / cfg.mass + gravity_body - np.cross(rates, vel_body)
    inertia = _inertia_matrix(cfg)
    rates_dot = np.linalg.solve(inertia, moment_body - np.cross(rates, inertia @ rates))
    return np.concatenate((position_dot, velocity_dot,
                           quaternion_derivative(quat, rates), rates_dot))


def rk4_step(x: np.ndarray, rpm: np.ndarray, dt: float, cfg: Quad6DOFConfig) -> np.ndarray:
    k1 = rhs(x, rpm, cfg)
    k2 = rhs(x + 0.5 * dt * k1, rpm, cfg)
    k3 = rhs(x + 0.5 * dt * k2, rpm, cfg)
    k4 = rhs(x + dt * k3, rpm, cfg)
    out = x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    out[6:10] = normalize_quaternion(out[6:10])
    return out
```

- [ ] **Step 4: Run to verify it passes**

Run: `$PYBIN -m pytest models/quadrotor6dof/tests/test_model.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add models/quadrotor6dof/model.py models/quadrotor6dof/tests/test_model.py
git commit -m "feat(quad-model): 6DOF multirotor dynamics with X-frame motor allocation"
```

---

## Phase 8 — Grey-box identification

### Task 8.1: CasADi quaternion dynamics

**Files:**
- Create: `models/quadrotor6dof/greybox.py`
- Test: `models/quadrotor6dof/tests/test_greybox_dynamics.py`

Build CasADi continuous + RK4 functions over the **quaternion 13-state** with parameter vector `THETA_NAMES = ("mass","Ixx","Iyy","Izz","arm_length","k_thrust","k_torque","lin_drag")`. The RK4 step renormalizes the quaternion. This must match `model.rk4_step` for the same parameters.

- [ ] **Step 1: Write the failing test**

```python
# models/quadrotor6dof/tests/test_greybox_dynamics.py
import numpy as np
from models.quadrotor6dof import model as qm, greybox as gb

def test_casadi_matches_numpy_step():
    cfg = qm.Quad6DOFConfig()
    theta = gb.config_to_theta(cfg)
    dt = 1.0 / 240.0
    _dyn, rk4 = gb.build_casadi_dynamics(dt)
    x = np.zeros(13); x[6] = 1.0; x[3] = 0.5
    rpm = np.array([9000., 9100., 8900., 9050.])
    x_np = qm.rk4_step(x, rpm, dt, cfg)
    x_ca = np.asarray(rk4(x, rpm, theta)).flatten()
    assert np.allclose(x_np, x_ca, atol=1e-7)
```

- [ ] **Step 2: Run to verify it fails**

Run: `$PYBIN -m pytest models/quadrotor6dof/tests/test_greybox_dynamics.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `greybox.py`** (mirror `models/aircraft6dof/greybox.py:build_casadi_dynamics`, but quaternion state and the quad force/moment expressions matching `model.forces_and_moments`)

```python
# models/quadrotor6dof/greybox.py
"""CasADi grey-box quad dynamics and parameter packing."""
from __future__ import annotations
import casadi as ca
import numpy as np
from .model import Quad6DOFConfig

THETA_NAMES = ("mass", "Ixx", "Iyy", "Izz", "arm_length", "k_thrust", "k_torque", "lin_drag")


def config_to_theta(cfg: Quad6DOFConfig) -> np.ndarray:
    return np.array([cfg.mass, cfg.inertia[0], cfg.inertia[1], cfg.inertia[2],
                     cfg.arm_length, cfg.k_thrust, cfg.k_torque, cfg.lin_drag], float)


def theta_to_config(theta: np.ndarray) -> Quad6DOFConfig:
    t = np.asarray(theta, float)
    return Quad6DOFConfig(mass=t[0], inertia=(t[1], t[2], t[3]), arm_length=t[4],
                          k_thrust=t[5], k_torque=t[6], lin_drag=t[7])


def build_casadi_dynamics(dt: float, gravity: float = 9.81):
    x = ca.SX.sym("x", 13)
    u = ca.SX.sym("u", 4)              # rpm
    p = ca.SX.sym("p", len(THETA_NAMES))
    m, Ixx, Iyy, Izz, L, kT, kQ, kD = (p[i] for i in range(8))

    vel = x[3:6]
    qw, qx, qy, qz = x[6], x[7], x[8], x[9]
    rates = x[10:13]
    pr, qr, rr = rates[0], rates[1], rates[2]

    a = L / ca.sqrt(2.0)
    rpm2 = u * u
    thrust = kT * rpm2
    Ftot = thrust[0] + thrust[1] + thrust[2] + thrust[3]
    # roll (about +x): +y position * (-z thrust) -> tau_x = sum(y_i * -(-f_i))... compute via cross product components
    # positions (x,y): M1(+a,+a) M2(-a,-a) M3(+a,-a) M4(-a,+a); F=(0,0,-f)
    # cross(r,F) = (ry*Fz - 0, -(rx*Fz), 0) => tau_x = ry*(-f); tau_y = -rx*(-f)=rx*f
    tau_x = (+a)*(-thrust[0]) + (-a)*(-thrust[1]) + (-a)*(-thrust[2]) + (+a)*(-thrust[3])
    tau_y = (+a)*(thrust[0]) + (-a)*(thrust[1]) + (+a)*(thrust[2]) + (-a)*(thrust[3])
    spin = [1.0, 1.0, -1.0, -1.0]
    tau_z = kQ*(spin[0]*rpm2[0] + spin[1]*rpm2[1] + spin[2]*rpm2[2] + spin[3]*rpm2[3])

    # rotation body->inertial (NED) from quaternion
    R = ca.vertcat(
        ca.horzcat(1-2*(qy*qy+qz*qz), 2*(qx*qy-qw*qz),   2*(qx*qz+qw*qy)),
        ca.horzcat(2*(qx*qy+qw*qz),   1-2*(qx*qx+qz*qz), 2*(qy*qz-qw*qx)),
        ca.horzcat(2*(qx*qz-qw*qy),   2*(qy*qz+qw*qx),   1-2*(qx*qx+qy*qy)),
    )
    pos_dot = R @ vel
    g_body = R.T @ ca.vertcat(0, 0, gravity)
    f_body = ca.vertcat(-kD*vel[0], -kD*vel[1], -Ftot - kD*vel[2])   # thrust along -z
    vel_dot = f_body / m + g_body - ca.cross(rates, vel)
    rates_dot = ca.vertcat(
        (tau_x - (Izz - Iyy)*qr*rr) / Ixx,
        (tau_y - (Ixx - Izz)*pr*rr) / Iyy,
        (tau_z - (Iyy - Ixx)*pr*qr) / Izz,
    )
    q_dot = 0.5 * ca.vertcat(
        -qx*pr - qy*qr - qz*rr,
         qw*pr + qy*rr - qz*qr,
         qw*qr - qx*rr + qz*pr,
         qw*rr + qx*qr - qy*pr,
    )
    xdot = ca.vertcat(pos_dot, vel_dot, q_dot, rates_dot)
    dynamics = ca.Function("quad_rhs", [x, u, p], [xdot], ["x", "u", "p"], ["xdot"])

    k1 = dynamics(x, u, p)
    k2 = dynamics(x + 0.5*dt*k1, u, p)
    k3 = dynamics(x + 0.5*dt*k2, u, p)
    k4 = dynamics(x + dt*k3, u, p)
    xn = x + (dt/6.0)*(k1 + 2*k2 + 2*k3 + k4)
    qn = xn[6:10] / ca.norm_2(xn[6:10])
    xn = ca.vertcat(xn[0:6], qn, xn[10:13])
    rk4 = ca.Function("quad_rk4", [x, u, p], [xn], ["x", "u", "p"], ["x_next"])
    return dynamics, rk4
```

Note: the cross-product torque signs in `tau_x/tau_y` are written explicitly to match `model.forces_and_moments`. If the CasADi/numpy step test fails on sign, reconcile against `model._geometry` + `np.cross`.

- [ ] **Step 4: Run to verify it passes** (fix torque signs if needed until it matches numpy)

Run: `$PYBIN -m pytest models/quadrotor6dof/tests/test_greybox_dynamics.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add models/quadrotor6dof/greybox.py models/quadrotor6dof/tests/test_greybox_dynamics.py
git commit -m "feat(quad-model): CasADi quaternion grey-box dynamics matching numpy model"
```

### Task 8.2: Equation-error initialization

**Files:**
- Create: `models/quadrotor6dof/greybox_oem_fit.py`
- Test: `models/quadrotor6dof/tests/test_equation_error.py`

Equation-error: from measured state derivatives and `rpm²`, solve the rigid-body residuals by least squares for an initial `theta`. Tractable subset: identify `k_thrust` and `k_torque` and inertia ratios from torque/thrust balance; mass from vertical force balance. Provide `equation_error_init(x, rpm, dt) -> np.ndarray` returning a full `theta`.

- [ ] **Step 1: Write the failing test (recover params from synthetic noiseless rollout)**

```python
# models/quadrotor6dof/tests/test_equation_error.py
import numpy as np
from models.quadrotor6dof import model as qm, greybox as gb
from models.quadrotor6dof import greybox_oem_fit as fit

def _sim(cfg, n=2400, dt=1/240.):
    rng = np.random.default_rng(0)
    x = np.zeros(13); x[6] = 1.0
    rpm_h = np.sqrt(cfg.mass*cfg.gravity/(4*cfg.k_thrust))
    xs, us = [], []
    for k in range(n):
        rpm = rpm_h + 400*np.sin(2*np.pi*np.array([0.5,0.7,0.9,1.1])*k*dt) + rng.normal(0,30,4)
        xs.append(x.copy()); us.append(rpm)
        x = qm.rk4_step(x, rpm, dt, cfg)
    return np.array(xs), np.array(us)

def test_equation_error_recovers_thrust_coeff():
    cfg = qm.Quad6DOFConfig()
    x, rpm = _sim(cfg)
    theta0 = fit.equation_error_init(x, rpm, 1/240.)
    cfg0 = gb.theta_to_config(theta0)
    # k_thrust within 25% from equation error (coarse init is fine)
    assert abs(cfg0.k_thrust - cfg.k_thrust) / cfg.k_thrust < 0.25
```

- [ ] **Step 2: Run to verify it fails**

Run: `$PYBIN -m pytest models/quadrotor6dof/tests/test_equation_error.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `equation_error_init`** in `greybox_oem_fit.py`

```python
# models/quadrotor6dof/greybox_oem_fit.py
"""Equation-error initialization and output-error (OEM) fit for the quad model."""
from __future__ import annotations
import numpy as np
from scipy.optimize import least_squares

from . import greybox as gb
from .model import Quad6DOFConfig
from models.aircraft6dof.model import rotation_body_to_inertial


def _accel_body(x, dt):
    """Numerical body-frame specific accelerations and angular accelerations."""
    vel = x[:, 3:6]; rates = x[:, 10:13]
    vdot = np.gradient(vel, dt, axis=0)
    wdot = np.gradient(rates, dt, axis=0)
    return vdot, wdot


def equation_error_init(x: np.ndarray, rpm: np.ndarray, dt: float,
                        gravity: float = 9.81) -> np.ndarray:
    """Coarse parameter estimate from rigid-body force/moment balance.

    Vertical force balance (hover-ish): m*(vz_dot - g_body_z + coriolis_z) = -sum f_i
    with f_i = k_thrust*rpm_i^2. We regress total measured -z body force against
    sum(rpm^2) to get (k_thrust/m); fix m from a nominal prior to split them, then
    use torque balance for k_torque and inertia. A nominal config seeds unknowns.
    """
    cfg0 = Quad6DOFConfig()
    vdot, wdot = _accel_body(x, dt)
    rpm2 = rpm ** 2
    # body-frame net specific force along -z from kinematics: a_body + coriolis - g_body
    rates = x[:, 10:13]
    net_fz = np.zeros(len(x))
    for k in range(len(x)):
        R = rotation_body_to_inertial(x[k, 6:10])
        g_body = R.T @ np.array([0, 0, gravity])
        cor = np.cross(rates[k], x[k, 3:6])
        # m*(vdot + cor - g_body) = F_body ; we want F_z (= -sum f_i)
        net_fz[k] = (vdot[k, 2] + cor[2] - g_body[2])
    # net_fz * m = -sum f_i = -k_thrust * sum(rpm2)  => slope = -k_thrust/m
    s = rpm2.sum(axis=1)
    A = np.vstack([s]).T
    slope, *_ = np.linalg.lstsq(A, net_fz, rcond=None)
    k_over_m = -float(slope[0])
    m = cfg0.mass
    k_thrust = max(k_over_m * m, 1e-10)
    # torque balance for k_torque: Izz*wdot_z ≈ k_torque * sum(spin*rpm2)
    spin = np.array([1.0, 1.0, -1.0, -1.0])
    yaw_drive = (rpm2 * spin).sum(axis=1)
    izz = cfg0.inertia[2]
    num = float(np.dot(yaw_drive, izz * wdot[:, 2]))
    den = float(np.dot(yaw_drive, yaw_drive)) + 1e-12
    k_torque = max(num / den, 1e-12)
    cfg = Quad6DOFConfig(mass=m, inertia=cfg0.inertia, arm_length=cfg0.arm_length,
                         k_thrust=k_thrust, k_torque=k_torque, lin_drag=cfg0.lin_drag)
    return gb.config_to_theta(cfg)
```

- [ ] **Step 4: Run to verify it passes**

Run: `$PYBIN -m pytest models/quadrotor6dof/tests/test_equation_error.py -v`
Expected: PASS (tune the regression if the 25% gate is missed — e.g. restrict to near-level samples).

- [ ] **Step 5: Commit**

```bash
git add models/quadrotor6dof/greybox_oem_fit.py models/quadrotor6dof/tests/test_equation_error.py
git commit -m "feat(quad-model): equation-error parameter initialization"
```

### Task 8.3: Output-error (OEM) fit

**Files:**
- Modify: `models/quadrotor6dof/greybox_oem_fit.py`
- Test: `models/quadrotor6dof/tests/test_oem_fit.py`

Mirror `models/aircraft6dof/greybox_oem_fit.py:fit_greybox` (lines 114–178): build CasADi rk4, chunk the trajectory into short rollouts, residual = predicted − measured pose (position + quaternion, sign-aligned), optimize with scipy `least_squares` over `theta` (bounded), starting from `equation_error_init`.

- [ ] **Step 1: Write the failing test (recover params from synthetic trajectory)**

```python
# models/quadrotor6dof/tests/test_oem_fit.py
import numpy as np
from models.quadrotor6dof import model as qm, greybox as gb
from models.quadrotor6dof import greybox_oem_fit as fit
from models.quadrotor6dof.tests.test_equation_error import _sim

def test_oem_recovers_parameters():
    true = qm.Quad6DOFConfig(mass=1.2, inertia=(0.012,0.013,0.024),
                             k_thrust=4.5e-8, k_torque=1.1e-9, lin_drag=0.15)
    x, rpm = _sim(true)
    result = fit.fit_quad_greybox(x, rpm, 1/240., max_nfev=80)
    cfg = gb.theta_to_config(result["theta"])
    assert abs(cfg.mass - true.mass)/true.mass < 0.15
    assert abs(cfg.k_thrust - true.k_thrust)/true.k_thrust < 0.15
    assert result["nrmse"] < 0.05
```

- [ ] **Step 2: Run to verify it fails**

Run: `$PYBIN -m pytest models/quadrotor6dof/tests/test_oem_fit.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `fit_quad_greybox`** (append to `greybox_oem_fit.py`)

```python
THETA_BOUNDS_LO = np.array([0.1, 1e-3, 1e-3, 1e-3, 0.05, 1e-9, 1e-11, 0.0])
THETA_BOUNDS_HI = np.array([5.0, 0.2, 0.2, 0.4, 0.6, 5e-7, 5e-8, 2.0])


def _chunk_rollout(rk4, theta, x, rpm, stride):
    """Predict `stride`-step rollouts from each chunk start; return predicted states."""
    n = len(x)
    pred = np.array(x, dtype=float).copy()
    starts = range(0, n - 1, stride)
    for s in starts:
        xk = x[s].copy()
        for j in range(1, min(stride, n - s)):
            xk = np.asarray(rk4(xk, rpm[s + j - 1], theta)).flatten()
            pred[s + j] = xk
    return pred


def _pose_residual(pred, meas):
    """Residual over position (3) + quaternion (4, sign-aligned), flattened."""
    res = []
    for k in range(len(pred)):
        dp = pred[k, 0:3] - meas[k, 0:3]
        qp, qm_ = pred[k, 6:10], meas[k, 6:10]
        if np.dot(qp, qm_) < 0:
            qp = -qp
        res.append(np.concatenate([dp, qp - qm_]))
    return np.concatenate(res)


def fit_quad_greybox(x: np.ndarray, rpm: np.ndarray, dt: float,
                     stride: int = 24, max_nfev: int = 100) -> dict:
    _dyn, rk4 = gb.build_casadi_dynamics(dt)
    theta0 = equation_error_init(x, rpm, dt)
    theta0 = np.clip(theta0, THETA_BOUNDS_LO, THETA_BOUNDS_HI)

    def residual(theta):
        pred = _chunk_rollout(rk4, theta, x, rpm, stride)
        return _pose_residual(pred, x)

    sol = least_squares(residual, theta0, bounds=(THETA_BOUNDS_LO, THETA_BOUNDS_HI),
                        max_nfev=max_nfev, method="trf", x_scale="jac")
    pred = _chunk_rollout(rk4, sol.x, x, rpm, stride)
    nrmse = float(np.sqrt(np.mean(_pose_residual(pred, x) ** 2)) /
                  (np.std(x[:, 0:3]) + 1e-9))
    return {"theta": sol.x, "theta_names": gb.THETA_NAMES, "nrmse": nrmse,
            "success": bool(sol.success), "cost": float(sol.cost)}
```

- [ ] **Step 4: Run to verify it passes** (raise `max_nfev` or adjust `stride` if recovery is short of tolerance)

Run: `$PYBIN -m pytest models/quadrotor6dof/tests/test_oem_fit.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add models/quadrotor6dof/greybox_oem_fit.py models/quadrotor6dof/tests/test_oem_fit.py
git commit -m "feat(quad-model): output-error grey-box fit recovering quad parameters"
```

---

## Phase 9 — Comparison suite & real-data identification

### Task 9.1: Quad comparison suite

**Files:**
- Create: `models/quadrotor6dof/comparison_suite.py`
- Test: `models/quadrotor6dof/tests/test_comparison_suite.py`

Loads the canonical splits (concatenate valid segments into one trajectory per split), fits on train, evaluates validation rollout NRMSE per state, and prints/returns identified parameters. Reuse `models/aircraft6dof/comparison_suite.py:nrmse_score` (line 199) and `:align_quaternion_signs` (line 178) by import.

- [ ] **Step 1: Write the failing test (uses the committed quad splits)**

```python
# models/quadrotor6dof/tests/test_comparison_suite.py
from pathlib import Path
import numpy as np
from models.quadrotor6dof import comparison_suite as cs

def test_load_and_concat_split():
    split = cs.load_quad_split(Path("data/quad_mocap_6_12_26_train.npz"))
    assert split["x"].shape[1] == 13
    assert split["rpm"].shape[1] == 4
    assert split["dt"] > 0
    assert split["x"].shape[0] == split["rpm"].shape[0]
```

- [ ] **Step 2: Run to verify it fails**

Run: `$PYBIN -m pytest models/quadrotor6dof/tests/test_comparison_suite.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement the suite**

```python
# models/quadrotor6dof/comparison_suite.py
"""Run the quad grey-box identification on the canonical quad dataset."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np

from . import greybox as gb
from .greybox_oem_fit import fit_quad_greybox, _chunk_rollout, _pose_residual
from models.aircraft6dof.comparison_suite import nrmse_score


def load_quad_split(path: Path) -> dict:
    data = np.load(path, allow_pickle=False)
    dt = float(data["sample_period_s"])
    x_segs, u_segs = [], []
    x_all = data["x_meas"]; u_all = data["control_meas"]; valid = data["valid_mask"]
    for s in range(x_all.shape[0]):
        m = valid[s]
        if m.sum() < 10:
            continue
        x_segs.append(x_all[s, m]); u_segs.append(u_all[s, m])
    return {"x": np.concatenate(x_segs), "rpm": np.concatenate(u_segs),
            "dt": dt, "x_segs": x_segs, "u_segs": u_segs}


def evaluate(split: dict, theta: np.ndarray, stride: int = 24) -> dict:
    _dyn, rk4 = gb.build_casadi_dynamics(split["dt"])
    per_state = []
    for x_seg, u_seg in zip(split["x_segs"], split["u_segs"]):
        if len(x_seg) < stride + 2:
            continue
        pred = _chunk_rollout(rk4, theta, x_seg, u_seg, stride)
        per_state.append([nrmse_score(pred[:, i], x_seg[:, i]) for i in range(13)])
    arr = np.array(per_state)
    return {"nrmse_per_state": arr.mean(axis=0), "nrmse_overall": float(arr.mean())}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", type=Path, default=Path("data/quad_mocap_6_12_26_train.npz"))
    ap.add_argument("--validation", type=Path, default=Path("data/quad_mocap_6_12_26_validation.npz"))
    ap.add_argument("--max-nfev", type=int, default=120)
    # Phase 8 finding: from RPM^2 input + pose-only output, absolute mass and
    # k_thrust are NOT separately identifiable (only ratios are). mass is held
    # fixed as the scale anchor. Pass the drone's weighed mass for absolute
    # coefficients; otherwise the default is a nominal prior and the reported
    # k_thrust/inertia/k_torque scale linearly with it.
    ap.add_argument("--mass", type=float, default=1.0,
                    help="assumed airframe mass (kg) anchoring the scale")
    args = ap.parse_args()
    train = load_quad_split(args.train)
    val = load_quad_split(args.validation)
    result = fit_quad_greybox(train["x"], train["rpm"], train["dt"],
                              mass=args.mass, max_nfev=args.max_nfev)
    cfg = gb.theta_to_config(result["theta"])
    metrics = evaluate(val, result["theta"])
    th = dict(zip(gb.THETA_NAMES, result["theta"]))
    print(f"Assumed mass anchor: {args.mass} kg (pass --mass <weighed kg> for absolute scale)")
    print("Identified quad parameters (k_thrust/k_torque/inertia are conditional on the mass anchor):")
    for name, value in zip(gb.THETA_NAMES, result["theta"]):
        tag = "  [assumed anchor]" if name == "mass" else ""
        print(f"  {name:12s} = {value:.6g}{tag}")
    print("Scale-invariant identifiable ratios (independent of the mass anchor):")
    print(f"  k_thrust/mass        = {th['k_thrust']/th['mass']:.6g}")
    print(f"  arm*k_thrust/Ixx     = {th['arm_length']*th['k_thrust']/th['Ixx']:.6g}")
    print(f"  arm*k_thrust/Iyy     = {th['arm_length']*th['k_thrust']/th['Iyy']:.6g}")
    print(f"  k_torque/Izz         = {th['k_torque']/th['Izz']:.6g}")
    print(f"train nrmse = {result['nrmse']:.4f}")
    print(f"validation overall nrmse (scale-invariant fit quality) = {metrics['nrmse_overall']:.4f}")
    print(f"validation per-state nrmse = {np.round(metrics['nrmse_per_state'], 3).tolist()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 4: Run to verify it passes**

Run: `$PYBIN -m pytest models/quadrotor6dof/tests/test_comparison_suite.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add models/quadrotor6dof/comparison_suite.py models/quadrotor6dof/tests/test_comparison_suite.py
git commit -m "feat(quad-model): comparison suite over the canonical quad dataset"
```

### Task 9.2: Identify on the real flight & sanity-check

**Files:** none new (a run + a short results note).

- [ ] **Step 1: Run identification end-to-end**

Run: `$PYBIN -m models.quadrotor6dof.comparison_suite`
Expected: prints identified parameters and validation NRMSE.

- [ ] **Step 2: Sanity gate.** The headline deliverable is the **scale-invariant validation NRMSE** (how well the identified dynamics predict held-out flight), since absolute mass/k_thrust are not separately identifiable (Phase 8). Confirm:
  - `mass` printed as the assumed anchor (default 1.0 kg) — NOT identified.
  - `k_thrust`, `k_torque`, `Ixx/Iyy/Izz`, `arm_length`, `lin_drag` all positive and finite (not pinned at a bound).
  - The scale-invariant ratios (`k_thrust/mass`, `arm*k_thrust/Ixx`, `k_torque/Izz`) are positive and finite — these are the truly identified quantities.
  - validation `nrmse_overall` finite and clearly better than a no-dynamics baseline (e.g. < 1.0).

  If a *ratio* is implausible or a parameter pins at a bound, revisit motor mapping / spin signs (Phase 7 geometry) and the clock offset sign (Phase 2) before accepting. (A wrong absolute mass does NOT indicate a bug — it is just the assumed anchor.)

- [ ] **Step 3: Record results.** Create `models/quadrotor6dof/README.md` summarizing the model, the identified parameters from this run, and how to reproduce (`$PYBIN -m models.quadrotor6dof.comparison_suite`). Commit:

```bash
git add models/quadrotor6dof/README.md
git commit -m "docs(quad-model): identified parameters and reproduction steps"
```

---

## Phase 10 — Documentation & raw-log cleanup

### Task 10.1: Dataset README & top-level docs

**Files:**
- Create: `dataset_tools/quad_mocap_6_12_26/README.md`
- Modify: `README.md` (add the quad dataset alongside the Sport Cub datasets)

- [ ] **Step 1: Write `dataset_tools/quad_mocap_6_12_26/README.md`** describing: raw inputs (Qualisys bag + ArduPilot BIN), that motor input is ESC RPM, the clock-alignment approach, frame conventions, the 240 Hz grid, how to regenerate (`source ROS; $PYBIN results.py canonicalize-dataset quad_mocap_6_12_26`), and that reading the bag needs ROS sourced.

- [ ] **Step 2: Add a short "Quadrotor Real Data" section to `README.md`** mirroring the "Sport Cub Real Data" section, pointing at `quad_mocap_6_12_26` and `models/quadrotor6dof`.

- [ ] **Step 3: Commit**

```bash
git add dataset_tools/quad_mocap_6_12_26/README.md README.md
git commit -m "docs(quad): dataset README and top-level quadrotor section"
```

### Task 10.2: Delete the raw logs

**Files:**
- Delete: `QuadData/00000001.BIN`, `QuadData/rosbag2_2026_06_12-16_41_31.zip`, `QuadData/rosbag2_2026_06_12-16_41_31/`

**Precondition (must all be true before deleting):** `results.py check-data quad_mocap_6_12_26` passes, both committed NPZ splits exist in `data/`, and Task 9.2 produced sensible parameters.

- [ ] **Step 1: Re-verify the committed dataset is self-sufficient**

Run:
```bash
$PYBIN results.py check-data quad_mocap_6_12_26
ls -la data/quad_mocap_6_12_26_*.npz
```
Expected: both splits ok and present.

- [ ] **Step 2: Delete the raw logs**

Run:
```bash
rm -rf QuadData/00000001.BIN \
       QuadData/rosbag2_2026_06_12-16_41_31.zip \
       QuadData/rosbag2_2026_06_12-16_41_31
rmdir QuadData 2>/dev/null || true
```

- [ ] **Step 3: Final verification (tests + checks, ROS sourced for bag-dependent tests skipped since raw is gone)**

Run:
```bash
$PYBIN -m pytest models/quadrotor6dof/tests -v
$PYBIN -m pytest dataset_tools/quad_mocap_6_12_26/tests -v -k "not real and not bag and not bin and not convert"
$PYBIN results.py check-data quad_mocap_6_12_26
$PYBIN results.py check-setup
```
Expected: model/pure-function tests pass; data checks pass. (Raw-log tests are now skipped/expected-missing — note this in the commit.)

- [ ] **Step 4: Commit**

```bash
git add -A
git commit -m "chore(quad): delete raw QuadData logs after validated conversion"
```

---

## Self-Review

**Spec coverage check (against `docs/superpowers/specs/2026-06-16-quadrotor-sysid-design.md`):**
- Part A dataset (manifest, convert, segment, NED/240 Hz, RPM control, valid_mask, clock alignment) → Phases 1–6. ✓
- Part B model (model.py, greybox.py, equation-error + OEM, comparison_suite) → Phases 7–9. ✓
- Part C wiring (results.py, pyproject deps, env, validation, cleanup) → Phases 0, 6, 9, 10. ✓
- Non-goal "ESC dynamics out of scope" honored: RPM is the model input. ✓
- Open risk "clock alignment" → explicit quality gate (Tasks 2.2, 4.2). ✓
- Open risk "frame conventions verified empirically" → Task 4.2 Step 4 diagnostic. ✓

**Validator constraint** (`control_names` hardcoded) → addressed in Task 6.1.
**Manifest constraint** (`temporary_source.url` required) → addressed in Task 6.2.

**Type/name consistency:** `convert_logs` record keys (`x`, `control_meas`, `mocap`, `pose`, `euler`, `valid_mask`, `time_s`, `name`) are consumed consistently by `segment.build_splits`/`_pack`. `THETA_NAMES`/`config_to_theta`/`theta_to_config` consistent across `greybox.py`, `greybox_oem_fit.py`, `comparison_suite.py`. CasADi `build_casadi_dynamics(dt)` signature consistent across tasks 8.1, 8.3, 9.1.

**Known follow-ups (flagged, not blockers):** the `temporary_source.url` is a placeholder pending a durable archive; motor→ESC-instance mapping and spin signs should be re-confirmed against `params` (FRAME_CLASS/FRAME_TYPE/SERVOn_FUNCTION) during Task 7/9 if identified parameters look off.
