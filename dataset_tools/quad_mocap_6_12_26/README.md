# quad_mocap_6_12_26

Motion-capture + ArduPilot ESC-RPM dataset from a quadrotor flight on 2026-06-12.
Committed as `data/quad_mocap_6_12_26_{train,validation}.npz`.

## Raw inputs

| Source | File | Description |
|--------|------|-------------|
| Qualisys MoCap | `QuadData/rosbag2_2026_06_12-16_41_31/` | ROS 2 MCAP bag, `/drone1/odom` topic (`nav_msgs/Odometry`), ~250 Hz, ~24 950 messages |
| ArduPilot flight log | `QuadData/00000001.BIN` | ESC RPM (4 motors, ~200 Hz), IMU gyro (~26 Hz), attitude, arm/disarm events, frame params |

The raw logs are **not committed** (deleted after the dataset was validated and
committed). Reading the bag requires ROS 2 sourced (`source /opt/ros/lyrical/setup.bash`).

## Motor input

The model input is the **ESC RPM** for each of the four motors (instances 8–11 in
the BIN log), resampled to the 240 Hz canonical grid by linear interpolation. ESC
dynamics are out of scope — RPM is treated as the direct actuator input.

## Clock alignment

The bag carries ROS epoch timestamps; the BIN carries boot-relative `TimeUS`
(microseconds since boot). There is no GPS or other bridge between them. The offset
is recovered by:

1. Resampling the bag quaternion stream to a uniform 100 Hz grid before differencing
   (to avoid spike artifacts from near-duplicate ROS timestamps).
2. Taking the **signed yaw rate** derived from the resampled quaternion, and negating
   it to account for the FLU→FRD sign flip.
3. Low-pass filtering both the mocap yaw-rate and the BIN gyro z-channel at 1 Hz.
4. Cross-correlating over the full possible lag range
   (`align.estimate_time_offset`).

The alignment quality (normalized peak correlation) is ~0.95 on this flight, and
the recovered offset is ~ −167.4 s (bin_time_s + offset ≈ bag_relative_s).

## Frame conventions

The Qualisys system outputs pose in an **ENU / FLU** frame
(`nav_msgs/Odometry` convention). The canonical dataset uses **NED / FRD**:

```
ENU_TO_NED = [[0,1,0],[1,0,0],[0,0,-1]]   # East,North,Up  →  North,East,Down
FLU_TO_FRD = diag([1,-1,-1])              # Fwd,Left,Up    →  Fwd,Right,Down
```

- Position: `pos_ned = ENU_TO_NED @ pos_enu`
- Quaternion: `R_ned = ENU_TO_NED @ R_enu_body_flu @ FLU_TO_FRD.T`

## 240 Hz canonical grid

The converter (`convert.py`) builds a uniform 240 Hz grid over the intersection of:
- The **armed window** (first motor spin-up → disarm event in the BIN).
- The **mocap coverage** (bag start → bag end, bag-relative time).

Mocap validity is tracked with a `valid_mask` per grid sample. The raw mocap has
~236 gaps larger than 60 ms (the threshold), leaving roughly **56% valid samples**
in about 61 contiguous fragments (median fragment ~0.49 s).

## Run-aware 2-second windows

The segmenter (`segment.py`) avoids using grid-tiled windows that straddle gaps.
Instead it walks each contiguous valid run and packs back-to-back **2-second (480-
sample)** windows within each run; runs shorter than 2 s contribute nothing.
This ensures every window is fully valid, at the cost of discarding short fragments.
The windows are assigned round-robin to train / validation (approximately 70/30).

## Regenerating from raw logs

With the raw logs present in `QuadData/`:

```bash
source /opt/ros/lyrical/setup.bash
.venv/bin/python results.py canonicalize-dataset quad_mocap_6_12_26
```

This calls `dataset_tools/quad_mocap_6_12_26/segment.py` (which invokes
`convert.py`, `raw_io.py`, and `align.py`) and writes the two NPZ split files
under `data/`.

Reading the bag (`raw_io.read_bag`) requires ROS 2 sourced. Reading the BIN
(`raw_io.read_bin`) uses `pymavlink` and does not need ROS.

## Canonical array schema

Each split NPZ follows the `sysid.timeseries.ragged.v1` format (see
`docs/DATASET_CONTRACT.md`). Key arrays:

| Key | Shape | Description |
|-----|-------|-------------|
| `x_meas` | `(N, W, 13)` | 13-state `[x_n,y_e,z_d, u,v,w, q_w,q_x,q_y,q_z, p,q,r]` |
| `control_meas` | `(N, W, 4)` | ESC RPM `[motor1, motor2, motor3, motor4]` |
| `valid_mask` | `(N, W)` | All-True per window (windows are pre-filtered fully-valid) |
| `sample_period_s` | scalar | `1/240` |
| `system_dof` | scalar | 6 |
| `state_names` | (13,) | column labels for `x_meas` |
| `control_names` | (4,) | column labels for `control_meas` |
