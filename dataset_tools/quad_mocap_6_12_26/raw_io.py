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


# ESC instances 8,9,10,11 correspond to motors 1..4 (servo outputs 9..12).
ESC_INSTANCES = (8, 9, 10, 11)


def read_bin(bin_path: Path) -> dict:
    """Read ESC RPM (motor input), RCIN (pilot stick command), IMU gyro, ATT,
    armed window, and params.

    Returns:
      esc:   {"t": [n] us, "rpm": [n,4]}  RPM resampled is NOT done here; the four
             instance streams are merged onto the union of ESC timestamps by
             nearest-previous hold so every row has all four motors.
      rcin:  {"t": [j] us, "pwm": [j,4]}  pilot RC input channels 1..4
             (roll, pitch, throttle, yaw) in PWM microseconds. This is the
             *command* used as the input of the quad_mocap_6_12_26_stick dataset.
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
    rc_t, rc_pwm = [], []
    params: dict[str, float] = {}
    disarm_us = None
    rpm_seen_us: list[int] = []

    while True:
        msg = m.recv_match(type=["ESC", "IMU", "ATT", "PARM", "ARM", "RCIN"], blocking=False)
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
        elif t == "RCIN":   # pilot sticks: C1 roll, C2 pitch, C3 throttle, C4 yaw
            rc_t.append(d["TimeUS"])
            rc_pwm.append((d["C1"], d["C2"], d["C3"], d["C4"]))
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
        "rcin": {"t": np.asarray(rc_t, float), "pwm": np.asarray(rc_pwm, float)},
        "gyro": {"t": np.asarray(g_t, float), "pqr": np.asarray(g_pqr, float)},
        "att": {"t": np.asarray(a_t, float), "rpy": np.asarray(a_rpy, float)},
        "armed_window_us": (armed_start, armed_end),
        "params": params,
    }
