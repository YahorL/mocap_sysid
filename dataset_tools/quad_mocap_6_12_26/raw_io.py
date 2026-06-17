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
