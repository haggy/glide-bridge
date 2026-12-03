#!/usr/bin/env python3
"""Republish topics from a glide_link relay as local ROS 2 topics: the live twin of the replay.

``robot/glide_link_relay.py`` serves the robot's topics over one TCP connection (the
robot's DDS is localhost-only). This node connects to it, subscribes to a set of topics,
and republishes each one on the laptop **under the same name, with the same message
type**, so the viewer and the planner run unchanged on a bag replay or on the live robot.
It also publishes link statistics on :data:`STATS_TOPIC` for
:mod:`glide_bridge.ros.link_viewer`.

Examples
--------
::

    source env/activate_ros.sh
    python -m glide_bridge.ros.live_source                     # robot at GLIDE_HOST / 10.42.0.45
    python -m glide_bridge.ros.live_source --host localhost    # a local relay (demos/link_demo.sh)
    python -m glide_bridge.ros.live_source --max-rate /camera_up/depth/image_raw=3
    python -m glide_bridge.ros.live_source --topics /odom /imu   # only these

Default topics (what the affordance + navfn pipeline needs, plus tf)::

    /camera_up/color/image_raw   /camera_up/depth/image_raw   /camera_up/color/camera_info
    /odom   /local_costmap/costmap   /tf   /tf_static

Conversions (relay wire encoding -> published message)
------------------------------------------------------
``jpeg`` / ``png`` color : ``sensor_msgs/Image`` ``rgb8`` (``mono8`` for 8-bit gray).
``png16`` depth : ``sensor_msgs/Image`` ``16UC1``, millimetres (32FC1 sources too: the
    relay already converted them to mm).
``grid`` : ``nav_msgs/OccupancyGrid`` rebuilt cell for cell (asked for with
    ``grid_png``; an older relay sends JSON, which is handled too).
``json`` : the recorded type, filled with ``set_message_fields`` (exact round trip).
``passthru`` : ``sensor_msgs/CompressedImage``.

Header stamps and frame ids are the robot's, untouched, so consumers can still pair
messages by stamp. QoS: images and ``camera_info`` best effort (as the cameras), ``/tf``
reliable depth 100, ``/tf_static`` reliable + transient local (late joiners get it), the
rest reliable depth 10.

Statistics (``std_msgs/String`` JSON on :data:`STATS_TOPIC`, 1 Hz)
-------------------------------------------------------------------
Per topic, over the last :data:`WINDOW_S` seconds:

- ``robot_hz``: rate the relay *received* the topic on the robot,
  ``(seq_last - seq_first) / (recv_last - recv_first)`` from the relay's ``seq`` counter
  and its receive times (so a ``--max-rate`` cap doesn't hide the source rate).
- ``link_hz``: rate messages arrived here; ``kb_s``: payload kB/s.
- ``link_ms``: median ``t_here - t_relay_recv``: relay queue + network + decode. On the
  real robot this includes the robot-laptop clock offset.
- ``dropped``: ``seq`` gaps on uncapped topics (the relay keeps only the newest image per
  client, so gaps mean the link or this node fell behind).
- ``min_link_ms``: smallest ``t_here - t_relay_recv`` in the window.

And for the whole link, ``clock_offset_s``: an estimate of laptop clock minus robot clock,
the smallest ``t_here - t_relay_recv`` over all topics in the last
:data:`OFFSET_WINDOW_S` s. The fastest message's trip (relay queue + network + decode) is
a few ms on loopback and ~10-50 ms on Wi-Fi, so this is the offset plus that minimum
delay: subtracting it from a latency measured against robot stamps gives the latency
above the link's best case, close enough when the clocks are hours or days apart (the
robot's clock isn't NTP-synced). ``null`` until something arrives.

The link reconnects every 2 s if the relay goes away.
"""

from __future__ import annotations

import argparse
import array
import io
import json
import math
import os
import statistics
import sys
import threading
import time
from collections import deque
from typing import Any, Sequence

import numpy as np
import numpy.typing as npt
import rclpy
from builtin_interfaces.msg import Time
from nav_msgs.msg import OccupancyGrid
from PIL import Image as PILImage
from rclpy.node import Node
from rclpy.publisher import Publisher
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rosidl_runtime_py.set_message import set_message_fields
from rosidl_runtime_py.utilities import get_message
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import String

from ..link import DEFAULT_PORT, GlideLink
from .image_msgs import numpy_to_image

STATS_TOPIC: str = "/glide_link/stats"
DEFAULT_HOST: str = os.environ.get("GLIDE_HOST", "10.42.0.45")
DEFAULT_TOPICS: tuple[str, ...] = (
    "/camera_up/color/image_raw", "/camera_up/depth/image_raw", "/camera_up/color/camera_info",
    "/odom", "/local_costmap/costmap", "/tf", "/tf_static")
WINDOW_S: float = 5.0          # rate/latency window, s
RECONNECT_S: float = 2.0
OFFSET_WINDOW_S: float = 30.0  # clock offset estimate window, s


def to_time(stamp_s: float | None) -> Time:
    """Seconds (float, robot clock) -> ``builtin_interfaces/Time``; None -> zero."""
    if stamp_s is None or not math.isfinite(stamp_s):
        return Time()
    sec = int(math.floor(stamp_s))
    return Time(sec=sec, nanosec=min(int(round((stamp_s - sec) * 1e9)), 999_999_999))


def _nan_for_none(o: Any) -> Any:
    """The relay's JSON writes non-finite floats as null; turn them back into NaN."""
    if o is None:
        return math.nan
    if isinstance(o, dict):
        return {k: _nan_for_none(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_nan_for_none(v) for v in o]
    return o


def qos_for(topic: str, type_name: str) -> QoSProfile:
    """Publisher QoS matching the robot's: see the module docstring."""
    if type_name in ("sensor_msgs/msg/Image", "sensor_msgs/msg/CompressedImage",
                     "sensor_msgs/msg/CameraInfo"):
        return qos_profile_sensor_data
    if topic == "/tf_static":
        return QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE,
                          durability=DurabilityPolicy.TRANSIENT_LOCAL)
    return QoSProfile(depth=100 if topic == "/tf" else 10)


def to_ros(header: dict, payload: bytes) -> Any:
    """Turn one relay message into the ROS message to publish.

    Parameters
    ----------
    header : dict
        Relay message header (``enc``, ``type``, ``stamp``, ``frame_id``, ...).
    payload : bytes
        Encoded message.

    Returns
    -------
    Any
        A message of type ``header["type"]`` (see the module's Conversions section).

    Raises
    ------
    ValueError
        Unknown wire encoding.
    """
    enc = header.get("enc")
    stamp = to_time(header.get("stamp"))
    frame_id = header.get("frame_id", "")
    if enc == "json":
        msg = get_message(header["type"])()
        set_message_fields(msg, _nan_for_none(json.loads(payload)))
        return msg
    if enc == "passthru":
        msg = CompressedImage()
        msg.header.stamp, msg.header.frame_id = stamp, frame_id
        msg.format, msg.data = header.get("format", ""), payload
        return msg
    if enc == "grid":
        info = header["info"]
        img = PILImage.open(io.BytesIO(payload))
        cells: npt.NDArray[np.int8] = np.array(img, dtype=np.uint8).view(np.int8)  # (H, W)
        g = OccupancyGrid()
        g.header.stamp, g.header.frame_id = stamp, frame_id
        g.info.resolution = float(info["resolution"])
        g.info.width, g.info.height = int(info["width"]), int(info["height"])
        set_message_fields(g.info.origin, info["origin"])
        g.data = array.array("b", cells.ravel().tobytes())    # int8[]: as rclpy stores it
        return g
    if enc == "png16":
        depth: npt.NDArray[np.uint16] = np.array(PILImage.open(io.BytesIO(payload)), np.uint16)
        encoding = "16UC1" if header.get("unit") == "mm" else header.get("src_encoding", "mono16")
        return numpy_to_image(depth, encoding if encoding in ("16UC1", "mono16") else "16UC1",
                              stamp, frame_id)
    if enc in ("jpeg", "png"):
        img = PILImage.open(io.BytesIO(payload))
        if img.mode == "L":
            src = header.get("src_encoding", "mono8")
            return numpy_to_image(np.asarray(img), src if src in ("mono8", "8UC1") else "mono8",
                                  stamp, frame_id)
        rgb: npt.NDArray[np.uint8] = np.asarray(img.convert("RGB"))         # (H, W, 3)
        return numpy_to_image(rgb, "rgb8", stamp, frame_id)
    raise ValueError(f"unknown relay encoding {enc!r}")


class TopicStats:
    """Arrival bookkeeping for one topic; see the module's Statistics section."""

    def __init__(self, topic: str, max_rate: float) -> None:
        self.topic, self.max_rate = topic, max_rate
        self.type = ""
        self.enc = ""
        self.count = 0
        self.dropped = 0
        self.errors = 0
        self.last_error = ""
        self._last_seq: int | None = None
        # (t_here, t_relay_recv, seq, payload bytes)
        self._hist: deque[tuple[float, float, int, int]] = deque(maxlen=2000)
        self._lock = threading.Lock()

    def add(self, header: dict, nbytes: int, now: float) -> None:
        """Record one received message (``now`` = local ``time.time()``)."""
        seq = int(header.get("seq") or 0)
        with self._lock:
            self.type, self.enc = header.get("type", self.type), header.get("enc", self.enc)
            if not self.max_rate and self._last_seq is not None and seq > self._last_seq + 1:
                self.dropped += seq - self._last_seq - 1
            self._last_seq = seq
            self.count += 1
            self._hist.append((now, float(header.get("recv") or now), seq, nbytes))

    def error(self, text: str) -> None:
        with self._lock:
            self.errors += 1
            self.last_error = text

    def summary(self, now: float) -> dict[str, Any]:
        """Rates and latency over the last :data:`WINDOW_S` s (0 / None if too few)."""
        with self._lock:
            h = [e for e in self._hist if now - e[0] <= WINDOW_S]
            out: dict[str, Any] = {"type": self.type, "enc": self.enc, "count": self.count,
                                   "dropped": self.dropped, "errors": self.errors,
                                   "last_error": self.last_error, "max_rate": self.max_rate,
                                   "age_s": now - self._hist[-1][0] if self._hist else None}
        out.update(robot_hz=0.0, link_hz=0.0, kb_s=0.0, link_ms=None, min_link_ms=None)
        if len(h) >= 2:
            dt_here, dt_relay = h[-1][0] - h[0][0], h[-1][1] - h[0][1]
            if dt_here > 0:
                out["link_hz"] = (len(h) - 1) / dt_here
            if dt_relay > 0:
                out["robot_hz"] = (h[-1][2] - h[0][2]) / dt_relay
            out["kb_s"] = sum(e[3] for e in h[1:]) / max(dt_here, 1e-9) / 1e3
        if h:
            out["link_ms"] = 1e3 * statistics.median(e[0] - e[1] for e in h)
            out["min_link_ms"] = 1e3 * min(e[0] - e[1] for e in h)
        return out


class LiveSource(Node):
    """Relay client that republishes every message as a local ROS 2 message.

    Parameters
    ----------
    host, port : str, int
        Relay address.
    topics : dict[str, float]
        Topic -> relay rate cap in Hz (0 = every message).
    """

    def __init__(self, host: str, port: int, topics: dict[str, float]) -> None:
        super().__init__("glide_link_live_source")
        self.host, self.port, self.topics = host, port, topics
        self.stats: dict[str, TopicStats] = {t: TopicStats(t, r) for t, r in topics.items()}
        self.pubs: dict[str, Publisher] = {}
        self.stats_pub = self.create_publisher(String, STATS_TOPIC, 10)
        self.link: GlideLink | None = None
        self.connected_since: float | None = None
        self.status = "connecting"
        self._bytes_prev: tuple[float, int] = (time.time(), 0)
        self._mb_s = 0.0
        self._last_log = 0.0
        self._min_delays: deque[tuple[float, float]] = deque()   # (t, min link delay s)
        self._stop = threading.Event()
        self.create_timer(1.0, self._publish_stats)
        threading.Thread(target=self._link_loop, daemon=True).start()

    def stop(self) -> None:
        self._stop.set()
        if self.link is not None:
            self.link.close()

    # --- relay side (link reader thread)
    def _link_loop(self) -> None:
        """Connect, subscribe, wait for the link to drop, repeat."""
        while not self._stop.is_set():
            try:
                link = GlideLink(self.host, self.port)
            except OSError as exc:
                self.status = f"no relay at {self.host}:{self.port} ({exc.strerror or exc})"
                self._stop.wait(RECONNECT_S)
                continue
            link.add_listener(self._on_message)
            for topic, rate in self.topics.items():
                link.subscribe(topic, max_rate=rate, decode=False, grid_png=True)
            self.link, self.connected_since = link, time.time()
            self._bytes_prev = (time.time(), 0)
            self.status = "connected"
            self.get_logger().info(f"connected to relay {self.host}:{self.port} "
                                   f"({link.hello.get('host', '?')}); {len(self.topics)} topics")
            while link.connected and not self._stop.is_set():
                time.sleep(0.2)
            if not self._stop.is_set():
                self.status = f"disconnected ({link.disconnect_reason or 'closed'})"
                self.get_logger().warning(f"relay link lost: {self.status}; reconnecting")
            self.connected_since = None
            self._stop.wait(RECONNECT_S)

    def _on_message(self, header: dict, payload: bytes) -> None:
        """GlideLink listener: convert and publish one message."""
        now = time.time()
        topic = header.get("topic", "")
        st = self.stats.get(topic)
        if st is None:
            return
        st.add(header, len(payload), now)
        try:
            msg = to_ros(header, payload)
            pub = self.pubs.get(topic)
            if pub is None:
                pub = self.pubs[topic] = self.create_publisher(
                    type(msg), topic, qos_for(topic, header.get("type", "")))
                self.get_logger().info(f"publishing {topic} [{header.get('type')}, "
                                       f"wire {header.get('enc')}]")
            pub.publish(msg)
        except Exception as exc:                                # keep the link alive
            st.error(f"{type(exc).__name__}: {exc}")

    # --- stats (executor thread)
    def _publish_stats(self) -> None:
        now = time.time()
        link = self.link
        total = link.bytes_received if link is not None and link.connected else 0
        t0, b0 = self._bytes_prev
        if total >= b0 and now > t0:
            self._mb_s = (total - b0) / (now - t0) / 1e6
        self._bytes_prev = (now, total)
        topics = {t: s.summary(now) for t, s in self.stats.items()}
        mins = [v["min_link_ms"] for v in topics.values() if v["min_link_ms"] is not None]
        if mins:
            self._min_delays.append((now, min(mins) / 1e3))
        while self._min_delays and now - self._min_delays[0][0] > OFFSET_WINDOW_S:
            self._min_delays.popleft()
        offset = min(d for _, d in self._min_delays) if self._min_delays else None
        doc = {"host": f"{self.host}:{self.port}",
               "relay_host": link.hello.get("host", "") if link is not None else "",
               "status": self.status, "t": now, "mb_s": self._mb_s,
               "connected_s": now - self.connected_since if self.connected_since else None,
               "clock_offset_s": offset, "topics": topics}
        self.stats_pub.publish(String(data=json.dumps(doc)))
        if now - self._last_log >= 10.0:
            self._last_log = now
            rates = ", ".join(f"{t.rsplit('/', 2)[-2] if t.count('/') > 1 else t.strip('/')}"
                              f" {s['link_hz']:.1f}/{s['robot_hz']:.1f}"
                              for t, s in doc["topics"].items())
            self.get_logger().info(f"{self.status}, {self._mb_s:.2f} MB/s; Hz here/robot: {rates}")


def parse_args(argv: Sequence[str] | None) -> tuple[argparse.Namespace, list[str]]:
    """Parse our options; everything else (``--ros-args ...``) is passed to rclpy."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--host", default=DEFAULT_HOST,
                   help=f"relay host: robot IP or localhost (default $GLIDE_HOST or {DEFAULT_HOST})")
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--topics", nargs="+", default=list(DEFAULT_TOPICS), metavar="TOPIC",
                   help="topics to republish (default: %(default)s)")
    p.add_argument("--max-rate", nargs="+", default=[], metavar="TOPIC=HZ",
                   help="relay-side rate caps, e.g. /camera_up/depth/image_raw=3")
    return p.parse_known_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point: ``python -m glide_bridge.ros.live_source [options]``."""
    args, ros_args = parse_args(argv if argv is not None else sys.argv[1:])
    topics: dict[str, float] = {t: 0.0 for t in args.topics}
    for spec in args.max_rate:
        topic, _, hz = spec.partition("=")
        if topic not in topics or not hz:
            print(f"--max-rate {spec!r}: expected TOPIC=HZ for one of --topics", file=sys.stderr)
            return 2
        topics[topic] = float(hz)
    rclpy.init(args=["live_source", *ros_args])
    node = LiveSource(args.host, args.port, topics)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except Exception:
        if rclpy.ok():           # a signal shut the context down mid-spin: normal stop
            raise
    finally:
        node.stop()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
