#!/usr/bin/env python3
"""Replay Glide camera streams from an MCAP recording as live ROS 2 topics.

Stands in for the robot's camera drivers: each stream comes out on the robot's own
topic (``/camera_up/color/image_raw``, ``/camera_down/color/image_raw``, ...) with the
same message type and the recorded timing, so downstream nodes can't tell a replay
from the live Glide. Streams are independent: a camera with fewer frames simply
publishes less often.

Examples
--------
::

    source env/activate_ros.sh
    python -m glide_bridge.ros.replay data/bags/bag.mcap --list     # what the bag holds
    python -m glide_bridge.ros.replay data/bags/bag.mcap            # up + down color
    python -m glide_bridge.ros.replay data/bags/bag.mcap --loop --rate 6
    python -m glide_bridge.ros.replay data/bags/bag.mcap --streams up_color up_depth
    python -m glide_bridge.ros.replay data/bags/bag.mcap --extra-topics /tf /tf_static
    python -m glide_bridge.ros.replay BAG --start-paused     # wait for "play" (see below)

Published (per stream, names from ``glide_bridge.topics.PRESETS["glide"]``)
-------------------------------------------------------------------------
``<stream base_topic>`` : sensor_msgs/msg/Image
    e.g. ``/camera_up/color/image_raw``. Recorded ``..._rfps`` topics lose the suffix.
    Raw images pass through untouched (encoding as recorded); CompressedImage
    recordings are decoded to ``rgb8``.
``<stream info_topic>`` : sensor_msgs/msg/CameraInfo
    e.g. ``/camera_up/color/camera_info``: the latest recorded intrinsics, re-sent with
    every frame of that stream and the same stamp, if the bag has them.
``/odom`` : nav_msgs/msg/Odometry
    As recorded, if the bag has it (``--no-nav`` to skip).
``/local_costmap/costmap`` : nav_msgs/msg/OccupancyGrid
    As recorded, if the bag has it (nav-mode bags; ``--no-nav`` to skip). With
    ``--synthetic-costmap`` the recorded one is replaced by the stand-in from
    :mod:`src.nav.synthetic_costmap` (``data/synthetic/<bag>/costmaps.npz``), published
    when its depth frame was captured.
``--extra-topics`` : as recorded
    Any other recorded topics (e.g. ``/tf``, ``/tf_static``, ``/imu``), with their
    recorded types, reliable QoS (``/tf_static`` also transient local, like a static
    broadcaster). ``/tf`` transforms are restamped one by one; ``/tf_static`` keeps its
    stamps.

Subscribed
----------
``/replay/control`` : std_msgs/msg/String
    ``"pause"`` holds playback after the message in flight, so every consumer keeps
    showing its last frame; ``"play"`` resumes with the recorded spacing (the replay
    clock skips the paused time). Reliable + transient local, so a latched sender
    reaches a replay started later. ``--start-paused`` waits for the first ``"play"``.
    The viewer's ``--controls`` window sends these.

Stamps
------
With restamping (the default), every message is stamped

.. math:: s' = \text{now} - (t_{log} - s) / \text{rate}

where :math:`s` is its recorded ``header.stamp`` and :math:`t_{log}` its log time: the
publish time, minus the recorded capture-to-log delay. A live driver stamps capture
time too, and keeping each topic's recorded offset is what lets a consumer pair a
depth frame with the ``/odom`` pose at the same moment. (The up camera's delay is
~250 ms, so viewer latencies include it, divided by ``rate``.)
"""

from __future__ import annotations

import argparse
import heapq
import json
import sys
import threading
import time
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.node import Node
from rclpy.publisher import Publisher
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rosidl_runtime_py.utilities import get_message
from builtin_interfaces.msg import Time
from nav_msgs.msg import OccupancyGrid, Odometry
from sensor_msgs.msg import CameraInfo, CompressedImage, Image
from std_msgs.msg import Header, String

from ..mcap_utils import list_topics
from . import DEFAULT_STREAMS, GLIDE_STREAMS, REPLAY_CONTROL_TOPIC
from .image_msgs import compressed_to_image
from .mcap_source import BagMessage, RecordedStream, find_recorded, iter_bag

ODOM_TOPIC: str = "/odom"
COSTMAP_TOPIC: str = "/local_costmap/costmap"
SYNTHETIC_DIR: Path = Path("data/synthetic")
TF_STATIC_TOPIC: str = "/tf_static"


def synthetic_costmaps(folder: Path) -> Iterator[BagMessage]:
    """Synthetic costmaps as OccupancyGrid messages, in time order.

    Parameters
    ----------
    folder : Path
        ``data/synthetic/<bag>``, written by :mod:`src.nav.synthetic_costmap`.

    Yields
    ------
    BagMessage
        On :data:`COSTMAP_TOPIC`, frame ``odom``; ``log_time_ns`` and ``header.stamp``
        are the depth frame's stamp (robot clock), so it is published when that frame
        was captured.
    """
    from src.nav.synthetic_costmap import to_occupancy    # lazy: pulls cv2 + mcap
    d = np.load(folder / "costmaps.npz")
    res = float(json.loads((folder / "meta.json").read_text())["params"]["resolution"])
    order: np.ndarray = np.argsort(d["stamp_ns"], kind="stable")
    for i in order:
        occ: np.ndarray = to_occupancy(d["cost"][i])               # (H, W) int8
        g = OccupancyGrid()
        ns = int(d["stamp_ns"][i])
        g.header.stamp = Time(sec=ns // 1_000_000_000, nanosec=ns % 1_000_000_000)
        g.header.frame_id = "odom"
        g.info.resolution = res
        g.info.height, g.info.width = occ.shape
        g.info.origin.position.x, g.info.origin.position.y = (float(v) for v in d["origin"][i])
        g.info.origin.orientation.w = 1.0
        g.data = occ.ravel().tolist()
        yield BagMessage(COSTMAP_TOPIC, "nav_msgs/msg/OccupancyGrid", ns, g)


class McapCameraReplay(Node):
    """Publish recorded camera streams on the robot's topics with recorded timing.

    Parameters
    ----------
    bag : Path
        Bag folder or ``.mcap`` file.
    streams : list of RecordedStream
        Streams to replay, from :func:`~glide_bridge.ros.mcap_source.find_recorded`.
    rate : float
        Playback speed multiplier; 1.0 is real time.
    restamp : bool
        Move ``header.stamp`` onto the replay clock (see the module's Stamps section).
        Needed for consumers to measure latency; turn off to keep sensor stamps.
    nav_topics : list of str
        Non-camera topics to republish as recorded (:data:`ODOM_TOPIC`,
        :data:`COSTMAP_TOPIC`), on the same timeline as the cameras.
    synthetic : Path, optional
        Synthetic costmap folder; its messages go out on :data:`COSTMAP_TOPIC`
        (don't also pass :data:`COSTMAP_TOPIC` in ``nav_topics``).
    extra_topics : dict[str, str], optional
        More recorded topics to republish as recorded: topic -> type name
        (``tf2_msgs/msg/TFMessage``). See the module's ``--extra-topics`` entry.
    start_paused : bool
        Hold before the first message until ``"play"`` arrives on
        :data:`~glide_bridge.ros.REPLAY_CONTROL_TOPIC`. The node must be spun (e.g. in a
        thread) for the control messages to arrive.

    Notes
    -----
    All streams share one clock. A message logged at bag time :math:`t_k` (ns, any
    stream) is published at wall time

    .. math:: w_k = w_0 + (t_k - t_0) / \\text{rate}

    where :math:`t_0` is the first logged message. Messages are read in log order, so
    the cameras interleave exactly as recorded. If decoding falls behind, messages go
    out immediately and the lag :math:`\\max(0, w_{now} - w_k)` is logged; nothing is
    skipped. A pause adds its length to :math:`w_0`, so playback resumes where it stopped.
    """

    def __init__(self, bag: Path, streams: list[RecordedStream], rate: float = 1.0,
                 restamp: bool = True, nav_topics: Sequence[str] = (),
                 synthetic: Path | None = None,
                 extra_topics: dict[str, str] | None = None,
                 start_paused: bool = False) -> None:
        super().__init__("mcap_camera_replay")
        self._playing = threading.Event()          # set = playing, clear = paused
        if not start_paused:
            self._playing.set()
        control_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                                 durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(String, REPLAY_CONTROL_TOPIC, self._on_control, control_qos)
        self.bag, self.streams, self.rate, self.restamp = bag, streams, rate, restamp
        self.synthetic = synthetic
        # Non-camera topic -> publisher. Nav2 publishes the costmap reliable; odom
        # subscribers on the robot are reliable too.
        self.nav_pubs: dict[str, Publisher] = {}
        nav_types = {ODOM_TOPIC: Odometry, COSTMAP_TOPIC: OccupancyGrid}
        for topic in [*nav_topics, *([COSTMAP_TOPIC] if synthetic else [])]:
            self.nav_pubs[topic] = self.create_publisher(nav_types[topic], topic,
                                                         QoSProfile(depth=5))
            self.get_logger().info(f"{topic}: " + (f"synthetic ({synthetic})"
                                   if topic == COSTMAP_TOPIC and synthetic else "as recorded"))
        latched = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.extra_pubs: dict[str, Publisher] = {}
        for topic, type_name in (extra_topics or {}).items():
            qos = latched if topic == TF_STATIC_TOPIC else QoSProfile(depth=10)
            self.extra_pubs[topic] = self.create_publisher(get_message(type_name), topic, qos)
            self.get_logger().info(f"{topic}: as recorded [{type_name}]")
        # recorded topic -> (stream, image publisher, info publisher or None)
        self.routes: dict[str, tuple[RecordedStream, Publisher, Publisher | None]] = {}
        self.info_of: dict[str, RecordedStream] = {}      # recorded info topic -> stream
        for rs in streams:
            image_pub = self.create_publisher(Image, rs.stream.base_topic,
                                              qos_profile_sensor_data)
            info_pub = None
            if rs.info_topic:
                info_pub = self.create_publisher(CameraInfo, rs.stream.info_topic,
                                                 qos_profile_sensor_data)
                self.info_of[rs.info_topic] = rs
            self.routes[rs.image_topic] = (rs, image_pub, info_pub)
            self.get_logger().info(
                f"{rs.stream.name}: {rs.image_topic} ({rs.count} frames) -> "
                f"{rs.stream.base_topic}"
                + (f" + {rs.stream.info_topic}" if info_pub else " (no CameraInfo)"))
        self.published: dict[str, int] = {rs.stream.name: 0 for rs in streams}
        self.published.update({t: 0 for t in self.nav_pubs})
        self.published.update({t: 0 for t in self.extra_pubs})
        self.max_lag_s = 0.0
        self.get_logger().info(f"{bag.name} at {rate}x real time")

    def _on_control(self, msg: String) -> None:
        """``"play"`` / ``"pause"`` from :data:`REPLAY_CONTROL_TOPIC`."""
        cmd = msg.data.strip().lower()
        if cmd == "play" and not self._playing.is_set():
            self._playing.set()
            self.get_logger().info("play")
        elif cmd == "pause" and self._playing.is_set():
            self._playing.clear()
            self.get_logger().info("paused")
        elif cmd not in ("play", "pause"):
            self.get_logger().warning(f"unknown control {msg.data!r} (want play / pause)")

    def _wait_while_paused(self) -> float:
        """Block while paused; return the seconds spent waiting (0 when playing)."""
        if self._playing.is_set():
            return 0.0
        t = time.monotonic()
        while not self._playing.wait(0.1):
            if not rclpy.ok():
                break
        return time.monotonic() - t

    def play_once(self) -> int:
        """Publish every recorded frame of every stream once.

        Returns
        -------
        int
            Image messages published in this pass (stops early on ROS shutdown).
        """
        recorded_nav = [t for t in self.nav_pubs if not (t == COSTMAP_TOPIC and self.synthetic)]
        topics = list(self.routes) + list(self.info_of) + recorded_nav + list(self.extra_pubs)
        messages: Iterator[BagMessage] = iter_bag(self.bag, topics)
        if self.synthetic is not None:
            messages = heapq.merge(messages, synthetic_costmaps(self.synthetic),
                                   key=lambda m: m.log_time_ns)
        latest_info: dict[str, CameraInfo] = {}           # stream name -> intrinsics
        t0_ns: int | None = None
        w0 = time.monotonic()
        last_log = w0
        n = 0
        for bm in messages:
            if not rclpy.ok():
                break
            if bm.topic in self.info_of:
                latest_info[self.info_of[bm.topic].stream.name] = bm.msg
                continue
            if t0_ns is None:
                t0_ns = bm.log_time_ns
            w0 += self._wait_while_paused()
            delay = w0 + (bm.log_time_ns - t0_ns) * 1e-9 / self.rate - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            else:
                self.max_lag_s = max(self.max_lag_s, -delay)

            if bm.topic in self.extra_pubs:
                if self.restamp and bm.topic != TF_STATIC_TOPIC:
                    if hasattr(bm.msg, "header"):
                        self._restamp(bm.msg.header, bm.log_time_ns)
                    for tr in getattr(bm.msg, "transforms", ()):      # tf2_msgs/TFMessage
                        self._restamp(tr.header, bm.log_time_ns)
                self.extra_pubs[bm.topic].publish(bm.msg)
                self.published[bm.topic] += 1
                continue
            if bm.topic in self.nav_pubs:
                if self.restamp:
                    self._restamp(bm.msg.header, bm.log_time_ns)
                self.nav_pubs[bm.topic].publish(bm.msg)
                self.published[bm.topic] += 1
                continue
            rs, image_pub, info_pub = self.routes[bm.topic]
            img: Image = (compressed_to_image(bm.msg) if isinstance(bm.msg, CompressedImage)
                          else bm.msg)
            if self.restamp:
                self._restamp(img.header, bm.log_time_ns)
            info = latest_info.get(rs.stream.name)
            if info_pub is not None and info is not None:
                info.header.stamp = img.header.stamp
                info_pub.publish(info)
            image_pub.publish(img)
            self.published[rs.stream.name] += 1
            n += 1

            now = time.monotonic()
            if now - last_log >= 5.0:
                counts = ", ".join(f"{k} {v}" for k, v in self.published.items())
                self.get_logger().info(f"published {counts}; max lag "
                                       f"{self.max_lag_s * 1e3:.0f} ms")
                last_log = now
        return n

    def _restamp(self, header: Header, log_time_ns: int) -> None:
        """Set ``header.stamp`` to now minus the recorded capture-to-log delay / rate.

        Parameters
        ----------
        header : Header
            Modified in place; its stamp is the recorded capture time on entry.
        log_time_ns : int
            The message's log time, ns, same (robot) clock as the recorded stamp.
        """
        recorded_ns = header.stamp.sec * 1_000_000_000 + header.stamp.nanosec
        delay_ns = max(log_time_ns - recorded_ns, 0) / self.rate
        now_ns = self.get_clock().now().nanoseconds - int(delay_ns)
        header.stamp = Time(sec=now_ns // 1_000_000_000, nanosec=now_ns % 1_000_000_000)


def parse_args(argv: Sequence[str] | None) -> tuple[argparse.Namespace, list[str]]:
    """Parse our options; everything else (``--ros-args ...``) is passed to rclpy."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                epilog="Run with --list first to see the bag's topics.")
    p.add_argument("bag", type=Path, help="bag folder or .mcap file")
    p.add_argument("--streams", nargs="+", default=DEFAULT_STREAMS,
                   choices=sorted(GLIDE_STREAMS), metavar="STREAM",
                   help=f"streams to replay (default: {' '.join(DEFAULT_STREAMS)}); "
                        f"choices: {', '.join(sorted(GLIDE_STREAMS))}")
    p.add_argument("--rate", type=float, default=1.0, help="playback speed, 1 = real time")
    p.add_argument("--loop", action="store_true", help="replay forever")
    p.add_argument("--keep-stamps", action="store_true",
                   help="publish recorded sensor stamps instead of the publish time")
    p.add_argument("--list", action="store_true", help="list the bag's topics and exit")
    p.add_argument("--no-nav", action="store_true",
                   help=f"don't republish {ODOM_TOPIC} and {COSTMAP_TOPIC}")
    p.add_argument("--synthetic-costmap", nargs="?", const="auto", default=None,
                   metavar="DIR", help=f"publish the synthetic costmap on {COSTMAP_TOPIC} "
                   f"instead of the recorded one; DIR defaults to {SYNTHETIC_DIR}/<bag>")
    p.add_argument("--extra-topics", nargs="+", default=[], metavar="TOPIC",
                   help="more recorded topics to republish as recorded, e.g. /tf /tf_static")
    p.add_argument("--start-paused", action="store_true",
                   help=f"publish nothing until 'play' arrives on {REPLAY_CONTROL_TOPIC}")
    return p.parse_known_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point: ``python -m glide_bridge.ros.replay BAG [options]``."""
    args, ros_args = parse_args(argv if argv is not None else sys.argv[1:])
    if args.list:
        for t, (ty, n) in sorted(list_topics(args.bag).items()):
            print(f"{n:8d}  {ty:35s}  {t}")
        return 0
    streams: list[RecordedStream] = []
    for name in args.streams:
        rs = find_recorded(args.bag, GLIDE_STREAMS[name])
        if rs is None:
            print(f"warning: no recording of {name} ({GLIDE_STREAMS[name].base_topic}) "
                  f"in {args.bag.name}; skipping", file=sys.stderr)
        else:
            streams.append(rs)
    if not streams:
        print("nothing to replay; run with --list to see the bag's topics", file=sys.stderr)
        return 1

    synthetic: Path | None = None
    if args.synthetic_costmap is not None:
        name = args.bag.name if args.bag.is_dir() else args.bag.parent.name
        synthetic = (SYNTHETIC_DIR / name if args.synthetic_costmap == "auto"
                     else Path(args.synthetic_costmap))
        if not (synthetic / "costmaps.npz").exists():
            print(f"no synthetic costmap at {synthetic}; make one with "
                  f"src/nav/synthetic_costmap.py", file=sys.stderr)
            return 1
    nav_topics: list[str] = []
    if not args.no_nav:
        recorded = list_topics(args.bag)
        nav_topics = [t for t in (ODOM_TOPIC, COSTMAP_TOPIC)
                      if t in recorded and not (t == COSTMAP_TOPIC and synthetic)]

    extra: dict[str, str] = {}
    if args.extra_topics:
        recorded_types = list_topics(args.bag)
        for topic in args.extra_topics:
            if topic not in recorded_types:
                print(f"warning: {topic} not in {args.bag.name}; skipping", file=sys.stderr)
            elif topic in (ODOM_TOPIC, COSTMAP_TOPIC) or any(
                    topic in (rs.image_topic, rs.info_topic) for rs in streams):
                print(f"warning: {topic} is already replayed; ignoring it in --extra-topics",
                      file=sys.stderr)
            else:
                extra[topic] = recorded_types[topic][0]

    rclpy.init(args=["replay", *ros_args])
    node = McapCameraReplay(args.bag, streams, args.rate, restamp=not args.keep_stamps,
                            nav_topics=nav_topics, synthetic=synthetic, extra_topics=extra,
                            start_paused=args.start_paused)
    # Spin in a thread so play / pause messages arrive while play_once() publishes.
    executor = SingleThreadedExecutor()
    executor.add_node(node)

    def spin() -> None:
        try:
            executor.spin()
        except ExternalShutdownException:
            pass

    spin_thread = threading.Thread(target=spin, daemon=True)
    spin_thread.start()
    if args.start_paused:
        node.get_logger().info(f"paused: waiting for 'play' on {REPLAY_CONTROL_TOPIC}")
    # Give subscribers a moment to discover the publishers so frame 0 isn't lost.
    time.sleep(0.5)
    try:
        passes = 0
        while rclpy.ok():
            n = node.play_once()
            passes += 1
            node.get_logger().info(f"pass {passes} done: {n} frames")
            if not args.loop or n == 0:
                break
    except KeyboardInterrupt:
        pass
    except Exception:
        # A signal (Ctrl-C, kill) shuts the rclpy context down mid-publish; that's a
        # normal stop. Anything else is a real error.
        if rclpy.ok():
            raise
    finally:
        # print, not the ROS logger: the context may already be shut down here.
        counts = ", ".join(f"{k} {v}" for k, v in node.published.items())
        print(f"published {counts}; max lag {node.max_lag_s * 1e3:.0f} ms")
        executor.shutdown()
        if rclpy.ok():
            rclpy.shutdown()
        spin_thread.join(timeout=2.0)
        node.destroy_node()
    return 0


if __name__ == "__main__":
    sys.exit(main())
