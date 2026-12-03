#!/usr/bin/env python3
"""glide_link relay: serve ROS 2 topics to a laptop over one TCP connection.

Runs on the Glide robot (ROS 2 Humble, Python 3.11) or next to a simulator.
Needs only rclpy, rosidl_runtime_py, numpy and OpenCV, which the robot already
has, so nothing is installed on the robot.

Wire format (both directions): every frame is
    !II  header_len, payload_len
    header_len bytes of UTF-8 JSON
    payload_len bytes of payload
Client -> relay headers:
    {"op": "subscribe", "topics": [{"topic": "/x", "max_rate": 6, "lossless": false,
                                    "grid_png": false}]}
    {"op": "unsubscribe", "topics": ["/x"]}
    {"op": "list"}                         -> relay answers {"op": "topics", ...}
Relay -> client headers:
    {"op": "hello", "proto": 1, "host": ..., "topics": {name: type}}
    {"op": "msg", "topic", "type", "seq", "stamp", "recv", "enc", ...}
      enc "jpeg"     payload is a JPEG (color, RGB order once decoded)
      enc "png"      payload is a PNG (8-bit mono/labels or 8-bit color)
      enc "png16"    payload is a 16-bit PNG; header "unit" says "mm" for depth
      enc "json"     payload is the message as JSON
      enc "passthru" payload is a CompressedImage's bytes; header "format"
      enc "grid"     payload is a PNG of an OccupancyGrid's int8 cells (as uint8 bytes,
                     row 0 = first row of ``data``); header "info" holds resolution,
                     width, height and origin. Only for subscriptions with "grid_png";
                     others get the grid as JSON (~0.5-1 MB per 420x420 costmap).
    {"op": "status", "topic", "state": "waiting"|"subscribed", ...}
Only the newest message per topic is kept for each client, so a slow Wi-Fi
link drops old frames instead of building a backlog. "seq" counts messages the
relay received on that topic, so gaps show where frames were dropped.

Threading: ROS callbacks run on a MultiThreadedExecutor with one mutually exclusive
callback group per topic: topics run in parallel, so small messages (/odom, /tf)
never wait behind an image, while each topic's messages stay in order. Images and
costmaps (when sent as PNG) are only stored in the callback; each such topic has an
encoder thread that encodes the newest stored message, so a slow encode skips frames
of that topic only. Those topics are subscribed raw (serialized bytes) and only the
message the encoder takes is deserialized: building a ~700 KB Python Image for every
frame, including the skipped ones, was a large share of the relay's CPU. On the robot (load ~16) the single-threaded version received
/odom and /tf at ~3 Hz instead of 30 and ~77 Hz (2026-12-03).

Usage on the robot: run via run_relay.sh, which sets the same DDS environment
as glide_launch.service.
"""

from __future__ import annotations

import argparse
import json
import math
import socket
import struct
import threading
import time
from collections import OrderedDict
from typing import Any

import cv2
import numpy as np
import rclpy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.convert import message_to_ordereddict
from rosidl_runtime_py.utilities import get_message

PROTO = 1
HDR = struct.Struct("!II")
MAX_HEADER = 1 << 20
COLOR_ENCODINGS = {"rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4}
# Message types that are too large to send as JSON unless asked for explicitly.
HEAVY_TYPES = {"sensor_msgs/msg/PointCloud2", "sensor_msgs/msg/LaserScan"}
# Types encoded on a per-topic worker thread instead of in the ROS callback.
WORKER_TYPES = {"sensor_msgs/msg/Image", "nav_msgs/msg/OccupancyGrid"}

# Best effort + volatile is compatible with every publisher QoS.
SUB_QOS = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=2,
                     reliability=ReliabilityPolicy.BEST_EFFORT,
                     durability=DurabilityPolicy.VOLATILE)


# --------------------------------------------------------------------- encoding

def _jsonable(o: Any) -> Any:
    """``json.dumps`` fallback: bytes/arrays/sequences -> lists, non-finite floats -> None."""
    if isinstance(o, (bytes, bytearray)):
        return list(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, float) and not math.isfinite(o):
        return None
    try:
        return list(o)
    except TypeError:
        return str(o)


def _stamp(msg: Any) -> float | None:
    """Header stamp of a ROS message in seconds, or None if it has no header."""
    h = getattr(msg, "header", None)
    if h is None:
        return None
    return h.stamp.sec + h.stamp.nanosec * 1e-9


def _image_array(msg: Any) -> np.ndarray:
    """Convert a ``sensor_msgs/Image`` to a numpy array.

    Parameters
    ----------
    msg : sensor_msgs.msg.Image
        Raw image message.

    Returns
    -------
    np.ndarray
        (H, W) or (H, W, C) array in native byte order; dtype follows the encoding
        (uint8 color/mono, uint16 for 16UC1/mono16, float32 for 32FC1).

    Notes
    -----
    Rows may be padded: each row is ``msg.step`` bytes, of which only
    ``width * channels * itemsize`` hold pixels.
    """
    enc = msg.encoding.lower()
    if enc in ("16uc1", "mono16"):
        dtype, ch = np.dtype(np.uint16), 1
    elif enc == "32fc1":
        dtype, ch = np.dtype(np.float32), 1
    elif enc in COLOR_ENCODINGS:
        dtype, ch = np.dtype(np.uint8), COLOR_ENCODINGS[enc]
    elif enc in ("mono8", "8uc1"):
        dtype, ch = np.dtype(np.uint8), 1
    elif enc == "8uc3":
        dtype, ch = np.dtype(np.uint8), 3
    else:
        raise ValueError(f"unsupported image encoding {msg.encoding!r}")
    if msg.is_bigendian:
        dtype = dtype.newbyteorder(">")
    h, w = msg.height, msg.width
    # msg.data is an array.array (rclpy) or bytes: both expose the buffer protocol, so no
    # copy here; the slice below is copied once.
    row: np.ndarray = np.frombuffer(msg.data, np.uint8).reshape(h, msg.step)  # (H, step) bytes
    row = row[:, : w * ch * dtype.itemsize]
    arr: np.ndarray = row.copy().view(dtype).reshape((h, w, ch) if ch > 1 else (h, w))
    return arr.astype(dtype.newbyteorder("="), copy=False)


def encode_image(msg: Any, lossless: bool, quality: int) -> tuple[dict, bytes]:
    """Encode a ``sensor_msgs/Image`` for the wire.

    Parameters
    ----------
    msg : sensor_msgs.msg.Image
        Image to encode.
    lossless : bool
        PNG instead of JPEG for color images.
    quality : int
        JPEG quality (0-100) for lossy color.

    Returns
    -------
    meta : dict
        Header fields: width, height, src_encoding, frame_id, enc (jpeg | png |
        png16) and, for png16, unit (mm | raw).
    payload : bytes
        Encoded image.

    Notes
    -----
    Mono/IR/label images are always PNG so labels survive. float32 depth (m) is
    sent as 16-bit PNG in millimetres: ``mm = clip(round(1000 * m), 0, 65535)``
    with NaN/inf mapped to 0 (no reading).
    """
    enc = msg.encoding.lower()
    arr: np.ndarray = _image_array(msg)
    meta: dict = {"width": msg.width, "height": msg.height, "src_encoding": msg.encoding,
            "frame_id": msg.header.frame_id}
    if enc in COLOR_ENCODINGS:
        if enc.startswith("rgb"):
            bgr: np.ndarray = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR if arr.shape[2] == 4 else cv2.COLOR_RGB2BGR)
        else:
            bgr = arr[..., :3]
        if lossless:
            ok, buf = cv2.imencode(".png", bgr, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            meta["enc"] = "png"
        else:
            ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
            meta["enc"] = "jpeg"
    elif enc == "8uc3":
        ok, buf = cv2.imencode(".png", arr, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        meta["enc"] = "png"
    elif arr.dtype == np.uint8:
        # mono / IR / segmentation labels: always lossless so labels survive.
        ok, buf = cv2.imencode(".png", arr, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        meta["enc"] = "png"
    else:
        if arr.dtype == np.float32:      # metres -> millimetres
            mm = np.nan_to_num(arr * 1000.0, nan=0.0, posinf=0.0, neginf=0.0)
            arr = np.clip(mm, 0, 65535).astype(np.uint16)
        ok, buf = cv2.imencode(".png", arr, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        meta["enc"] = "png16"
        meta["unit"] = "mm" if enc in ("16uc1", "32fc1") else "raw"
    if not ok:
        raise ValueError("image encoding failed")
    return meta, buf.tobytes()


def encode_grid(msg: Any) -> tuple[dict, bytes]:
    """Encode a ``nav_msgs/OccupancyGrid`` as a lossless PNG.

    Parameters
    ----------
    msg : nav_msgs.msg.OccupancyGrid
        Grid with ``data`` row-major, ``info.height`` rows of ``info.width`` cells.

    Returns
    -------
    meta : dict
        ``enc = "grid"``, ``frame_id`` and ``info``: resolution (m/cell), width,
        height, origin ``{"position": {x, y, z}, "orientation": {x, y, z, w}}``.
    payload : bytes
        8-bit grayscale PNG, (height, width), each pixel the cell's int8 value
        reinterpreted as uint8 (-1 unknown -> 255), so every value survives.

    Notes
    -----
    Costmaps are mostly runs of identical values, so the PNG is typically tens of KB
    where JSON is ~0.5-1 MB for 420 x 420 cells.
    """
    h, w = msg.info.height, msg.info.width
    cells: np.ndarray = np.asarray(msg.data, dtype=np.int8).reshape(h, w)   # (H, W) int8
    ok, buf = cv2.imencode(".png", cells.view(np.uint8), [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise ValueError("grid encoding failed")
    o = msg.info.origin
    info = {"resolution": msg.info.resolution, "width": w, "height": h,
            "origin": {"position": {"x": o.position.x, "y": o.position.y, "z": o.position.z},
                       "orientation": {"x": o.orientation.x, "y": o.orientation.y,
                                       "z": o.orientation.z, "w": o.orientation.w}}}
    return {"enc": "grid", "frame_id": msg.header.frame_id, "info": info}, buf.tobytes()


def encode_message(msg: Any, type_name: str, lossless: bool,
                   quality: int, grid_png: bool = False) -> tuple[dict, bytes]:
    """Encode any ROS message: images via :func:`encode_image`, CompressedImage
    passed through, OccupancyGrid via :func:`encode_grid` if ``grid_png``, everything
    else as JSON. Returns (header fields, payload)."""
    if grid_png and type_name == "nav_msgs/msg/OccupancyGrid":
        return encode_grid(msg)
    if type_name == "sensor_msgs/msg/Image":
        return encode_image(msg, lossless, quality)
    if type_name == "sensor_msgs/msg/CompressedImage":
        return ({"enc": "passthru", "format": msg.format, "frame_id": msg.header.frame_id},
                bytes(msg.data))
    d = message_to_ordereddict(msg, truncate_length=None)
    return {"enc": "json"}, json.dumps(d, default=_jsonable).encode()


# ---------------------------------------------------------------------- framing

def pack(header: dict, payload: bytes = b"") -> bytes:
    """Frame a message: ``!II`` (header_len, payload_len), JSON header, payload."""
    h = json.dumps(header, default=_jsonable).encode()
    return HDR.pack(len(h), len(payload)) + h + payload


def recv_exact(sock: socket.socket, n: int) -> bytes:
    """Read exactly ``n`` bytes; raises ConnectionError if the peer closes first."""
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("peer closed")
        buf += chunk
    return bytes(buf)


def recv_frame(sock: socket.socket) -> tuple[dict, bytes]:
    """Read one framed message. Returns (JSON header, payload bytes)."""
    hl, pl = HDR.unpack(recv_exact(sock, HDR.size))
    if hl > MAX_HEADER:
        raise ConnectionError("header too large")
    header = json.loads(recv_exact(sock, hl))
    payload = recv_exact(sock, pl) if pl else b""
    return header, payload


# ---------------------------------------------------------------------- clients

class Client:
    """One connected laptop: its subscriptions and an outgoing queue drained by
    :meth:`writer` on its own thread."""

    def __init__(self, sock: socket.socket, addr: tuple[str, int], relay: "Relay") -> None:
        self.sock, self.addr, self.relay = sock, addr, relay
        self.subs: dict[str, dict] = {}   # topic -> {max_rate, lossless, grid_png, last_sent}
        self.pending: "OrderedDict[str, list[bytes]]" = OrderedDict()
        self.control: list[bytes] = []
        self.cv = threading.Condition()
        self.alive = True
        self.sent_bytes = 0

    def wants(self, topic: str, now: float) -> dict | None:
        """Subscription settings if this client should get ``topic`` now (rate cap
        honoured with 5% slack), else None."""
        s = self.subs.get(topic)
        if s is None:
            return None
        rate = s.get("max_rate") or 0
        if rate > 0 and now - s["last_sent"] < 1.0 / rate * 0.95:
            return None
        return s

    def offer(self, topic: str, frame: bytes, now: float, keep_all: bool = False) -> None:
        """Queue a packed frame for sending.

        Parameters
        ----------
        topic : str
            Topic the frame belongs to.
        frame : bytes
            Packed frame (see :func:`pack`).
        now : float
            Current time.time(), recorded for the rate cap.
        keep_all : bool
            Queue up to 500 messages instead of keeping only the newest. Used for
            small JSON messages so odometry and IMU arrive complete; images keep
            only the newest frame.
        """
        with self.cv:
            sub = self.subs.get(topic)
            if sub is None:          # unsubscribed meanwhile
                return
            sub["last_sent"] = now
            q = self.pending.get(topic)
            if keep_all and q is not None:
                q.append(frame)
                del q[:-500]
            else:
                self.pending[topic] = [frame]
            self.pending.move_to_end(topic)
            self.cv.notify()

    def send_control(self, frame: bytes) -> None:
        with self.cv:
            self.control.append(frame)
            self.cv.notify()

    def writer(self) -> None:
        """Thread body: send control frames, then pending frames, until closed."""
        try:
            while self.alive:
                with self.cv:
                    while self.alive and not self.pending and not self.control:
                        self.cv.wait(1.0)
                    batch = self.control + [f for q in self.pending.values() for f in q]
                    self.control, self.pending = [], OrderedDict()
                for frame in batch:
                    self.sock.sendall(frame)
                    self.sent_bytes += len(frame)
        except OSError:
            pass
        finally:
            self.close()

    def reader(self) -> None:
        """Thread body: read client requests and pass them to the relay."""
        try:
            while self.alive:
                header, _ = recv_frame(self.sock)
                self.relay.handle_request(self, header)
        except (OSError, ConnectionError, ValueError):
            pass
        finally:
            self.close()

    def close(self) -> None:
        if not self.alive:
            return
        self.alive = False
        with self.cv:
            self.cv.notify_all()
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.sock.close()
        self.relay.drop_client(self)


# ------------------------------------------------------------------------ relay

class Relay(Node):
    """ROS 2 node that subscribes to topics on demand and fans them out to clients."""

    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__("glide_link_relay")
        self.args = args
        self.lock = threading.Lock()
        self.peers: list[Client] = []
        self.ros_subs: dict[str, Any] = {}  # topic -> rclpy subscription
        self.subscribing: set[str] = set()  # topics being subscribed right now (race guard)
        self.types: dict[str, str] = {}
        self.seq: dict[str, int] = {}
        self.wanted: set[str] = set()
        self.errors: dict[str, str] = {}
        # Worker-encoded topics: newest (msg, recv time, seq, targets) per topic, an event
        # per topic to wake its encoder thread, and how many stored frames were replaced
        # before being encoded (skipped).
        self.latest: dict[str, tuple[Any, float, int, list]] = {}   # msg is raw bytes here
        self.classes: dict[str, Any] = {}                             # topic -> message class
        self.events: dict[str, threading.Event] = {}
        self.skipped: dict[str, int] = {}
        self.running = True
        self.create_timer(1.0, self._resolve_pending)
        self.create_timer(args.stats_every, self._log_stats) if args.stats_every > 0 else None
        self._last_stats: tuple[float, int] = (time.time(), 0)

    # --- ROS side
    def topic_table(self) -> dict[str, str]:
        """Topics in the ROS graph: name -> first advertised type."""
        return {name: types[0] for name, types in self.get_topic_names_and_types()}

    def _resolve_pending(self) -> None:
        """Timer: subscribe to wanted topics whose publishers have appeared."""
        with self.lock:
            missing = [t for t in self.wanted if t not in self.ros_subs]
        if not missing:
            return
        table = self.topic_table()
        for topic in missing:
            if topic in table:
                self._subscribe_ros(topic, table[topic])

    def _subscribe_ros(self, topic: str, type_name: str) -> None:
        """Subscribe to ``topic`` once. Called from the resolve timer and from client
        reader threads, which run concurrently: reserve the topic under the lock first,
        or both create a subscription and every message is counted and sent twice."""
        with self.lock:
            if topic in self.ros_subs or topic in self.subscribing:
                return
            self.subscribing.add(topic)
        try:
            self._create_ros_sub(topic, type_name)
        finally:
            with self.lock:
                self.subscribing.discard(topic)

    def _create_ros_sub(self, topic: str, type_name: str) -> None:
        try:
            cls = get_message(type_name)
        except Exception as exc:  # message package not on this machine
            self.errors[topic] = f"cannot import {type_name}: {exc}"
            self._broadcast_status(topic, "error", error=self.errors[topic])
            with self.lock:
                self.wanted.discard(topic)
            return
        with self.lock:
            self.types[topic] = type_name
            self.classes[topic] = cls
            self.seq.setdefault(topic, 0)
            start_worker = type_name in WORKER_TYPES and topic not in self.events
            if start_worker:
                self.events[topic] = threading.Event()
                self.skipped.setdefault(topic, 0)
        if start_worker:
            threading.Thread(target=self._encoder, args=(topic,), daemon=True,
                             name=f"encode{topic}").start()
        sub = self.create_subscription(cls, topic, lambda m, t=topic: self._on_msg(t, m),
                                       self._qos_for(topic, type_name),
                                       # own group: parallel to other topics, in order
                                       callback_group=MutuallyExclusiveCallbackGroup(),
                                       # worker topics: serialized bytes, see _encoder
                                       raw=type_name in WORKER_TYPES)
        with self.lock:
            self.ros_subs[topic] = sub
        self.get_logger().info(f"subscribed {topic} [{type_name}]")
        self._broadcast_status(topic, "subscribed", type=type_name)

    def _qos_for(self, topic: str, type_name: str) -> QoSProfile:
        """Best effort for images; otherwise match the publishers, so latched topics
        such as /tf_static (reliable + transient local) still deliver their last message."""
        if type_name.startswith("sensor_msgs/msg/") and "Image" in type_name:
            return SUB_QOS
        try:
            infos = self.get_publishers_info_by_topic(topic)
        except Exception:
            return SUB_QOS
        if not infos:
            return SUB_QOS
        reliable = all(i.qos_profile.reliability == ReliabilityPolicy.RELIABLE for i in infos)
        latched = all(i.qos_profile.durability == DurabilityPolicy.TRANSIENT_LOCAL for i in infos)
        return QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=10 if latched else 5,
                          reliability=ReliabilityPolicy.RELIABLE if reliable else ReliabilityPolicy.BEST_EFFORT,
                          durability=DurabilityPolicy.TRANSIENT_LOCAL if latched else DurabilityPolicy.VOLATILE)

    def _on_msg(self, topic: str, msg: Any) -> None:
        """ROS callback: count the message, find the clients that want it now, then
        either hand it to the topic's encoder thread (images, grids) or encode and
        offer it right here (small messages)."""
        now = time.time()
        with self.lock:
            self.seq[topic] += 1
            seq = self.seq[topic]
            targets = [(c, c.wants(topic, now)) for c in self.peers]
        targets = [(c, s) for c, s in targets if s is not None]
        if not targets:
            return
        ev = self.events.get(topic)
        if ev is not None:
            with self.lock:
                if topic in self.latest:
                    self.skipped[topic] += 1          # previous one never got encoded
                self.latest[topic] = (msg, now, seq, targets)
            ev.set()
            return
        self._deliver(topic, msg, now, seq, targets)

    def _encoder(self, topic: str) -> None:
        """Thread body for one worker-encoded topic: encode the newest stored message."""
        ev = self.events[topic]
        while self.running:
            if not ev.wait(0.5):
                continue
            ev.clear()
            with self.lock:
                item = self.latest.pop(topic, None)
            if item is None:
                continue
            raw, now, seq, targets = item
            try:
                msg = deserialize_message(raw, self.classes[topic])
            except Exception as exc:
                if self.errors.get(topic) != str(exc):
                    self.errors[topic] = str(exc)
                    self.get_logger().warning(f"{topic}: cannot deserialize: {exc}")
                continue
            self._deliver(topic, msg, now, seq, targets)

    def _deliver(self, topic: str, msg: Any, now: float, seq: int,
                 targets: list[tuple["Client", dict]]) -> None:
        """Encode once per (lossless, grid_png) setting and offer to each client."""
        type_name = self.types[topic]
        encoded: dict[tuple[bool, bool], tuple[bytes, bool]] = {}   # key -> (frame, keep_all)
        for client, sub in targets:
            key = (bool(sub.get("lossless")), bool(sub.get("grid_png")))
            if key not in encoded:
                try:
                    meta, payload = encode_message(msg, type_name, key[0],
                                                   self.args.jpeg_quality, key[1])
                except Exception as exc:
                    if self.errors.get(topic) != str(exc):
                        self.errors[topic] = str(exc)
                        self.get_logger().warning(f"{topic}: {exc}")
                    return
                header = {"op": "msg", "topic": topic, "type": type_name, "seq": seq,
                          "stamp": _stamp(msg), "recv": now}
                header.update(meta)
                encoded[key] = (pack(header, payload), meta["enc"] == "json")
            frame, keep_all = encoded[key]
            client.offer(topic, frame, now, keep_all=keep_all)

    # --- client side
    def add_client(self, sock: socket.socket, addr: tuple[str, int]) -> None:
        c = Client(sock, addr, self)
        with self.lock:
            self.peers.append(c)
        self.get_logger().info(f"client connected {addr[0]}:{addr[1]}")
        c.send_control(pack({"op": "hello", "proto": PROTO, "host": socket.gethostname(),
                             "topics": self.topic_table()}))
        threading.Thread(target=c.writer, daemon=True).start()
        threading.Thread(target=c.reader, daemon=True).start()

    def drop_client(self, c: Client) -> None:
        with self.lock:
            if c in self.peers:
                self.peers.remove(c)
            still = {t for cl in self.peers for t in cl.subs}
            idle = [t for t in self.ros_subs if t not in still]
            self.wanted &= still
            subs = [self.ros_subs.pop(t) for t in idle]
        for s in subs:   # stop receiving topics nobody wants (saves robot CPU)
            self.destroy_subscription(s)
        self.get_logger().info(f"client disconnected {c.addr[0]}:{c.addr[1]} "
                               f"({c.sent_bytes / 1e6:.1f} MB sent)")

    def handle_request(self, c: Client, req: dict) -> None:
        """Handle one client request (subscribe, unsubscribe, list, ping)."""
        op = req.get("op")
        if op == "subscribe":
            table = None
            for spec in req.get("topics", []):
                if isinstance(spec, str):
                    spec = {"topic": spec}
                topic = spec["topic"]
                with self.lock:
                    c.subs[topic] = {"max_rate": float(spec.get("max_rate") or 0),
                                     "lossless": bool(spec.get("lossless")),
                                     "grid_png": bool(spec.get("grid_png")), "last_sent": 0.0}
                    self.wanted.add(topic)
                    known = topic in self.ros_subs
                if known:
                    c.send_control(pack({"op": "status", "topic": topic, "state": "subscribed",
                                         "type": self.types[topic]}))
                    continue
                table = table if table is not None else self.topic_table()
                if topic in table:
                    if table[topic] in HEAVY_TYPES and not spec.get("allow_heavy"):
                        with self.lock:
                            c.subs.pop(topic, None)
                        c.send_control(pack({"op": "status", "topic": topic, "state": "error",
                                             "error": f"{table[topic]} is too large to stream; "
                                                      "pass allow_heavy"}))
                        continue
                    self._subscribe_ros(topic, table[topic])
                else:
                    c.send_control(pack({"op": "status", "topic": topic, "state": "waiting",
                                         "error": "no publisher yet; will subscribe when it appears"}))
        elif op == "unsubscribe":
            with self.lock:
                for t in req.get("topics", []):
                    c.subs.pop(t, None)
        elif op == "list":
            c.send_control(pack({"op": "topics", "topics": self.topic_table()}))
        elif op == "ping":
            c.send_control(pack({"op": "pong", "t": req.get("t"), "relay_time": time.time()}))

    def _broadcast_status(self, topic: str, state: str, **extra: Any) -> None:
        with self.lock:
            clients = [c for c in self.peers if topic in c.subs]
        for c in clients:
            c.send_control(pack(dict({"op": "status", "topic": topic, "state": state}, **extra)))

    def _log_stats(self) -> None:
        with self.lock:
            sent = sum(c.sent_bytes for c in self.peers)
            n = len(self.peers)
        t0, s0 = self._last_stats
        now = time.time()
        if n:
            with self.lock:
                skipped = {t: k for t, k in self.skipped.items() if k}
            self.get_logger().info(f"{n} client(s), {(sent - s0) / (now - t0) / 1e6:.2f} MB/s, "
                                   f"{len(self.ros_subs)} topic(s)"
                                   + (f", encoder skipped (total): {skipped}" if skipped else ""))
        self._last_stats = (now, sent)


def serve(relay: Relay, host: str, port: int) -> None:
    """Accept TCP clients forever and hand each to the relay."""
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((host, port))
    srv.listen(8)
    relay.get_logger().info(f"glide_link relay listening on {host}:{port}")
    while True:
        sock, addr = srv.accept()
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        relay.add_client(sock, addr)


def main() -> None:
    p = argparse.ArgumentParser(description="Serve ROS 2 topics to glide_bridge clients over TCP")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8770)
    p.add_argument("--jpeg-quality", type=int, default=90)
    p.add_argument("--stats-every", type=float, default=10.0,
                   help="seconds between throughput log lines (0 = off)")
    p.add_argument("--threads", type=int, default=4,
                   help="ROS callback threads (default 4); images are encoded on their own "
                        "per-topic threads besides these")
    args = p.parse_args()

    rclpy.init()
    relay = Relay(args)
    threading.Thread(target=serve, args=(relay, args.host, args.port), daemon=True).start()
    executor = MultiThreadedExecutor(num_threads=max(1, args.threads))
    executor.add_node(relay)
    try:
        while rclpy.ok():
            try:
                executor.spin_once(timeout_sec=0.5)
            except (KeyboardInterrupt, ExternalShutdownException):
                break
            except Exception as exc:
                if not rclpy.ok():        # rclpy's SIGINT handler shut the context down
                    print(f"glide_link relay stopping ({type(exc).__name__})", flush=True)
                    break
                # A client disconnect destroys unwanted subscriptions from its own thread;
                # an executor thread may be taking from one at that moment. Harmless.
                if type(exc).__name__ == "InvalidHandle":
                    continue
                raise
    finally:
        relay.running = False
        executor.shutdown(timeout_sec=1.0)
        relay.destroy_node()
        rclpy.try_shutdown() if hasattr(rclpy, "try_shutdown") else rclpy.shutdown()


if __name__ == "__main__":
    main()
