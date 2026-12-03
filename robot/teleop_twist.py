#!/usr/bin/env python3
"""Keyboard teleop for Glide: publish ``geometry_msgs/Twist`` on ``/cmd_vel``.

Runs **on the robot** (ROS 2 Humble, Python 3.11, rclpy only; nothing to install). The
robot's Cyclone DDS is bound to localhost, so a laptop can't publish to it directly; start
it from the laptop with ``./glide_robot.sh teleop`` (SSH with a terminal) after
``./glide_robot.sh deploy``.

Two modes, matching the two steering paths on Glide. Both publish the same Twist; only
the meaning of the keys and the limits change.

``--mode standard`` (default): Glidance's ``alpha_controller`` (``nav start``)

==========  =================================================================
Up          release the brakes: ``linear.x = 0``
Down        one step more negative: ``linear.x -= brake_max / brake_steps``
            (only with ``--allow-negative``: this drives the motors backwards, see Notes)
Left        steer left one step: ``angular.z += w_step`` (max ``+w_max``)
Right       steer right one step: ``angular.z -= w_step`` (min ``-w_max``)
space       steering straight (``angular.z = 0``)
b           ``linear.x = -brake_max`` (only with ``--allow-negative``)
q, Ctrl-C   quit; sends brakes released + straight (``--on-quit hold`` keeps the brake)
==========  =================================================================

``--mode differential``: ``diff_drive.py`` (``nav start --diff`` + ``diff start``), which
reads ``linear.x`` as an assist speed (never negative) and ``angular.z`` as a yaw rate

==========  =================================================================
Up / Down   assist speed one step up / down: ``linear.x`` in ``[0, v_max]`` (0 = the
            person pushes, no assist)
Left/Right  yaw rate one step left / right: ``angular.z`` (rad/s, max ``+-w_max``)
space       straight (``angular.z = 0``)
b           no assist (``linear.x = 0``)
q, Ctrl-C   quit; sends ``linear.x = 0``, ``angular.z = 0``
==========  =================================================================

It starts at zero (brakes released / no assist, straight) and publishes the current
command continuously at ``--rate`` Hz. The console shows the command, who else is on
``/cmd_vel``, the robot's response (``/brake_ratio``, ``/wheels_headings``,
``/wheels_feedback``, ``/odom``; ``/diff_drive/status`` in differential mode) and a log
of key events.

Examples
--------
::

    ./glide_robot.sh deploy && ./glide_robot.sh teleop           # from the laptop
    ./glide_robot.sh teleop --brake-steps 10 --w-step 0.05       # options pass through
    ./glide_robot.sh teleop --mode differential                  # with diff_drive.py
    python3 robot/teleop_twist.py --dry-run                      # anywhere, no ROS:
                                                                 # try the keys/display
    # on the robot, by hand (same DDS environment as glide_launch.service):
    python3 /data/glide_link/teleop_twist.py --csv /data/glide_link/teleop.csv

Notes
-----
How Glidance's ``alpha_controller`` (compiled) maps ``/cmd_vel``, measured on the robot
(nav mode, 2026-12-02):

- **Negative ``linear.x`` drives the wheel motors backwards** (seen on the kickstand).
  The controller publishes ``/brake_ratio`` (``glide_msgs/DriveCommand``, both
  ``brake_ratio_left/right``) = ``round(-linear.x * 100)``: -0.2 -> 20, -0.5 -> 50,
  -1.0 -> 100 (``max_brake_ratio``), 0 -> 0, within ~30 ms, and the motor board turned
  that into backward wheel drive: both wheels, faster with each step, strong enough to
  move Glide while it was on its kickstand, stopping when the value went back to 0. On
  the ground it would drive Glide backwards (towards the user) unless pushed. It is
  sent **only when the value changes**, so it stays on after the commands stop until a
  new value is sent. Because of this, Down/b are disabled unless ``--allow-negative``
  is given, and then capped at ``--brake-max`` (default 0.2 = ratio 20).
- ``linear.x >= 0`` does nothing to the brakes or motors, even while the wheels roll
  (robot pushed with ``linear.x = 0`` held: ratio stayed 0); no speed-limit behaviour.
- **Steering: ``angular.z`` is the steering angle in rad** (not a turn rate), passed
  straight to ``/wheels_headings.steering`` at 30 Hz. Positive = left. The measured
  steering (``/wheels_feedback.steering``) follows within ~0.04 rad (~-0.04 rad offset at
  rest). It steers at any ``linear.x``. Limit: ``max_heading_angle`` 0.785 rad (45 deg).
- ``/wheels_feedback`` ``wheel_left/right`` are wheel *angles* that wrap (they hold still
  when the robot does), not speeds; ``/odom`` has the speed.

Put Glide on its kickstand first. In nav mode Nav2's ``controller_server`` is listed as
another ``/cmd_vel`` publisher but sends nothing without a goal; any other node there
would mix its commands with these.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import select
import signal
import sys
import termios
import threading
import time
import tty
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, TextIO

# Arrow keys arrive as escape sequences: "ESC [ A" normally, "ESC O A" when the terminal
# is in application-cursor mode. Map both.
KEYS: dict[bytes, str] = {
    b"\x1b[A": "up", b"\x1bOA": "up",
    b"\x1b[B": "down", b"\x1bOB": "down",
    b"\x1b[C": "right", b"\x1bOC": "right",
    b"\x1b[D": "left", b"\x1bOD": "left",
    b" ": "center", b"b": "full_brake", b"B": "full_brake",
    b"q": "quit", b"Q": "quit", b"\x03": "quit",
}

# Feedback topics shown when they exist; topics whose type ends in one of
# AUTO_WATCH_TYPES are added as they appear (the DriveCommand topic name is unconfirmed).
DEFAULT_WATCH: tuple[str, ...] = ("/wheels_headings", "/wheels_feedback", "/odom", "/brake_ratio")
DIFF_WATCH: tuple[str, ...] = ("/diff_drive/status", "/wheels_feedback", "/odom")
AUTO_WATCH_TYPES: tuple[str, ...] = ("/DriveCommand", "/DriveFeedback")


@dataclass
class Command:
    """Teleop command state, kept as integer step levels so repeated presses don't drift.

    Parameters
    ----------
    brake_max : float
        Standard mode: ``-linear.x`` at full brake (1.0 = brake ratio 100, the
        controller's maximum). Differential mode: the assist speed limit ``v_max``, m/s.
    brake_steps : int
        Down presses from released to full brake (differential: Up presses from 0 to
        ``v_max``).
    w_step : float
        ``angular.z`` change per Left/Right press: rad (steering angle) in standard
        mode, rad/s (yaw rate) in differential mode.
    w_max : float
        ``|angular.z|`` limit (rounded down to whole steps).
    mode : str
        ``"standard"`` or ``"differential"``.

    Notes
    -----
    Standard: ``linear.x = -brake_max * brake_level / brake_steps`` (0 = released),
    expected brake ratio on the robot ``round(-linear.x * 100)``.
    Differential: ``linear.x = +brake_max * brake_level / brake_steps`` (assist speed).
    Both: ``angular.z = steer_level * w_step``.
    """

    brake_max: float
    brake_steps: int
    w_step: float
    w_max: float
    mode: str = "standard"
    brake_level: int = 0
    steer_level: int = 0

    def __post_init__(self) -> None:
        self.steer_max: int = max(1, int(math.floor(self.w_max / self.w_step + 1e-9)))

    @property
    def diff(self) -> bool:
        return self.mode == "differential"

    @property
    def v(self) -> float:
        """``linear.x``. Standard: 0 (released) down to ``-brake_max``.
        Differential: 0 (no assist) up to ``+brake_max`` (= ``v_max``)."""
        sign = 1.0 if self.diff else -1.0
        return sign * self.brake_max * self.brake_level / self.brake_steps + 0.0   # no -0.0

    @property
    def w(self) -> float:
        """``angular.z``: steering angle on Glide, rad (positive = left)."""
        return self.steer_level * self.w_step

    @property
    def brake_frac(self) -> float:
        """Commanded brake, 0 (released) to 1 (``brake_max``)."""
        return self.brake_level / self.brake_steps

    @property
    def expected_ratio(self) -> int:
        """Brake ratio the controller should publish on ``/brake_ratio`` (0-100)."""
        return min(100, round(-self.v * 100))

    def apply(self, action: str) -> str:
        """Apply one key action and describe the change.

        Parameters
        ----------
        action : str
            A value of ``KEYS`` other than ``"quit"``.

        Returns
        -------
        str
            Event text such as ``"down: brake 40% (ratio 40), linear.x -0.20 -> -0.40"``,
            or ``"<action>: no change (limit)"``.
        """
        v0, w0 = self.v, self.w
        b0, s0 = self.brake_level, self.steer_level
        if self.diff:                       # assist speed: Up faster, Down slower, b none
            if action == "up":
                self.brake_level = min(self.brake_steps, self.brake_level + 1)
            elif action == "down":
                self.brake_level = max(0, self.brake_level - 1)
            elif action == "full_brake":
                self.brake_level = 0
        elif action == "up":
            self.brake_level = 0
        elif action == "down":
            self.brake_level = min(self.brake_steps, self.brake_level + 1)
        elif action == "full_brake":
            self.brake_level = self.brake_steps
        if action == "left":
            self.steer_level = min(self.steer_max, self.steer_level + 1)
        elif action == "right":
            self.steer_level = max(-self.steer_max, self.steer_level - 1)
        elif action == "center":
            self.steer_level = 0
        if (b0, s0) == (self.brake_level, self.steer_level):
            return f"{action}: no change (limit)"
        parts: list[str] = []
        if b0 != self.brake_level and self.diff:
            parts.append(f"assist {self.brake_frac:.0%}, linear.x {v0:+.3f} -> {self.v:+.3f} m/s")
        elif b0 != self.brake_level:
            parts.append(f"negative {self.brake_frac:.0%} (/brake_ratio {self.expected_ratio}), "
                         f"linear.x {v0:+.2f} -> {self.v:+.2f}")
        if s0 != self.steer_level and self.diff:
            parts.append(f"angular.z {w0:+.2f} -> {self.w:+.2f} rad/s yaw rate ({steer_word(self.w)})")
        elif s0 != self.steer_level:
            parts.append(f"angular.z {w0:+.2f} -> {self.w:+.2f} rad = {math.degrees(self.w):+.0f} deg "
                         f"({steer_word(self.w)})")
        return f"{action}: " + "; ".join(parts)


def steer_word(w: float) -> str:
    """``"left"``, ``"right"`` or ``"straight"`` for a steering value (positive = left)."""
    return "straight" if abs(w) < 1e-9 else ("left" if w > 0 else "right")


def bar(frac: float, width: int = 20) -> str:
    """ASCII bar, e.g. ``[########............]`` for 0.4."""
    n: int = round(max(0.0, min(1.0, frac)) * width)
    return "[" + "#" * n + "." * (width - n) + "]"


# --------------------------------------------------------------------------- ROS side


class RosLink:
    """Publisher on the command topic plus best-effort subscribers to feedback topics.

    Parameters
    ----------
    topic : str
        Twist topic to publish on.
    watch : list of str
        Feedback topics to show when they exist.

    Notes
    -----
    Feedback subscriptions are best effort, which matches both reliable and best-effort
    publishers. Types come from the live graph (``rosidl_runtime_py``), so topics with
    Glidance's own message types work without importing them by name.
    """

    def __init__(self, topic: str, watch: list[str]) -> None:
        import rclpy
        from geometry_msgs.msg import Twist
        from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy

        from rclpy.executors import SingleThreadedExecutor

        rclpy.init()
        self.rclpy = rclpy
        self.Twist = Twist
        self.node = rclpy.create_node("glide_teleop_twist")
        self.topic = topic
        self.pub = self.node.create_publisher(Twist, topic, 10)
        self.fb_qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=5,
                                 reliability=ReliabilityPolicy.BEST_EFFORT)
        self.watch: list[str] = list(watch)
        self.subs: dict[str, Any] = {}
        self.latest: dict[str, tuple[float, str, Any]] = {}   # topic -> (mono t, type, msg)
        self.graph: dict[str, Any] = {"subs": [], "others": []}
        self.types: dict[str, str] = {}
        # Callbacks run on their own thread. Spinning from the key loop (spin_once per
        # tick) cost so much under the robot's load that publishing fell to ~3 Hz.
        # Listen on our own topic too: a command that isn't one we just sent comes from
        # another node. (controller_server is always listed as a publisher in nav mode but
        # sends nothing without a goal, so the publisher list alone over-warns.)
        self.recent_sent: deque[tuple[float, float]] = deque(maxlen=40)
        self.foreign: dict[str, Any] = {"count": 0, "last": None, "value": None}
        self.node.create_subscription(Twist, topic, self._on_own_topic, 10)
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.node)
        self.running = True
        self.thread = threading.Thread(target=self._spin, daemon=True)
        self.thread.start()
        # Graph queries block for up to ~0.5 s under the robot's load; on the key/publish
        # loop they caused 150-530 ms gaps in /cmd_vel (diff_drive then went neutral).
        threading.Thread(target=self._graph_loop, daemon=True).start()

    def _graph_loop(self) -> None:
        while self.running:
            try:
                self.refresh_graph()
            except Exception:                      # shutting down, or a transient DDS error
                pass
            time.sleep(1.0)

    def _spin(self) -> None:
        while self.running and self.rclpy.ok():
            try:
                self.executor.spin_once(timeout_sec=0.1)
            except Exception:                       # shutting down underneath us
                if self.running:
                    raise
                return

    def _on_own_topic(self, msg: Any) -> None:
        vw = (msg.linear.x, msg.angular.z)
        if not any(abs(vw[0] - a) < 1e-6 and abs(vw[1] - b) < 1e-6 for a, b in list(self.recent_sent)):
            self.foreign.update(count=self.foreign["count"] + 1, last=time.monotonic(), value=vw)

    def start_publishing(self, rate_hz: float, get_cmd: Callable[[], tuple[float, float]]) -> None:
        """Publish ``get_cmd()`` at a fixed rate from its own thread.

        Notes
        -----
        Publishing from the key/display loop gave 150-530 ms gaps on the loaded robot
        (redraws and graph queries delayed it), and ``diff_drive.py`` goes neutral after
        0.5 s without a Twist. ``sent``, ``last_sent`` and ``max_gap_s`` (since the last
        read) report how it is keeping up.
        """
        self.sent = 0
        self.last_sent = 0.0
        self.max_gap_s = 0.0
        self.pub_running = True

        def loop() -> None:
            period = 1.0 / rate_hz
            nxt = time.monotonic()
            while self.pub_running:
                v, w = get_cmd()
                now = time.monotonic()
                if self.last_sent:
                    self.max_gap_s = max(self.max_gap_s, now - self.last_sent)
                self.publish(v, w)
                self.sent += 1
                self.last_sent = now
                nxt += period
                if nxt < now:                         # fell behind: don't burst
                    nxt = now + period
                time.sleep(max(0.0, nxt - time.monotonic()))
        self.pub_thread = threading.Thread(target=loop, daemon=True)
        self.pub_thread.start()

    def publish(self, v: float, w: float) -> None:
        msg = self.Twist()
        msg.linear.x = float(v)
        msg.angular.z = float(w)
        self.recent_sent.append((msg.linear.x, msg.angular.z))
        self.pub.publish(msg)

    def refresh_graph(self) -> None:
        """Re-read the ROS graph: who listens and who else publishes on the command
        topic, and subscribe to feedback topics that have appeared."""
        from rosidl_runtime_py.utilities import get_message

        self.types = {name: types[0] for name, types in self.node.get_topic_names_and_types()}
        me = self.node.get_name()
        self.graph["subs"] = [i.node_name for i in self.node.get_subscriptions_info_by_topic(self.topic)
                              if i.node_name != me]
        self.graph["others"] = [i.node_name for i in self.node.get_publishers_info_by_topic(self.topic)
                                if i.node_name != me]
        wanted: list[str] = list(self.watch) + sorted(
            t for t, ty in self.types.items() if ty.endswith(AUTO_WATCH_TYPES))
        for t in wanted:
            if t in self.subs or t not in self.types or t == self.topic:
                continue
            try:
                cls = get_message(self.types[t])
            except (AttributeError, ModuleNotFoundError, ValueError):
                self.latest[t] = (time.monotonic(), self.types[t], "type not importable")
                self.subs[t] = None
                continue
            self.subs[t] = self.node.create_subscription(
                cls, t, self._callback(t, self.types[t]), self.fb_qos)
            if t not in self.watch:
                self.watch.append(t)

    def _callback(self, topic: str, type_name: str) -> Callable[[Any], None]:
        def cb(msg: Any) -> None:
            self.latest[topic] = (time.monotonic(), type_name, msg)
        return cb

    def close(self, v: float, w: float, final_msgs: int = 3) -> None:
        """Stop the publishing thread, publish a final command a few times, shut down."""
        self.pub_running = False
        if getattr(self, "pub_thread", None) is not None:
            self.pub_thread.join(timeout=1.0)
        for _ in range(final_msgs):
            self.publish(v, w)
            time.sleep(0.05)
        self.running = False
        self.thread.join(timeout=2.0)
        self.executor.shutdown(timeout_sec=1.0)
        self.node.destroy_node()
        if self.rclpy.ok():
            self.rclpy.shutdown()


def summarize(msg: Any, max_fields: int = 6) -> str:
    """One-line summary of a feedback message: odometry speeds, or its first numeric
    fields (headers and covariances skipped).

    Parameters
    ----------
    msg : ROS message or str
        A str (e.g. an error note) is returned as is.
    max_fields : int
        Most fields to show for a generic message.
    """
    if isinstance(msg, str):
        return msg
    data = getattr(msg, "data", None)
    if isinstance(data, str) and data.startswith("{"):          # diff_drive status JSON
        try:
            import json
            s = json.loads(data)
            out = (f"{s.get('reason')}  levels L{s.get('left')} R{s.get('right')} "
                   f"(sent {s.get('output')})  wheels {s.get('v_l'):+.3f} {s.get('v_r'):+.3f} m/s  "
                   f"yaw {s.get('w_meas'):+.2f} (target {s.get('w_target'):+.2f})  {s.get('mode')}")
            if s.get("other_wheels_feedback_publishers"):
                out += f"  WARNING other /wheels_feedback: {s['other_wheels_feedback_publishers']}"
            return out
        except (ValueError, TypeError):
            return data[:120]
    if hasattr(msg, "twist") and hasattr(msg, "pose") and hasattr(msg.twist, "twist"):
        tw = msg.twist.twist
        return f"v {tw.linear.x:+.2f} m/s   w {tw.angular.z:+.2f} rad/s (actual)"
    from rosidl_runtime_py import message_to_ordereddict

    out: list[str] = []

    def walk(prefix: str, val: Any) -> None:
        if len(out) >= max_fields:
            return
        if isinstance(val, dict):
            for k, v in val.items():
                if k in ("header", "stamp") or "covariance" in k:
                    continue
                walk(f"{prefix}{k}.", v)
        elif isinstance(val, bool) or isinstance(val, int):
            out.append(f"{prefix[:-1] or 'value'}={int(val)}")
        elif isinstance(val, float):
            out.append(f"{prefix[:-1] or 'value'}={val:.3f}")
        elif isinstance(val, (list, tuple)) and val and all(isinstance(x, (int, float)) for x in val):
            shown = ", ".join(f"{x:.2f}" for x in val[:4]) + (", ..." if len(val) > 4 else "")
            out.append(f"{prefix[:-1] or 'value'}=[{shown}]")
        elif isinstance(val, str) and val:
            out.append(f"{prefix[:-1] or 'value'}={val[:20]}")

    walk("", message_to_ordereddict(msg))
    return "  ".join(out) if out else "(no numeric fields)"


# --------------------------------------------------------------------------- console


class Display:
    """Status block redrawn in place (ANSI), or one line per change with ``plain``.

    Parameters
    ----------
    out : TextIO
        Usually ``sys.stdout``.
    plain : bool
        Print a line per event and a short status line every few seconds instead of
        redrawing (for logs, or terminals without ANSI support).
    """

    def __init__(self, out: TextIO, plain: bool) -> None:
        self.out = out
        self.plain = plain
        self.lines_drawn = 0
        self.last_plain_status = 0.0

    def draw(self, lines: list[str]) -> None:
        if self.plain:
            return
        buf: list[str] = []
        if self.lines_drawn:
            buf.append(f"\x1b[{self.lines_drawn}F")       # cursor up to the block start
        for ln in lines:
            buf.append("\x1b[2K" + ln + "\n")               # clear line, write
        for _ in range(max(0, self.lines_drawn - len(lines))):
            buf.append("\x1b[2K\n")                         # blank leftovers
        self.lines_drawn = max(len(lines), self.lines_drawn)
        self.out.write("".join(buf))
        self.out.flush()

    def event(self, text: str) -> None:
        if self.plain:
            self.out.write(text + "\n")
            self.out.flush()

    def status(self, text: str, every_s: float = 5.0) -> None:
        if self.plain and time.monotonic() - self.last_plain_status >= every_s:
            self.last_plain_status = time.monotonic()
            self.out.write(text + "\n")
            self.out.flush()


def read_actions(fd: int, timeout_s: float) -> list[str]:
    """Wait up to ``timeout_s`` for key presses on ``fd`` and decode them to actions.

    Returns
    -------
    list of str
        Actions in the order pressed (empty on timeout). Unknown keys are dropped.
    """
    r, _, _ = select.select([fd], [], [], max(0.0, timeout_s))
    if not r:
        return []
    data: bytes = os.read(fd, 256)
    if not data:                                      # EOF: terminal gone
        return ["quit"]
    actions: list[str] = []
    i = 0
    while i < len(data):
        for n in (3, 1):                              # escape sequences first
            chunk = data[i:i + n]
            if chunk in KEYS:
                actions.append(KEYS[chunk])
                i += n
                break
        else:
            i += 1
    return actions


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("standard", "differential"), default="standard",
                    help="standard: Glidance's alpha_controller (angular.z = steering angle); "
                         "differential: diff_drive.py (linear.x = assist speed, angular.z = yaw "
                         "rate). Default standard")
    ap.add_argument("--v-max", type=float, default=0.14,
                    help="differential: assist speed at the top Up step, m/s (default 0.14)")
    ap.add_argument("--v-steps", type=int, default=7,
                    help="differential: Up presses from 0 to --v-max (default 7 = 0.02 m/s each)")
    ap.add_argument("--topic", default="/cmd_vel", help="Twist topic (default /cmd_vel)")
    ap.add_argument("--rate", type=float, default=10.0, help="publish rate, Hz (default 10)")
    ap.add_argument("--allow-negative", action="store_true",
                    help="enable Down/b (negative linear.x). On Glide this drives the wheel "
                         "motors BACKWARDS; kickstand only until it is understood")
    ap.add_argument("--brake-max", type=float, default=0.2,
                    help="-linear.x at the last Down step; 1.0 = ratio 100 (default 0.2)")
    ap.add_argument("--brake-steps", type=int, default=5,
                    help="Down presses from released to full brake (default 5 = 20%% each)")
    ap.add_argument("--on-quit", choices=("release", "hold"), default="release",
                    help="what to send when quitting: release = brakes off + straight "
                         "(default), hold = keep the current brake, steer straight. The "
                         "controller only sends a brake ratio when it changes, so a held "
                         "brake stays on after the script exits")
    ap.add_argument("--w-step", type=float, default=0.1,
                    help="angular.z per Left/Right press: rad of steering angle (standard), "
                         "rad/s of yaw rate (differential). Default 0.1")
    ap.add_argument("--w-max", type=float, default=None,
                    help="|angular.z| limit (default 0.785 rad = alpha_controller's "
                         "max_heading_angle; differential 0.6 rad/s = diff_drive's --w-max)")
    ap.add_argument("--watch", default=None,
                    help="comma-separated feedback topics (default: "
                         f"{','.join(DEFAULT_WATCH)}; differential: {','.join(DIFF_WATCH)}. "
                         "DriveCommand/DriveFeedback topics are added automatically)")
    ap.add_argument("--csv", type=str, default=None,
                    help="append every command change to this CSV (wall time, linear.x, "
                         "angular.z, event) to line up with a bag later")
    ap.add_argument("--plain", action="store_true",
                    help="no in-place redraw: one line per change (default if not a terminal)")
    ap.add_argument("--dry-run", action="store_true",
                    help="no ROS: don't publish, just show what would be sent")
    args = ap.parse_args()
    if args.rate <= 0 or args.brake_steps < 1 or args.w_step <= 0 or not 0 < args.brake_max <= 1:
        ap.error("--rate, --brake-steps and --w-step must be > 0, 0 < --brake-max <= 1")
    diff = args.mode == "differential"
    if diff and (args.v_steps < 1 or not 0 < args.v_max <= 0.3):
        ap.error("--v-steps must be >= 1 and 0 < --v-max <= 0.3 m/s")
    if args.w_max is None:
        args.w_max = 0.6 if diff else 0.785
    if args.watch is None:
        args.watch = ",".join(DIFF_WATCH if diff else DEFAULT_WATCH)

    if not sys.stdin.isatty():
        print("teleop needs a terminal for the keys (from the laptop: ./glide_robot.sh teleop, "
              "which runs ssh -t)", file=sys.stderr)
        return 2

    cmd = (Command(args.v_max, args.v_steps, args.w_step, args.w_max, mode="differential") if diff
           else Command(args.brake_max, args.brake_steps, args.w_step, args.w_max))
    link: RosLink | None = None
    if not args.dry_run:
        try:
            link = RosLink(args.topic, [t for t in args.watch.split(",") if t])
        except ImportError as exc:
            print(f"rclpy not available ({exc}); source the ROS environment, or use --dry-run",
                  file=sys.stderr)
            return 2

    csv_file: TextIO | None = open(args.csv, "a", newline="") if args.csv else None
    writer = csv.writer(csv_file) if csv_file else None
    if writer and csv_file and csv_file.tell() == 0:
        writer.writerow(["wall_time_s", "linear_x", "angular_z", "brake_frac", "event"])

    display = Display(sys.stdout, plain=args.plain or not sys.stdout.isatty())
    events: deque[str] = deque(maxlen=8)

    def log_event(text: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        events.appendleft(f"{stamp}  {text}")
        display.event(f"{stamp}  {text}   -> linear.x {cmd.v:+.2f}  angular.z {cmd.w:+.2f}")
        if writer and csv_file:
            writer.writerow([f"{time.time():.3f}", f"{cmd.v:.4f}", f"{cmd.w:.4f}",
                             f"{cmd.brake_frac:.3f}", text])
            csv_file.flush()

    # Quit cleanly (and send the stop) on Ctrl-C, ssh hangup or kill. SIGINT is reset
    # explicitly: a process started in the background by a non-interactive shell
    # inherits it ignored.
    def on_signal(signum: int, _frame: Any) -> None:
        raise KeyboardInterrupt
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, on_signal)

    fd = sys.stdin.fileno()
    old_tty = termios.tcgetattr(fd)
    tty.setcbreak(fd)                       # keys arrive immediately, no echo; Ctrl-C works
    t_start = time.monotonic()
    next_draw = t_start
    last_key = t_start
    max_gap_shown = 0.0
    sent = 0
    if link is not None:
        link.start_publishing(args.rate, lambda: (cmd.v, cmd.w))
    log_event(f"start [{args.mode}]: {'no assist' if diff else 'brakes released'}, straight "
              f"({'DRY RUN, nothing published' if link is None else 'publishing on ' + args.topic})")
    try:
        while True:
            now = time.monotonic()
            for action in read_actions(fd, next_draw - now):
                last_key = time.monotonic()
                if action == "quit":
                    raise KeyboardInterrupt
                if action in ("down", "full_brake") and not args.allow_negative and not diff:
                    log_event(f"{action}: ignored (negative linear.x drives the motors "
                              "backwards; start with --allow-negative to enable)")
                    continue
                change = cmd.apply(action)
                if change:
                    log_event(change)
            now = time.monotonic()
            sent = link.sent if link is not None else int((now - t_start) * args.rate)
            last_sent = link.last_sent if link is not None and link.last_sent else now
            if link is not None and link.max_gap_s > 0.25 and link.max_gap_s > max_gap_shown:
                max_gap_shown = link.max_gap_s
                log_event(f"WARNING: {link.max_gap_s * 1000:.0f} ms between Twists "
                          "(diff_drive goes neutral after 500 ms)")
            if now >= next_draw:
                if not display.plain:
                    display.draw(render(args, cmd, link, sent, now - t_start, now - last_sent,
                                        now - last_key, events))
                display.status(f"status: linear.x {cmd.v:+.2f}, angular.z {cmd.w:+.2f} rad, "
                               f"sent {sent}" + (f", listeners {len(link.graph['subs'])}, "
                                                 f"other publishers {link.graph['others'] or 'none'}, "
                                                 f"foreign commands {link.foreign['count']}"
                                                 if link else ""))
                next_draw = now + 0.1
    except KeyboardInterrupt:
        pass
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_tty)
        if diff:
            cmd.apply("full_brake")                          # = no assist in differential
        elif args.on_quit == "release":
            cmd.apply("up")
        cmd.apply("center")
        if link is not None:
            link.close(cmd.v, cmd.w)
        what = ("no assist" if diff else "brakes released" if cmd.brake_level == 0
                else f"brake held at {cmd.brake_frac:.0%} (ratio {cmd.expected_ratio}; stays on)")
        log_event(f"quit: sent {what} + straight" if link else "quit")
        if not display.plain:
            print(f"\n{events[0]}  (sent {sent} commands)")
        if csv_file:
            csv_file.close()
    return 0


def foreign_note(link: RosLink) -> str:
    """Warning text if another node has actually sent commands on our topic."""
    f = link.foreign
    if not link.graph["others"]:
        return ""
    if not f["count"]:
        return "   (idle: none of their commands seen)"
    v, w = f["value"]
    return (f"   <- WARNING: {f['count']} of their commands seen, last {time.monotonic() - f['last']:.1f} s "
            f"ago (linear.x {v:.2f}, angular.z {w:+.2f}); they mix with these")


def render(args: argparse.Namespace, cmd: Command, link: RosLink | None, sent: int,
           up_s: float, since_pub_s: float, since_key_s: float, events: deque[str]) -> list[str]:
    """Lines of the status block."""
    mode = "DRY RUN (not published)" if link is None else f"-> {args.topic}"
    step_pct = 100 / cmd.brake_steps
    lines: list[str] = [
        f"Glide teleop [{cmd.mode}] {mode}   geometry_msgs/Twist @ {args.rate:g} Hz   up {up_s:6.1f} s"]
    if cmd.diff:
        lines += [
            f"  keys: Up/Down assist +-{cmd.brake_max / cmd.brake_steps:.3f} m/s | Left/Right yaw rate "
            f"+-{cmd.w_step:g} rad/s | space straight | b no assist | q quit",
            "",
            "COMMAND (what is published; diff_drive.py turns it into wheel levels)",
            f"  linear.x   {cmd.v:+6.3f} m/s assist   {bar(cmd.brake_frac)} step {cmd.brake_level}/{cmd.brake_steps}"
            + ("   NO ASSIST (person pushes)" if cmd.brake_level == 0 else ""),
            f"  angular.z  {cmd.w:+5.2f} rad/s yaw rate   {steer_word(cmd.w):8s} "
            f"step {cmd.steer_level:+d}/{cmd.steer_max}",
        ]
    else:
        lines += [
            f"  keys: Up linear.x 0 | Down more negative ({step_pct:.0f}%, needs --allow-negative) | Left/Right steer "
            f"+-{cmd.w_step:g} rad | space straight | b max negative | q quit",
            "",
            "COMMAND (what is published)",
            f"  linear.x   {cmd.v:+5.2f}   (negative drives the motors backwards; expected /brake_ratio {cmd.expected_ratio})",
            f"  negative   {bar(cmd.brake_frac)} {cmd.brake_frac:4.0%}  step {cmd.brake_level}/{cmd.brake_steps}"
            + (f"   AT -{cmd.brake_max:g}" if cmd.brake_level == cmd.brake_steps else "")
            + ("   ZERO" if cmd.brake_level == 0 else ""),
            f"  angular.z  {cmd.w:+5.2f} rad = steering {math.degrees(cmd.w):+5.1f} deg   "
            f"{steer_word(cmd.w):8s} step {cmd.steer_level:+d}/{cmd.steer_max}",
        ]
    lines += [f"  sent {sent} msgs, last {since_pub_s:4.2f} s ago; last key {since_key_s:5.1f} s ago", ""]
    if link is None:
        lines += ["ROS GRAPH / FEEDBACK: not connected (--dry-run)"]
    else:
        subs = link.graph["subs"]
        others = link.graph["others"]
        lines += [
            "ROS GRAPH",
            f"  listeners on {args.topic}: {len(subs)} ({', '.join(sorted(set(subs))) or 'none'})"
            + ("   <- nothing will act on these commands" if not subs else ""),
            f"  other publishers: {', '.join(sorted(set(others))) or 'none'}" + foreign_note(link),
            "",
            "FEEDBACK (latest received)",
        ]
        now = time.monotonic()
        for t in link.watch:
            if t in link.latest:
                t_rx, type_name, msg = link.latest[t]
                lines.append(f"  {t:<24} {summarize(msg)}   ({now - t_rx:4.1f} s ago, {type_name})")
            elif t in link.types:
                lines.append(f"  {t:<24} (no message yet)")
            else:
                lines.append(f"  {t:<24} (topic not present)")
    lines += ["", "EVENTS (newest first)"] + [f"  {e}" for e in events]
    return lines


if __name__ == "__main__":
    sys.exit(main())
