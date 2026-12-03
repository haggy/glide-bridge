#!/usr/bin/env python3
"""Differential-drive steering for Glide: ``geometry_msgs/Twist`` -> per-wheel drive levels.

An alternative to Glidance's steering path (``/cmd_vel`` -> ``alpha_controller`` ->
steering joint). The steering joint barely turns the body on alpha033 (see Notes), so
this turns Glide by driving its two wheel motors at different strengths, forward only,
while the person walks. It takes the same Twist on ``/cmd_vel`` as the standard mode, so
a planner or ``teleop_twist.py`` works unchanged with either mode.

Runs **on the robot** (ROS 2 Humble, Python 3.11, rclpy + stdlib only). It owns the
motor-board serial port, so Glidance's motor-board driver must not be running: start
the stack with ``./glide_robot.sh nav start --diff`` (same stack, ``motorboard`` off),
then ``./glide_robot.sh diff start``. In that mode this node also publishes
``/wheels_feedback`` in place of the driver, so ``alpha_controller``'s ``/odom`` and the
costmap pose keep working.

**Shadow mode is the default:** it reads the encoders, runs the controller and shows
the levels it *would* send, but writes no drive command. ``--armed`` enables output.
Arm with Glide on its kickstand first and someone at the power switch (the 2026-11-18
incident on alpha033 was wheels driving unexpectedly; see README).

Twist interpretation
--------------------
- ``linear.x``: assist speed, m/s, clipped to ``[0, --v-max]`` (0.14). **Negative values
  are treated as 0**: this mode never drives backwards. 0 = no assist (the person pushes).
- ``angular.z``: yaw rate, rad/s, positive = left (REP 103), clipped to ``--w-max``.
  With ``--angular curvature``, ``angular.z / linear.x`` is taken as the path curvature
  instead and the yaw rate follows the person's actual speed (for planners whose
  speed the person doesn't walk at).

Examples
--------
::

    ./glide_robot.sh deploy
    ./glide_robot.sh nav start --diff          # Glidance's stack without its motor driver
    ./glide_robot.sh diff start                # shadow mode: no output
    ./glide_robot.sh teleop --mode differential
    ./glide_robot.sh diff start --armed --max-level 3   # drives the motors; kickstand first

    # anywhere, no robot and no ROS: simulated board, scripted Twist, plot
    uv run python robot/diff_drive.py --sim --demo --plot data/plots/diff_drive_sim.png

Notes
-----
Motor-board protocol (ASCII over ``/dev/ttyBMB.control``, 115200 8N1), from the lab's
2026-11 tests in ``/data/glide-transport`` and Glidance's driver binary:

- ``S14 <L> -<R>\\r``: wheel drive levels 0-7, **forward** (right wheel mirrored).
  ``S14 -0 0\\r`` = neutral. Glidance's driver sends its "brake ratio" as
  ``S14 -<b> <b>``, the mirror image, which is why negative ``linear.x`` in the
  standard mode drives both wheels **backwards** (seen 2026-11-18 and 2026-12-02).
- ``G6 2\\r\\n`` -> ``P6 <l> <r>``: wheel encoder counters, signed 16-bit, wrapping,
  5140 ticks per wheel revolution.
- ``G16\\r\\n`` -> ``P16 <deg>``: steering joint angle, degrees.
- ``S16 <deg>\\r``: steering joint target (not used here).

Steering joint vs. differential: the lab's ground tests (``ground_turn_binding.json``)
saw only 2-3.5 deg of heading change for a 5 deg joint command with ~2.2 deg deadband,
and on 2026-12-02 a 40 deg joint command moved the joint (encoder) but not the body.

Control, every tick (``--rate`` Hz), with ``b`` = 0.20 m wheel separation:

- measured wheel speeds ``v_l, v_r`` (m/s) from encoder ticks over the last 0.2 s,
  ``m_per_tick = pi * 0.1905 / 5140``; ``v = (v_l + v_r) / 2``, ``w = (v_r - v_l) / b``.
- common level ``c = k_v * v_cmd + kp_v * e_v + I_v`` (``e_v = v_cmd - v``), 0 if
  ``v_cmd = 0``; ``k_v`` = 55.9 levels per m/s (lab estimate).
- turn level ``t = k_w * w_cmd + kp_w * e_w + I_w`` (``e_w = w_cmd - w``),
  ``k_w = ff_gain * k_v * b / 2``, clipped to ``+-max_turn_diff``.
- ``L = clip(c - t, 0, max_level)``, ``R = clip(c + t, 0, max_level)``, rate-limited
  (rise ``--level-rise``/s, fall ``--level-fall``/s), rounded to integers.

Guards (any of them -> neutral): no Twist for ``--cmd-timeout`` s; no encoder reply for
0.35 s; the person backing up (both wheels < -0.03 m/s; drive resumes by itself once
both are >= -0.01 m/s for 0.2 s, so forward assist never pushes against them); a wheel
at level >= 4 with < 8 ticks of progress in 1.5 s (stall: neutral for 1 s, then it
retries; a zero Twist clears it at once); main loop stalled 0.5 s (watchdog thread).
Any nonzero output is at least ``--min-level`` (default 3): levels 1-2 are mostly inside
the motors' deadband.
Before the first drive the wheels must be still for 0.5 s. On exit (q, Ctrl-C, kill,
error) it sends neutral three times.

Encoder signs verified on alpha033 in shadow mode (2026-12-02, pushed by hand on the
kickstand): forward/back gave both wheels +/-, a left turn positive ``w``, a right turn
negative, so ``--wheel-sign 1,1`` (default) is right. ``--wheel-test`` the same day:
``S14 4 -0`` moved only the left wheel forward, ``S14 0 -4`` only the right (~0.09 m/s
at level 4, unloaded), so ``S14 L -R`` is forward, left first. ``/wheels_feedback``
(``--feedback-sign 1,-1``, default) gives ``alpha_controller``'s ``/odom`` the right
signs: pushed forward ``v > 0``, back ``v < 0``, turned left ``w > 0`` (same day).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import select
import signal
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, TextIO

PORT: Path = Path("/dev/ttyBMB.control")
TICKS_PER_REV: float = 5140.0
WHEEL_DIAMETER_M: float = 0.1905
WHEEL_SEPARATION_M: float = 0.20
M_PER_TICK: float = math.pi * WHEEL_DIAMETER_M / TICKS_PER_REV
NEUTRAL: bytes = b"S14 -0 0\r"
Q_WHEELS: bytes = b"G6 2\r\n"
Q_STEER: bytes = b"G16\r\n"
RE_WHEELS = re.compile(r"P6\s+(-?\d+)\s+(-?\d+)")
RE_STEER = re.compile(r"P16\s+(-?\d+(?:\.\d+)?)")


def clip(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


def tick_step(prev: int, cur: int) -> int:
    """Signed difference of two wrapping int16 counters (``cur - prev``)."""
    return (cur - prev + 32768) % 65536 - 32768


def drive_command(left: int, right: int) -> bytes:
    """``S14`` bytes for forward levels ``left, right`` in 0..7 (neutral if both 0).

    Raises
    ------
    ValueError
        If a level is outside 0..7 (never send a negative: that is reverse drive).
    """
    if not (isinstance(left, int) and isinstance(right, int) and 0 <= left <= 7 and 0 <= right <= 7):
        raise ValueError(f"drive levels must be ints in 0..7, got {left!r}, {right!r}")
    return NEUTRAL if left == right == 0 else f"S14 {left} -{right}\r".encode("ascii")


# --------------------------------------------------------------------------- boards


class Board(Protocol):
    """What the node needs from the motor board (real serial port or simulation)."""

    def query_wheels(self) -> None: ...
    def query_steering(self) -> None: ...
    def poll(self, timeout_s: float) -> list[tuple[str, Any]]: ...
    def drive(self, left: int, right: int) -> None: ...
    def close(self) -> None: ...


def port_users(port: Path) -> list[str]:
    """PIDs (with command names) of other processes that have ``port`` open."""
    target = port.resolve()
    users: list[str] = []
    if not Path("/proc").is_dir():                   # not Linux (a laptop test): can't check
        return users
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit() or int(proc.name) == os.getpid():
            continue
        try:
            if any(fd.resolve() == target for fd in (proc / "fd").iterdir()):
                cmd = (proc / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
                users.append(f"{proc.name} {cmd[:80]}")
        except (FileNotFoundError, PermissionError, ProcessLookupError, NotADirectoryError):
            continue
    return users


class SerialBoard:
    """The motor board over its serial port, opened exclusively (``TIOCEXCL``).

    Parameters
    ----------
    port : Path
        Serial device.
    armed : bool
        Allow drive writes. If False, :meth:`drive` raises; only ``G6``/``G16`` queries
        are written.
    """

    def __init__(self, port: Path, armed: bool) -> None:
        import fcntl
        import termios

        users = port_users(port)
        if users:
            raise RuntimeError("motor-board port is in use (Glidance's driver? use "
                               "`nav start --diff`):\n  " + "\n  ".join(users))
        self.armed = armed
        self.lock = threading.Lock()                 # drive writes come from 2 threads
        self.buffer = ""
        self.fd: int | None = os.open(str(port), os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        try:
            fcntl.ioctl(self.fd, termios.TIOCEXCL)
            attrs = termios.tcgetattr(self.fd)
            attrs[:4] = [0, 0, termios.CS8 | termios.CREAD | termios.CLOCAL, 0]
            attrs[4:6] = [termios.B115200, termios.B115200]
            attrs[6][termios.VMIN] = attrs[6][termios.VTIME] = 0
            termios.tcsetattr(self.fd, termios.TCSANOW, attrs)
            termios.tcflush(self.fd, termios.TCIFLUSH)
        except BaseException:
            self.close()
            raise

    def _write(self, data: bytes, deadline_s: float = 0.05) -> None:
        assert self.fd is not None
        end = time.monotonic() + deadline_s
        while data:
            try:
                n = os.write(self.fd, data)
                data = data[n:]
            except BlockingIOError:
                if time.monotonic() > end:
                    raise TimeoutError("motor-board serial write timed out")
                select.select([], [self.fd], [], 0.002)

    def query_wheels(self) -> None:
        with self.lock:
            self._write(Q_WHEELS)

    def query_steering(self) -> None:
        with self.lock:
            self._write(Q_STEER)

    def poll(self, timeout_s: float) -> list[tuple[str, Any]]:
        """Read whatever arrived within ``timeout_s``; return parsed replies.

        Returns
        -------
        list of (str, value)
            ``("wheels", (l, r))`` raw counters, ``("steering", deg)``.
        """
        assert self.fd is not None
        if not select.select([self.fd], [], [], max(0.0, timeout_s))[0]:
            return []
        try:
            chunk = os.read(self.fd, 4096)
        except BlockingIOError:
            return []
        if not chunk:
            raise RuntimeError("motor-board port disconnected")
        self.buffer += chunk.decode("ascii", errors="replace").replace("\r", "\n")
        if len(self.buffer) > 16384:
            raise RuntimeError("motor board is sending unparsed data")
        *lines, self.buffer = self.buffer.split("\n")
        out: list[tuple[str, Any]] = []
        for line in lines:
            line = line.strip()
            if m := RE_WHEELS.fullmatch(line):
                out.append(("wheels", (int(m.group(1)), int(m.group(2)))))
            elif m := RE_STEER.fullmatch(line):
                out.append(("steering", float(m.group(1))))
        return out

    def drive(self, left: int, right: int) -> None:
        cmd = drive_command(left, right)
        if not self.armed and cmd != NEUTRAL:
            raise RuntimeError("drive write while not armed")
        if not self.armed:
            return                                    # shadow mode writes nothing at all
        with self.lock:
            self._write(cmd)

    def close(self) -> None:
        if self.fd is not None:
            try:
                import fcntl
                import termios
                fcntl.ioctl(self.fd, termios.TIOCNXCL)
            except OSError:
                pass
            os.close(self.fd)
            self.fd = None


class SimBoard:
    """Simulated board for ``--sim``: wheel speeds follow the drive levels plus a push.

    Parameters
    ----------
    m_s_per_level : float
        Unloaded wheel speed per drive level, m/s (1 / 55.9, the lab estimate).
    tau_s : float
        First-order response time of each wheel.

    Notes
    -----
    Wheel ``i`` speed: ``dv_i/dt = (push + level_i * m_s_per_level - v_i) / tau``.
    ``push`` (m/s, both wheels) is set by the demo script, standing in for the person.
    Counters wrap like the real int16 ones; replies arrive one poll after the query.
    """

    def __init__(self, m_s_per_level: float = 1 / 55.9, tau_s: float = 0.25) -> None:
        self.k = m_s_per_level
        self.tau = tau_s
        self.levels: tuple[int, int] = (0, 0)
        self.v: list[float] = [0.0, 0.0]
        self.ticks: list[float] = [0.0, 0.0]
        self.push: float = 0.0
        self.t: float = time.monotonic()
        self.pending: list[tuple[str, Any]] = []
        self.writes: list[bytes] = []

    def _advance(self) -> None:
        now = time.monotonic()
        dt = now - self.t
        self.t = now
        for i in (0, 1):
            target = self.push + self.levels[i] * self.k
            self.v[i] += (target - self.v[i]) * min(1.0, dt / self.tau)
            self.ticks[i] += self.v[i] * dt / M_PER_TICK

    def query_wheels(self) -> None:
        self._advance()
        raw = tuple(((int(round(x)) + 32768) % 65536) - 32768 for x in self.ticks)
        self.pending.append(("wheels", raw))

    def query_steering(self) -> None:
        self.pending.append(("steering", -2.2))

    def poll(self, timeout_s: float) -> list[tuple[str, Any]]:
        if not self.pending:
            time.sleep(max(0.0, timeout_s))
        out, self.pending = self.pending, []
        return out

    def drive(self, left: int, right: int) -> None:
        cmd = drive_command(left, right)
        self._advance()
        self.levels = (left, right)
        self.writes.append(cmd)

    def close(self) -> None:
        pass


# --------------------------------------------------------------------------- control


@dataclass
class Params:
    """Controller settings; defaults follow the lab's ``model_differential_settings.json``."""

    v_max: float = 0.14                 # m/s, assist speed limit
    w_max: float = 0.6                  # rad/s, yaw rate limit
    w_accel: float = 2.0                # rad/s^2, yaw-target slew limit
    max_level: int = 7                  # S14 level cap (0..7)
    max_turn_diff: int = 7              # |L - R| cap, levels (max_level also applies)
    min_level: int = 3                  # nonzero outputs start here (motor deadband)
    k_v: float = 55.88                  # levels per m/s (feedforward)
    kp_v: float = 30.0
    ki_v: float = 12.0
    ff_gain: float = 1.0                # turn feedforward gain (1 = ideal unloaded wheels)
    kp_w: float = 3.0                   # levels per rad/s of yaw error
    ki_w: float = 1.5
    level_rise: float = 20.0            # levels/s
    level_fall: float = 30.0            # levels/s
    angular: str = "rate"               # "rate" or "curvature"
    b: float = WHEEL_SEPARATION_M

    @property
    def k_w(self) -> float:
        """Turn feedforward, levels per rad/s: ``ff_gain * k_v * b / 2``."""
        return self.ff_gain * self.k_v * self.b / 2


@dataclass
class Controller:
    """Twist -> forward wheel levels. Pure: no I/O, no clock.

    Parameters
    ----------
    p : Params
    """

    p: Params
    w_target: float = 0.0
    i_v: float = 0.0
    i_w: float = 0.0
    ramp: list[float] = field(default_factory=lambda: [0.0, 0.0])
    last: dict[str, float] = field(default_factory=dict)

    def reset(self) -> None:
        self.w_target = self.i_v = self.i_w = 0.0
        self.ramp = [0.0, 0.0]

    def quantize(self, effort: float) -> int:
        """Effort (levels, float) -> S14 level: 0 below 0.5, else at least ``min_level``.

        Notes
        -----
        ``level = 0`` if ``effort < 0.5``, else ``clip(max(min_level, round(effort)), 0,
        max_level)``. The jump 0 -> ``min_level`` skips levels 1-2, which barely move
        the wheels (lab tests: no clear response at level 1).
        """
        if effort < 0.5:
            return 0
        lo = min(self.p.min_level, self.p.max_level)
        return int(clip(max(lo, math.floor(effort + 0.5)), 0, self.p.max_level))

    def targets(self, lin_x: float, ang_z: float, v_meas: float) -> tuple[float, float]:
        """Assist speed and yaw-rate targets (before slew limiting) from a Twist.

        Returns
        -------
        v_cmd : float
            m/s in ``[0, v_max]``.
        w_cmd : float
            rad/s in ``[-w_max, w_max]``.
        """
        v_cmd = clip(lin_x, 0.0, self.p.v_max)
        if self.p.angular == "curvature" and lin_x > 1e-3:
            w_cmd = (ang_z / lin_x) * max(v_meas, v_cmd)       # curvature * actual speed
        else:
            w_cmd = ang_z
        return v_cmd, clip(w_cmd, -self.p.w_max, self.p.w_max)

    def step(self, dt: float, lin_x: float, ang_z: float, v_l: float, v_r: float) -> tuple[int, int]:
        """One control tick.

        Parameters
        ----------
        dt : float
            Seconds since the previous tick (clipped to 0..0.1).
        lin_x, ang_z : float
            The Twist (m/s, rad/s).
        v_l, v_r : float
            Measured wheel speeds, m/s, forward positive.

        Returns
        -------
        (int, int)
            Left and right drive levels, 0..``max_level``.
        """
        p = self.p
        dt = clip(dt, 0.0, 0.1)
        v = (v_l + v_r) / 2
        w = (v_r - v_l) / p.b
        v_cmd, w_cmd = self.targets(lin_x, ang_z, v)
        self.w_target += clip(w_cmd - self.w_target, -p.w_accel * dt, p.w_accel * dt)
        lmax = float(p.max_level)
        # common (assist) level: only when asked to assist
        if v_cmd > 0:
            e_v = v_cmd - v
            common_raw = p.k_v * v_cmd + p.kp_v * e_v + self.i_v
            if 0 < common_raw < lmax or (common_raw >= lmax and e_v < 0) or (common_raw <= 0 and e_v > 0):
                self.i_v = clip(self.i_v + p.ki_v * e_v * dt, -lmax, lmax)
            common = clip(p.k_v * v_cmd + p.kp_v * e_v + self.i_v, 0.0, lmax)
        else:
            self.i_v = 0.0
            common = 0.0
        # turn level: a level difference between the wheels
        dmax = float(min(p.max_turn_diff, p.max_level))
        if abs(self.w_target) > 1e-3 or v_cmd > 0:
            e_w = self.w_target - w
            turn_raw = p.k_w * self.w_target + p.kp_w * e_w + self.i_w
            if -dmax < turn_raw < dmax or (turn_raw >= dmax and e_w < 0) or (turn_raw <= -dmax and e_w > 0):
                self.i_w = clip(self.i_w + p.ki_w * e_w * dt, -dmax, dmax)
            turn = clip(p.k_w * self.w_target + p.kp_w * e_w + self.i_w, -dmax, dmax)
        else:                                     # nothing asked: don't fight the person
            self.i_w = 0.0
            turn = 0.0
        efforts = [clip(common - turn, 0.0, lmax), clip(common + turn, 0.0, lmax)]
        for i in (0, 1):
            rate = p.level_rise if efforts[i] > self.ramp[i] else p.level_fall
            self.ramp[i] += clip(efforts[i] - self.ramp[i], -rate * dt, rate * dt)
        left, right = (self.quantize(x) for x in self.ramp)
        self.last = dict(v=v, w=w, v_cmd=v_cmd, w_cmd=w_cmd, w_target=self.w_target,
                         common=common, turn=turn)
        return left, right


# --------------------------------------------------------------------------- guards


@dataclass
class WheelOdom:
    """Encoder counters -> accumulated ticks and wheel speeds.

    Parameters
    ----------
    signs : tuple of int
        Multiply raw counters so that forward is positive, per wheel.
    window_s : float
        Speed estimate window.
    """

    signs: tuple[int, int] = (1, 1)
    window_s: float = 0.2
    prev: tuple[int, int] | None = None
    accum: list[int] = field(default_factory=lambda: [0, 0])
    hist: deque[tuple[float, int, int]] = field(default_factory=lambda: deque(maxlen=200))
    last_rx: float | None = None

    def update(self, now: float, raw: tuple[int, int]) -> None:
        if self.prev is not None:
            for i in (0, 1):
                self.accum[i] += self.signs[i] * tick_step(self.prev[i], raw[i])
        self.prev = raw
        self.last_rx = now
        self.hist.append((now, self.accum[0], self.accum[1]))

    def speeds(self, now: float) -> tuple[float, float]:
        """Wheel speeds, m/s (forward positive), over the last ``window_s``."""
        pts = [h for h in self.hist if h[0] >= now - self.window_s]
        if len(pts) < 2 or pts[-1][0] - pts[0][0] < 0.03:
            return 0.0, 0.0
        dt = pts[-1][0] - pts[0][0]
        return ((pts[-1][1] - pts[0][1]) * M_PER_TICK / dt, (pts[-1][2] - pts[0][2]) * M_PER_TICK / dt)

    def ticks_since(self, t0: float) -> tuple[int, int] | None:
        """Ticks gained since time ``t0`` (None if no history that old)."""
        old = [h for h in self.hist if h[0] <= t0]
        if not old:
            return None
        return self.accum[0] - old[-1][1], self.accum[1] - old[-1][2]


@dataclass
class Guards:
    """Safety state. ``check`` returns the reason to hold neutral, or None."""

    cmd_timeout_s: float = 0.5
    enc_timeout_s: float = 0.35
    held: str | None = None                 # stall hold: cleared by a zero Twist or timeout
    held_until: float = 0.0
    stall_s: float = 1.5                    # no progress for this long at level >= 4
    stall_hold_s: float = 1.0               # then neutral this long, then retry
    backing: bool = False                   # person rolling Glide backwards
    forward_since: float | None = None
    stall_since: list[float | None] = field(default_factory=lambda: [None, None])
    still_since: float | None = None
    baseline_ok: bool = False

    def check(self, now: float, cmd_age: float | None, cmd_zero: bool, odom: WheelOdom,
              levels: tuple[int, int]) -> str | None:
        if odom.last_rx is None or now - odom.last_rx > self.enc_timeout_s:
            self.baseline_ok = False
            self.still_since = None
            return "encoder_stale"
        v_l, v_r = odom.speeds(now)
        # Backing up is normal use: drop the drive (forward-only levels would push against
        # the person) and resume once the wheels stop rolling backwards. Not latched:
        # S14 drives forward (wheel test, 2026-12-02), so reverse motion is the person.
        if v_l < -0.03 and v_r < -0.03:
            self.backing = True
            self.forward_since = None
        elif self.backing:
            if v_l >= -0.01 and v_r >= -0.01:
                self.forward_since = self.forward_since or now
                if now - self.forward_since >= 0.2:
                    self.backing = False
            else:
                self.forward_since = None
        if self.backing:
            return "backing_up"
        # stall: strong drive, no progress (e.g. the person holding Glide still). Pause
        # briefly to spare the motor, then try again by itself.
        for i in (0, 1):
            if levels[i] >= 4:
                self.stall_since[i] = self.stall_since[i] or now
                if now - self.stall_since[i] >= self.stall_s:
                    gained = odom.ticks_since(now - self.stall_s)
                    if gained is not None and abs(gained[i]) < 8:
                        self.held = f"stall_{'LR'[i]} (retry in {self.stall_hold_s:g} s)"
                        self.held_until = now + self.stall_hold_s
            else:
                self.stall_since[i] = None
        if self.held:
            if (now >= self.held_until
                    or (cmd_zero and cmd_age is not None and cmd_age <= self.cmd_timeout_s)):
                self.held = None
                self.stall_since = [None, None]
            else:
                return self.held
        if cmd_age is None or cmd_age > self.cmd_timeout_s:
            return "no_command"
        if not self.baseline_ok:                 # wheels still before the first drive
            if abs(v_l) < 0.01 and abs(v_r) < 0.01:
                self.still_since = self.still_since or now
                if now - self.still_since >= 0.5:
                    self.baseline_ok = True
            else:
                self.still_since = None
            if not self.baseline_ok:
                return "waiting_still"
        return None


# --------------------------------------------------------------------------- ROS


class RosIO:
    """``/cmd_vel`` subscriber, ``/diff_drive/status`` and optional ``/wheels_feedback``.

    Parameters
    ----------
    topic : str
        Twist topic.
    feedback : bool
        Publish ``glide_msgs/DriveFeedback`` on ``/wheels_feedback`` (needs glide_msgs).
    """

    def __init__(self, topic: str, feedback: bool) -> None:
        import rclpy
        from geometry_msgs.msg import Twist
        from rclpy.executors import SingleThreadedExecutor
        from std_msgs.msg import String

        rclpy.init()
        self.rclpy = rclpy
        self.String = String
        self.node = rclpy.create_node("glide_diff_drive")
        self.cmd: tuple[float, float, float] | None = None       # (lin_x, ang_z, mono t)
        self.cmd_count = 0
        self.cmd_gap_max = 0.0                                   # s, since last read_gaps()
        self.others: list[str] = []                              # other /wheels_feedback publishers
        self.node.create_subscription(Twist, topic, self._on_twist, 10)
        self.status_pub = self.node.create_publisher(String, "/diff_drive/status", 10)
        self.fb_pub = None
        self.DriveFeedback = None
        if feedback:
            try:
                from glide_msgs.msg import DriveFeedback
                self.DriveFeedback = DriveFeedback
                self.fb_pub = self.node.create_publisher(DriveFeedback, "/wheels_feedback", 10)
            except ImportError:
                print("glide_msgs not importable: /wheels_feedback not published", file=sys.stderr)
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.node)
        self.running = True
        self.thread = threading.Thread(target=self._spin, daemon=True)
        self.thread.start()
        # Graph queries can block for a long time under load: keep them off the control loop.
        threading.Thread(target=self._graph_loop, daemon=True).start()

    def _graph_loop(self) -> None:
        while self.running:
            try:
                self.others = self.other_publishers("/wheels_feedback")
            except Exception:
                pass
            time.sleep(2.0)

    def _spin(self) -> None:
        while self.running and self.rclpy.ok():
            try:
                self.executor.spin_once(timeout_sec=0.1)
            except Exception:
                if self.running:
                    raise
                return

    def _on_twist(self, msg: Any) -> None:
        now = time.monotonic()
        if self.cmd is not None:
            self.cmd_gap_max = max(self.cmd_gap_max, now - self.cmd[2])
        self.cmd = (float(msg.linear.x), float(msg.angular.z), now)
        self.cmd_count += 1

    def publish_status(self, status: dict[str, Any]) -> None:
        self.status_pub.publish(self.String(data=json.dumps(status)))

    def publish_feedback(self, left_deg: float, right_deg: float, steering_rad: float) -> None:
        if self.fb_pub is not None:
            self.fb_pub.publish(self.DriveFeedback(wheel_left=float(left_deg), wheel_right=float(right_deg),
                                                   steering=float(steering_rad)))

    def other_publishers(self, topic: str) -> list[str]:
        me = self.node.get_name()
        return [i.node_name for i in self.node.get_publishers_info_by_topic(topic) if i.node_name != me]

    def close(self) -> None:
        self.running = False
        self.thread.join(timeout=2.0)
        self.executor.shutdown(timeout_sec=1.0)
        self.node.destroy_node()
        if self.rclpy.ok():
            self.rclpy.shutdown()


# --------------------------------------------------------------------------- main loop

DEMO: list[tuple[float, float, float, float]] = [
    # (until t s, linear.x m/s, angular.z rad/s, simulated push m/s)
    (2.0, 0.0, 0.0, 0.0),     # still: baseline
    (6.0, 0.08, 0.0, 0.0),    # assist straight
    (10.0, 0.08, 0.3, 0.0),   # assist + left
    (14.0, 0.08, -0.3, 0.0),  # assist + right
    (18.0, 0.0, 0.3, 0.6),    # person walks 0.6 m/s, no assist, steer left
    (20.0, 0.0, 0.0, 0.0),    # stop
]


def wheel_angle_deg(ticks: int, sign: int) -> float:
    """Wrapping wheel angle like Glidance's ``/wheels_feedback`` (deg, fmod 360)."""
    return math.fmod(sign * ticks * 360.0 / TICKS_PER_REV, 360.0)


def run(args: argparse.Namespace) -> int:
    p = Params(v_max=args.v_max, w_max=args.w_max, max_level=args.max_level,
               max_turn_diff=args.max_turn_diff, min_level=args.min_level, angular=args.angular,
               level_rise=args.level_rise, level_fall=args.level_fall)
    ctrl = Controller(p)
    odom = WheelOdom(signs=tuple(args.wheel_sign))           # type: ignore[arg-type]
    guards = Guards(cmd_timeout_s=args.cmd_timeout)
    board: Board
    if args.sim:
        board = SimBoard()
        armed = True                                          # the simulated board is safe
    else:
        try:
            board = SerialBoard(Path(args.port), armed=args.armed)
        except (RuntimeError, OSError) as exc:
            print(f"diff_drive: {exc}", file=sys.stderr)
            return 1
        armed = args.armed
    ros: RosIO | None = None
    if not args.demo:
        try:
            ros = RosIO(args.topic, feedback=not args.no_wheels_feedback)
        except ImportError as exc:
            print(f"rclpy not available ({exc}); use --demo, or source the ROS environment",
                  file=sys.stderr)
            board.close()
            return 2

    levels: tuple[int, int] = (0, 0)
    sent: tuple[int, int] | None = None
    steering_deg: float | None = None
    last_loop = [time.monotonic()]
    stop = threading.Event()
    trace: list[dict[str, float]] = []
    csv_file: TextIO | None = open(args.csv, "a", newline="") if args.csv else None
    writer = csv.writer(csv_file) if csv_file else None
    if writer and csv_file and csv_file.tell() == 0:
        writer.writerow(["wall_time_s", "lin_x", "ang_z", "v_l", "v_r", "w_meas", "w_target",
                         "left", "right", "sent", "reason"])

    def send(lr: tuple[int, int]) -> None:
        """Write a drive command when the levels change (armed only)."""
        nonlocal sent
        if lr != sent:
            if armed:
                board.drive(*(lr[::-1] if args.swap_wheels else lr))
            sent = lr

    # Watchdog: if the main loop stalls, go neutral from this thread.
    def watchdog() -> None:
        while not stop.wait(0.1):
            if armed and time.monotonic() - last_loop[0] > 0.5:
                try:
                    board.drive(0, 0)
                except Exception:
                    pass
    threading.Thread(target=watchdog, daemon=True).start()

    def on_signal(signum: int, _frame: Any) -> None:
        raise KeyboardInterrupt
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, on_signal)

    mode = "SIM" if args.sim else ("ARMED" if armed else "SHADOW (no output)")
    print(f"diff_drive {mode}: Twist {args.topic if ros else '(demo script)'} -> S14 levels "
          f"(max {p.max_level}, turn diff {p.max_turn_diff}), angular={p.angular}, "
          f"v_max {p.v_max} m/s, w_max {p.w_max} rad/s", flush=True)
    t0 = time.monotonic()
    t_prev = t0
    next_wheels = next_steer = next_status = next_print = t0
    others: list[str] = []
    reason: str | None = "starting"
    loop_gap_max = 0.0                     # s, longest main-loop iteration since last print
    enc_gap_max = 0.0                      # s, longest gap between encoder replies
    try:
        while True:
            now = time.monotonic()
            loop_gap_max = max(loop_gap_max, now - last_loop[0])
            last_loop[0] = now
            if now >= next_wheels:
                board.query_wheels()
                next_wheels = now + 1 / args.rate
            if now >= next_steer:
                board.query_steering()
                next_steer = now + 0.1
            for kind, val in board.poll(0.004):
                if kind == "wheels":
                    t_rx = time.monotonic()
                    if odom.last_rx is not None:
                        enc_gap_max = max(enc_gap_max, t_rx - odom.last_rx)
                    odom.update(t_rx, val)
                elif kind == "steering":
                    steering_deg = val
            now = time.monotonic()
            # command
            if args.demo:
                el = now - t0
                row = next((r for r in DEMO if el < r[0]), None)
                if row is None:
                    break
                lin_x, ang_z, push = row[1], row[2], row[3]
                if isinstance(board, SimBoard):
                    board.push = push
                cmd_age: float | None = 0.0
            elif ros is not None and ros.cmd is not None:
                lin_x, ang_z, t_cmd = ros.cmd
                cmd_age = now - t_cmd
            else:
                lin_x = ang_z = 0.0
                cmd_age = None
            dt = now - t_prev
            t_prev = now
            v_l, v_r = odom.speeds(now)
            # Guards judge what is actually on the motors: nothing, in shadow mode.
            applied = (sent or (0, 0)) if armed else (0, 0)
            reason = guards.check(now, cmd_age, lin_x <= 0 and abs(ang_z) < 1e-6, odom, applied)
            if reason:
                ctrl.reset()
                levels = (0, 0)
            else:
                levels = ctrl.step(dt, lin_x, ang_z, v_l, v_r)
            send(levels)
            # outputs
            if ros is not None and now >= next_status:
                if ros.fb_pub is not None and odom.prev is not None:
                    ros.publish_feedback(wheel_angle_deg(odom.accum[0], args.feedback_sign[0]),
                                         wheel_angle_deg(odom.accum[1], args.feedback_sign[1]),
                                         math.radians(steering_deg or 0.0))
                others = ros.others
                ros.publish_status(dict(
                    mode=mode, reason=reason or "driving", lin_x=lin_x, ang_z=ang_z,
                    cmd_age_s=None if cmd_age is None else round(cmd_age, 3),
                    v_l=round(v_l, 3), v_r=round(v_r, 3), w_meas=round((v_r - v_l) / p.b, 3),
                    w_target=round(ctrl.w_target, 3), left=levels[0], right=levels[1],
                    output=list(sent) if armed and sent else [0, 0],
                    steering_deg=steering_deg, ticks=list(odom.accum),
                    other_wheels_feedback_publishers=others))
                next_status = now + (1 / 30 if ros.fb_pub is not None else 0.1)
            if writer and csv_file:
                writer.writerow([f"{time.time():.3f}", f"{lin_x:.3f}", f"{ang_z:.3f}", f"{v_l:.3f}",
                                 f"{v_r:.3f}", f"{(v_r - v_l) / p.b:.3f}", f"{ctrl.w_target:.3f}",
                                 levels[0], levels[1], int(armed), reason or ""])
            if args.plot:
                trace.append(dict(t=now - t0, lin_x=lin_x, ang_z=ang_z, v_l=v_l, v_r=v_r,
                                  w=(v_r - v_l) / p.b, w_t=ctrl.w_target, L=levels[0], R=levels[1]))
            if now >= next_print:
                cmd_gap = ros.cmd_gap_max if ros is not None else 0.0
                if ros is not None:
                    ros.cmd_gap_max = 0.0
                slow = max(loop_gap_max, cmd_gap, enc_gap_max) > 0.15
                gaps = (f" | gaps ms: loop {loop_gap_max * 1000:.0f} twist {cmd_gap * 1000:.0f} "
                        f"enc {enc_gap_max * 1000:.0f}" if slow else "")
                loop_gap_max = enc_gap_max = 0.0
                print(f"{time.strftime('%H:%M:%S')} {reason or 'driving':<14} cmd v {lin_x:+.2f} w {ang_z:+.2f}"
                      f" | wheels {v_l:+.3f} {v_r:+.3f} m/s, w {(v_r - v_l) / p.b:+.2f}"
                      f" | levels L{levels[0]} R{levels[1]}{'' if armed else ' (not sent)'}"
                      + (f" | steer {steering_deg:+.1f} deg" if steering_deg is not None else "")
                      + gaps
                      + (f" | WARNING other /wheels_feedback publishers: {others}" if others else ""),
                      flush=True)
                next_print = now + args.print_every
            # pace the loop
            wait = min(next_wheels, next_steer) - time.monotonic()
            if wait > 0:
                time.sleep(min(wait, 0.01))
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        if armed:
            for _ in range(3):
                try:
                    board.drive(0, 0)
                except Exception as exc:
                    print(f"NEUTRAL WRITE FAILED: {exc}: use the power switch", file=sys.stderr)
                time.sleep(0.05)
        board.close()
        if ros is not None:
            ros.close()
        if csv_file:
            csv_file.close()
        print(f"diff_drive stopped ({reason or 'driving'})" + (", neutral sent" if armed else ""),
              flush=True)
    if args.plot and trace:
        plot(trace, Path(args.plot))
    return 0


def wheel_test(args: argparse.Namespace) -> int:
    """Drive each ``S14`` field alone and report which encoder moves, and which way.

    Sequence, for field 1 (``S14 N -0``) then field 2 (``S14 0 -N``): wait for still
    wheels, drive ``--test-level`` for ``--test-seconds``, neutral, settle 1.5 s. The
    encoders are sampled throughout; no ROS. Neutral on any exit, if a wheel exceeds
    0.8 m/s, or if the encoders stop answering.

    Returns
    -------
    int
        0 if both fields gave a clear answer, 1 otherwise.

    Notes
    -----
    Verdict per field: ticks gained by each encoder (forward-positive, ``--wheel-sign``)
    during the drive window; the wheel with the larger ``|ticks|`` is the one driven, its
    sign is the direction. Best with the wheels free to spin (base lifted); on the
    kickstand with the wheels on the floor the body can roll and turn the other wheel too.
    """
    board: Board = SimBoard() if args.sim else SerialBoard(Path(args.port), armed=True)
    odom = WheelOdom(signs=tuple(args.wheel_sign))           # type: ignore[arg-type]
    level = args.test_level
    results: dict[int, tuple[int, int]] = {}

    def on_signal(signum: int, _frame: Any) -> None:
        raise KeyboardInterrupt
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, on_signal)

    def sample(seconds: float) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            board.query_wheels()
            for kind, val in board.poll(0.02):
                if kind == "wheels":
                    odom.update(time.monotonic(), val)
            now = time.monotonic()
            if odom.last_rx is None or now - odom.last_rx > 0.5:
                if now - (odom.last_rx or end - seconds) > 0.5:
                    raise RuntimeError("encoders not answering")
            v_l, v_r = odom.speeds(now)
            if max(abs(v_l), abs(v_r)) > 0.8:
                raise RuntimeError(f"wheel too fast ({v_l:+.2f}, {v_r:+.2f} m/s)")
            time.sleep(0.02)

    print(f"wheel test: level {level} for {args.test_seconds:.1f} s per field"
          f"{' (SIM)' if args.sim else ''}. Glide on its kickstand, wheels free if possible.", flush=True)
    ok = True
    try:
        board.drive(0, 0)
        sample(1.0)
        for field in (1, 2):
            t_wait = time.monotonic() + 5.0
            while True:                                   # wait for still wheels
                sample(0.3)
                v_l, v_r = odom.speeds(time.monotonic())
                if abs(v_l) < 0.01 and abs(v_r) < 0.01:
                    break
                if time.monotonic() > t_wait:
                    raise RuntimeError("wheels not still; hold the Glide steady")
            start = list(odom.accum)
            cmd = (level, 0) if field == 1 else (0, level)
            print(f"  field {field}: sending {drive_command(*cmd).decode().strip()} ...", flush=True)
            board.drive(*cmd)
            sample(args.test_seconds)
            gained = (odom.accum[0] - start[0], odom.accum[1] - start[1])
            board.drive(0, 0)
            sample(1.5)
            results[field] = gained
            m = [g * M_PER_TICK for g in gained]
            print(f"  field {field}: encoder L {gained[0]:+6d} ticks ({m[0]:+.3f} m), "
                  f"encoder R {gained[1]:+6d} ticks ({m[1]:+.3f} m)", flush=True)
    except KeyboardInterrupt:
        ok = False
        print("  interrupted", flush=True)
    except RuntimeError as exc:
        ok = False
        print(f"  ABORTED: {exc}", flush=True)
    finally:
        for _ in range(3):
            try:
                board.drive(0, 0)
            except Exception as exc:
                print(f"NEUTRAL WRITE FAILED: {exc}: use the power switch", file=sys.stderr)
            time.sleep(0.05)
        board.close()
        print("  neutral sent", flush=True)
    if not ok or len(results) < 2:
        return 1
    print("verdict:")
    clear = True
    wheel_of: dict[int, int] = {}
    for field, (gl, gr) in results.items():
        big, small = (gl, gr) if abs(gl) >= abs(gr) else (gr, gl)
        wheel = 0 if abs(gl) >= abs(gr) else 1
        wheel_of[field] = wheel
        if abs(big) < 50:
            print(f"  field {field}: no clear motion (< 50 ticks): level {level} may be in the "
                  "deadband; try --test-level 4")
            clear = False
            continue
        if abs(small) > 0.5 * abs(big):
            print(f"  field {field}: both wheels moved similarly: the body rolled; lift the base")
            clear = False
        print(f"  field {field} drives the {'LEFT' if wheel == 0 else 'RIGHT'} encoder, "
              f"{'FORWARD' if big > 0 else 'BACKWARD'}")
    if clear:
        if wheel_of.get(1) == 1 and wheel_of.get(2) == 0:
            print("  => fields are swapped relative to the encoders: run diff_drive with --swap-wheels")
        elif wheel_of.get(1) == 0 and wheel_of.get(2) == 1:
            print("  => field order matches the encoders (no --swap-wheels)")
        else:
            print("  => both fields moved the same encoder: inconclusive")
            clear = False
    return 0 if clear else 1


def plot(trace: list[dict[str, float]], out: Path) -> None:
    """Commanded vs measured speed and yaw rate, and the wheel levels, to a PNG."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = [r["t"] for r in trace]
    fig, ax = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    ax[0].plot(t, [r["lin_x"] for r in trace], "k--", label="linear.x (assist target)")
    ax[0].plot(t, [(r["v_l"] + r["v_r"]) / 2 for r in trace], label="measured v")
    ax[0].set_ylabel("m/s")
    ax[1].plot(t, [r["ang_z"] for r in trace], "k--", label="angular.z")
    ax[1].plot(t, [r["w_t"] for r in trace], ":", label="slew-limited target")
    ax[1].plot(t, [r["w"] for r in trace], label="measured (v_r - v_l) / b")
    ax[1].set_ylabel("rad/s")
    ax[2].step(t, [r["L"] for r in trace], where="post", label="left level")
    ax[2].step(t, [r["R"] for r in trace], where="post", label="right level")
    ax[2].set(ylabel="S14 level", xlabel="t (s)", ylim=(-0.5, 7.5))
    for a in ax:
        a.legend(loc="upper right", fontsize=8)
        a.grid(alpha=0.3)
    fig.suptitle("diff_drive on the simulated board (DEMO schedule)")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=90)
    print(f"saved {out}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--armed", action="store_true",
                    help="send drive commands (default: shadow mode, nothing sent). Only with "
                         "kickstand first, someone at the power switch")
    ap.add_argument("--topic", default="/cmd_vel", help="Twist topic (default /cmd_vel)")
    ap.add_argument("--port", default=str(PORT), help=f"motor-board serial port (default {PORT})")
    ap.add_argument("--angular", choices=("rate", "curvature"), default="rate",
                    help="angular.z is a yaw rate (default), or angular.z/linear.x is a curvature")
    ap.add_argument("--v-max", type=float, default=0.14, help="assist speed limit, m/s (default 0.14)")
    ap.add_argument("--w-max", type=float, default=0.6, help="yaw rate limit, rad/s (default 0.6)")
    ap.add_argument("--max-level", type=int, default=4,
                    help="S14 level cap, 1..7 (default 4; 7 = full power, the lab used up to 7)")
    ap.add_argument("--max-turn-diff", type=int, default=7,
                    help="|L-R| level cap (default 7: --max-level is the limit)")
    ap.add_argument("--min-level", type=int, default=3,
                    help="nonzero outputs start at this level, 0..7 (default 3; levels 1-2 are "
                         "mostly motor deadband). 0 or 1 = off")
    ap.add_argument("--level-rise", type=float, default=20.0, help="levels/s up (default 20)")
    ap.add_argument("--level-fall", type=float, default=30.0, help="levels/s down (default 30)")
    ap.add_argument("--cmd-timeout", type=float, default=0.5,
                    help="neutral if no Twist for this long, s (default 0.5)")
    ap.add_argument("--rate", type=float, default=40.0, help="encoder query/control rate, Hz (default 40)")
    ap.add_argument("--wheel-sign", type=lambda s: [int(x) for x in s.split(",")], default=[1, 1],
                    help="raw encoder sign per wheel so that forward = positive, 'L,R' (default 1,1; "
                         "verify in shadow mode)")
    ap.add_argument("--feedback-sign", type=lambda s: [int(x) for x in s.split(",")], default=[1, -1],
                    help="sign per wheel for /wheels_feedback angles (default 1,-1: right mirrored "
                         "like Glidance's driver)")
    ap.add_argument("--no-wheels-feedback", action="store_true",
                    help="don't publish /wheels_feedback (default: publish, replacing the driver's)")
    ap.add_argument("--csv", default=None, help="append one row per control tick to this CSV")
    ap.add_argument("--print-every", type=float, default=0.5, help="console status period, s")
    ap.add_argument("--sim", action="store_true", help="simulated motor board (no hardware)")
    ap.add_argument("--demo", action="store_true", help="scripted Twist schedule instead of ROS")
    ap.add_argument("--plot", default=None, help="with --demo: save a PNG of the run here")
    ap.add_argument("--swap-wheels", action="store_true",
                    help="send the left level in the second S14 field and the right in the first "
                         "(if --wheel-test shows the fields are swapped)")
    ap.add_argument("--wheel-test", action="store_true",
                    help="with --armed: drive each S14 field alone and report which wheel moves "
                         "(no ROS; kickstand, wheels free if possible)")
    ap.add_argument("--test-level", type=int, default=4, help="--wheel-test drive level (default 4)")
    ap.add_argument("--test-seconds", type=float, default=1.5,
                    help="--wheel-test drive time per field, s (default 1.5)")
    args = ap.parse_args()
    if not 1 <= args.max_level <= 7 or not 1 <= args.max_turn_diff <= 7:
        ap.error("--max-level and --max-turn-diff must be in 1..7")
    if not 0 <= args.min_level <= 7:
        ap.error("--min-level must be in 0..7")
    if not 0 < args.v_max <= 0.3 or not 0 < args.w_max <= 1.0:
        ap.error("--v-max must be in (0, 0.3] m/s and --w-max in (0, 1] rad/s")
    for s in (args.wheel_sign, args.feedback_sign):
        if len(s) != 2 or any(x not in (-1, 1) for x in s):
            ap.error("signs must be 'L,R' with each 1 or -1")
    if args.demo and not args.sim:
        ap.error("--demo needs --sim (the scripted schedule never drives real hardware)")
    if args.armed and not args.sim and os.path.exists("/bin/systemctl"):
        import subprocess
        state = subprocess.run(["systemctl", "is-active", "glide_launch.service"],
                               capture_output=True, text=True).stdout.strip()
        if state == "active":
            ap.error("glide_launch.service is active (Glidance's driver owns the board); "
                     "use ./glide_robot.sh nav start --diff")
    if args.wheel_test:
        if not (args.armed or args.sim):
            ap.error("--wheel-test drives the motors: add --armed (or --sim)")
        if not 1 <= args.test_level <= 7 or not 0.3 <= args.test_seconds <= 3:
            ap.error("--test-level must be 1..7 and --test-seconds 0.3..3")
        try:
            return wheel_test(args)
        except (RuntimeError, OSError) as exc:
            print(f"diff_drive: {exc}", file=sys.stderr)
            return 1
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
