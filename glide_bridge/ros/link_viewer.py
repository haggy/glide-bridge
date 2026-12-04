#!/usr/bin/env python3
"""Live check of the robot -> relay -> laptop link: camera, raw costmap, rates and robot state.

Subscribes on the laptop to what :mod:`glide_bridge.ros.live_source` republishes (the
robot's own topic names) and to its link statistics, and shows two matplotlib windows.

Figure 1, images (row 1 only with ``--navfn``):

==============================================  ============================================
forward camera + sittability heatmap (the       planner preview: navigation field toward the
planner's input)                                BEV's hot cells (:mod:`src.nav.navfn`:
                                                cost-to-goal, downhill arrows, lookahead
                                                path, heading, the ``angular.z`` it would
                                                send; nothing is published)
raw forward camera (``/camera_up/color``)       raw ``/local_costmap/costmap`` (gray unknown,
                                                viridis 0..100) with the robot at the latest
                                                ``/odom`` pose
==============================================  ============================================

Figure 2, statistics: the per-topic rate table | robot state (odometry, costmap, camera
intrinsics, tf and link details), and **Start / Pause / Stop** buttons that record
figure 1's panels (only) to an H.264 MP4 (:class:`RecordControls`):

- **Start** begins a new recording, or resumes a paused one right after its last frame.
- **Pause** stops capturing; the frames so far are kept.
- **Stop** finishes the file: ``data/plots/recordings/link_<YYYY-mm-dd_HH-MM-SS>.mp4``
  under the current directory (``--record-dir``). Closing the windows while recording
  also saves it.

The recording doesn't capture the window: a thread composes the same panels and titles
off-screen with OpenCV/PIL (:class:`FrameComposer`, ``--record-width`` px wide, default
1400) whenever one changes, so the video has every camera frame, costmap and model
output at the rate they arrive, however slowly matplotlib redraws. Video time follows
wall time at ``--record-fps`` (default 10; a frame is held until the next change),
minus the paused stretches; encoding runs on its own thread.

Window speed: matplotlib needs ~300 ms to redraw figure 1 at Retina size on the Intel
Mac (images ~230 ms, titles ~75 ms), so the window shows ~2-3 updates/s. It redraws only
when a panel changed, with each image shrunk to its panel's pixel size first, and
figure 2 refreshes at 2 Hz. The costmap panel's robot pose follows the costmap's rate
(~5 Hz).

``--navfn`` runs the affordance model and planner on what arrives through the link,
exactly as ``demos/stream_demo.sh`` does on a bag replay
(:class:`glide_bridge.ros.viewer.AffordanceWorker`), in a child process
(:class:`~glide_bridge.ros.viewer.AffordanceProcess`) so its Python work never holds up
the window (``--navfn-in-process`` for the old way). Its panels are stamped with the
color frame they came from, so their latency is capture -> link -> model -> planner.
When the goal (the hot cells) is lost, the planner panel keeps its last field for up to
``--max-planner-reset-delay-frames`` planner updates (default 20, ~5 s at 3-5 Hz; its
title shows ``goal lost: holding k/N``) before going black; a goal found during the hold
replaces the field in place.

Rate table columns, per topic:

- **robot Hz**: rate the relay received it on the robot (from the relay's ``seq``).
- **link Hz**: rate it arrived in ``live_source``; **laptop Hz**: rate it arrived here,
  after being republished on the laptop's ROS graph (end to end).
- **kB/s**: payload bandwidth over the link.
- **link ms**: median ``live_source`` receive time minus the relay's receive time (queue +
  network + decode).
- **age ms**: median ``now - header.stamp`` here: capture to display, for topics with a
  header.
- **drops**: ``seq`` gaps on uncapped topics (frames the relay replaced before sending).

Clock offset: the robot's clock isn't synced to the laptop's (on 2026-12-03 it was ~7.4
days behind), which would put days into link ms, age ms and the panels' latencies.
``live_source`` estimates the offset (``clock_offset_s``: laptop minus robot, plus the
link's fastest trip) and, when it is over :data:`CLOCK_SYNC_S`, those numbers are shown
with it subtracted (marked ``*``; the LINK line in robot state shows the offset). They are
then the time above the link's best case, a few to ~50 ms low. Under
:data:`CLOCK_SYNC_S` (simulation, or a synced robot) nothing is subtracted.

Examples
--------
::

    ./demos/link_demo.sh                           # simulated robot from a bag, all-in-one
    ./demos/link_demo.sh --robot                   # the real robot (relay must be running)
    # by hand, with live_source already running:
    source env/activate_ros.sh
    python -m glide_bridge.ros.link_viewer
    python -m glide_bridge.ros.link_viewer --headless --duration 20 --snapshot data/plots/link.png
    # -> data/plots/link.png (images) and data/plots/link_stats.png (statistics)
    python -m glide_bridge.ros.link_viewer --navfn                 # + model and planner row
    python -m glide_bridge.ros.link_viewer --navfn data/runs/<run>/best.pt

Notes
-----
The tf section composes ``/tf`` + ``/tf_static`` from ``base_footprint`` to the up
camera's optical frame (``camera_info.header.frame_id``) and prints its position and the
optical axis pitch, next to the ``CAM_IN_BASE`` constant the BEV uses
(:mod:`src.model.bev`), so the two can be compared on the live robot.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable, NamedTuple, Sequence

import matplotlib
import numpy as np
import numpy.typing as npt

from . import GLIDE_STREAMS
from .live_source import STATS_TOPIC

COLOR: str = GLIDE_STREAMS["up_color"].base_topic
COLOR_INFO: str = GLIDE_STREAMS["up_color"].info_topic or "/camera_up/color/camera_info"
DEPTH: str = GLIDE_STREAMS["up_depth"].base_topic
ODOM: str = "/odom"
COSTMAP: str = "/local_costmap/costmap"
TF, TF_STATIC = "/tf", "/tf_static"
BASE_FRAME: str = "base_footprint"
WINDOW_S: float = 5.0
CLOCK_SYNC_S: float = 1.0      # clock offsets under this are treated as synced clocks


class Meter:
    """Arrival times and header-stamp ages of one topic, measured here. Thread-safe."""

    def __init__(self) -> None:
        self._t: deque[tuple[float, float | None]] = deque(maxlen=2000)   # (arrival, age s)
        self._lock = threading.Lock()

    def add(self, stamp_s: float | None) -> None:
        now = time.time()
        age = now - stamp_s if stamp_s else None
        with self._lock:
            self._t.append((now, age))

    def summary(self, now: float) -> tuple[float, float | None]:
        """(Hz, median age ms) over the last :data:`WINDOW_S` s."""
        with self._lock:
            h = [e for e in self._t if now - e[0] <= WINDOW_S]
        hz = (len(h) - 1) / (h[-1][0] - h[0][0]) if len(h) >= 2 and h[-1][0] > h[0][0] else 0.0
        ages = [e[1] for e in h if e[1] is not None]
        return hz, (1e3 * statistics.median(ages) if ages else None)


def quat_matrix(x: float, y: float, z: float, w: float) -> npt.NDArray[np.float64]:
    """Rotation matrix (3, 3) of a unit quaternion (x, y, z, w)."""
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def chain(edges: dict[str, tuple[str, npt.NDArray[np.float64], npt.NDArray[np.float64]]],
          parent: str, child: str) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]] | None:
    """Pose of ``child`` in ``parent`` by walking the tf tree up from ``child``.

    Parameters
    ----------
    edges : dict
        child frame -> (parent frame, (3,) translation m, (3, 3) rotation).
    parent, child : str
        Frames; ``parent`` must be an ancestor of ``child``.

    Returns
    -------
    (t, R) or None
        ``p_parent = R @ p_child + t``; None if ``parent`` isn't reached.

    Notes
    -----
    Composes ``T_parent_child = T_parent_c1 T_c1_c2 ... T_cn_child``.
    """
    path = []
    f = child
    while f != parent:
        if f not in edges or len(path) > 64:
            return None
        p, t, r = edges[f]
        path.append((t, r))
        f = p
    t_acc: npt.NDArray[np.float64] = np.zeros(3)
    r_acc: npt.NDArray[np.float64] = np.eye(3)
    for t, r in reversed(path):
        t_acc = t_acc + r_acc @ t
        r_acc = r_acc @ r
    return t_acc, r_acc


class LinkState:
    """Latest messages from the ROS callbacks, read by the GUI thread."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.meters: dict[str, Meter] = {t: Meter() for t in
                                         (COLOR, DEPTH, COLOR_INFO, ODOM, COSTMAP, TF, TF_STATIC)}
        self.rgb: tuple[int, npt.NDArray[np.uint8]] | None = None   # (count, (H, W, 3))
        self.n_rgb = 0
        self.odom: Any = None
        self.costmap: tuple[int, npt.NDArray[np.int8], npt.NDArray[np.float64], float, str] | None = None
        self.n_costmap = 0
        self.info: Any = None
        self.stats: dict[str, Any] | None = None
        self.stats_t = 0.0
        # child -> (parent, t, R, static)
        self.tf: dict[str, tuple[str, npt.NDArray[np.float64], npt.NDArray[np.float64], bool]] = {}

    def clock_offset(self) -> float:
        """Laptop minus robot clock to subtract from latencies, s (0 if synced or unknown).

        Notes
        -----
        ``live_source``'s ``clock_offset_s`` (offset + the link's fastest trip), used
        only when its magnitude is over :data:`CLOCK_SYNC_S`.
        """
        with self.lock:
            off = (self.stats or {}).get("clock_offset_s")
        return float(off) if off is not None and abs(off) > CLOCK_SYNC_S else 0.0


def _stamp(msg: Any) -> float | None:
    s = msg.header.stamp
    return s.sec + s.nanosec * 1e-9


def render_details(st: LinkState, now: float) -> str:
    """The text block (monospace) for the details panel."""
    with st.lock:
        odom, info, cm, stats, tf = st.odom, st.info, st.costmap, st.stats, dict(st.tf)
    lines: list[str] = []
    if stats is None:
        lines.append("LINK      no stats from live_source yet (is it running?)")
    else:
        up = stats.get("connected_s")
        lines.append(f"LINK      {stats['host']} ({stats.get('relay_host') or '?'})  {stats['status']}"
                     + (f"  up {up:.0f} s" if up else ""))
        lines.append(f"          {stats['mb_s']:.2f} MB/s total, stats {now - stats['t']:.1f} s old")
        off = stats.get("clock_offset_s")
        if off is not None:
            lines.append(f"          robot clock {-off:+.3f} s vs laptop ({-off / 86400:+.2f} d): "
                         + ("ages/latencies corrected (*)" if abs(off) > CLOCK_SYNC_S
                            else "synced, no correction"))
    if odom is not None:
        p, q = odom.pose.pose.position, odom.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y ** 2 + q.z ** 2))
        v, w = odom.twist.twist.linear, odom.twist.twist.angular
        lines += [f"ODOM      {odom.header.frame_id} -> {odom.child_frame_id}",
                  f"          x {p.x:+8.3f} m  y {p.y:+8.3f} m  yaw {math.degrees(yaw):+7.1f} deg",
                  f"          v_x {v.x:+.2f} m/s  w_z {w.z:+.2f} rad/s"]
    else:
        lines.append("ODOM      waiting ...")
    if cm is not None:
        _, occ, origin, res, frame = cm
        h, w = occ.shape
        unknown = float((occ == -1).mean())
        lethal = float((occ >= 99).mean())
        same = (odom is None or frame == odom.header.frame_id)
        lines += [f"COSTMAP   frame '{frame}'" + ("" if same else
                  f"  != odom frame '{odom.header.frame_id}' (!)"),
                  f"          {w} x {h} cells @ {res:.3f} m = {w * res:.1f} x {h * res:.1f} m,"
                  f" origin ({origin[0]:+.2f}, {origin[1]:+.2f})",
                  f"          unknown {unknown:.0%}  lethal {lethal:.0%}"]
    else:
        lines.append("COSTMAP   waiting ...")
    if info is not None:
        k = info.k
        lines += [f"CAMERA    {info.width} x {info.height}  frame '{info.header.frame_id}'",
                  f"          fx {k[0]:.1f}  fy {k[4]:.1f}  cx {k[2]:.1f}  cy {k[5]:.1f}"
                  f"  {info.distortion_model}"]
    else:
        lines.append("CAMERA    waiting for camera_info ...")
    n_static = sum(1 for e in tf.values() if e[3])
    lines.append(f"TF        {len(tf)} frames ({n_static} static)"
                 + (f"; map -> odom ({tf['odom'][1][0]:+.2f}, {tf['odom'][1][1]:+.2f})"
                    if "odom" in tf and tf["odom"][0] == "map" else ""))
    if info is not None and tf:
        edges = {c: (p, t, r) for c, (p, t, r, _) in tf.items()}
        pose = chain(edges, BASE_FRAME, info.header.frame_id)
        if pose is None:
            lines.append(f"          {info.header.frame_id} not connected to {BASE_FRAME} yet")
        else:
            t, r = pose
            axis = r[:, 2]                                   # optical z (viewing direction)
            pitch = math.degrees(math.asin(max(-1.0, min(1.0, -axis[2]))))
            try:
                from src.model.bev import CAM_IN_BASE
                ref = f"  (bev CAM_IN_BASE x {CAM_IN_BASE[0]:+.2f}, y {CAM_IN_BASE[1]:+.2f})"
            except Exception:
                ref = ""
            lines += [f"          camera in {BASE_FRAME}: x {t[0]:+.3f} y {t[1]:+.3f} "
                      f"z {t[2]:+.3f} m{ref}",
                      f"          optical axis pitch {pitch:+.1f} deg (+ = down)"]
    return "\n".join(lines)


def render_table(st: LinkState, now: float) -> str:
    """The rate table (monospace)."""
    with st.lock:
        stats = st.stats
    topics = list(dict.fromkeys([*(stats or {}).get("topics", {}), *st.meters]))
    head = f"{'topic':32s} {'robot':>6s} {'link':>6s} {'laptop':>6s} {'kB/s':>7s} " \
           f"{'link':>6s} {'age':>6s} {'drops':>6s}"
    unit = f"{'':32s} {'Hz':>6s} {'Hz':>6s} {'Hz':>6s} {'':>7s} {'ms':>6s} {'ms':>6s} {'':>6s}"
    rows = [head, unit, "-" * len(head)]

    def num(v: float | None, fmt: str) -> str:
        return format(v, fmt) if v is not None else "-"

    off_ms = 1e3 * st.clock_offset()
    if off_ms:
        rows[1] = (f"{'':32s} {'Hz':>6s} {'Hz':>6s} {'Hz':>6s} {'':>7s} {'ms*':>6s} "
                   f"{'ms*':>6s} {'':>6s}")

    def fix(v: float | None) -> float | None:
        return v - off_ms if v is not None else None

    for t in topics:
        s = (stats or {}).get("topics", {}).get(t, {})
        hz, age = st.meters[t].summary(now) if t in st.meters else (None, None)
        age = fix(age)
        name = t if len(t) <= 32 else "..." + t[-29:]
        row = (f"{name:32s} {num(s.get('robot_hz'), '6.1f'):>6s} {num(s.get('link_hz'), '6.1f'):>6s} "
               f"{num(hz, '6.1f'):>6s} {num(s.get('kb_s'), '7.0f'):>7s} "
               f"{num(fix(s.get('link_ms')), '6.0f'):>6s} {num(age, '6.0f'):>6s} "
               f"{num(s.get('dropped'), 'd'):>6s}")
        if s.get("errors"):
            row += f"  {s['errors']} err: {s['last_error'][:40]}"
        rows.append(row)
    if off_ms:
        rows.append(f"* robot clock offset ({-off_ms / 1e3:+.0f} s) subtracted")
    return "\n".join(rows)


NAV_HEAT_LABEL = "color + sittability heatmap (planner input)"
NAV_PLAN_LABEL = "planner preview: cost-to-goal, path, heading"


class Panel(NamedTuple):
    """One image panel of figure 1, as :meth:`PanelSource.panels` returns it."""

    row: int
    col: int
    key: tuple                                   # changes when the panel has new content
    image: npt.NDArray[np.uint8] | None          # (H, W, 3) RGB, None while waiting
    title: str


class PanelSource:
    """What figure 1 shows: each panel's newest image and title. Thread-safe.

    Shared by the window and the recording, so both show the same thing.

    Parameters
    ----------
    st : LinkState
    nav : sequence of glide_bridge.ros.viewer.StreamMonitor
        Empty, or the (navfn, heatmap overlay) monitors from ``--navfn``.
    worker : AffordanceWorker or AffordanceProcess, optional
        Its ``navfn_held`` count goes into the planner title while a lost goal's field is
        held (``--max-planner-reset-delay-frames``).

    Notes
    -----
    Layout: with ``nav``, row 0 = heatmap overlay | planner preview and row 1 = raw color
    | raw costmap; without, only the raw row (row 0). The costmap image (with the robot at
    the newest ``/odom`` pose) is rendered once per costmap message and cached.
    """

    def __init__(self, st: LinkState, nav: Sequence[Any] = (), worker: Any = None) -> None:
        self.st, self.nav, self.worker = st, list(nav), worker
        self.n_rows = 2 if nav else 1
        self._cm: tuple[int, npt.NDArray[np.uint8]] | None = None    # (count, image)
        self._lock = threading.Lock()

    def _costmap_image(self, cm: tuple, odom: Any) -> npt.NDArray[np.uint8]:
        from src.nav.costmap_view import costmap_image
        with self._lock:
            if self._cm is not None and self._cm[0] == cm[0]:
                return self._cm[1]
            n, occ, origin, res, _ = cm
            pose = None
            if odom is not None:
                p, q = odom.pose.pose.position, odom.pose.pose.orientation
                pose = np.array([p.x, p.y, math.atan2(2 * (q.w * q.z + q.x * q.y),
                                                      1 - 2 * (q.y ** 2 + q.z ** 2))])
            img: npt.NDArray[np.uint8] = costmap_image(occ, origin, res, pose)
            self._cm = (n, img)
            return img

    def panels(self, now: float) -> list[Panel]:
        """Every panel's current key, image and title (``now`` = ``time.time()``)."""
        st = self.st
        off = st.clock_offset()
        star = "*" if off else ""
        with st.lock:
            rgb, cm, odom = st.rgb, st.costmap, st.odom
        raw = self.n_rows - 1
        out: list[Panel] = []
        if rgb is None:
            out.append(Panel(raw, 0, (-1,), None, f"{COLOR}: waiting ..."))
        else:
            hz, age = st.meters[COLOR].summary(now)
            out.append(Panel(raw, 0, (rgb[0],), rgb[1],
                             f"{COLOR}  #{rgb[0]}  {hz:.1f} Hz"
                             + (f"  age {age - off * 1e3:.0f} ms{star}" if age is not None
                                else "")))
        if cm is None:
            out.append(Panel(raw, 1, (-1,), None, f"{COSTMAP}: waiting ..."))
        else:
            hz, _ = st.meters[COSTMAP].summary(now)
            out.append(Panel(raw, 1, (cm[0],), self._costmap_image(cm, odom),
                             f"{COSTMAP} ({cm[4]})  #{cm[0]}  {hz:.1f} Hz"))
        if self.nav:
            navfn_m, heat_m = self.nav
            for col, m, label in ((0, heat_m, NAV_HEAT_LABEL), (1, navfn_m, NAV_PLAN_LABEL)):
                item = m.latest()
                if item is None:
                    out.append(Panel(0, col, (-1, 0), None, f"{label}: waiting for color, "
                                     "depth, camera_info, odom, costmap ..."))
                    continue
                held = self.worker.navfn_held if self.worker is not None and col == 1 else 0
                hold = (f"  [goal lost: holding {held}/{self.worker.navfn_hold_frames}]"
                        if held else "")
                out.append(Panel(0, col, (item[0], held), item[1],
                                 f"{label}  #{item[0]}  {m.fps():.1f} Hz  latency "
                                 f"{(m.last_latency() - off) * 1e3:.0f} ms{star}{hold}"))
        return out


class FrameComposer:
    """Draw figure 1's panels into one RGB frame with OpenCV and PIL (no matplotlib).

    Parameters
    ----------
    n_rows : int
        Panel rows (2 columns each).
    width : int
        Frame width, px; the height keeps figure 1's aspect (14 x 11 in with the model
        row, 14 x 5.8 in without).

    Notes
    -----
    Each panel is a white cell: its title (DejaVu Sans, as matplotlib's default font)
    centred in a strip at the top, the image scaled to fit below it, centred. A cell is
    re-rendered only when its panel's key changes, so a frame costs a few ms plus one
    resize per changed panel, against ~300 ms for redrawing figure 1 in matplotlib at
    Retina size on the Intel Mac.
    """

    def __init__(self, n_rows: int, width: int = 1400) -> None:
        import matplotlib.font_manager as fm
        from PIL import ImageFont
        self.n_rows = n_rows
        w = width - width % 4
        h = round(w * (11 if n_rows == 2 else 5.8) / 14)
        self.size = (w, h - h % 2)
        self.cell = (w // 2, self.size[1] // n_rows)                      # (W, H) px
        self.title_h = max(16, round(self.cell[1] * 0.045))
        self.font = ImageFont.truetype(fm.findfont("DejaVu Sans"), round(self.title_h * 0.62))
        self._frame: npt.NDArray[np.uint8] = np.full((self.size[1], self.size[0], 3), 255,
                                                     np.uint8)
        self._keys: dict[tuple[int, int], tuple] = {}

    def _cell(self, p: Panel) -> npt.NDArray[np.uint8]:
        import cv2
        from PIL import Image as PILImage, ImageDraw
        cw, ch = self.cell
        cell: npt.NDArray[np.uint8] = np.full((ch, cw, 3), 255, np.uint8)  # (H, W, 3) RGB
        strip = PILImage.new("RGB", (cw, self.title_h), "white")
        draw = ImageDraw.Draw(strip)
        tw = draw.textlength(p.title, font=self.font)
        draw.text(((cw - tw) / 2, self.title_h / 2), p.title, fill="black", font=self.font,
                  anchor="lm")
        cell[:self.title_h] = np.asarray(strip)
        if p.image is not None:
            ih, iw = p.image.shape[:2]
            bw, bh = cw - 8, ch - self.title_h - 4                    # image box, px
            sc = min(bw / iw, bh / ih)
            nw, nh = max(1, round(iw * sc)), max(1, round(ih * sc))
            img = cv2.resize(p.image, (nw, nh),
                             interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_LINEAR)
            x0, y0 = (cw - nw) // 2, self.title_h + (bh - nh) // 2
            cell[y0:y0 + nh, x0:x0 + nw] = img[..., :3]
        return cell

    def compose(self, panels: Sequence[Panel]) -> npt.NDArray[np.uint8] | None:
        """The frame for these panels (a new array), or None if no panel changed."""
        changed = [p for p in panels if self._keys.get((p.row, p.col)) != p.key]
        if not changed:
            return None
        cw, ch = self.cell
        for p in changed:
            self._frame[p.row * ch:(p.row + 1) * ch, p.col * cw:(p.col + 1) * cw] = self._cell(p)
            self._keys[(p.row, p.col)] = p.key
        return self._frame.copy()


class RecordControls:
    """Start / Pause / Stop buttons that record figure 1's panels to an MP4.

    Parameters
    ----------
    source : PanelSource
        What to record; frames are composed off-screen by :class:`FrameComposer`.
    button_axes : sequence of 3 matplotlib.axes.Axes
        Where the Start, Pause and Stop buttons go.
    out_dir : Path
        Recordings go to ``out_dir/link_<YYYY-mm-dd_HH-MM-SS>.mp4``.
    fps : float
        Video frame rate, frames/s.
    width : int
        Video width, px.

    Notes
    -----
    States: idle -> (Start) recording <-> (Pause / Start) paused -> (Stop) idle. Stop is
    also called on exit, so a recording still running when the windows close is saved.

    While recording, a thread polls ``source`` every 20 ms and adds a frame whenever a
    panel changed, independent of the window: the video gets every camera frame, costmap
    and model output at the rate they arrive here, however slowly matplotlib redraws.
    """

    def __init__(self, source: PanelSource, button_axes: Sequence[Any], out_dir: Path,
                 fps: float, width: int = 1400) -> None:
        from matplotlib.widgets import Button
        self.source, self.out_dir, self.fps, self.width = source, out_dir, fps, width
        self.recorder: Any = None                 # VideoRecorder while recording/paused
        self.n_composed = 0
        self.message = "not recording"
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        colors = (("#c8e6c9", "#a5d6a7"), ("#fff3c4", "#ffe082"), ("#ffcdd2", "#ef9a9a"))
        self.buttons = [Button(ax, label, color=c, hovercolor=h)
                        for ax, label, (c, h) in zip(button_axes, ("Start", "Pause", "Stop"),
                                                     colors)]
        for b, cb in zip(self.buttons, (self.start, self.pause, self.stop)):
            b.on_clicked(lambda _e, cb=cb: cb())

    def _compose_loop(self, rec: Any) -> None:
        composer = FrameComposer(self.source.n_rows, self.width)
        while not self._stop.wait(0.02):
            if rec.paused:
                continue
            frame = composer.compose(self.source.panels(time.time()))
            if frame is not None:
                rec.add_frame(frame)
                self.n_composed += 1

    def start(self) -> None:
        """Start a new recording, or resume the paused one."""
        if self.recorder is None:
            from .viewer import VideoRecorder
            path = self.out_dir / f"link_{time.strftime('%Y-%m-%d_%H-%M-%S')}.mp4"
            self.recorder = VideoRecorder(path, self.fps)
            self.n_composed = 0
            self._stop.clear()
            self._thread = threading.Thread(target=self._compose_loop, args=(self.recorder,),
                                            daemon=True)
            self._thread.start()
            print(f"recording figure 1 to {path}")
        else:
            self.recorder.resume()

    def pause(self) -> None:
        """Freeze capture, keeping the frames so far."""
        if self.recorder is not None:
            self.recorder.pause()

    def stop(self) -> None:
        """Finish and save the recording (no-op when idle)."""
        if self.recorder is None:
            return
        rec, self.recorder = self.recorder, None
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        rec.close()
        self.message = (f"saved {rec.path} ({rec.seconds:.1f} s, {self.n_composed} distinct "
                        f"frames)" if rec.n_written else "nothing recorded")

    def status(self) -> str:
        """One line for the statistics figure."""
        rec = self.recorder
        if rec is None:
            return self.message
        state = "PAUSED" if rec.paused else "REC"
        return f"{state}  {rec.seconds:5.1f} s  {self.n_composed} frames  -> {rec.path.name}"


def build_windows(source: PanelSource, record_dir: Path = Path("data/plots/recordings"),
                  record_fps: float = 10.0, record_width: int = 1400
                  ) -> tuple[list["matplotlib.figure.Figure"], list[Callable[[int], list]],
                             RecordControls]:
    """The two figures and their refresh functions.

    Parameters
    ----------
    source : PanelSource
        Figure 1's panels (and the link state, for figure 2).
    record_dir, record_fps, record_width
        Where and how the Start / Pause / Stop buttons record (:class:`RecordControls`).

    Returns
    -------
    figs : [images, statistics]
        Images: the panels of ``source``. Statistics: the rate table | robot state, and
        the recording buttons.
    updates : list of callable
        One per figure, ``update(frame_index) -> list``. The images figure's returns the
        panels it changed: redraw only when it isn't empty. The statistics one always
        changes its text (returns ``[]``; redraw it on a timer).
    controls : RecordControls
    """
    import cv2
    import matplotlib.pyplot as plt

    st = source.st
    # --- figure 1: images
    n_rows = source.n_rows
    fig = plt.figure(figsize=(14, 11 if n_rows == 2 else 5.8), layout="constrained")
    fig.canvas.manager.set_window_title("Glide link: camera, model, planner, costmap")
    gs = fig.add_gridspec(n_rows, 2)
    axes: dict[tuple[int, int], tuple[Any, Any]] = {}                 # (row, col) -> (ax, im)
    for p in source.panels(time.time()):
        ax = fig.add_subplot(gs[p.row, p.col])
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(p.title, fontsize=10)
        axes[(p.row, p.col)] = (ax, ax.imshow(np.zeros((2, 2, 4), np.uint8),
                                              interpolation="nearest"))
    shown: dict[tuple[int, int], tuple] = {}

    # Constrained layout re-measures every title on every draw (~10 ms each at 2x); the
    # slots only move when the window is resized, so lay out on the first draw and on
    # resizes, and draw with the layout fixed in between.
    engine = fig.get_layout_engine()
    relayout = [True]

    def on_draw_layout(_e: Any) -> None:
        if relayout[0] and fig.get_layout_engine() is engine:
            relayout[0] = False
            fig.set_layout_engine("none")

    def on_resize(_e: Any) -> None:
        relayout[0] = True
        engine.execute(fig)

    fig.canvas.mpl_connect("draw_event", on_draw_layout)
    fig.canvas.mpl_connect("resize_event", on_resize)

    # --- figure 2: statistics
    fig_s = plt.figure(figsize=(15, 3.5), layout="constrained")
    fig_s.canvas.manager.set_window_title("Glide link: statistics")
    gs_s = fig_s.add_gridspec(2, 2, height_ratios=[1, 0.13])
    ax_tab, ax_det = fig_s.add_subplot(gs_s[0, 0]), fig_s.add_subplot(gs_s[0, 1])
    gs_b = gs_s[1, :].subgridspec(1, 5, width_ratios=[1, 1, 1, 0.2, 9])
    controls = RecordControls(source, [fig_s.add_subplot(gs_b[0, i]) for i in range(3)],
                              record_dir, record_fps, record_width)
    ax_rec = fig_s.add_subplot(gs_b[0, 4])
    ax_rec.set_axis_off()
    txt_rec = ax_rec.text(0, 0.5, "", family="monospace", fontsize=10, va="center",
                          ha="left", transform=ax_rec.transAxes)
    for a in (ax_tab, ax_det):
        a.set_axis_off()
    txt_tab = ax_tab.text(0, 1, "", family="monospace", fontsize=9, va="top", ha="left",
                          transform=ax_tab.transAxes)
    txt_det = ax_det.text(0, 1, "", family="monospace", fontsize=9, va="top", ha="left",
                          transform=ax_det.transAxes)
    ax_tab.set_title("topic rates through the link", fontsize=10, loc="left")
    ax_det.set_title("robot state", fontsize=10, loc="left")

    def set_image(ax: Any, im: Any, img: npt.NDArray[np.uint8]) -> None:
        """Show an RGB image, shrunk to the panel's pixel size and as RGBA.

        Notes
        -----
        The panel's slot in the grid (before the equal-aspect shrink) at the canvas
        resolution (2x on HiDPI screens) bounds the size:
        ``s = min(1, slot_w / W, slot_h / H)``. matplotlib then only copies pixels
        (``interpolation="nearest"`` at ~1:1) instead of resampling a larger image.
        """
        h, w = img.shape[:2]
        slot = ax.get_position(original=True)
        fw, fh = fig.bbox.width, fig.bbox.height                     # px
        sc = min(1.0, slot.width * fw / w, slot.height * fh / h)
        if sc < 1.0:
            img = cv2.resize(img, (max(1, round(w * sc)), max(1, round(h * sc))),
                             interpolation=cv2.INTER_AREA)
        rgba: npt.NDArray[np.uint8] = cv2.cvtColor(img, cv2.COLOR_RGB2RGBA)  # (h, w, 4)
        if im.get_array().shape[:2] != rgba.shape[:2]:
            im.set_extent((-0.5, rgba.shape[1] - 0.5, rgba.shape[0] - 0.5, -0.5))
        im.set_data(rgba)

    def update_images(_: int) -> list:
        changed: list = []
        for p in source.panels(time.time()):
            if shown.get((p.row, p.col)) == p.key:
                continue
            shown[(p.row, p.col)] = p.key
            ax, im = axes[(p.row, p.col)]
            if p.image is not None:
                set_image(ax, im, p.image)
            ax.set_title(p.title, fontsize=10)
            changed.append(im)
        return changed

    def update_stats(_: int) -> list:
        now = time.time()
        txt_tab.set_text(render_table(st, now))
        txt_det.set_text(render_details(st, now))
        line = controls.status()
        txt_rec.set_text(("● " if line.startswith("REC") else "") + "figure 1 video: " + line)
        txt_rec.set_color("#c62828" if line.startswith("REC") else "black")
        return []

    return [fig, fig_s], [update_images, update_stats], controls


def parse_args(argv: Sequence[str] | None) -> tuple[argparse.Namespace, list[str]]:
    """Parse our options; everything else (``--ros-args ...``) is passed to rclpy."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--duration", type=float, help="close after this many seconds")
    p.add_argument("--snapshot", type=Path, help="save the window to this PNG on exit")
    p.add_argument("--headless", action="store_true",
                   help="no window: refresh offscreen (use with --duration and --snapshot)")
    p.add_argument("--navfn", nargs="?", const="latest", default=None, metavar="CKPT",
                   help="add a row with the planner (src.nav.navfn) on the affordance model's "
                        "hot cells, and the heatmap; CKPT defaults to the newest "
                        "data/runs/*/best.pt. Publishes nothing")
    p.add_argument("--max-planner-reset-delay-frames", type=int, default=20, metavar="N",
                   help="with --navfn: when the goal is lost, keep showing the last planner "
                        "field for up to N planner updates (~3-5 Hz) before clearing it; "
                        "0 clears immediately (default: %(default)s)")
    p.add_argument("--record-dir", type=Path, default=Path("data/plots/recordings"),
                   help="where the Start/Pause/Stop buttons save figure 1 videos "
                        "(default: %(default)s, relative to the current directory)")
    p.add_argument("--record-fps", type=float, default=10.0,
                   help="video frame rate of those recordings (default: %(default)s)")
    p.add_argument("--record-width", type=int, default=1400,
                   help="video width, px; the height follows figure 1's aspect "
                        "(default: %(default)s)")
    p.add_argument("--navfn-in-process", action="store_true",
                   help="with --navfn: run the model in the viewer's process (as before) "
                        "instead of its own; for comparison")
    return p.parse_known_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point: ``python -m glide_bridge.ros.link_viewer [options]``."""
    args, ros_args = parse_args(argv if argv is not None else sys.argv[1:])
    if args.headless:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    import rclpy
    from nav_msgs.msg import OccupancyGrid, Odometry
    from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
    from sensor_msgs.msg import CameraInfo, Image
    from std_msgs.msg import String
    from tf2_msgs.msg import TFMessage

    from .image_msgs import image_to_numpy

    st = LinkState()
    worker = None
    nav: list[Any] = []
    if args.navfn is not None:
        from src.model.infer import latest_checkpoint

        from ..topics import CameraStream
        from .viewer import AffordanceProcess, AffordanceWorker, StreamMonitor
        ckpt = latest_checkpoint() if args.navfn == "latest" else Path(args.navfn)
        print(f"affordance model: {ckpt}"
              + (" (in this process)" if args.navfn_in_process else " (own process)"))
        heat, navfn = (StreamMonitor(CameraStream(name, topic, "color"))
                       for name, topic in (("up_heatmap", COLOR), ("navfn", COSTMAP)))
        hold = args.max_planner_reset_delay_frames
        worker = (AffordanceWorker(ckpt, heat, None, None, None, navfn, navfn_hold_frames=hold)
                  if args.navfn_in_process else
                  AffordanceProcess(ckpt, {"heat": heat, "navfn": navfn}, hold))
        nav = [navfn, heat]
    rclpy.init(args=["link_viewer", *ros_args])
    node = Node("glide_link_viewer")

    def on_color(msg: Image) -> None:
        st.meters[COLOR].add(_stamp(msg))
        rgb: npt.NDArray[np.uint8] = image_to_numpy(msg)              # (H, W, 3) RGB
        with st.lock:
            st.n_rgb += 1
            st.rgb = (st.n_rgb, rgb)
        if worker is not None:
            worker.add_color(rgb, _stamp(msg))

    def on_depth(msg: Image) -> None:
        st.meters[DEPTH].add(_stamp(msg))
        if worker is not None:
            worker.add_depth(image_to_numpy(msg), _stamp(msg))         # (H, W) uint16 mm

    def on_costmap(msg: OccupancyGrid) -> None:
        st.meters[COSTMAP].add(_stamp(msg))
        occ: npt.NDArray[np.int8] = np.asarray(msg.data, np.int8).reshape(
            msg.info.height, msg.info.width)                           # row = y, col = x
        o = msg.info.origin.position
        with st.lock:
            st.n_costmap += 1
            st.costmap = (st.n_costmap, occ, np.array([o.x, o.y]), float(msg.info.resolution),
                          msg.header.frame_id)
        if worker is not None:
            worker.set_costmap(_stamp(msg), occ, np.array([o.x, o.y]), float(msg.info.resolution))

    def on_odom(msg: Odometry) -> None:
        st.meters[ODOM].add(_stamp(msg))
        with st.lock:
            st.odom = msg
        if worker is not None:
            p, q = msg.pose.pose.position, msg.pose.pose.orientation
            yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y ** 2 + q.z ** 2))
            worker.add_odom(_stamp(msg), np.array([p.x, p.y, yaw]))

    def on_info(msg: CameraInfo) -> None:
        st.meters[COLOR_INFO].add(_stamp(msg))
        with st.lock:
            st.info = msg
        if worker is not None:
            worker.set_k(np.array(msg.k, float).reshape(3, 3))

    def on_tf(msg: TFMessage, static: bool) -> None:
        topic = TF_STATIC if static else TF
        st.meters[topic].add(_stamp(msg.transforms[0]) if msg.transforms else None)
        with st.lock:
            for tr in msg.transforms:
                t, q = tr.transform.translation, tr.transform.rotation
                st.tf[tr.child_frame_id] = (tr.header.frame_id, np.array([t.x, t.y, t.z]),
                                            quat_matrix(q.x, q.y, q.z, q.w), static)

    def on_stats(msg: String) -> None:
        doc = json.loads(msg.data)
        with st.lock:
            st.stats, st.stats_t = doc, time.time()

    sensor = qos_profile_sensor_data          # best effort: matches both kinds of publisher
    node.create_subscription(Image, COLOR, on_color, sensor)
    node.create_subscription(Image, DEPTH, on_depth, sensor)
    node.create_subscription(CameraInfo, COLOR_INFO, on_info, sensor)
    node.create_subscription(Odometry, ODOM, on_odom, sensor)
    node.create_subscription(OccupancyGrid, COSTMAP, on_costmap, QoSProfile(depth=2))
    node.create_subscription(TFMessage, TF, lambda m: on_tf(m, False), QoSProfile(depth=100))
    node.create_subscription(
        TFMessage, TF_STATIC, lambda m: on_tf(m, True),
        QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE,
                   durability=DurabilityPolicy.TRANSIENT_LOCAL))
    node.create_subscription(String, STATS_TOPIC, on_stats, 10)
    executor = SingleThreadedExecutor()
    executor.add_node(node)

    def spin() -> None:
        try:
            executor.spin()
        except ExternalShutdownException:
            pass

    spin_thread = threading.Thread(target=spin, daemon=True)
    spin_thread.start()
    if worker is not None:
        worker.start()
    figs, updates, controls = build_windows(PanelSource(st, nav, worker), args.record_dir,
                                            args.record_fps, args.record_width)
    t0 = time.time()
    try:
        if args.headless:
            while rclpy.ok() and (args.duration is None or time.time() - t0 < args.duration):
                for update in updates:
                    update(0)
                time.sleep(0.1)
        else:
            # figure 1: poll at 10 Hz, redraw only when a panel changed (draw_idle
            # coalesces, so a slow redraw just skips polls); figure 2: text at 2 Hz
            def poll() -> None:
                if updates[0](0):
                    figs[0].canvas.draw_idle()
            poller = figs[0].canvas.new_timer(interval=100)
            poller.add_callback(poll)
            poller.start()
            anims = [FuncAnimation(figs[1], updates[1], interval=500, cache_frame_data=False)]
            if args.duration is not None:
                closer = figs[0].canvas.new_timer(interval=int(args.duration * 1000))
                closer.single_shot = True
                closer.add_callback(lambda: (poller.stop(),
                                             [a.event_source.stop() for a in anims],
                                             plt.close("all")))
                closer.start()
            plt.show()                     # returns when both windows are closed
            poller.stop()
            del anims
    except KeyboardInterrupt:
        pass
    finally:
        controls.stop()                    # save a recording still running at exit
        if args.snapshot:
            args.snapshot.parent.mkdir(parents=True, exist_ok=True)
            paths = [args.snapshot, args.snapshot.with_name(args.snapshot.stem + "_stats"
                                                            + args.snapshot.suffix)]
            for f, u, path in zip(figs, updates, paths):
                u(0)
                f.savefig(path, dpi=90)
                print(f"saved {path}")
        print(render_table(st, time.time()))
        if worker is not None:
            worker.stop()
            print(f"navfn: {nav[0].fps():.1f} Hz, heatmap {nav[1].fps():.1f} Hz, "
                  f"last latency {nav[0].last_latency() * 1e3:.0f} ms (capture -> planner)"
                  if nav[0].latest() else "navfn: no output (missing depth, camera_info, odom "
                  "or costmap, or costmap resolution != BEV cell)")
        executor.shutdown()
        if rclpy.ok():
            rclpy.shutdown()
        spin_thread.join(timeout=2.0)
        node.destroy_node()
    return 0


if __name__ == "__main__":
    sys.exit(main())
