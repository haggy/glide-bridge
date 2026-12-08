#!/usr/bin/env python3
"""Live matplotlib "video" of Glide camera topics, plus a timing report when it closes.

One panel per stream, laid out with a column per camera (forward/up, down) and a
row per image kind (color on top, depth below). A third row shows each color frame
after :meth:`src.img_processing.obj_detection.ObjectDetection.apply_bounding_boxes`,
which runs on every received color frame of both cameras. With ``--affordance`` that
row is replaced by the affordance model (:mod:`src.model.infer`): on the left, the up
camera's color with the predicted sittability heatmap overlaid; on the right, the
bird's-eye view of that heatmap, projected with the up camera's depth (forward up,
1 m grid, camera = cyan triangle at the bottom). With ``--costmap`` as well, a row
below shows ``/local_costmap/costmap`` (left) and the same costmap after
:func:`src.model.bev.bev2costmap` (right), its hot cells in cyan, both with the robot
at the ``/odom`` pose nearest the depth frame (red circle + heading arrow; odom +y up).
With ``--navfn`` as well, the down color panel (row 1, right) is replaced by the
navigation field toward those hot cells (:mod:`src.nav.navfn`, as panel 3 of
``demos/navfn_demo.py``): cost-to-goal, downhill arrows, the lookahead path and desired
heading (blue) and the ``angular.z`` the planner would send. Nothing is published.
``--heatmap-top`` swaps the forward color panel and the heatmap panel below it.
``--controls`` opens a second window with Play / Pause / Capture for a replay started with
``--start-paused`` (:class:`ReplayControls`); Capture writes the forward camera's RGB,
depth and heatmap to ``--capture-dir`` (default ``data/plots/stream_demo_caps``).
Each panel updates
independently whenever its own topic delivers a frame. This
is the consumer end of the pipeline and the visual check for it: if each panel shows
frames in order at its camera's rate with low latency, the pub/sub path works.

Examples
--------
::

    source env/activate_ros.sh
    python -m glide_bridge.ros.viewer                     # up/down x color/depth, 2x2
    python -m glide_bridge.ros.viewer --streams up_color down_color   # color only
    python -m glide_bridge.ros.viewer --duration 30 --plot data/plots/timing.png
    python -m glide_bridge.ros.viewer --headless --duration 20 --plot timing.png
    python -m glide_bridge.ros.viewer --no-detections     # skip the detection row
    python -m glide_bridge.ros.viewer --affordance        # heatmap + BEV row, newest best.pt
    python -m glide_bridge.ros.viewer --affordance data/runs/RUN/best.pt
    python -m glide_bridge.ros.viewer --affordance --costmap   # + costmap row (needs /odom)
    python -m glide_bridge.ros.viewer --streams up_color --affordance --costmap --navfn
    python -m glide_bridge.ros.viewer --streams up_color --affordance --costmap --navfn --heatmap-top
    python -m glide_bridge.ros.viewer --record data/videos/window.mp4   # also save video
    python -m glide_bridge.ros.viewer --headless --record out.mp4       # offscreen video

With ``--record`` the window is written to a video at ``--record-fps`` (wall-clock
time, so playback speed matches what was on screen). With ``--headless`` the same
window is drawn offscreen instead of shown. ``demos/record_bag_video.sh`` records one
pass of a bag this way.

Close the window (or Ctrl-C) to stop. With ``--plot`` a figure is saved showing, per
stream, the inter-arrival interval, the latency, an interval histogram, and a few
frames sampled across the run.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import matplotlib
import numpy as np

from ..topics import CameraStream
from . import DEFAULT_STREAMS, GLIDE_STREAMS

CAMERA_LABELS: dict[str, str] = {"up": "forward (up)", "down": "downward"}
ODOM_TOPIC: str = "/odom"
COSTMAP_TOPIC: str = "/local_costmap/costmap"
# Top to bottom. "detections" and "affordance" are derived in the viewer, not robot topics.
KIND_ROWS: tuple[str, ...] = ("color", "depth", "detections", "affordance", "costmap",
                               "mono", "labels")
PSEUDO_LABELS: dict[str, str] = {"up_heatmap": "forward (up) sittability heatmap",
                                 "up_bev": "bird's-eye view of the heatmap (from up depth)",
                                 "costmap": "local costmap",
                                 "costmap_heat": "costmap + BEV hot cells (cyan)",
                                 "navfn": "navfn: cost-to-goal + heading"}
# Pseudo-streams that aren't tied to a camera column: name -> fixed column.
PSEUDO_COLS: dict[str, int] = {"costmap": 0, "costmap_heat": 1, "navfn": 1}


def detection_stream(source: CameraStream) -> CameraStream:
    """Pseudo-stream for the detector output on a color stream.

    Parameters
    ----------
    source : CameraStream
        A color stream, e.g. ``up_color``.

    Returns
    -------
    CameraStream
        Named ``<camera>_detections`` with kind ``"detections"``, so
        :func:`grid_layout` puts it in the source camera's column, below depth.
        ``base_topic`` is the source topic (the frames it was computed from); nothing
        is published there.
    """
    cam = source.name.partition("_")[0]
    return CameraStream(f"{cam}_detections", source.base_topic, "detections")


class VideoRecorder:
    """Write a matplotlib figure to a video file at a fixed wall-clock frame rate.

    Parameters
    ----------
    path : Path
        Output file. ``.mp4`` uses H.264 if OpenCV has it, else MPEG-4 Part 2
        (``mp4v``); ``.avi`` uses Motion JPEG.
    fps : float
        Video frame rate, frames/s.
    scale : float
        Video size relative to the canvas (0.5 = half width and height). A HiDPI canvas
        is 2x its on-screen size, and H.264 encoding costs ~110 ms per 2800 x 2200 frame
        vs ~35 ms at half size.

    Notes
    -----
    Recording starts at the first :meth:`grab` / :meth:`add_frame`. Each hands a frame
    (for :meth:`grab`, a copy of the canvas: ~10 ms on the GUI thread) to an encoder
    thread, stamped with the number of video frames due by then,
    ``due = floor((t - t0) * fps) + 1``. The encoder fills video time up to ``due - 1``
    with the previous frame (what was on screen until now) and writes the new one at
    ``due``, so video time tracks wall time however irregularly frames arrive; at
    :meth:`close` the last frame is held until the stop time. Resizing, colour
    conversion and encoding happen on that thread (OpenCV releases the GIL), so they
    never hold up the caller. If the encoder falls behind, a pending frame is replaced by
    a newer one. Frames keep the size of the first (later ones are resized; H.264 needs
    even sizes, so it is rounded down).

    :meth:`pause` stops writing; :meth:`resume` moves ``t0`` forward by the time spent
    paused, so the video continues right after its last frame (no gap, no repeated
    frames for the pause).
    """

    def __init__(self, path: Path, fps: float, scale: float = 1.0) -> None:
        self.path = path
        self.fps = fps
        self.scale = scale
        self.codec = ""
        self._writer = None                       # cv2.VideoWriter, opened on first frame
        self._size: tuple[int, int] = (0, 0)      # (W, H) px of the video
        self._t0: float | None = None             # wall time of the first grab, s
        self._paused_at: float | None = None      # wall time of pause(), s
        self.n_written = 0
        self.error: str | None = None
        # newest pending (frames due, (H, W, 4) RGBA or (H, W, 3) RGB uint8 frame)
        self._pending: tuple[int, np.ndarray] | None = None
        self._last: np.ndarray | None = None     # last written frame, (h, w, 3) BGR
        self._cv = threading.Condition()
        self._closing = False
        self._thread = threading.Thread(target=self._encode_loop, daemon=True)
        self._thread.start()

    def _open(self, size: tuple[int, int]) -> None:
        import cv2
        self.path.parent.mkdir(parents=True, exist_ok=True)
        codecs = ("avc1", "mp4v") if self.path.suffix.lower() == ".mp4" else ("MJPG",)
        level = cv2.getLogLevel()
        cv2.setLogLevel(0)  # silent: a failed try logs an error
        try:
            for codec in codecs:
                w = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*codec), self.fps,
                                    size)
                if w.isOpened():
                    self._writer, self._size, self.codec = w, size, codec
                    return
        finally:
            cv2.setLogLevel(level)
        raise RuntimeError(f"OpenCV can't write {self.path} (tried {', '.join(codecs)})")

    @property
    def paused(self) -> bool:
        return self._paused_at is not None

    @property
    def seconds(self) -> float:
        """Length of the video written so far, s."""
        return self.n_written / self.fps

    def pause(self) -> None:
        """Stop writing frames until :meth:`resume`; grabs in between are ignored."""
        if self._paused_at is None:
            self._paused_at = time.time()

    def resume(self) -> None:
        """Continue writing right after the last frame written before :meth:`pause`."""
        if self._paused_at is not None:
            if self._t0 is not None:
                self._t0 += time.time() - self._paused_at
            self._paused_at = None

    def grab(self, fig: "matplotlib.figure.Figure") -> None:
        """Queue the figure's last drawn canvas, to be repeated as wall time requires."""
        if self._paused_at is None and not self._closing:
            self.add_frame(np.array(fig.canvas.buffer_rgba()))     # (H, W, 4) uint8 copy

    def add_frame(self, frame: np.ndarray) -> None:
        """Queue a frame shown from now on: (H, W, 4) RGBA or (H, W, 3) RGB uint8.

        The caller must not modify ``frame`` afterwards (it is encoded on another
        thread).
        """
        if self._paused_at is not None or self._closing:
            return
        now = time.time()
        if self._t0 is None:
            self._t0 = now
        due = int((now - self._t0) * self.fps) + 1                 # total frames by now
        with self._cv:
            self._pending = (due, frame)
            self._cv.notify()

    def _encode_loop(self) -> None:
        import cv2
        while True:
            with self._cv:
                while self._pending is None and not self._closing:
                    self._cv.wait()
                if self._pending is None:
                    return
                due, rgba = self._pending
                self._pending = None
            if self.error is not None:
                continue
            try:
                if self._writer is None:
                    h, w = rgba.shape[:2]
                    w, h = int(w * self.scale), int(h * self.scale)
                    self._open((w - w % 2, h - h % 2))
                bgr: np.ndarray = cv2.cvtColor(                           # (H, W, 3) uint8
                    rgba, cv2.COLOR_RGBA2BGR if rgba.shape[2] == 4 else cv2.COLOR_RGB2BGR)
                if bgr.shape[1::-1] != self._size:
                    bgr = cv2.resize(bgr, self._size, interpolation=cv2.INTER_AREA)
                self._fill(due - 1)                       # until now: the previous frame
                if due > self.n_written:
                    self._writer.write(bgr)
                    self.n_written += 1
                self._last = bgr
            except Exception as exc:                    # report once, keep the GUI alive
                self.error = f"{type(exc).__name__}: {exc}"
                print(f"video {self.path}: {self.error}", file=sys.stderr)

    def _fill(self, n: int) -> None:
        """Repeat the last written frame until ``n`` frames are written."""
        while self._last is not None and self.n_written < n:
            self._writer.write(self._last)
            self.n_written += 1

    def close(self) -> None:
        """Encode what is pending, finish the file and print what was written."""
        t_end = self._paused_at or time.time()
        with self._cv:
            self._closing = True
            self._cv.notify()
        self._thread.join()
        if self._writer is not None and self._t0 is not None and self.error is None:
            self._fill(int((t_end - self._t0) * self.fps) + 1)    # hold the last frame
        if self._writer is None:
            print(f"no video written to {self.path} (nothing was drawn)")
            return
        self._writer.release()
        self._writer = None
        print(f"saved video {self.path}: {self.n_written} frames, "
              f"{self.n_written / self.fps:.1f} s at {self.fps:g} fps ({self.codec}, "
              f"{self._size[0]}x{self._size[1]})")


def panel_label(stream: CameraStream) -> str:
    """Short panel title, e.g. ``forward (up) depth``."""
    if stream.name in PSEUDO_LABELS:
        return PSEUDO_LABELS[stream.name]
    cam, _, rest = stream.name.partition("_")
    return f"{CAMERA_LABELS[cam]} {rest}" if cam in CAMERA_LABELS and rest else stream.name


def grid_layout(streams: Sequence[CameraStream]) -> tuple[dict[str, tuple[int, int]], int, int]:
    """Place streams on a grid: one column per camera, one row per image kind.

    Parameters
    ----------
    streams : sequence of CameraStream
        Streams to show, e.g. ``up_color, down_color, up_depth, down_depth``.

    Returns
    -------
    cells : dict[str, tuple[int, int]]
        Stream name -> ``(row, col)``.
    n_rows, n_cols : int
        Grid size. Rows follow :data:`KIND_ROWS` (color above depth above IR);
        columns follow the order cameras first appear in ``streams``. A stream
        without a camera prefix (e.g. ``segmentation``) gets its own column.

    Examples
    --------
    ``up_color, down_color, up_depth, down_depth`` gives a 2x2 grid with up on the
    left, down on the right, color on top and depth below.

    Notes
    -----
    A ``<camera>_bev`` stream goes one column right of its camera (the BEV sits next to
    the heatmap it projects), adding a column if needed. Streams in
    :data:`PSEUDO_COLS` (the costmap row) take their fixed column.
    """
    cams: list[str] = []
    for s in streams:
        if s.name in PSEUDO_COLS:
            continue
        cam = s.name.partition("_")[0] if s.name.partition("_")[2] else s.name
        if cam not in cams:
            cams.append(cam)
    kinds = [k for k in KIND_ROWS if any(s.kind == k for s in streams)]
    kinds += sorted({s.kind for s in streams} - set(kinds))
    cells: dict[str, tuple[int, int]] = {}
    n_cols = len(cams)
    for s in streams:
        if s.name in PSEUDO_COLS:
            col = PSEUDO_COLS[s.name]
            n_cols = max(n_cols, col + 1)
            cells[s.name] = (kinds.index(s.kind), col)
            continue
        cam = s.name.partition("_")[0] if s.name.partition("_")[2] else s.name
        col = cams.index(cam) + (1 if s.name.endswith("_bev") else 0)
        n_cols = max(n_cols, col + 1)
        cells[s.name] = (kinds.index(s.kind), col)
    return cells, len(kinds), n_cols


class StreamMonitor:
    """Arrival record and newest frame for one image topic. Thread-safe.

    Parameters
    ----------
    stream : CameraStream
        Which stream this monitors; ``stream.base_topic`` is the subscribed topic.
    max_thumbs : int
        Upper bound on frames kept for the report (evenly spaced over the run).

    Attributes
    ----------
    recv : list of float
        Receive time of each frame, wall-clock seconds (``time.time()``).
    latency : list of float
        ``recv - header.stamp`` in seconds. Meaningful only when the publisher stamps
        with its publish time (the replay default) on the same clock.
    shape : tuple of int
        Shape of the last frame, ``(H, W)`` or ``(H, W, C)``.
    encoding : str
        ROS encoding of the last frame.
    """

    def __init__(self, stream: CameraStream, max_thumbs: int = 6) -> None:
        self.stream = stream
        self.max_thumbs = max_thumbs
        self.recv: list[float] = []
        self.latency: list[float] = []
        self.shape: tuple[int, ...] = ()
        self.encoding = ""
        self._latest: tuple[int, np.ndarray] | None = None   # (frame index, image)
        self._pool: list[tuple[int, np.ndarray]] = []         # thumbnail candidates
        self._keep_every = 1
        self._lock = threading.Lock()

    def add(self, img: np.ndarray, encoding: str, stamp_s: float) -> None:
        """Record one received frame.

        Parameters
        ----------
        img : np.ndarray
            Decoded image, ``(H, W)`` or ``(H, W, C)``.
        encoding : str
            ROS encoding.
        stamp_s : float
            ``header.stamp`` in seconds.

        Notes
        -----
        Thumbnails are kept by doubling decimation: every ``keep_every``-th frame
        is pooled, and when the pool exceeds ``4 * max_thumbs`` every other entry is
        dropped and ``keep_every`` doubles. Memory stays bounded and the pool stays
        roughly uniform over the run.
        """
        now = time.time()
        with self._lock:
            k = len(self.recv)
            self.recv.append(now)
            self.latency.append(now - stamp_s)
            self.shape, self.encoding = img.shape, encoding
            self._latest = (k, img)
            if self.max_thumbs > 0 and k % self._keep_every == 0:
                self._pool.append((k, img[::2, ::2].copy()))
                if len(self._pool) > 4 * self.max_thumbs:
                    del self._pool[1::2]
                    self._keep_every *= 2

    def latest(self) -> tuple[int, np.ndarray] | None:
        """Newest ``(frame index, image)``, or None before the first frame."""
        with self._lock:
            return self._latest

    def last_latency(self) -> float:
        """Latency of the newest frame in seconds (0 before the first frame)."""
        with self._lock:
            return self.latency[-1] if self.latency else 0.0

    def fps(self, window: int = 30) -> float:
        """Arrival rate over the last ``window`` frames: :math:`(n - 1) / (r_{-1} - r_{-n})`."""
        with self._lock:
            r = self.recv[-window:]
        return (len(r) - 1) / (r[-1] - r[0]) if len(r) > 1 and r[-1] > r[0] else 0.0

    def thumbnails(self) -> list[tuple[int, np.ndarray]]:
        """Up to ``max_thumbs`` pooled frames, evenly spaced over the run."""
        with self._lock:
            pool = list(self._pool)
        if not pool:
            return []
        idx: np.ndarray = np.linspace(0, len(pool) - 1, min(self.max_thumbs, len(pool)))
        return [pool[i] for i in np.unique(idx.round().astype(int))]


def to_display(img: np.ndarray, encoding: str, depth_max_m: float = 5.0) -> np.ndarray:
    """Make any supported image displayable by ``imshow``.

    Parameters
    ----------
    img : np.ndarray
        Output of :func:`glide_bridge.ros.image_msgs.image_to_numpy`.
    encoding : str
        ROS encoding of ``img``.
    depth_max_m : float, optional
        Depth that maps to the top of the colour scale, metres.

    Returns
    -------
    np.ndarray
        ``(H, W, 3)`` uint8 RGB. Depth is scaled as
        ``rgb = turbo(clip(d / depth_max_m, 0, 1))`` with ``d`` in metres
        (16-bit encodings are mm, so ``d = raw / 1000``); 0 (no reading) is black.
    """
    if img.ndim == 3:
        return img[..., :3]
    if encoding in ("16UC1", "mono16", "32FC1"):
        d: np.ndarray = img.astype(np.float32) / (1.0 if encoding == "32FC1" else 1000.0)
        rgb: np.ndarray = (matplotlib.colormaps["turbo"](np.clip(d / depth_max_m, 0, 1))[..., :3]
                           * 255).astype(np.uint8)
        rgb[d <= 0] = 0
        return rgb
    return np.repeat(img[..., None], 3, axis=2)


def save_report(monitors: list[StreamMonitor], path: Path, depth_max_m: float = 5.0) -> None:
    """Save the timing figure for a finished run.

    Parameters
    ----------
    monitors : list of StreamMonitor
        One per subscribed stream; streams with fewer than 2 frames get no curves.
    path : Path
        Output PNG.
    depth_max_m : float, optional
        Colour range for depth thumbnails, metres.

    Notes
    -----
    Per stream, interval :math:`\\Delta_k = r_k - r_{k-1}` (receive times), rate
    :math:`(N - 1) / (r_{N-1} - r_0)`, jitter :math:`\\operatorname{std}(\\Delta)`.
    Times are relative to the first frame of any stream, so streams line up.
    """
    import matplotlib.pyplot as plt

    active = [m for m in monitors if len(m.recv) >= 2]
    if not active:
        print("fewer than 2 frames on every stream; no report", file=sys.stderr)
        return
    t0 = min(m.recv[0] for m in active)
    # Streams can differ in rate by 10x or more; then intervals go on a log axis with
    # log-spaced histogram bins shared by all streams. Narrow ranges stay linear.
    all_dt: np.ndarray = np.concatenate([np.diff(m.recv) for m in active]) * 1e3
    lo, hi = max(float(all_dt.min()), 1.0), float(all_dt.max())
    log_dt = hi / lo > 4.0
    bins: np.ndarray = (np.geomspace(lo * 0.9, hi * 1.1, 40) if log_dt
                        else np.linspace(lo * 0.95, hi * 1.05, 40))
    dt_scale, dt_unit = ("log", "ms, log") if log_dt else ("linear", "ms")
    thumbs = {m.stream.name: m.thumbnails() for m in monitors}
    rows = [m for m in monitors if thumbs[m.stream.name]]

    fig = plt.figure(figsize=(13, 4.2 + 2.3 * len(rows)), layout="constrained")
    grid = fig.add_gridspec(1 + len(rows), 1, height_ratios=[1.8] + [1] * len(rows))
    ax_dt, ax_lat, ax_hist = grid[0].subgridspec(1, 3).subplots()
    summary = []
    for i, m in enumerate(active):
        color = f"C{i}"
        r: np.ndarray = np.asarray(m.recv, dtype=np.float64)
        dt_ms: np.ndarray = np.diff(r) * 1e3
        lat_ms: np.ndarray = np.asarray(m.latency) * 1e3
        fps = (len(r) - 1) / (r[-1] - r[0])
        label = f"{m.stream.name}: {fps:.2f} fps"
        ax_dt.plot(r[1:] - t0, dt_ms, ".", ms=3, color=color, label=label)
        ax_lat.plot(r - t0, lat_ms, ".", ms=3, color=color,
                    label=f"{m.stream.name}: median {np.median(lat_ms):.1f} ms")
        ax_hist.hist(dt_ms, bins=bins, color=color, alpha=0.6,
                     label=f"{m.stream.name}: jitter {np.std(dt_ms):.0f} ms")
        summary.append(f"{m.stream.name} {len(r)} frames {fps:.2f} fps, median interval "
                       f"{np.median(dt_ms):.0f} ms, median latency {np.median(lat_ms):.1f} ms")
    ax_dt.set(xlabel="time since first frame (s)", ylabel=f"interval ({dt_unit})",
              title="Inter-arrival interval", yscale=dt_scale)
    ax_lat.set(xlabel="time since first frame (s)", ylabel="latency (ms)",
               title="Publish -> receive latency")
    ax_hist.set(xlabel=f"interval ({dt_unit})", ylabel="frames", title="Interval histogram",
                xscale=dt_scale)
    for ax in (ax_dt, ax_lat, ax_hist):
        ax.legend(fontsize=8, loc="best")

    n_cols = max(len(t) for t in thumbs.values()) if rows else 0
    for row, m in enumerate(rows, start=1):
        axs = np.atleast_1d(grid[row].subgridspec(1, n_cols).subplots())
        for ax in axs:
            ax.axis("off")
        for ax, (k, img) in zip(axs, thumbs[m.stream.name]):
            ax.imshow(to_display(img, m.encoding, depth_max_m))
            ax.set_title(f"{m.stream.name} #{k}", fontsize=9)

    fig.suptitle(", ".join(f"{m.stream.base_topic}: {len(m.recv)} frames" for m in monitors))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=100)
    plt.close(fig)
    print(f"saved {path}")
    for line in summary:
        print(f"  {line}")


class AffordanceWorker:
    """Run the affordance model on the newest up color frame, in its own thread.

    Parameters
    ----------
    ckpt : Path
        AffordGlide checkpoint.
    heat_out, bev_out : StreamMonitor or None
        Receive the overlay and BEV images (``rgb8``), stamped with the color frame. Any
        output may be None (or a sink with ``discard = True``): it is then not rendered.
    cost_out, cost_heat_out : StreamMonitor, optional
        If given, receive the costmap and the costmap after
        :func:`src.model.bev.bev2costmap` (``rgb8``, from
        :func:`src.nav.costmap_view.costmap_image`), once the worker has a costmap
        (:meth:`set_costmap`) and odometry (:meth:`add_odom`).
    navfn_out : StreamMonitor, optional
        If given (with the costmap monitors), receives the navigation field toward the hot
        cells (:func:`src.nav.costmap_view.navfn_image`): ~70 ms more per update on the
        desktop.
    navfn_hold_frames : int
        When the hot cells disappear after a field with a goal was shown, keep that field
        (publish nothing to ``navfn_out``) for up to this many planner updates before
        publishing the black "no goal in view" image. A goal reappearing during the hold
        replaces the field directly. 0 (default) = publish every update as computed.
        :attr:`navfn_held` counts the updates held so far (0 when not holding).

    Notes
    -----
    Callbacks only store frames (:meth:`add_color`, :meth:`add_depth`, :meth:`set_k`),
    so the model never blocks the ROS executor. The thread takes the newest color
    frame (older ones are skipped if it falls behind), pairs it with the depth frame
    nearest in header stamp (the up camera's depth often lags color by 33-65 ms) and
    needs the color ``CameraInfo`` for the BEV; until then only the overlay is shown.
    One update costs ~20 ms (model, GPU) + ~150 ms (BEV floor fit and projection).

    For the costmap row the BEV heat is placed with the ``/odom`` pose and the costmap
    (with its own origin) whose stamps are nearest the depth frame's, so both panels
    show one moment. Nearest, not newest: the robot's recorder logged camera frames
    0.3-4 s after capture but odom and costmaps within ~0.1 s, so on a replay the newest
    costmap is seconds ahead of the depth frame being processed.
    """

    def __init__(self, ckpt: Path, heat_out: StreamMonitor | None,
                 bev_out: StreamMonitor | None,
                 cost_out: StreamMonitor | None = None,
                 cost_heat_out: StreamMonitor | None = None,
                 navfn_out: StreamMonitor | None = None, navfn_hold_frames: int = 0) -> None:
        from src.model.infer import HeatmapPredictor
        self.predict = HeatmapPredictor(ckpt)
        self.predict(np.zeros((360, 640, 3), np.uint8))     # warm up before frames arrive
        self.heat_out, self.bev_out = heat_out, bev_out
        self.cost_out, self.cost_heat_out = cost_out, cost_heat_out
        self.navfn_out = navfn_out
        self.navfn_hold_frames = navfn_hold_frames
        self.navfn_held = 0                  # no-goal updates skipped since the last goal
        self._navfn_showing_goal = False     # last published field had a goal
        self._predict_lock = threading.Lock()  # the model, shared with heat_for()
        self._color: tuple[float, np.ndarray] | None = None
        self._depth: deque[tuple[float, np.ndarray]] = deque(maxlen=12)
        self._k: np.ndarray | None = None
        # (stamp s, (3,) x m, y m, yaw rad); odom is ~10 Hz, x rate on replay
        self._odom: deque[tuple[float, np.ndarray]] = deque(maxlen=400)
        # (stamp s, (H, W) int8 occupancy, (2,) origin m, resolution m); ~5 Hz, 20 KB each
        self._costmaps: deque[tuple[float, np.ndarray, np.ndarray, float]] = deque(maxlen=60)
        self._cv = threading.Condition()
        self._stop = False
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        with self._cv:
            self._stop = True
            self._cv.notify()
        self._thread.join(timeout=2.0)

    def heat_for(self, rgb: np.ndarray) -> np.ndarray:
        """The heatmap of one frame, (H, W) float32 in [0, 1], from any thread."""
        with self._predict_lock:
            return self.predict(rgb)

    def add_color(self, img: np.ndarray, stamp: float) -> None:
        """Newest up color frame, (H, W, 3) uint8 RGB; replaces any not yet processed."""
        with self._cv:
            self._color = (stamp, img)
            self._cv.notify()

    def add_depth(self, img: np.ndarray, stamp: float) -> None:
        """Up depth frame, (H, W) uint16 mm."""
        with self._cv:
            self._depth.append((stamp, img))

    def set_k(self, k: np.ndarray) -> None:
        """Color intrinsics (3, 3), px. Depth is registered to color."""
        with self._cv:
            self._k = k

    def add_odom(self, stamp: float, pose: np.ndarray) -> None:
        """Robot pose in odom: (3,) x (m), y (m), yaw (rad, CCW from +x)."""
        with self._cv:
            self._odom.append((stamp, pose))

    def set_costmap(self, stamp: float, occupancy: np.ndarray, origin: np.ndarray,
                    resolution: float) -> None:
        """Costmap: (H, W) int8 OccupancyGrid values, cell [0, 0] corner (m), m/cell."""
        with self._cv:
            self._costmaps.append((stamp, occupancy, origin, resolution))

    def _run(self) -> None:
        from src.model.bev import CELL, HEAT_PLACEHOLDER_VAL, UpFrame, bev, bev2costmap
        from src.model.infer import overlay, render_bev
        from src.nav.costmap_view import costmap_image, navfn_image
        from src.nav.navfn import cost_to_goal, gradient, seat_goals, steer, step_costs
        warned = False
        while True:
            with self._cv:
                while self._color is None and not self._stop:
                    self._cv.wait()
                if self._stop:
                    return
                stamp, rgb = self._color
                self._color = None
                depth = min(self._depth, key=lambda d: abs(d[0] - stamp), default=None)
                k = self._k
                costmap = odom = None
                if depth is not None:
                    costmap = min(self._costmaps, key=lambda c: abs(c[0] - depth[0]),
                                  default=None)
                    odom = min(self._odom, key=lambda o: abs(o[0] - depth[0]), default=None)
            with self._predict_lock:
                heat: np.ndarray = self.predict(rgb)               # (H, W) in [0, 1]
            if _wanted(self.heat_out):
                self.heat_out.add(overlay(rgb, heat), "rgb8", stamp)
            if depth is None or k is None or depth[1].shape != rgb.shape[:2]:
                continue
            frame = UpFrame(0.0, rgb, depth[1], k, depth[0] - stamp)
            bev_rgb, (bev_heat,), _ = bev(frame, [heat])
            if _wanted(self.bev_out):
                self.bev_out.add(render_bev(bev_rgb, bev_heat), "rgb8", stamp)
            if (not any(map(_wanted, (self.cost_out, self.cost_heat_out, self.navfn_out)))
                    or costmap is None or odom is None):
                continue
            _, occ, origin, res = costmap
            if abs(res - CELL) > 1e-6:
                if not warned:
                    print(f"costmap resolution {res} m != BEV cell {CELL} m; "
                          f"bev2costmap needs them equal, skipping", file=sys.stderr)
                    warned = True
                continue
            pose = odom[1]
            altered = bev2costmap(bev_heat, occ.copy(), res, pose, origin)
            hot: np.ndarray = altered == HEAT_PLACEHOLDER_VAL             # (H, W) bool
            if _wanted(self.cost_out):
                self.cost_out.add(costmap_image(occ, origin, res, pose), "rgb8", stamp)
            if _wanted(self.cost_heat_out):
                self.cost_heat_out.add(costmap_image(occ, origin, res, pose, hot), "rgb8",
                                       stamp)
            if _wanted(self.navfn_out):
                cost = step_costs(altered)
                D = cost_to_goal(cost, seat_goals(hot, cost, res), res)
                grad = gradient(D)
                has_goal = bool(np.isfinite(D).any())
                if (not has_goal and self._navfn_showing_goal
                        and self.navfn_held < self.navfn_hold_frames):
                    self.navfn_held += 1         # keep the last field on screen
                    continue
                cmd = steer(D, origin, res, pose, grad=grad)
                self.navfn_out.add(navfn_image(D, grad, origin, res, pose, cmd, altered),
                                   "rgb8", stamp)
                self._navfn_showing_goal = has_goal
                self.navfn_held = 0              # after add: the title tracks the image


def _wanted(sink: object) -> bool:
    """True if an :class:`AffordanceWorker` output should be rendered."""
    return sink is not None and not getattr(sink, "discard", False)


class _QueueSink:
    """:class:`StreamMonitor` stand-in in the model process: forwards images to the parent."""

    discard = False

    def __init__(self, name: str, q: "multiprocessing.Queue") -> None:
        self.name, self.q = name, q

    def add(self, img: np.ndarray, encoding: str, stamp_s: float) -> None:
        self.q.put(("img", self.name, img, encoding, stamp_s))


def _affordance_main(ckpt: Path, hold: int, outputs: list[str],
                     in_q: "multiprocessing.Queue", out_q: "multiprocessing.Queue") -> None:
    """Body of :class:`AffordanceProcess`'s child: feed a worker from ``in_q``.

    Notes
    -----
    Inputs arriving while the model loads are dropped (they keep coming). ``("held", n)``
    goes to the parent whenever :attr:`AffordanceWorker.navfn_held` changes, ``None`` on
    ``in_q`` stops.
    """
    worker: AffordanceWorker | None = None
    stop = threading.Event()

    def feed() -> None:
        while True:
            item = in_q.get()
            if item is None:
                stop.set()
                return
            w = worker
            if w is not None:
                getattr(w, item[0])(*item[1:])

    threading.Thread(target=feed, daemon=True).start()
    try:
        sinks = {n: _QueueSink(n, out_q) if n in outputs else None
                 for n in ("heat", "bev", "cost", "cost_heat", "navfn")}
        worker = AffordanceWorker(ckpt, sinks["heat"], sinks["bev"], sinks["cost"],
                                  sinks["cost_heat"], sinks["navfn"], navfn_hold_frames=hold)
        worker.start()
        out_q.put(("ready",))
        held = 0
        while not stop.wait(0.05):
            if worker.navfn_held != held:
                held = worker.navfn_held
                out_q.put(("held", held))
        worker.stop()
    except Exception as exc:                                   # reported by the parent
        out_q.put(("error", f"{type(exc).__name__}: {exc}"))


class AffordanceProcess:
    """:class:`AffordanceWorker` in a child process, with the same input methods.

    The model, BEV and planner then never hold the viewer's GIL (in-process they cost the
    GUI ~130 ms of waiting per redraw on the Intel Mac), and torch's OpenMP stays out of
    the viewer process.

    Parameters
    ----------
    ckpt : Path
        AffordGlide checkpoint.
    outputs : dict[str, StreamMonitor]
        Which outputs to compute and where they go, keyed by ``"heat"``, ``"bev"``,
        ``"cost"``, ``"cost_heat"``, ``"navfn"`` (as :class:`AffordanceWorker`'s
        ``*_out``); the rest are skipped.
    navfn_hold_frames : int
        As :class:`AffordanceWorker`; :attr:`navfn_held` mirrors the child's count.

    Notes
    -----
    Inputs and outputs are pickled through ``multiprocessing`` queues (``spawn``): about
    1 MB per color + depth pair and 0.7-4.8 MB per output image, a few ms each. Output
    latency is measured when the image reaches the parent's monitor, so it includes the
    hop. The model loads in the child after :meth:`start` (a few seconds); inputs sent
    before it is ready are dropped there.
    """

    def __init__(self, ckpt: Path, outputs: dict[str, StreamMonitor],
                 navfn_hold_frames: int = 0) -> None:
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        self.outputs = outputs
        self.navfn_hold_frames = navfn_hold_frames
        self.navfn_held = 0
        self.ready = False
        self.error: str | None = None
        self._in = ctx.Queue()
        self._out = ctx.Queue()
        self._proc = ctx.Process(target=_affordance_main, name="affordance_model",
                                 args=(ckpt, navfn_hold_frames, list(outputs), self._in,
                                       self._out), daemon=True)
        self._stop = threading.Event()
        self._reader = threading.Thread(target=self._read, daemon=True)

    def start(self) -> None:
        self._proc.start()
        self._reader.start()

    def stop(self) -> None:
        self._stop.set()
        if self._proc.is_alive():
            self._in.put(None)
            self._proc.join(timeout=5.0)
            if self._proc.is_alive():
                self._proc.terminate()
        self._reader.join(timeout=2.0)
        # Frames still buffered for the (now gone) child would make the queues' feeder
        # threads block interpreter exit; drop them.
        for q in (self._in, self._out):
            q.cancel_join_thread()
            q.close()

    def _read(self) -> None:
        import queue
        while not self._stop.is_set():
            try:
                item = self._out.get(timeout=0.2)
            except queue.Empty:
                continue
            except (EOFError, OSError):
                return
            if item[0] == "img":
                _, name, img, encoding, stamp = item
                self.outputs[name].add(img, encoding, stamp)
            elif item[0] == "held":
                self.navfn_held = item[1]
            elif item[0] == "ready":
                self.ready = True
            elif item[0] == "error":
                self.error = item[1]
                print(f"affordance model process failed: {item[1]}", file=sys.stderr)

    def _send(self, *item: object) -> None:
        if self.ready and not self._stop.is_set() and self._proc.is_alive():
            try:
                self._in.put(item)
            except (ValueError, OSError):        # closed by stop() meanwhile
                pass

    def add_color(self, img: np.ndarray, stamp: float) -> None:
        self._send("add_color", img, stamp)

    def add_depth(self, img: np.ndarray, stamp: float) -> None:
        self._send("add_depth", img, stamp)

    def set_k(self, k: np.ndarray) -> None:
        self._send("set_k", k)

    def add_odom(self, stamp: float, pose: np.ndarray) -> None:
        self._send("add_odom", stamp, pose)

    def set_costmap(self, stamp: float, occupancy: np.ndarray, origin: np.ndarray,
                    resolution: float) -> None:
        self._send("set_costmap", stamp, occupancy, origin, resolution)


@dataclass
class CaptureFrame:
    """One forward-camera moment for the Capture button.

    Attributes
    ----------
    stamp : float
        Color ``header.stamp``, s (replay clock on a replay).
    rgb : np.ndarray
        (H, W, 3) uint8 RGB, the raw color frame.
    depth : np.ndarray or None
        (H, W) uint16 depth, mm, registered to color: the up depth frame nearest
        ``stamp``.
    depth_dt : float or None
        Depth stamp minus color stamp, s (the up camera's depth often lags 33-65 ms).
    heat : np.ndarray or None
        (H, W) float32 sittability heatmap in [0, 1] for ``rgb``; None without
        ``--affordance``.
    k : np.ndarray or None
        (3, 3) color intrinsics, px.
    behind_s : float
        How much older this frame is than the newest color frame received, s (0 when
        it is the current frame; see :meth:`CaptureBuffer.frame`).
    """

    stamp: float
    rgb: np.ndarray
    depth: np.ndarray | None
    depth_dt: float | None
    heat: np.ndarray | None
    k: np.ndarray | None
    behind_s: float = 0.0


class CaptureBuffer:
    """Recent up color and depth frames and the intrinsics, for the Capture button.

    Parameters
    ----------
    depth_tol_s : float
        A depth frame belongs to a color frame when their stamps differ by at most this,
        s (the up camera's depth usually trails color by 33-65 ms).
    keep : int
        Frames kept per stream (90 = 15 s at 6 fps).

    Notes
    -----
    The robot logged up depth frames up to ~4 s after their color frame (11-26 bags:
    71 % of color frames are logged before their depth), and a replay publishes in log
    order. So when the replay is paused, the newest color frame's depth has often not
    been published yet. :meth:`frame` then falls back to the newest color frame whose
    depth has arrived, so the saved RGB and depth always belong together.
    """

    def __init__(self, depth_tol_s: float = 0.1, keep: int = 90) -> None:
        self.depth_tol_s = depth_tol_s
        self._lock = threading.Lock()
        self._color: deque[tuple[float, np.ndarray]] = deque(maxlen=keep)
        self._depth: deque[tuple[float, np.ndarray]] = deque(maxlen=keep)
        self._k: np.ndarray | None = None

    def add_color(self, img: np.ndarray, stamp: float) -> None:
        """Up color frame, (H, W, 3) uint8 RGB, stamp s."""
        with self._lock:
            self._color.append((stamp, img))

    def add_depth(self, img: np.ndarray, stamp: float) -> None:
        """Up depth frame, (H, W) uint16 mm, stamp s."""
        with self._lock:
            self._depth.append((stamp, img))

    def set_k(self, k: np.ndarray) -> None:
        """Color intrinsics (3, 3), px."""
        with self._lock:
            self._k = k

    def frame(self) -> CaptureFrame | None:
        """The newest color frame that has a depth frame within ``depth_tol_s``.

        Returns
        -------
        CaptureFrame or None
            ``heat`` is None (the caller adds it). If no recent color frame has its
            depth yet, the newest color frame with the nearest depth (``depth_dt``
            shows the gap). None before any color frame.
        """
        with self._lock:
            colors, depths, k = list(self._color), list(self._depth), self._k
        if not colors:
            return None
        newest = colors[-1][0]

        def nearest(stamp: float) -> tuple[float, np.ndarray] | None:
            return min(depths, key=lambda d: abs(d[0] - stamp), default=None)

        for stamp, rgb in reversed(colors):
            d = nearest(stamp)
            if d is not None and abs(d[0] - stamp) <= self.depth_tol_s:
                return CaptureFrame(stamp, rgb, d[1], d[0] - stamp, None, k, newest - stamp)
        stamp, rgb = colors[-1]
        d = nearest(stamp)
        return CaptureFrame(stamp, rgb, None if d is None else d[1],
                            None if d is None else d[0] - stamp, None, k, 0.0)


def save_capture(frame: CaptureFrame, out_dir: Path, tag: str = "",
                 extra: dict[str, object] | None = None,
                 figure: matplotlib.figure.Figure | None = None) -> list[Path]:
    """Write one capture as PNGs plus a JSON sidecar.

    Parameters
    ----------
    frame : CaptureFrame
        What to save.
    out_dir : Path
        Created if missing.
    tag : str
        Prefix for the file names (e.g. the bag name).
    extra : dict, optional
        More fields for the JSON (e.g. the checkpoint).
    figure : matplotlib.figure.Figure, optional
        Also saved, as it is on screen, to ``<prefix>_figure.png``. Call from the GUI
        thread.

    Returns
    -------
    list of Path
        The files written: ``<prefix>_rgb.png`` (8-bit RGB), ``<prefix>_depth.png``
        (16-bit, mm, 0 = no reading), ``<prefix>_heat.png`` (8-bit gray,
        ``round(255 * heat)``) and ``<prefix>_heat.npy`` (float32 [0, 1]),
        ``<prefix>_figure.png`` (with ``figure``), ``<prefix>_meta.json``. Depth and
        heat only when the frame has them.
    """
    from PIL import Image as PILImage
    out_dir.mkdir(parents=True, exist_ok=True)
    now = time.time()
    prefix = (f"{tag}_" if tag else "") + time.strftime("%Y-%m-%d_%H-%M-%S",
                                                        time.localtime(now)) \
        + f"-{int(now * 1000) % 1000:03d}"
    files: list[Path] = [out_dir / f"{prefix}_rgb.png"]
    PILImage.fromarray(np.ascontiguousarray(frame.rgb)).save(files[-1])
    if frame.depth is not None:
        files.append(out_dir / f"{prefix}_depth.png")
        PILImage.fromarray(np.ascontiguousarray(frame.depth.astype(np.uint16))).save(files[-1])
    if frame.heat is not None:
        heat: np.ndarray = np.clip(frame.heat, 0.0, 1.0).astype(np.float32)   # (H, W)
        files.append(out_dir / f"{prefix}_heat.png")
        PILImage.fromarray(np.round(heat * 255).astype(np.uint8)).save(files[-1])
        files.append(out_dir / f"{prefix}_heat.npy")
        np.save(files[-1], heat)
    if figure is not None:
        files.append(out_dir / f"{prefix}_figure.png")
        figure.savefig(files[-1])
    meta = {"color_stamp_s": frame.stamp,
            "depth_minus_color_s": frame.depth_dt,
            "behind_newest_color_s": frame.behind_s,
            "size_hw": list(frame.rgb.shape[:2]),
            "depth_units": "mm, uint16, 0 = no reading",
            "heat_png": "round(255 * heat), heat in [0, 1]",
            "figure_png": "the viewer window at capture time; its panels show the newest "
                          "frames, behind_newest_color_s after the saved frame",
            "K": None if frame.k is None else np.asarray(frame.k).tolist(),
            "files": [f.name for f in files], **(extra or {})}
    files.append(out_dir / f"{prefix}_meta.json")
    files[-1].write_text(json.dumps(meta, indent=2))
    return files


class ReplayControls:
    """Play / Pause / Capture buttons for a replay (figure 2 of the viewer).

    Parameters
    ----------
    node : rclpy.node.Node
        Publishes on :data:`~glide_bridge.ros.REPLAY_CONTROL_TOPIC` (latched).
    button_axes : sequence of 3 matplotlib.axes.Axes
        Where the Play, Pause and Capture buttons go.
    grab : callable
        Returns the :class:`CaptureFrame` to save (with its heatmap), or None if no
        frame arrived yet.
    out_dir : Path
        Captures go here (:func:`save_capture`).
    tag : str
        File-name prefix for captures.
    extra : dict, optional
        Added to each capture's JSON.
    figure : matplotlib.figure.Figure, optional
        The viewer window, saved with each capture (``<prefix>_figure.png``).

    Notes
    -----
    Starts paused: ``"pause"`` is sent (latched) on construction, so a replay run with
    ``--start-paused`` waits for Play. Pause stops the replay publishing, so every panel
    keeps its last frame; the model finishes the frame in flight. Capture saves the
    frame :meth:`CaptureBuffer.frame` picks (the current one unless its depth hasn't
    arrived yet) with the heatmap computed for that frame, so RGB, depth and heatmap
    belong together.
    """

    def __init__(self, node: rclpy.node.Node, button_axes: Sequence[matplotlib.axes.Axes],
                 grab: Callable[[], CaptureFrame | None], out_dir: Path, tag: str = "",
                 extra: dict[str, object] | None = None,
                 figure: matplotlib.figure.Figure | None = None) -> None:
        from matplotlib.widgets import Button
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
        from std_msgs.msg import String

        from . import REPLAY_CONTROL_TOPIC
        self._String = String
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                         durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub = node.create_publisher(String, REPLAY_CONTROL_TOPIC, qos)
        self.grab, self.out_dir, self.tag, self.extra = grab, out_dir, tag, extra
        self.figure = figure
        self.playing = False
        self.n_captures = 0
        self.message = f"captures -> {out_dir}/"
        colors = (("#c8e6c9", "#a5d6a7"), ("#fff3c4", "#ffe082"), ("#bbdefb", "#90caf9"))
        self.buttons = [Button(ax, label, color=c, hovercolor=h)
                        for ax, label, (c, h) in zip(button_axes, ("Play", "Pause", "Capture"),
                                                     colors)]
        for b, cb in zip(self.buttons, (self.play, self.pause, self.capture)):
            b.on_clicked(lambda _e, cb=cb: cb())
        self._send("pause")

    def _send(self, cmd: str) -> None:
        self.pub.publish(self._String(data=cmd))

    def play(self) -> None:
        """Start or resume the replay."""
        self.playing = True
        self._send("play")

    def pause(self) -> None:
        """Hold the replay on the current frame."""
        self.playing = False
        self._send("pause")

    def capture(self) -> None:
        """Save the current RGB, depth and heatmap (:func:`save_capture`)."""
        frame = self.grab()
        if frame is None:
            self.message = "nothing to capture yet (press Play first)"
            return
        files = save_capture(frame, self.out_dir, self.tag, self.extra, self.figure)
        self.n_captures += 1
        notes = [f"no {n}" for n, v in (("depth", frame.depth), ("heatmap", frame.heat))
                 if v is None]
        if frame.behind_s > 0:
            notes.append(f"frame {frame.behind_s:.2f} s before the current one: its depth "
                         f"hadn't arrived yet")
        elif frame.depth_dt is not None and abs(frame.depth_dt) > 0.1:
            notes.append(f"depth {frame.depth_dt * 1e3:+.0f} ms off")
        self.message = (f"saved {files[0].name.removesuffix('_rgb.png')}_*"
                        + (f"\n({'; '.join(notes)})" if notes else ""))
        print(f"capture: {', '.join(str(f) for f in files)}")

    def status(self) -> str:
        """Two lines for the controls window."""
        state = "PLAYING" if self.playing else "PAUSED"
        return f"{state}   captures: {self.n_captures}\n{self.message}"


def build_window(monitors: Sequence[StreamMonitor], depth_max: float,
                 swap: Sequence[tuple[str, str]] = (),
                 ) -> tuple["matplotlib.figure.Figure", Callable[[int], list]]:
    """Make the viewer figure and the function that refreshes its panels.

    Parameters
    ----------
    monitors : sequence of StreamMonitor
        One panel each, placed by :func:`grid_layout`.
    depth_max : float
        Depth colour range, m.
    swap : sequence of (str, str)
        Pairs of stream names whose panels trade places after :func:`grid_layout`
        (pairs with a stream that isn't shown are ignored).

    Returns
    -------
    fig : matplotlib.figure.Figure
    update : callable
        ``update(frame_index) -> list``: updates each panel whose stream has a new frame
        since the last call and returns their images (empty when nothing changed, so
        the caller can skip the redraw). It doesn't draw.
    """
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    cells, n_rows, n_cols = grid_layout([m.stream for m in monitors])
    for a, b in swap:
        if a in cells and b in cells:
            cells[a], cells[b] = cells[b], cells[a]
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6.4 * n_cols, 4.0 * n_rows),
                             squeeze=False, layout="constrained")
    fig.canvas.manager.set_window_title("Glide camera streams")
    used = set(cells.values())
    for (r, c), ax in np.ndenumerate(axes):
        if (r, c) not in used:
            ax.set_visible(False)
    panels = []
    for m in monitors:
        ax = axes[cells[m.stream.name]]
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_xlabel(m.stream.base_topic, fontsize=9, family="monospace")
        ax.set_title(f"{panel_label(m.stream)}: waiting ...", fontsize=10)
        if m.stream.kind == "depth":
            fig.colorbar(ScalarMappable(Normalize(0, depth_max), "turbo"), ax=ax,
                         shrink=0.85, label="depth (m), black = no reading")
        panels.append((ax, ax.imshow(np.zeros((2, 2, 3), np.uint8)), [-1]))

    def update(_: int) -> list:
        changed: list = []
        for m, (ax, im, shown) in zip(monitors, panels):
            item = m.latest()
            if item is None or item[0] == shown[0]:
                continue          # this stream has nothing new; others may
            k, img = item
            shown[0] = k
            rgb = to_display(img, m.encoding, depth_max)
            if im.get_array().shape[:2] != rgb.shape[:2]:
                im.set_extent((-0.5, rgb.shape[1] - 0.5, rgb.shape[0] - 0.5, -0.5))
            im.set_data(rgb)
            lat = m.last_latency()
            ax.set_title(f"{panel_label(m.stream)}   frame {k}   "
                         f"{m.fps():.1f} fps   latency {lat * 1e3:.1f} ms",
                         fontsize=10)
            changed.append(im)
        return changed

    return fig, update


def parse_args(argv: Sequence[str] | None) -> tuple[argparse.Namespace, list[str]]:
    """Parse our options; everything else (``--ros-args ...``) is passed to rclpy."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--streams", nargs="+", default=DEFAULT_STREAMS,
                   choices=sorted(GLIDE_STREAMS), metavar="STREAM",
                   help=f"streams to show, one panel each (default: "
                        f"{' '.join(DEFAULT_STREAMS)}); choices: "
                        f"{', '.join(sorted(GLIDE_STREAMS))}")
    p.add_argument("--duration", type=float, help="stop after this many seconds")
    p.add_argument("--plot", type=Path, help="save a timing report PNG here on exit")
    p.add_argument("--snapshot", type=Path,
                   help="save the window as it last looked to this PNG on exit")
    p.add_argument("--headless", action="store_true",
                   help="no window; just collect stats (use with --plot), or draw the "
                        "window offscreen with --record")
    p.add_argument("--record", type=Path,
                   help="save the window as a video (.mp4, or .avi for Motion JPEG)")
    p.add_argument("--record-fps", type=float, default=15.0, help="video frame rate")
    p.add_argument("--thumbs", type=int, default=6, help="frames per stream in the report")
    p.add_argument("--depth-max", type=float, default=5.0, help="depth colour range, m")
    p.add_argument("--no-detections", action="store_true",
                   help="don't run ObjectDetection on color frames (no detection row)")
    p.add_argument("--affordance", nargs="?", const="latest", default=None, metavar="CKPT",
                   help="replace the detection row with the affordance heatmap (left) and "
                        "its BEV (right); CKPT defaults to the newest data/runs/*/best.pt")
    p.add_argument("--costmap", action="store_true",
                   help="with --affordance: add a row with /local_costmap/costmap (left) "
                        "and it with the BEV's hot cells marked (right); needs /odom")
    p.add_argument("--heatmap-top", action="store_true",
                   help="with --affordance: swap the forward color panel (top left) and the "
                        "heatmap panel below it, so the heatmap is on top")
    p.add_argument("--controls", action="store_true",
                   help="second window with Play / Pause / Capture for a replay started "
                        "with --start-paused (starts paused)")
    p.add_argument("--capture-dir", type=Path, default=Path("data/plots/stream_demo_caps"),
                   help="where --controls' Capture saves RGB, depth and heatmap")
    p.add_argument("--capture-tag", default="", help="file-name prefix for captures")
    p.add_argument("--navfn", action="store_true",
                   help="with --costmap: show the navigation field toward the hot cells "
                        "(src.nav.navfn) in place of the down color panel; publishes nothing")
    return p.parse_known_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point: ``python -m glide_bridge.ros.viewer [options]``."""
    args, ros_args = parse_args(argv if argv is not None else sys.argv[1:])
    if args.costmap and args.affordance is None:
        print("--costmap needs --affordance (it marks the affordance BEV's hot cells)",
              file=sys.stderr)
        return 2
    if args.navfn and not args.costmap:
        print("--navfn needs --costmap (it plans on the costmap's hot cells)", file=sys.stderr)
        return 2
    if args.navfn and "down_color" in args.streams:
        print("--navfn: not showing down_color (the navfn panel takes its place)")
        args.streams = [s for s in args.streams if s != "down_color"]
    if args.controls and args.headless:
        print("--controls needs a window (not --headless)", file=sys.stderr)
        return 2
    if args.headless:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import rclpy
    from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image

    from .image_msgs import image_to_numpy, stamp_to_sec

    sources = [StreamMonitor(GLIDE_STREAMS[name], args.thumbs)
               for name in dict.fromkeys(args.streams)]
    # Color stream name -> monitor of its detector output (third row).
    detections: dict[str, StreamMonitor] = {}
    detector = None
    worker: AffordanceWorker | None = None
    affordance: list[StreamMonitor] = []
    if args.affordance is not None:
        from src.model.infer import latest_checkpoint
        ckpt = latest_checkpoint() if args.affordance == "latest" else Path(args.affordance)
        print(f"affordance model: {ckpt}")
        up_c, up_d = GLIDE_STREAMS["up_color"], GLIDE_STREAMS["up_depth"]
        affordance = [StreamMonitor(CameraStream("up_heatmap", up_c.base_topic, "affordance"),
                                    args.thumbs),
                      StreamMonitor(CameraStream("up_bev", up_d.base_topic, "affordance"),
                                    args.thumbs)]
        costmap_row: list[StreamMonitor] = []
        if args.costmap:
            costmap_row = [StreamMonitor(CameraStream(name, COSTMAP_TOPIC, "costmap"),
                                         args.thumbs) for name in ("costmap", "costmap_heat")]
            if args.navfn:
                costmap_row.append(StreamMonitor(CameraStream("navfn", COSTMAP_TOPIC, "color"),
                                                 args.thumbs))
        worker = AffordanceWorker(ckpt, *affordance, *costmap_row)
        affordance += costmap_row
    elif not args.no_detections:
        from src.img_processing.obj_detection import ObjectDetection
        detector = ObjectDetection()
        # Warm up (model load to GPU, first-call setup) before frames arrive.
        detector.apply_bounding_boxes(np.zeros((360, 640, 3), np.uint8))
        detections = {m.stream.name: StreamMonitor(detection_stream(m.stream), args.thumbs)
                      for m in sources if m.stream.kind == "color"}
    monitors = sources + list(detections.values()) + affordance

    rclpy.init(args=["viewer", *ros_args])
    node = Node("camera_stream_viewer")
    for m in sources:
        det = detections.get(m.stream.name)

        def on_image(msg: Image, m: StreamMonitor = m, det: StreamMonitor | None = det) -> None:
            img: np.ndarray = image_to_numpy(msg)        # (H, W, 3) uint8 RGB for color
            stamp = stamp_to_sec(msg.header.stamp)
            m.add(img, msg.encoding, stamp)
            if det is not None:
                # Copy so a detector that draws in place can't alter the color panel.
                # The detection panel's latency includes the detector's run time.
                boxed: np.ndarray = detector.apply_bounding_boxes(img.copy())
                det.add(boxed, "rgb8", stamp)
        node.create_subscription(Image, m.stream.base_topic, on_image,
                                 qos_profile_sensor_data)
        node.get_logger().info(f"{m.stream.name}: subscribed to {m.stream.base_topic}"
                               + (f" (+ {det.stream.name})" if det else ""))
    if worker is not None:
        from sensor_msgs.msg import CameraInfo
        up_c, up_d = GLIDE_STREAMS["up_color"], GLIDE_STREAMS["up_depth"]
        node.create_subscription(
            Image, up_c.base_topic,
            lambda msg: worker.add_color(image_to_numpy(msg), stamp_to_sec(msg.header.stamp)),
            qos_profile_sensor_data)
        node.create_subscription(
            Image, up_d.base_topic,
            lambda msg: worker.add_depth(image_to_numpy(msg), stamp_to_sec(msg.header.stamp)),
            qos_profile_sensor_data)
        if up_c.info_topic:
            node.create_subscription(
                CameraInfo, up_c.info_topic,
                lambda msg: worker.set_k(np.array(msg.k, float).reshape(3, 3)),
                qos_profile_sensor_data)
        if args.costmap:
            from nav_msgs.msg import OccupancyGrid, Odometry
            from rclpy.qos import QoSProfile

            def on_odom(msg: Odometry) -> None:
                q = msg.pose.pose.orientation
                yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y ** 2 + q.z ** 2))
                p = msg.pose.pose.position
                worker.add_odom(stamp_to_sec(msg.header.stamp), np.array([p.x, p.y, yaw]))

            def on_costmap(msg: OccupancyGrid) -> None:
                occ: np.ndarray = np.asarray(msg.data, np.int8).reshape(
                    msg.info.height, msg.info.width)                    # row = y, col = x
                o = msg.info.origin.position
                worker.set_costmap(stamp_to_sec(msg.header.stamp), occ,
                                   np.array([o.x, o.y]), float(msg.info.resolution))

            # Best effort accepts both reliable and best-effort odom publishers; the
            # costmap is reliable (Nav2 and the replay), and a volatile reliable
            # subscription also matches Nav2's transient-local publisher.
            node.create_subscription(Odometry, ODOM_TOPIC, on_odom, qos_profile_sensor_data)
            node.create_subscription(OccupancyGrid, COSTMAP_TOPIC, on_costmap,
                                     QoSProfile(depth=2))
        worker.start()
        node.get_logger().info(f"affordance: {up_c.base_topic} + {up_d.base_topic} "
                               f"+ {up_c.info_topic}"
                               + (f" + {ODOM_TOPIC} + {COSTMAP_TOPIC}" if args.costmap else ""))
    capture_buf: CaptureBuffer | None = None
    if args.controls:
        from sensor_msgs.msg import CameraInfo
        up_c, up_d = GLIDE_STREAMS["up_color"], GLIDE_STREAMS["up_depth"]
        capture_buf = CaptureBuffer()
        node.create_subscription(
            Image, up_c.base_topic,
            lambda msg: capture_buf.add_color(image_to_numpy(msg),
                                              stamp_to_sec(msg.header.stamp)),
            qos_profile_sensor_data)
        node.create_subscription(
            Image, up_d.base_topic,
            lambda msg: capture_buf.add_depth(image_to_numpy(msg),
                                              stamp_to_sec(msg.header.stamp)),
            qos_profile_sensor_data)
        if up_c.info_topic:
            node.create_subscription(
                CameraInfo, up_c.info_topic,
                lambda msg: capture_buf.set_k(np.array(msg.k, float).reshape(3, 3)),
                qos_profile_sensor_data)
    executor = SingleThreadedExecutor()
    executor.add_node(node)

    def spin() -> None:
        try:
            executor.spin()
        except ExternalShutdownException:
            pass                  # Ctrl-C / SIGINT shut the context down: normal stop

    spin_thread = threading.Thread(target=spin, daemon=True)
    spin_thread.start()
    t_start = time.time()

    swap: list[tuple[str, str]] = [("up_color", "up_heatmap")] if args.heatmap_top else []
    recorder = VideoRecorder(args.record, args.record_fps) if args.record else None
    try:
        if args.headless and recorder is not None:
            # Offscreen: refresh, draw and grab on our own clock.
            fig, update = build_window(monitors, args.depth_max, swap)
            started = False
            while rclpy.ok() and (args.duration is None
                                  or time.time() - t_start < args.duration):
                t_next = time.time() + 1 / args.record_fps
                update(0)
                started = started or any(m.recv for m in monitors)
                if started:               # start the video at the first frame
                    fig.canvas.draw()
                    recorder.grab(fig)
                time.sleep(max(t_next - time.time(), 0.0))
        elif args.headless:
            while rclpy.ok() and (args.duration is None
                                  or time.time() - t_start < args.duration):
                time.sleep(0.1)
        else:
            fig, update = build_window(monitors, args.depth_max, swap)
            if args.controls:
                def grab() -> CaptureFrame | None:
                    fr = capture_buf.frame()
                    if fr is not None and worker is not None:
                        fr.heat = worker.heat_for(fr.rgb)
                    return fr

                extra = {"checkpoint": str(ckpt)} if worker is not None else {}
                fig_c = plt.figure(figsize=(7.5, 1.9))
                fig_c.canvas.manager.set_window_title("Glide replay controls")
                controls = ReplayControls(
                    node, [fig_c.add_axes((0.03 + 0.32 * i, 0.5, 0.29, 0.42))
                           for i in range(3)],
                    grab, args.capture_dir, args.capture_tag, extra, figure=fig)
                txt = fig_c.text(0.03, 0.24, "", family="monospace", fontsize=8, va="center")

                def show_status() -> None:
                    if txt.get_text() != controls.status():
                        txt.set_text(controls.status())
                        fig_c.canvas.draw_idle()

                status_timer = fig_c.canvas.new_timer(interval=250)
                status_timer.add_callback(show_status)
                status_timer.start()
                # Closing either window ends the viewer.
                for f in (fig, fig_c):
                    f.canvas.mpl_connect("close_event", lambda _e: plt.close("all"))
            # Poll at ~30 Hz and redraw only when a stream has a new frame, so each
            # panel runs at its own camera's rate and a paused replay costs ~nothing.
            # (FuncAnimation without blitting redraws the whole figure every tick:
            # a full CPU core even with no new frames.)
            poller = fig.canvas.new_timer(interval=33)
            poller.add_callback(lambda: fig.canvas.draw_idle() if update(0) else None)
            poller.start()
            if recorder is not None:
                # Grab what was last drawn; starts once any stream has delivered.
                rec_timer = fig.canvas.new_timer(interval=int(1000 / args.record_fps))
                rec_timer.add_callback(
                    lambda: recorder.grab(fig) if any(m.recv for m in monitors) else None)
                rec_timer.start()
            if args.duration is not None:
                closer = fig.canvas.new_timer(interval=int(args.duration * 1000))
                closer.single_shot = True
                closer.add_callback(lambda: (poller.stop(), plt.close("all")))
                closer.start()
            plt.show()
            poller.stop()
            if args.snapshot:
                args.snapshot.parent.mkdir(parents=True, exist_ok=True)
                fig.savefig(args.snapshot, dpi=90)
                print(f"saved window snapshot {args.snapshot}")
    except KeyboardInterrupt:
        pass
    finally:
        if worker is not None:
            worker.stop()
        if recorder is not None:
            recorder.close()
        executor.shutdown()
        if rclpy.ok():
            rclpy.shutdown()
        # Exiting while the spin thread is still inside rclpy aborts the process
        # ("terminate called without an active exception").
        spin_thread.join(timeout=2.0)
        node.destroy_node()

    for m in monitors:
        print(f"{m.stream.name}: received {len(m.recv)} frames on {m.stream.base_topic}")
    if args.plot:
        matplotlib.use("Agg", force=True)
        save_report(monitors, args.plot, args.depth_max)
    return 0 if any(m.recv for m in monitors) else 1


if __name__ == "__main__":
    sys.exit(main())
