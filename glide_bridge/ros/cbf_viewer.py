#!/usr/bin/env python3
"""Live matplotlib figure of the CBF-RRT planner (:mod:`src.planner_cbf`) on Glide topics.

Subscribes to what the replay (or, later, ``live_source``) publishes: the up color and
depth images, the up camera's ``camera_info``, ``/odom`` and ``/local_costmap/costmap``.
For each new up color frame a worker thread runs the affordance model (heatmap), projects
it to the BEV with the nearest depth frame, marks the hot cells in the nearest costmap
(:func:`src.model.bev.bev2costmap`, robot at the ``/odom`` pose nearest the depth stamp)
and plans to them (:func:`src.planner_cbf.pipeline.plan`). The figure shows:

- top left: up color + predicted sittability heatmap;
- right: the costmap with seat cells, goal region, ``h = 0``, the CBF-RRT tree, the
  chosen branch and the path spline, robot and lookahead point
  (:func:`src.planner_cbf.plot.draw_plan`);
- bottom left: the tracking yaw rate and the speed (the person's vs after the filter's
  braking) before/after the safety filter, and the clearance ``h`` at the robot and along
  the spline, over the last 30 s.

Nothing is published: the yaw rate is what the planner *would* send as ``angular.z``.
The safety filter is :class:`src.planner_cbf.safety.NoOpFilter` by default; ``--filter cbf``
selects :class:`src.planner_cbf.safety.LookaheadCBF`.

Examples
--------
::

    ./demos/cbf/stream_cbf.sh                        # replay + this viewer (preferred)
    source env/activate_ros.sh
    python -m glide_bridge.ros.cbf_viewer                       # with a replay running
    python -m glide_bridge.ros.cbf_viewer --record data/plots/cbf_stream.mp4
    python -m glide_bridge.ros.cbf_viewer --headless --duration 40 --save data/plots/cbf_stream.png

Notes
-----
Planning runs at the up color rate at most (~6 fps on the bags; frames that arrive while
the worker is busy are skipped, newest kept). The worker's timings are printed every
10 plans. Close the window (or Ctrl-C) to stop; ``--save`` writes the last figure.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import threading
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Callable

import numpy as np

from . import GLIDE_STREAMS
from .replay import COSTMAP_TOPIC, ODOM_TOPIC

os.environ.pop("QT_QPA_PLATFORM_PLUGIN_PATH", None)   # cv2's Qt plugins break pyplot's
import matplotlib  # noqa: E402

if TYPE_CHECKING:
    import matplotlib.figure

    from src.planner_cbf.glide_model import GlideLimits
    from src.planner_cbf.pipeline import Plan
    from src.planner_cbf.rrt import RRTParams

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


@dataclass
class Frame:
    """One worker output for the figure.

    Attributes
    ----------
    stamp : float
        Up color stamp, s.
    overlay : np.ndarray
        (H, W, 3) uint8 RGB, color + heatmap.
    plan : src.planner_cbf.pipeline.Plan or None
        None until depth, intrinsics, odom and a costmap have all arrived.
    speed : float
        Walking speed from ``/odom`` pose displacement (:meth:`CbfWorker._speed`), m/s.
    ms : dict
        Timings, ms: ``heat``, ``bev``, ``plan``.
    waiting : str
        What the worker still lacks (empty once planning).
    """

    stamp: float
    overlay: np.ndarray
    plan: Plan | None
    speed: float
    ms: dict[str, float]
    waiting: str = ""


class CbfWorker:
    """Heatmap -> BEV -> costmap hot cells -> CBF-RRT, on a thread; newest frame only.

    Parameters
    ----------
    ckpt : Path
        Affordance model checkpoint.
    filter_name : str
        Safety filter (:data:`src.planner_cbf.safety.FILTERS`).
    lim : src.planner_cbf.glide_model.GlideLimits
    params : src.planner_cbf.rrt.RRTParams
    reach_m : float
        Goal radius around seat cells, m.
    """

    def __init__(self, ckpt: Path, filter_name: str, lim: GlideLimits, params: RRTParams,
                 reach_m: float) -> None:
        from src.model.infer import HeatmapPredictor
        from src.planner_cbf.safety import make_filter
        self.predict = HeatmapPredictor(ckpt)
        self.predict(np.zeros((360, 640, 3), np.uint8))     # warm up before frames arrive
        self.safety = make_filter(filter_name)
        self.lim, self.params, self.reach_m = lim, params, reach_m
        self._color: tuple[float, np.ndarray] | None = None
        self._depth: deque[tuple[float, np.ndarray]] = deque(maxlen=12)
        self._k: np.ndarray | None = None
        # (stamp s, (4,) x m, y m, yaw rad, v m/s)
        self._odom: deque[tuple[float, np.ndarray]] = deque(maxlen=400)
        # (stamp s, (H, W) int8 occupancy, (2,) origin m, resolution m)
        self._costmaps: deque[tuple[float, np.ndarray, np.ndarray, float]] = deque(maxlen=60)
        self._cv = threading.Condition()
        self._stop = False
        self.latest: Frame | None = None
        self.n_plans = 0
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        """Start the worker thread."""
        self._thread.start()

    def stop(self) -> None:
        """Stop the worker thread (waits up to 2 s)."""
        with self._cv:
            self._stop = True
            self._cv.notify()
        self._thread.join(timeout=2.0)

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

    def add_odom(self, stamp: float, state: np.ndarray) -> None:
        """Odom: (4,) x (m), y (m), yaw (rad, CCW from +x), twist.linear.x (m/s, unused)."""
        with self._cv:
            self._odom.append((stamp, state))

    def set_costmap(self, stamp: float, occupancy: np.ndarray, origin: np.ndarray,
                    resolution: float) -> None:
        """Costmap: (H, W) int8 OccupancyGrid values, cell [0, 0] corner (m), m/cell."""
        with self._cv:
            self._costmaps.append((stamp, occupancy, origin, resolution))

    def _speed(self, t: float, half_window_s: float = 0.25) -> float:
        """Walking speed at ``t`` from odom pose displacement over ``t +- half_window_s``, m/s.

        Notes
        -----
        ``v = |p(t + w) - p(t - w)| / (t_b - t_a)`` with the odom samples nearest each end.
        The bags' ``twist.linear.x`` isn't usable (median ~2.7 m/s on 11-25 23-29 while
        the pose moves ~0.7 m/s), and single-step pose differences spike, hence the window.
        """
        with self._cv:
            od = list(self._odom)
        if len(od) < 2:
            return float("nan")
        a = min(od, key=lambda o: abs(o[0] - (t - half_window_s)))
        b = min(od, key=lambda o: abs(o[0] - (t + half_window_s)))
        if b[0] - a[0] < 0.1:
            return float("nan")
        return float(np.hypot(*(b[1][:2] - a[1][:2])) / (b[0] - a[0]))

    def _run(self) -> None:
        from src.model.bev import CELL, UpFrame, bev, bev2costmap
        from src.model.infer import overlay
        from src.planner_cbf.pipeline import plan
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
            t0 = time.perf_counter()
            heat: np.ndarray = self.predict(rgb)                     # (H, W) float [0, 1]
            t1 = time.perf_counter()
            ms = {"heat": 1e3 * (t1 - t0)}
            over = overlay(rgb, heat)
            speed = self._speed(depth[0]) if depth is not None else float("nan")
            missing = [name for name, v in (("depth", depth), ("camera_info", k),
                                            ("/odom", odom), ("costmap", costmap)) if v is None]
            if depth is not None and depth[1].shape != rgb.shape[:2]:
                missing.append("depth size == color size")
            if missing:
                self.latest = Frame(stamp, over, None, speed, ms, "waiting for " + ", ".join(missing))
                continue
            _, occ, origin, res = costmap
            if abs(res - CELL) > 1e-6:
                if not warned:
                    print(f"costmap resolution {res} m != BEV cell {CELL} m; "
                          f"bev2costmap needs them equal, skipping", file=sys.stderr)
                    warned = True
                continue
            frame = UpFrame(0.0, rgb, depth[1], k, depth[0] - stamp)
            _, (bev_heat,), _ = bev(frame, [heat])
            pose = odom[1][:3]
            altered = bev2costmap(bev_heat, occ.copy(), res, pose, origin)
            t2 = time.perf_counter()
            pl = plan(altered, origin, res, pose, self.safety, self.lim, self.params,
                      reach_m=self.reach_m, v_nom=speed)
            t3 = time.perf_counter()
            ms.update(bev=1e3 * (t2 - t1), plan=1e3 * (t3 - t2))
            self.latest = Frame(stamp, over, pl, speed, ms)
            self.n_plans += 1
            if self.n_plans % 10 == 0:
                print(f"plan {self.n_plans}: heat {ms['heat']:.0f} ms, bev {ms['bev']:.0f} ms, "
                      f"plan {ms['plan']:.0f} ms (rrt {pl.ms['rrt']:.0f}); "
                      f"{'path' if pl.rrt.success else 'no path'}"
                      f"{'' if pl.has_goal else ' (no seat)'}", flush=True)


def build_figure(worker: CbfWorker, view_m: float | None
                 ) -> tuple[matplotlib.figure.Figure, Callable[[int], bool]]:
    """The demo figure and its ``update()`` (redraws when the worker has a new frame).

    Parameters
    ----------
    worker : CbfWorker
    view_m : float, optional
        Half-width of the costmap view around the robot, m (None = whole costmap).

    Returns
    -------
    fig : matplotlib.figure.Figure
    update : callable
        ``update(_frame_no) -> bool``: True if it redrew.
    """
    import matplotlib.pyplot as plt

    from src.planner_cbf.plot import HistoryPoint, draw_history, draw_plan, summary

    fig = plt.figure(figsize=(16, 9.5))
    gs = fig.add_gridspec(4, 2, width_ratios=[1.0, 1.05],
                          height_ratios=[1.15, 0.45, 0.45, 0.45])
    ax_cam = fig.add_subplot(gs[0, 0])
    ax_w = fig.add_subplot(gs[1, 0])
    ax_v = fig.add_subplot(gs[2, 0], sharex=ax_w)
    ax_h = fig.add_subplot(gs[3, 0], sharex=ax_w)
    ax_map = fig.add_subplot(gs[:, 1])
    hist: list[HistoryPoint] = []
    shown: list[float] = [-1.0]
    t_first: list[float] = []
    ax_cam.set_title("waiting for /camera_up/color/image_raw ...")
    ax_cam.axis("off")

    def update(_: int) -> bool:
        f = worker.latest
        if f is None or f.stamp == shown[0]:
            return False
        shown[0] = f.stamp
        if not t_first:
            t_first.append(f.stamp)
        t_rel = f.stamp - t_first[0]
        ax_cam.cla()
        ax_cam.imshow(f.overlay)
        ax_cam.axis("off")
        v = f"{f.speed:.2f} m/s" if math.isfinite(f.speed) else "n/a"
        ax_cam.set_title(f"up color + sittability heatmap  (t = {t_rel:.1f} s, "
                         f"walking speed {v}; heat {f.ms['heat']:.0f} ms)", fontsize=9)
        ax_map.cla()
        if f.plan is None:
            ax_map.set_title(f.waiting, fontsize=9)
            ax_map.axis("off")
        else:
            p = f.plan
            draw_plan(ax_map, p, view_m=view_m)
            ax_map.set_title(summary(p) + f"\nBEV {f.ms['bev']:.0f} ms, plan {f.ms['plan']:.0f} ms",
                             fontsize=9)
            hist.append(HistoryPoint(t_rel, p.omega_nom, p.omega_safe, p.h_robot,
                                     p.spline_min_h, p.rrt.success, p.v_nom, p.v_safe))
        for a in (ax_w, ax_v, ax_h):
            a.cla()
        draw_history(ax_w, ax_h, hist, ax_v=ax_v, v_max=worker.lim.v_max)
        return True

    fig.tight_layout()
    return fig, update


def parse_args(argv: Sequence[str] | None) -> tuple[argparse.Namespace, list[str]]:
    """Parse our options; everything else (``--ros-args ...``) is passed to rclpy."""
    from src.planner_cbf.glide_model import GlideLimits
    from src.planner_cbf.rrt import RRTParams
    from src.planner_cbf.safety import FILTERS
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--affordance", default="latest", metavar="CKPT",
                   help="model checkpoint (default: newest data/runs/*/best.pt)")
    p.add_argument("--filter", default="noop", choices=sorted(FILTERS),
                   help="safety filter (default: noop, the pass-through placeholder)")
    p.add_argument("--reach", type=float, default=1.0, help="goal radius around seats, m")
    p.add_argument("--v-plan", type=float, default=GlideLimits().v_plan,
                   help="speed used to roll out tree edges, m/s")
    p.add_argument("--v-max", type=float, default=GlideLimits().v_max,
                   help="speed bound the safety filter must hold for, m/s")
    p.add_argument("--budget", type=float, default=RRTParams().time_budget_s,
                   help="RRT time limit per plan, s")
    p.add_argument("--iters", type=int, default=RRTParams().max_iter, help="RRT iterations")
    p.add_argument("--view", type=float, default=None, metavar="M",
                   help="show only M m around the robot (default: the whole costmap)")
    p.add_argument("--record", type=Path, default=None, help="also write the figure as a video")
    p.add_argument("--record-fps", type=float, default=6.0)
    p.add_argument("--save", type=Path, default=None, help="save the last figure as an image")
    p.add_argument("--headless", action="store_true", help="no window (with --duration)")
    p.add_argument("--duration", type=float, default=None, help="stop after this many s")
    return p.parse_known_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point: ``python -m glide_bridge.ros.cbf_viewer [options]``."""
    args, ros_args = parse_args(argv if argv is not None else sys.argv[1:])
    if args.headless:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import rclpy
    from nav_msgs.msg import OccupancyGrid, Odometry
    from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, qos_profile_sensor_data
    from sensor_msgs.msg import CameraInfo, Image

    from src.model.infer import latest_checkpoint
    from src.planner_cbf.glide_model import GlideLimits
    from src.planner_cbf.rrt import RRTParams

    from .image_msgs import image_to_numpy, stamp_to_sec
    from .viewer import VideoRecorder

    ckpt = latest_checkpoint() if args.affordance == "latest" else Path(args.affordance)
    print(f"affordance model: {ckpt}; safety filter: {args.filter}")
    lim = GlideLimits(v_max=args.v_max, v_plan=args.v_plan)
    params = replace(RRTParams(), max_iter=args.iters, time_budget_s=args.budget)
    worker = CbfWorker(ckpt, args.filter, lim, params, args.reach)

    rclpy.init(args=["cbf_viewer", *ros_args])
    node = Node("cbf_planner_viewer")
    up_c, up_d = GLIDE_STREAMS["up_color"], GLIDE_STREAMS["up_depth"]
    node.create_subscription(
        Image, up_c.base_topic,
        lambda msg: worker.add_color(image_to_numpy(msg), stamp_to_sec(msg.header.stamp)),
        qos_profile_sensor_data)
    node.create_subscription(
        Image, up_d.base_topic,
        lambda msg: worker.add_depth(image_to_numpy(msg), stamp_to_sec(msg.header.stamp)),
        qos_profile_sensor_data)
    node.create_subscription(
        CameraInfo, up_c.info_topic,
        lambda msg: worker.set_k(np.array(msg.k, float).reshape(3, 3)), qos_profile_sensor_data)

    def on_odom(msg: Odometry) -> None:
        q = msg.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y ** 2 + q.z ** 2))
        p = msg.pose.pose.position
        worker.add_odom(stamp_to_sec(msg.header.stamp),
                        np.array([p.x, p.y, yaw, msg.twist.twist.linear.x]))

    def on_costmap(msg: OccupancyGrid) -> None:
        occ: np.ndarray = np.asarray(msg.data, np.int8).reshape(
            msg.info.height, msg.info.width)                        # row = y, col = x
        o = msg.info.origin.position
        worker.set_costmap(stamp_to_sec(msg.header.stamp), occ, np.array([o.x, o.y]),
                           float(msg.info.resolution))

    # As the viewer: best effort odom; reliable volatile costmap (matches Nav2 and replay).
    node.create_subscription(Odometry, ODOM_TOPIC, on_odom, qos_profile_sensor_data)
    node.create_subscription(OccupancyGrid, COSTMAP_TOPIC, on_costmap, QoSProfile(depth=2))
    node.get_logger().info(f"subscribed: {up_c.base_topic}, {up_d.base_topic}, "
                           f"{up_c.info_topic}, {ODOM_TOPIC}, {COSTMAP_TOPIC}")
    worker.start()
    executor = SingleThreadedExecutor()
    executor.add_node(node)

    def spin() -> None:
        try:
            executor.spin()
        except ExternalShutdownException:
            pass

    threading.Thread(target=spin, daemon=True).start()
    fig, update = build_figure(worker, args.view)
    recorder = VideoRecorder(args.record, args.record_fps) if args.record else None
    t_start = time.time()
    try:
        if args.headless:
            while args.duration is None or time.time() - t_start < args.duration:
                if update(0):
                    fig.canvas.draw()
                    if recorder is not None:
                        recorder.grab(fig)
                time.sleep(0.05)
        else:
            from matplotlib.animation import FuncAnimation

            def tick(i: int) -> list:
                if update(i) and recorder is not None:
                    fig.canvas.draw()
                    recorder.grab(fig)
                if args.duration is not None and time.time() - t_start > args.duration:
                    plt.close(fig)
                return []

            anim = FuncAnimation(fig, tick, interval=100, cache_frame_data=False)  # noqa: F841
            plt.show()
    except KeyboardInterrupt:
        pass
    finally:
        if args.save is not None:
            args.save.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(args.save, dpi=80)
            print(f"saved {args.save}")
        if recorder is not None:
            recorder.close()
            print(f"saved {args.record} ({recorder.n_written} frames)")
        worker.stop()
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    print(f"{worker.n_plans} plans")
    return 0


if __name__ == "__main__":
    sys.exit(main())
