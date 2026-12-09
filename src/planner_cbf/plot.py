"""Matplotlib drawing of a :class:`~.pipeline.Plan`, shared by the ``demos/cbf`` scripts.

The costmap panel (:func:`draw_plan`) shows, in odom metres with +y up:

- the costmap: free white, cost in grays, blocked near-black, unknown light gray;
- seat cells (cyan) and the goal region (green);
- the barrier's zero level ``h = 0`` (red dashed): the robot centre must stay outside;
- the CBF-RRT tree (thin gray), the chosen branch's rollout (orange), and the path
  spline (blue, red where ``h < 0``: the spline cut a corner the tree didn't);
- the robot (red circle + heading) and the tracking lookahead point (blue dot).

:func:`draw_history` plots the command before/after the safety filter and the
clearance over time (two panels sharing the time axis; no dual y axes).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import matplotlib.axes
import matplotlib.patches
import numpy as np
import numpy.typing as npt
from matplotlib.collections import LineCollection

from .pipeline import Plan
from .safety import LETHAL

SEAT_RGB: tuple[float, float, float] = (0.0, 0.85, 0.95)
GOAL_RGB: tuple[float, float, float] = (0.30, 0.75, 0.35)
TREE_COLOR: str = "0.55"
BRANCH_COLOR: str = "#e8871e"
SPLINE_COLOR: str = "#2f6fd6"
UNSAFE_COLOR: str = "#d62728"
ROBOT_COLOR: str = "#d62728"
WALKED_COLOR: str = "#8e44ad"    # the person's actual walk (approach problems)
ROBOT_RADIUS_M: float = 0.2


def costmap_rgb(occupancy: npt.NDArray[np.int8], seats: npt.NDArray[np.bool_],
                goals: npt.NDArray[np.bool_]) -> npt.NDArray[np.float64]:
    """(H, W, 3) float RGB of a costmap with seat and goal cells painted, row 0 = lowest y."""
    occ = occupancy.astype(np.float64)
    gray = 1.0 - 0.6 * np.clip(occ, 0, LETHAL - 1) / (LETHAL - 1)       # free 1 -> 0.4
    img = np.repeat(gray[..., None], 3, axis=2)
    img[occupancy == -1] = 0.86
    img[occupancy >= LETHAL] = 0.12
    img[goals] = 0.55 * img[goals] + 0.45 * np.array(GOAL_RGB)
    img[seats] = SEAT_RGB
    return img


def draw_walked(ax: matplotlib.axes.Axes, xy: npt.NDArray[np.float64], lw: float = 1.0) -> None:
    """Overlay the person's actual walk (``(K, 2)`` odom m) on a :func:`draw_plan` axes.

    Dashed, ending in a star at the pose where the seat was in view (the goal frame).
    """
    ax.plot(xy[:, 0], xy[:, 1], color=WALKED_COLOR, ls=(0, (3, 2)), lw=lw, zorder=4)
    ax.plot(xy[-1, 0], xy[-1, 1], marker="*", color=WALKED_COLOR, ms=6 * max(lw, 0.6),
            ls="", zorder=4)


def draw_plan(ax: matplotlib.axes.Axes, p: Plan, title: str | None = None,
              view_m: float | None = None, lw: float = 1.0, labels: bool = True) -> None:
    """Draw one plan on a cleared axes (see the module docstring for the legend).

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    p : Plan
    title : str, optional
        Default: a summary of the plan (filter, success, sizes, timings, command).
    view_m : float, optional
        Half-width of a square view centred on the robot, m. Default: the whole map.
    lw : float
        Scale for line widths and marker sizes (about 0.5 for a paper column).
    labels : bool
        Label the axes ("odom x (m)", "odom y (m)").
    """
    fld = p.field
    ext = fld.extent()
    ax.imshow(costmap_rgb(p.occupancy, p.seats, p.goals), origin="lower", extent=ext,
              interpolation="nearest")
    h, w = fld.shape
    xs = fld.origin[0] + (np.arange(w) + 0.5) * fld.resolution
    ys = fld.origin[1] + (np.arange(h) + 0.5) * fld.resolution
    if fld.blocked.any():
        ax.contour(xs, ys, fld.dist_m - fld.margin, levels=[0.0], colors=UNSAFE_COLOR,
                   linewidths=1.0 * lw, linestyles="--")
    tree = p.rrt.tree
    segs = [e[:, :2] for e in tree.edges if len(e) > 1]
    if segs:
        ax.add_collection(LineCollection(segs, colors=TREE_COLOR, linewidths=0.7 * lw))
    if len(p.rrt.path):
        ax.plot(p.rrt.path[:, 0], p.rrt.path[:, 1], color=BRANCH_COLOR, lw=1.5 * lw)
        ax.plot(p.rrt.waypoints[:, 0], p.rrt.waypoints[:, 1], "o", color=BRANCH_COLOR, ms=3 * lw)
    if len(p.spline) > 1:
        pts = p.spline.reshape(-1, 1, 2)
        sp = np.concatenate([pts[:-1], pts[1:]], axis=1)
        bad = (p.spline_h[:-1] < 0) | (p.spline_h[1:] < 0)
        ax.add_collection(LineCollection(sp, colors=[UNSAFE_COLOR if b else SPLINE_COLOR
                                                     for b in bad], linewidths=2.5 * lw))
        ax.plot(*p.target, "o", color=SPLINE_COLOR, ms=8 * lw, mec="white", mew=1.5 * lw)
    x, y, yaw = (float(v) for v in p.pose)
    ax.add_patch(matplotlib.patches.Circle((x, y), ROBOT_RADIUS_M, fill=False,
                                           color=ROBOT_COLOR, lw=2 * lw))
    ax.arrow(x, y, 0.5 * math.cos(yaw), 0.5 * math.sin(yaw), color=ROBOT_COLOR, width=0.02 * lw,
             length_includes_head=True)
    if view_m is not None:
        ax.set_xlim(x - view_m, x + view_m)
        ax.set_ylim(y - view_m, y + view_m)
    else:
        ax.set_xlim(ext[0], ext[1])
        ax.set_ylim(ext[2], ext[3])
    ax.set_aspect("equal")
    if labels:
        ax.set_xlabel("odom x (m)")
        ax.set_ylabel("odom y (m)")
    ax.set_title(title if title is not None else summary(p), fontsize=9)


def summary(p: Plan) -> str:
    """Two-line description of a plan, for titles and logs."""
    r = p.rrt
    if not p.has_goal:
        state = "no seat in the costmap"
    elif r.success:
        state = (f"path {p.spline_length:.1f} m, min h on spline {p.spline_min_h:+.2f} m")
    else:
        state = "no path yet"
    return (f"CBF-RRT [{p.filter_name}]: {state}\n"
            f"{len(r.tree.states)} nodes / {r.iterations} it, {p.ms['total']:.0f} ms;  "
            f"v {p.v_nom:.2f} -> {p.v_safe:.2f} m/s, "
            f"omega {p.omega_nom:+.2f} -> {p.omega_safe:+.2f} rad/s;  "
            f"h(robot) {p.h_robot:+.2f} m")


@dataclass
class HistoryPoint:
    """One planning step for :func:`draw_history`; times in s, rates rad/s, h in m."""

    t: float
    omega_nom: float
    omega_safe: float
    h_robot: float
    spline_min_h: float
    success: bool
    v_nom: float = math.nan      # person's speed, m/s
    v_safe: float = math.nan     # after the filter (braked), m/s


def draw_history(ax_w: matplotlib.axes.Axes, ax_h: matplotlib.axes.Axes,
                 hist: Sequence[HistoryPoint], window_s: float | None = 30.0,
                 lw: float = 1.0, title: bool = True,
                 ax_v: matplotlib.axes.Axes | None = None, v_max: float | None = None
                 ) -> None:
    """Command (top) and clearance (bottom) over the last ``window_s`` seconds.

    Parameters
    ----------
    ax_w, ax_h : matplotlib.axes.Axes
        Cleared axes for the yaw rate and the barrier.
    ax_v : matplotlib.axes.Axes, optional
        Axes for the speed: the person's and the filtered (braked) one.
    v_max : float, optional
        Speed limit drawn on ``ax_v``, m/s.
    hist : sequence of HistoryPoint
        Oldest first.
    window_s : float, optional
        Time span shown, s, ending at the newest point (times shown relative to it).
        None: the whole history on its own time axis.
    lw : float
        Line width scale.
    title : bool
        Put the summary title on ``ax_w``.
    """
    if not hist:
        ax_w.set_title("waiting for the first plan ...", fontsize=9)
        return
    if window_s is None:
        pts = list(hist)
        t: npt.NDArray[np.float64] = np.array([q.t for q in pts])
        xlim = (float(t[0]), float(t[-1]))
        xlabel = "time (s)"
    else:
        t_end = hist[-1].t
        pts = [q for q in hist if q.t >= t_end - window_s]
        t = np.array([q.t - t_end for q in pts])
        xlim = (-window_s, 0.5)
        xlabel = "time relative to newest plan (s)"
    ax_w.plot(t, [q.omega_nom for q in pts], color="0.5", lw=2 * lw, label="nominal (tracking)")
    ax_w.plot(t, [q.omega_safe for q in pts], color=SPLINE_COLOR, lw=2 * lw, ls="--",
              label="after safety filter")
    ax_w.axhline(0, color="0.8", lw=0.8 * lw)
    ax_w.set_ylabel(r"$\omega$ (rad/s)")
    ax_w.set_ylim(-0.7, 0.7)
    ax_w.legend(loc="upper left", frameon=False)
    if title:
        ok = [q.success for q in pts]
        span = "whole sequence" if window_s is None else f"last {window_s:.0f} s"
        ax_w.set_title(f"command and clearance, {span} "
                       f"(path found in {sum(ok)}/{len(ok)} plans)", fontsize=9)
    if ax_v is not None:
        ax_v.plot(t, [q.v_nom for q in pts], color="0.5", lw=2 * lw, label="person")
        ax_v.plot(t, [q.v_safe for q in pts], color=SPLINE_COLOR, lw=2 * lw, ls="--",
                  label="after safety filter")
        if v_max is not None:
            ax_v.axhline(v_max, color=UNSAFE_COLOR, lw=1 * lw, ls="--")
        ax_v.set_ylabel("$v$ (m/s)")
        ax_v.set_ylim(bottom=0)
        ax_v.legend(loc="lower left", ncol=2, frameon=False)   # speeds sit near the top
    ax_h.plot(t, [q.h_robot for q in pts], color=ROBOT_COLOR, lw=2 * lw, label="$h$ at robot")
    sm = [q.spline_min_h if math.isfinite(q.spline_min_h) else np.nan for q in pts]
    ax_h.plot(t, sm, color=SPLINE_COLOR, lw=2 * lw, label="min $h$ on spline")
    ax_h.axhline(0, color=UNSAFE_COLOR, lw=1 * lw, ls="--")
    ax_h.set_ylabel("$h$ (m)")
    ax_h.set_xlabel(xlabel)
    ax_h.legend(loc="upper left", frameon=False)
    for a in (ax_w, ax_h) if ax_v is None else (ax_w, ax_v, ax_h):
        a.set_xlim(*xlim)
        a.grid(True, color="0.92", lw=0.6 * lw)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
