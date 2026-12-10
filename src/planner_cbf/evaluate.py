"""Run the planner over exported frames and score it (the paper's evaluation).

Frames come from ``demos/cbf/export_frames.py`` (``data/cbf_frames/<bag>/``): the
costmap with seat cells and the robot pose for every few up color frames of a bag. Each
frame is planned independently, as the live viewer does.

Two kinds of planning problem:

- *Current pose* (:func:`run_sequence`): plan from the robot's pose at the frame, as the
  live viewer does. By the time a seat is in the costmap the person is usually close to
  it, so these paths are short (median well under 1 m).
- *Approach* (:func:`approach_problems`, :func:`run_approaches`): plan on a frame's
  costmap from the pose the robot had ``lead_s`` seconds **earlier**, i.e. as if the seat
  had been seen from there. The person's actual walk between the two poses is the
  reference (:attr:`Approach.walked`). These are the 2-5 m approaches the paper evaluates.

Metrics per frame (:class:`FrameResult`), following the proposal: success (a branch
reached the goal region), planning time, path length (the branch's rollout, m), lowest
clearance on the path, goal validity (the path ends in a goal cell), plus the clearance
at the robot and the yaw rate before/after the safety filter.

The proposal's "collisions" (path points with ``h < 0``) can't happen any more, except
on the way out of a start already inside the buffer: the path is the branch itself, and
every rollout state passed the ``h`` check. The safety
metric is instead how often that check had to cut a rollout short
(:attr:`FrameResult.clearance_stops` of :attr:`FrameResult.rollouts`): each cut is a
motion that would have entered the buffer. Without a filter the check is all that
keeps the tree safe; with the CBF it should rarely fire.

Examples
--------
::

    from src.planner_cbf.evaluate import load_frames, run_sequence, summarize
    fs = load_frames(Path("data/cbf_frames/rosbag2_alpha_033_2026-11-25_23-29-23"))
    results = run_sequence(fs, NoOpFilter())
    print(summarize(results))
    print(summarize(run_approaches(fs, NoOpFilter())))    # plans from 3 s earlier
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import numpy.typing as npt

from .glide_model import GlideLimits
from .goals import HEAT_PLACEHOLDER_VAL, REACH_M, in_goal
from .pipeline import Plan, plan
from .rrt import RRTParams
from .safety import SafetyFilter


@dataclass
class FrameSet:
    """One exported bag (see ``demos/cbf/export_frames.py`` for the fields' units)."""

    name: str
    folder: Path
    t: npt.NDArray[np.float64]              # (N,) s since the first up color frame
    occupancy: npt.NDArray[np.int8]         # (N, H, W) with seat cells = -100
    origin: npt.NDArray[np.float64]         # (N, 2) m
    pose: npt.NDArray[np.float64]           # (N, 3) x m, y m, yaw rad
    speed: npt.NDArray[np.float64]          # (N,) m/s
    resolution: float                       # m
    meta: dict[str, object] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.t)

    def overlay_path(self, i: int) -> Path:
        """JPEG of frame ``i``'s color + heatmap (320x180)."""
        return self.folder / "overlay" / f"{i:04d}.jpg"


def load_frames(folder: Path) -> FrameSet:
    """Load ``frames.npz`` + ``meta.json`` from an export folder."""
    d = np.load(folder / "frames.npz")
    meta = json.loads((folder / "meta.json").read_text())
    return FrameSet(str(meta.get("bag", folder.name)), folder, d["t"], d["occupancy"],
                    d["origin"], d["pose"], d["speed"], float(d["resolution"]), meta)


@dataclass
class FrameResult:
    """Scores of one planned frame (lengths m, times ms, rates rad/s)."""

    index: int
    t: float
    has_goal: bool
    success: bool
    rrt_ms: float
    total_ms: float
    nodes: int
    iterations: int
    length_m: float
    min_h: float               # lowest h on the path, m (inf without a path)
    rollouts: int              # rollouts simulated while growing the tree
    clearance_stops: int       # rollouts the h check cut short (would enter the buffer)
    goal_valid: bool           # path ends in a goal cell
    h_robot: float
    omega_nom: float
    omega_safe: float
    speed: float               # walking speed at the frame, m/s
    v_safe: float = math.nan   # speed after the filter (braked), m/s
    start: int = -1            # approach problems: frame whose pose was the start


def score(i: int, t: float, speed: float, p: Plan) -> FrameResult:
    """Metrics of one :class:`~.pipeline.Plan`."""
    ok = p.rrt.success and len(p.path) > 0
    end_ok = ok and in_goal(p.goals, p.field, float(p.path[-1, 0]), float(p.path[-1, 1]))
    return FrameResult(i, t, p.has_goal, p.rrt.success, p.ms["rrt"], p.ms["total"],
                       len(p.rrt.tree.states), p.rrt.iterations, p.path_length,
                       p.path_min_h, p.rrt.rollouts, p.rrt.clearance_stops, end_ok,
                       p.h_robot, p.omega_nom, p.omega_safe, speed, p.v_safe)


def plan_frame(fs: FrameSet, i: int, safety: SafetyFilter, lim: GlideLimits = GlideLimits(),
               params: RRTParams = RRTParams(), reach_m: float = REACH_M) -> Plan:
    """Plan on frame ``i`` of a :class:`FrameSet` (filter input: the measured speed)."""
    return plan(fs.occupancy[i], fs.origin[i], fs.resolution, fs.pose[i], safety, lim, params,
                reach_m=reach_m, v_nom=float(fs.speed[i]))


def run_sequence(fs: FrameSet, safety: SafetyFilter, lim: GlideLimits = GlideLimits(),
                 params: RRTParams = RRTParams(), reach_m: float = REACH_M
                 ) -> list[FrameResult]:
    """Plan on every frame of a set and score each (see the module docstring)."""
    return [score(i, float(fs.t[i]), float(fs.speed[i]),
                  plan_frame(fs, i, safety, lim, params, reach_m)) for i in range(len(fs))]


APPROACH_LEAD_S: float = 3.0     # s, how much earlier the approach start pose is
APPROACH_TOL_S: float = 0.5      # s, allowed mismatch to lead_s (frames are ~0.3 s apart)
APPROACH_BORDER_M: float = 0.3   # m, the start must be this far inside the costmap


@dataclass
class Approach:
    """One approach problem: frame ``goal``'s costmap, frame ``start``'s pose.

    Attributes
    ----------
    start, goal : int
        Frame indices; ``t[goal] - t[start]`` is about the lead time.
    lead_s : float
        Actual ``t[goal] - t[start]``, s.
    walked : np.ndarray
        (K, 2) the person's poses from ``start`` to ``goal`` (odom, m): what they did.
    """

    start: int
    goal: int
    lead_s: float
    walked: npt.NDArray[np.float64]

    @property
    def walked_m(self) -> float:
        """Length of the walked path, m."""
        return float(np.linalg.norm(np.diff(self.walked, axis=0), axis=1).sum())


def approach_problems(fs: FrameSet, lead_s: float = APPROACH_LEAD_S,
                      tol_s: float = APPROACH_TOL_S, border_m: float = APPROACH_BORDER_M
                      ) -> list[Approach]:
    """Approach problems of a frame set: every frame with seat cells, started earlier.

    Parameters
    ----------
    fs : FrameSet
    lead_s : float
        How long before the goal frame the start pose is, s.
    tol_s : float
        Skip a goal frame if no frame is within ``tol_s`` of ``t - lead_s``.
    border_m : float
        Skip it if the start pose is closer than this to the edge of the goal frame's
        costmap (it is a rolling window around the robot, 7 m wide in our bags).

    Returns
    -------
    list of Approach
        In goal-frame order. Frames whose start pose is already in the goal region are
        kept here and dropped by :func:`run_approaches` (no planning needed).

    Notes
    -----
    The costmap is the goal frame's (what was known once the seat was seen); cells the
    robot hadn't observed are unknown and, as everywhere, free. With ~0.8 m/s walking
    the start is ~2.5 m back for ``lead_s = 3``, inside the 3.5 m half-window.
    """
    out: list[Approach] = []
    hw = 0.5 * fs.resolution * np.array(fs.occupancy.shape[2:0:-1], np.float64)  # (x, y) m
    for j in range(len(fs)):
        if not (fs.occupancy[j] == HEAT_PLACEHOLDER_VAL).any():
            continue
        i = int(np.argmin(np.abs(fs.t - (fs.t[j] - lead_s))))
        if i >= j or abs(fs.t[j] - fs.t[i] - lead_s) > tol_s:
            continue
        centre: npt.NDArray[np.float64] = fs.origin[j] + hw
        if np.any(np.abs(fs.pose[i, :2] - centre) > hw - border_m):
            continue
        out.append(Approach(i, j, float(fs.t[j] - fs.t[i]), fs.pose[i:j + 1, :2].copy()))
    return out


def plan_approach(fs: FrameSet, a: Approach, safety: SafetyFilter,
                  lim: GlideLimits = GlideLimits(), params: RRTParams = RRTParams(),
                  reach_m: float = REACH_M) -> Plan:
    """Plan an :class:`Approach`: frame ``a.goal``'s costmap from ``a.start``'s pose."""
    return plan(fs.occupancy[a.goal], fs.origin[a.goal], fs.resolution, fs.pose[a.start],
                safety, lim, params, reach_m=reach_m, v_nom=float(fs.speed[a.start]))


def run_approaches(fs: FrameSet, safety: SafetyFilter, lim: GlideLimits = GlideLimits(),
                   params: RRTParams = RRTParams(), lead_s: float = APPROACH_LEAD_S,
                   reach_m: float = REACH_M) -> list[FrameResult]:
    """Plan and score every approach problem of a set (``index`` = goal frame).

    Problems whose start is already in the goal region are skipped, so every result
    needs a real approach.
    """
    out: list[FrameResult] = []
    for a in approach_problems(fs, lead_s):
        p = plan_approach(fs, a, safety, lim, params, reach_m)
        if in_goal(p.goals, p.field, float(p.pose[0]), float(p.pose[1])):
            continue
        r = score(a.goal, float(fs.t[a.goal]), float(fs.speed[a.start]), p)
        r.start = a.start
        out.append(r)
    return out


def summarize(results: list[FrameResult]) -> dict[str, float]:
    """Aggregate scores over the frames that had a goal region.

    Returns
    -------
    dict
        ``frames``, ``with_goal``, ``success_rate`` (of frames with a goal),
        ``rrt_ms_median``, ``total_ms_median``, ``length_m_median``, ``min_h_median``
        (successful frames), ``clearance_stop_rate`` (rollouts the ``h`` check cut short,
        of all rollouts on frames with a goal), ``goal_valid_rate`` (of successful frames),
        ``braked_rate`` / ``steered_rate`` (frames with a goal whose tracking command the
        filter slowed / turned differently).
    """
    g = [r for r in results if r.has_goal]
    s = [r for r in g if r.success]

    def med(v: list[float]) -> float:
        return float(np.median(v)) if v else math.nan

    return {"frames": len(results), "with_goal": len(g),
            "success_rate": len(s) / len(g) if g else math.nan,
            "rrt_ms_median": med([r.rrt_ms for r in g]),
            "total_ms_median": med([r.total_ms for r in g]),
            "length_m_median": med([r.length_m for r in s]),
            "min_h_median": med([r.min_h for r in s]),
            "clearance_stop_rate": (sum(r.clearance_stops for r in g)
                                    / max(1, sum(r.rollouts for r in g)) if g else math.nan),
            "goal_valid_rate": sum(r.goal_valid for r in s) / len(s) if s else math.nan,
            "braked_rate": sum(r.v_safe < r.speed - 1e-3 for r in g) / len(g) if g else math.nan,
            "steered_rate": (sum(abs(r.omega_safe - r.omega_nom) > 1e-3 for r in g) / len(g)
                             if g else math.nan)}
