"""One planning step: costmap with seat cells + pose -> tree, path spline, safe command.

Examples
--------
::

    from src.planner_cbf.pipeline import plan
    from src.planner_cbf.safety import NoOpFilter
    p = plan(altered, origin, res, pose, NoOpFilter())   # altered: bev2costmap output
    p.v_safe, p.omega_safe  # m/s (brakes), rad/s: the Twist the Glide would be sent
    p.spline, p.spline_h    # (K, 2) path spline, m; clearance along it, m

Notes
-----
Order: clearance field (:class:`~.safety.ObstacleField`) -> goal region
(:func:`~.goals.goal_region`) -> CBF-RRT (:func:`~.rrt.plan_rrt`) -> spline of the
branch (:func:`~.spline.path_spline`) -> lookahead tracking (:func:`~.spline.track`)
-> safety filter on that command (with the person's speed as ``v_nom``). Pose and costmap must share a frame (odom; see
CLAUDE.md on the costmap's ``map`` vs ``odom``).
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from .glide_model import GlideLimits
from .goals import REACH_M, goal_region, hot_cells
from .rrt import RRTParams, RRTResult, plan_rrt
from .safety import ObstacleField, SafetyFilter
from .spline import length, path_spline, track


@dataclass
class Plan:
    """Everything one planning step computed (for the planner's user and the plots).

    Attributes
    ----------
    occupancy : np.ndarray
        (H, W) int8 costmap planned on (with seat cells).
    field : ObstacleField
    seats, goals : np.ndarray
        (H, W) bool seat cells and goal cells.
    pose : np.ndarray
        (3,) robot x, y (m), yaw (rad).
    rrt : RRTResult
    spline : np.ndarray
        (K, 2) path spline, m (empty if no path).
    spline_h : np.ndarray
        (K,) barrier along the spline, m.
    target : np.ndarray
        (2,) lookahead point, m.
    omega_nom, omega_safe : float
        Tracking yaw rate before and after the safety filter, rad/s.
    v_nom, v_safe : float
        Speed before (the person's) and after the safety filter (braked), m/s.
    h_robot : float
        Barrier at the robot, m.
    filter_name : str
    ms : dict
        Timings, ms: ``field``, ``goals``, ``rrt``, ``total``.
    """

    occupancy: npt.NDArray[np.int8]
    field: ObstacleField
    seats: npt.NDArray[np.bool_]
    goals: npt.NDArray[np.bool_]
    pose: npt.NDArray[np.float64]
    rrt: RRTResult
    spline: npt.NDArray[np.float64]
    spline_h: npt.NDArray[np.float64]
    target: npt.NDArray[np.float64]
    omega_nom: float
    omega_safe: float
    v_nom: float
    v_safe: float
    h_robot: float
    filter_name: str
    ms: dict[str, float]

    @property
    def has_goal(self) -> bool:
        """True if the costmap had any goal cell."""
        return bool(self.goals.any())

    @property
    def spline_length(self) -> float:
        """Spline length, m."""
        return length(self.spline)

    @property
    def spline_min_h(self) -> float:
        """Lowest clearance along the spline, m (inf if no spline)."""
        return float(self.spline_h.min()) if len(self.spline_h) else float("inf")


def plan(occupancy: npt.NDArray[np.int8], origin: npt.NDArray[np.float64], resolution: float,
         pose: npt.NDArray[np.float64], safety: SafetyFilter,
         lim: GlideLimits = GlideLimits(), params: RRTParams = RRTParams(),
         reach_m: float = REACH_M, lookahead_m: float = 0.8,
         v_nom: float | None = None) -> Plan:
    """Plan from ``pose`` to the seat goal region of one costmap.

    Parameters
    ----------
    occupancy : np.ndarray
        (H, W) int8 OccupancyGrid after ``bev2costmap`` (row = y, col = x).
    origin : np.ndarray
        (2,) odom corner of cell [0, 0], m.
    resolution : float
        m per cell.
    pose : np.ndarray
        (3,) robot x, y (m), yaw (rad), same frame as the costmap.
    safety : SafetyFilter
        Used in the tree's rollouts and on the tracking command.
    lim : GlideLimits
    params : RRTParams
    reach_m : float
        Goal radius around seat cells, m.
    lookahead_m : float
        Tracking lookahead along the spline, m.
    v_nom : float, optional
        The person's current speed, m/s, for the tracking command's filter; default
        ``lim.v_plan``. (Tree rollouts always use ``lim.v_plan``.)

    Returns
    -------
    Plan
    """
    t0 = time.perf_counter()
    pose = np.asarray(pose, np.float64)[:3]
    fld = ObstacleField.from_occupancy(occupancy, origin, resolution)
    t1 = time.perf_counter()
    seats = hot_cells(occupancy)
    goals = goal_region(occupancy, fld, reach_m)
    t2 = time.perf_counter()
    res = plan_rrt(pose, goals, fld, safety, lim, params)
    t3 = time.perf_counter()
    spline = path_spline(res.waypoints)
    spline_h = fld.h_many(spline) if len(spline) else np.empty(0)
    w_nom, target = track(spline, pose, lookahead_m, w_max=lim.w_max)
    v_in = lim.v_plan if v_nom is None or not np.isfinite(v_nom) else float(v_nom)
    v_safe, w_safe = safety(pose, v_in, w_nom, fld, lim)
    t4 = time.perf_counter()
    ms = {"field": 1e3 * (t1 - t0), "goals": 1e3 * (t2 - t1), "rrt": 1e3 * (t3 - t2),
          "total": 1e3 * (t4 - t0)}
    return Plan(occupancy, fld, seats, goals, pose, res, spline, spline_h, target, w_nom,
                w_safe, v_in, v_safe, fld.h(pose[0], pose[1]), safety.name, ms)
