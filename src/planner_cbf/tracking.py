"""Following the planned path: lookahead pursuit along the tree's branch.

Notes
-----
The path is the chosen branch's dense rollout states (:attr:`.rrt.RRTResult.path`, one
state every ``dt`` = 0.1 s, about 5 cm apart at the planning speed). Each of them was
simulated with the safety filter and passed the rollout's ``h`` check, so the path keeps
the tree's clearance. There is no smoothing step: an earlier version fitted a cubic
B-spline through the branch's nodes, which cut corners and could enter the buffer the
tree had kept out of.

Tracking (:func:`track`): aim at the point ``lookahead_m`` further along the path from
the closest one, ``omega = clip(k * wrap(heading to it - yaw), +-w_max)``, as
:func:`src.nav.navfn.steer` does on its field.
"""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt

from .glide_model import heading_control


def length(pts: npt.NDArray[np.float64]) -> float:
    """Polyline length, m."""
    return float(np.hypot(*np.diff(pts, axis=0).T).sum()) if len(pts) > 1 else 0.0


def track(path: npt.NDArray[np.float64], pose: npt.NDArray[np.float64],
          lookahead_m: float = 0.8, k: float = 1.0, w_max: float = 0.6
          ) -> tuple[float, npt.NDArray[np.float64]]:
    """Nominal yaw rate that follows the path (lookahead pursuit).

    Parameters
    ----------
    path : np.ndarray
        (K, 2) points along the path, m (spacing need not be even).
    pose : np.ndarray
        (3,) robot x, y (m), yaw (rad).
    lookahead_m : float
        Arc length ahead of the closest path point to aim at, m.
    k : float
        Gain, (rad/s) per rad of heading error.
    w_max : float
        Yaw-rate limit, rad/s.

    Returns
    -------
    omega : float
        rad/s (0 for an empty path).
    target : np.ndarray
        (2,) lookahead point, m (the robot position if the path is empty).
    """
    if len(path) == 0:
        return 0.0, np.asarray(pose[:2], np.float64)
    i0 = int(np.argmin(np.hypot(path[:, 0] - pose[0], path[:, 1] - pose[1])))
    seg = np.hypot(*np.diff(path[i0:], axis=0).T) if len(path) - i0 > 1 else np.empty(0)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    j = i0 + int(np.searchsorted(s, lookahead_m))
    target = path[min(j, len(path) - 1)]
    if math.hypot(target[0] - pose[0], target[1] - pose[1]) < 1e-6:
        return 0.0, target
    return heading_control(pose, target, k, w_max), target
