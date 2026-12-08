"""Path splines: smooth the tree's waypoints into a cubic B-spline and track it.

Notes
-----
The path spline is a clamped uniform cubic B-spline whose control points are the tree
branch's node positions (start first, goal node last). It starts and ends exactly on
those nodes and stays inside their convex hull piecewise, but it cuts corners: it is not
guaranteed collision-free even when the tree is, which is why :mod:`.pipeline` reports
``h`` along it. Basis for segment ``i``, ``t`` in ``[0, 1]``::

    p(t) = 1/6 [ (1-t)^3 P_i + (3t^3 - 6t^2 + 4) P_{i+1}
                 + (-3t^3 + 3t^2 + 3t + 1) P_{i+2} + t^3 P_{i+3} ]

with the first and last control points repeated three times (clamped). The result is
resampled to points ``ds`` m apart by arc length.

Tracking (:func:`track`): aim at the point ``lookahead_m`` further along the spline
from the closest one, ``omega = clip(k * wrap(heading to it - yaw), +-w_max)``, as
:func:`src.nav.navfn.steer` does on its field.
"""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt

from .glide_model import heading_control

_B: npt.NDArray[np.float64] = np.array([[-1, 3, -3, 1], [3, -6, 3, 0], [-3, 0, 3, 0],
                                        [1, 4, 1, 0]], np.float64) / 6.0


def bspline(ctrl: npt.NDArray[np.float64], per_segment: int = 12) -> npt.NDArray[np.float64]:
    """Clamped uniform cubic B-spline through control points.

    Parameters
    ----------
    ctrl : np.ndarray
        (M, 2) control points, m.
    per_segment : int
        Samples per spline segment.

    Returns
    -------
    np.ndarray
        (K, 2) points from ``ctrl[0]`` to ``ctrl[-1]``; ``ctrl`` itself if M < 2.
    """
    if len(ctrl) < 2:
        return ctrl.copy()
    P = np.vstack([ctrl[:1], ctrl[:1], ctrl, ctrl[-1:], ctrl[-1:]])
    t = np.linspace(0.0, 1.0, per_segment, endpoint=False)
    T = np.column_stack([t ** 3, t ** 2, t, np.ones_like(t)]) @ _B      # (S, 4)
    pts = [T @ P[i:i + 4] for i in range(len(P) - 3)]
    return np.vstack([*pts, ctrl[-1:]])


def resample(pts: npt.NDArray[np.float64], ds: float = 0.05) -> npt.NDArray[np.float64]:
    """Points ``ds`` m apart along a polyline (by arc length), keeping both ends."""
    if len(pts) < 2:
        return pts.copy()
    seg = np.hypot(*np.diff(pts, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] < 1e-9:
        return pts[:1].copy()
    q = np.append(np.arange(0.0, s[-1], ds), s[-1])
    return np.column_stack([np.interp(q, s, pts[:, 0]), np.interp(q, s, pts[:, 1])])


def path_spline(waypoints: npt.NDArray[np.float64], ds: float = 0.05
                ) -> npt.NDArray[np.float64]:
    """Spline of a tree branch: :func:`bspline` of the node positions, resampled.

    Parameters
    ----------
    waypoints : np.ndarray
        (M, >=2) node states (x, y, ...), m.
    ds : float
        Output spacing, m.

    Returns
    -------
    np.ndarray
        (K, 2) x, y, m.
    """
    if len(waypoints) == 0:
        return np.empty((0, 2))
    return resample(bspline(np.asarray(waypoints, np.float64)[:, :2]), ds)


def length(pts: npt.NDArray[np.float64]) -> float:
    """Polyline length, m."""
    return float(np.hypot(*np.diff(pts, axis=0).T).sum()) if len(pts) > 1 else 0.0


def track(spline: npt.NDArray[np.float64], pose: npt.NDArray[np.float64],
          lookahead_m: float = 0.8, k: float = 1.0, w_max: float = 0.6
          ) -> tuple[float, npt.NDArray[np.float64]]:
    """Nominal yaw rate that follows the spline (lookahead pursuit).

    Parameters
    ----------
    spline : np.ndarray
        (K, 2) points ~evenly spaced, m.
    pose : np.ndarray
        (3,) robot x, y (m), yaw (rad).
    lookahead_m : float
        Arc length ahead of the closest spline point to aim at, m.
    k : float
        Gain, (rad/s) per rad of heading error.
    w_max : float
        Yaw-rate limit, rad/s.

    Returns
    -------
    omega : float
        rad/s (0 for an empty spline).
    target : np.ndarray
        (2,) lookahead point, m (the robot position if the spline is empty).
    """
    if len(spline) == 0:
        return 0.0, np.asarray(pose[:2], np.float64)
    i0 = int(np.argmin(np.hypot(spline[:, 0] - pose[0], spline[:, 1] - pose[1])))
    seg = np.hypot(*np.diff(spline[i0:], axis=0).T) if len(spline) - i0 > 1 else np.empty(0)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    j = i0 + int(np.searchsorted(s, lookahead_m))
    target = spline[min(j, len(spline) - 1)]
    if math.hypot(target[0] - pose[0], target[1] - pose[1]) < 1e-6:
        return 0.0, target
    return heading_control(pose, target, k, w_max), target
