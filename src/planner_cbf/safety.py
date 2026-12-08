"""Barrier function from a costmap, and the safety-filter interface the planner calls.

The barrier is the robot's clearance: ``h(x, y) = d(x, y) - margin``, with ``d`` the
distance (m) from the point to the nearest blocked costmap cell. Safe set:
``h >= 0``. A :class:`SafetyFilter` maps the nominal yaw rate to a safe one; the
planner (:mod:`.rrt`) and the tracking command (:mod:`.pipeline`) both go through it.

:class:`NoOpFilter` passes the nominal command through unchanged: the placeholder until
the speed-independent CBF exists. With it the tree is kept collision-free only by the
planner's own check (``h >= 0`` along every edge), so the demo shows plain RRT behaviour.

Notes
-----
Blocked cells: OccupancyGrid ``>= lethal`` (99 = inscribed, 100 = lethal; the Glide
costmap is already inflated by the robot radius, so the inscribed cells are where the
robot *centre* may not go) and any other negative value except -1 (``bev2costmap``'s
seat cells: the seat itself is an obstacle; the goal is next to it). Unknown (-1) cells
are free, as in :data:`src.nav.navfn.UNKNOWN_COST` (CLAUDE.md: don't block them
without asking).

``d`` is OpenCV's exact Euclidean distance transform between cell centres, times the
resolution; :meth:`ObstacleField.h` interpolates it bilinearly. Points outside the map
get ``d`` of the nearest edge cell (the costmap says nothing beyond it).

The future CBF: with ``v`` a disturbance in ``[0, v_max]`` and ``omega`` the input,
``h(x, y)`` alone has relative degree 2 in ``omega``; a look-ahead barrier such as
``h_l(s) = d(x + l cos theta, y + l sin theta) - margin`` puts ``omega`` in
``dh_l/dt = v grad d . (cos theta, sin theta) + l omega grad d . (-sin theta, cos theta)``.
:meth:`ObstacleField.grad` provides ``grad d`` for that.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Protocol

import cv2
import numpy as np
import numpy.typing as npt

LETHAL: int = 99              # as src.nav.navfn.LETHAL
FAR_M: float = 50.0           # clearance reported when the map has no blocked cell, m
MARGIN_M: float = 0.05        # extra clearance on top of the costmap's inflation, m


@dataclass
class ObstacleField:
    """Clearance map ``d`` (m) of one costmap, with bilinear lookup.

    Build with :meth:`from_occupancy`.

    Attributes
    ----------
    dist_m : np.ndarray
        (H, W) float32, distance from each cell centre to the nearest blocked cell
        centre, m; 0 on blocked cells.
    blocked : np.ndarray
        (H, W) bool.
    origin : np.ndarray
        (2,) odom position of the corner of cell [0, 0], m.
    resolution : float
        Cell size, m.
    margin : float
        Subtracted from ``d`` in :meth:`h`, m.
    """

    dist_m: npt.NDArray[np.float32]
    blocked: npt.NDArray[np.bool_]
    origin: npt.NDArray[np.float64]
    resolution: float
    margin: float = MARGIN_M
    _grad: tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]] | None = field(
        default=None, repr=False)

    @classmethod
    def from_occupancy(cls, occupancy: npt.NDArray[np.int8], origin: npt.NDArray[np.float64],
                       resolution: float, margin: float = MARGIN_M, lethal: int = LETHAL
                       ) -> ObstacleField:
        """Clearance field of an OccupancyGrid (see the module notes for what's blocked).

        Parameters
        ----------
        occupancy : np.ndarray
            (H, W) int8, row = odom y, col = odom x; may contain ``bev2costmap`` seat cells.
        origin : np.ndarray
            (2,) corner of cell [0, 0], m.
        resolution : float
            m per cell.
        margin : float
            Clearance subtracted in :meth:`h`, m.
        lethal : int
            Occupancy at or above this is blocked.

        Returns
        -------
        ObstacleField
        """
        blocked: npt.NDArray[np.bool_] = (occupancy >= lethal) | (occupancy < -1)
        if blocked.any():
            free = (~blocked).astype(np.uint8)
            dist: npt.NDArray[np.float32] = cv2.distanceTransform(
                free, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) * np.float32(resolution)
        else:
            dist = np.full(occupancy.shape, FAR_M, np.float32)
        return cls(dist, blocked, np.asarray(origin, np.float64), float(resolution), margin)

    @property
    def shape(self) -> tuple[int, int]:
        """(H, W) cells."""
        return self.dist_m.shape  # type: ignore[return-value]

    def extent(self) -> tuple[float, float, float, float]:
        """``(x_min, x_max, y_min, y_max)`` of the map, m (for ``imshow``)."""
        h, w = self.shape
        ox, oy = float(self.origin[0]), float(self.origin[1])
        return ox, ox + w * self.resolution, oy, oy + h * self.resolution

    def _uv(self, x: float, y: float) -> tuple[float, float]:
        """Centre coordinates (col, row) of a point, clamped to the map."""
        h, w = self.shape
        u = (x - self.origin[0]) / self.resolution - 0.5
        v = (y - self.origin[1]) / self.resolution - 0.5
        return min(max(u, 0.0), w - 1.0), min(max(v, 0.0), h - 1.0)

    def _bilinear(self, a: npt.NDArray[np.float32], x: float, y: float) -> float:
        u, v = self._uv(x, y)
        h, w = self.shape
        c0, r0 = min(int(u), w - 2) if w > 1 else 0, min(int(v), h - 2) if h > 1 else 0
        fu, fv = u - c0, v - r0
        c1, r1 = min(c0 + 1, w - 1), min(r0 + 1, h - 1)
        return float((1 - fv) * ((1 - fu) * a[r0, c0] + fu * a[r0, c1])
                     + fv * ((1 - fu) * a[r1, c0] + fu * a[r1, c1]))

    def h(self, x: float, y: float) -> float:
        """Barrier value ``d(x, y) - margin`` at a point (odom, m); >= 0 is safe."""
        return self._bilinear(self.dist_m, x, y) - self.margin

    def h_many(self, xy: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """:meth:`h` of (N, 2) points, m."""
        return np.array([self.h(float(p[0]), float(p[1])) for p in xy])

    def grad(self, x: float, y: float) -> tuple[float, float]:
        """``(dd/dx, dd/dy)`` at a point, dimensionless (m per m)."""
        if self._grad is None:
            gy, gx = np.gradient(self.dist_m)               # per cell, rows then cols
            self._grad = ((gx / self.resolution).astype(np.float32),
                          (gy / self.resolution).astype(np.float32))
        return self._bilinear(self._grad[0], x, y), self._bilinear(self._grad[1], x, y)

    def inside(self, x: float, y: float) -> bool:
        """True if the point lies on the map."""
        x0, x1, y0, y1 = self.extent()
        return x0 <= x < x1 and y0 <= y < y1


class SafetyFilter(Protocol):
    """Maps a nominal yaw rate to a safe one; what the CBF will implement.

    The filter is given the speed *bound*, not the speed: the person sets ``v``, so a
    safe ``omega`` must work for every ``v`` in ``[0, v_max]``.
    """

    name: str

    def __call__(self, s: npt.NDArray[np.float64], omega_nom: float, field: ObstacleField,
                 v_max: float, w_max: float) -> float:
        """Safe yaw rate.

        Parameters
        ----------
        s : np.ndarray
            (3,) state x (m), y (m), theta (rad), odom.
        omega_nom : float
            Nominal yaw rate, rad/s.
        field : ObstacleField
            Barrier ``h`` and its gradient for the current costmap.
        v_max : float
            Highest walking speed the condition must hold for, m/s.
        w_max : float
            Yaw-rate limit, rad/s; the result must lie in ``[-w_max, w_max]``.

        Returns
        -------
        float
            Yaw rate, rad/s.
        """
        ...


class NoOpFilter:
    """Pass-through safety filter: returns the nominal yaw rate (clipped to ``w_max``).

    Placeholder for the speed-independent CBF, so the planner and demos run end to end.
    """

    name: str = "no-op"

    def __call__(self, s: npt.NDArray[np.float64], omega_nom: float, field: ObstacleField,
                 v_max: float, w_max: float) -> float:
        """``clip(omega_nom, -w_max, w_max)``; see :class:`SafetyFilter`."""
        return max(-w_max, min(w_max, omega_nom))


FILTERS: dict[str, type] = {"noop": NoOpFilter}


def make_filter(name: str) -> SafetyFilter:
    """Filter by name (``"noop"``); new CBFs register in :data:`FILTERS`.

    Raises
    ------
    KeyError
        Unknown name.
    """
    return FILTERS[name]()


def clearance_text(h: float) -> str:
    """Short label for a barrier value, e.g. ``"h = +0.42 m"``."""
    return "h = n/a" if not math.isfinite(h) else f"h = {h:+.2f} m"
