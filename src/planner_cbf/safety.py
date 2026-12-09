"""Barrier functions from a costmap, and the safety filters the planner calls.

The clearance is ``d(x, y)``, the distance (m) from a point to the nearest blocked
costmap cell, and ``h(x, y) = d(x, y) - margin`` (:meth:`ObstacleField.h`). A
:class:`SafetyFilter` maps the nominal command ``(v, omega)`` (a Twist: speed m/s, yaw
rate rad/s) to a safe one; the planner (:mod:`.rrt`) and the tracking command
(:mod:`.pipeline`) both go through it.

- :class:`NoOpFilter` passes the command through (``omega`` clipped to ``w_max``): the
  baseline. The tree is then kept collision-free only by the planner's own check.
- :class:`LookaheadCBF` (``"cbf"``) is the CBF-QP described below.

Safe set
--------
The state ``x = (p, theta)`` (position, heading) with input ``u = (v, omega)`` is safe if

1. the robot is clear of every obstacle by the buffer: ``h0(x) = d(p) - r_o >= 0``;
2. the speed is at most ``v_max``: ``0 <= v <= v_max``;
3. the yaw rate is at most ``w_max``: ``|omega| <= w_max``.

The Glide has brakes, so ``v`` is an input that can only be *lowered* from what the person
pushes (``v <= v_nom``); ``omega`` is the yaw command. Conditions 2 and 3 are therefore
bounds on the input, ``0 <= v <= min(v_nom, v_max)``, ``|omega| <= w_max``, enforced
exactly as the box of the QP. Condition 1 is the barrier.

``r_o`` is ``margin``: the costmap is taken to be already inflated by the Glide's outer
radius (to be verified), so ``r_o`` is just the extra buffer.

The CBF
-------
With ``u_hat = (cos theta, sin theta)``, ``n_hat = (-sin theta, cos theta)``:

- ``dh0/dt = v grad d(p) . u_hat``. Only ``v`` appears: ``h0`` alone can make the filter
  brake, never steer.
- The look-ahead barrier ``hl(x) = d(q) - r_o`` at ``q = p + l u_hat`` (``l`` m ahead)
  has ``dhl/dt = v grad d(q) . u_hat + l omega grad d(q) . n_hat``: steering appears.

Both are kept, as ``dh/dt >= -alpha h`` constraints, linear in ``u``::

    min   (v - v_nom)^2 / v_max^2 + kappa (omega - omega_nom)^2 / w_max^2
    s.t.  v g0                       >= -alpha h0      (g0 = grad d(p) . u_hat)
          v gl + l omega gn          >= -alpha hl      (gl = grad d(q) . u_hat,
          0 <= v <= min(v_nom, v_max),  |omega| <= w_max          gn = grad d(q) . n_hat)

``kappa < 1`` makes steering cheaper than braking. The safe set is
``{h0 >= 0} cap {hl >= 0}``, inside condition 1; :meth:`LookaheadCBF.h` returns
``min(h0, hl)``.

Feasibility: ``u = (0, 0)`` (stop, don't turn) satisfies both constraints whenever
``h0, hl >= 0``, because the brakes can always stop. So the QP is feasible on the whole
safe set and the set is forward invariant (in continuous time). Outside it (``h < 0``,
e.g. a start inside the buffer) the constraints may be infeasible; the filter then picks
the command that violates them least and reports it (:attr:`CbfInfo.feasible`).

The QP has two variables, so it is solved exactly by enumeration (:func:`qp2`): the
optimum is the nominal command, its projection onto one constraint line, or a vertex.

Notes
-----
Blocked cells: OccupancyGrid ``>= lethal`` (99 = inscribed, 100 = lethal; the Glide
costmap is already inflated by the robot radius, so the inscribed cells are where the
robot *centre* may not go) and any other negative value except -1 (``bev2costmap``'s
seat cells: the seat itself is an obstacle; the goal is next to it). Unknown (-1) cells
are free, as in :data:`src.nav.navfn.UNKNOWN_COST` (CLAUDE.md: don't block them
without asking).

``d`` is OpenCV's exact Euclidean distance transform between cell centres, times the
resolution; :meth:`ObstacleField.h` interpolates it bilinearly and
:meth:`ObstacleField.grad` its central-difference gradient. Points outside the map get
``d`` of the nearest edge cell (the costmap says nothing beyond it).

The condition is continuous-time; the planner applies it every ``dt = 0.1`` s
(sample-and-hold), so small violations between samples are possible. The rollout's
``h >= 0`` check in :mod:`.rrt` remains as a backstop.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Protocol

import cv2
import numpy as np
import numpy.typing as npt

from .glide_model import GlideLimits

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
    """Maps a nominal command ``(v, omega)`` to a safe one (see the module notes)."""

    name: str

    def __call__(self, s: npt.NDArray[np.float64], v_nom: float, omega_nom: float,
                 field: ObstacleField, lim: GlideLimits) -> tuple[float, float]:
        """Safe command.

        Parameters
        ----------
        s : np.ndarray
            (3,) state x (m), y (m), theta (rad), odom.
        v_nom : float
            Speed the person is pushing at (or the planner's rollout speed), m/s.
        omega_nom : float
            Nominal yaw rate, rad/s.
        field : ObstacleField
            Clearance ``d`` and its gradient for the current costmap.
        lim : GlideLimits
            ``v_max`` (m/s) and ``w_max`` (rad/s).

        Returns
        -------
        tuple of float
            ``(v, omega)``: speed in ``[0, v_nom]`` (the brakes can only slow down), m/s,
            and yaw rate in ``[-w_max, w_max]``, rad/s.
        """
        ...


class NoOpFilter:
    """Pass-through filter: the nominal command, ``omega`` clipped to ``w_max``.

    The baseline: no braking and no speed limit, so ``v`` is what the person pushes.
    """

    name: str = "no-op"

    def __call__(self, s: npt.NDArray[np.float64], v_nom: float, omega_nom: float,
                 field: ObstacleField, lim: GlideLimits) -> tuple[float, float]:
        """``(max(v_nom, 0), clip(omega_nom, -w_max, w_max))``; see :class:`SafetyFilter`."""
        return max(0.0, v_nom), max(-lim.w_max, min(lim.w_max, omega_nom))


def qp2(z_nom: npt.NDArray[np.float64], weights: npt.NDArray[np.float64],
        a: npt.NDArray[np.float64], b: npt.NDArray[np.float64], n_soft: int
        ) -> tuple[npt.NDArray[np.float64], bool]:
    """Exact solution of a two-variable QP with linear inequality constraints.

    Minimises ``sum(weights * (z - z_nom)**2)`` subject to ``a @ z >= b``. The first
    ``n_soft`` rows may be relaxed: if no point satisfies all rows, the result satisfies
    the others (the hard rows, e.g. input bounds) and minimises the largest violation of
    the soft ones, then the cost.

    Parameters
    ----------
    z_nom : np.ndarray
        (2,) nominal point.
    weights : np.ndarray
        (2,) positive cost weights.
    a : np.ndarray
        (m, 2) constraint rows.
    b : np.ndarray
        (m,) right-hand sides.
    n_soft : int
        Number of leading rows that may be relaxed.

    Returns
    -------
    z : np.ndarray
        (2,) solution.
    feasible : bool
        True if every row holds (to 1e-9).

    Notes
    -----
    In the scaled coordinates ``y = sqrt(weights) * z`` the cost is Euclidean distance,
    so the optimum is ``z_nom`` itself, the projection of ``z_nom`` onto one constraint
    line, or the intersection of two lines; all are enumerated (``m + m(m-1)/2 + 1``
    candidates) and the best one satisfying the constraints is returned. With the soft rows
    infeasible (only outside the safe set) the result is the least-violating of these
    candidates, a good but not exactly min-max answer.
    """
    # Scalar Python: with at most a handful of rows this is ~10x faster than numpy.
    s0, s1 = math.sqrt(float(weights[0])), math.sqrt(float(weights[1]))
    rows = [(float(r[0]) / s0, float(r[1]) / s1, float(rb)) for r, rb in zip(a, b)]
    yn0, yn1 = s0 * float(z_nom[0]), s1 * float(z_nom[1])
    cands: list[tuple[float, float]] = [(yn0, yn1)]
    m = len(rows)
    for i in range(m):
        a0, a1, bi = rows[i]
        nn = a0 * a0 + a1 * a1
        if nn > 1e-12:
            t = (bi - a0 * yn0 - a1 * yn1) / nn
            cands.append((yn0 + t * a0, yn1 + t * a1))
        for j in range(i + 1, m):
            c0, c1, bj = rows[j]
            det = a0 * c1 - a1 * c0
            if abs(det) > 1e-12:
                cands.append(((bi * c1 - a1 * bj) / det, (a0 * bj - bi * c0) / det))
    tol = 1e-9
    best: tuple[float, float, float, float] | None = None   # (violation, cost, y0, y1)
    for y0, y1 in cands:
        viol = 0.0
        hard_ok = True
        for k, (a0, a1, bk) in enumerate(rows):
            sl = a0 * y0 + a1 * y1 - bk
            if sl < -tol:
                if k >= n_soft:
                    hard_ok = False
                    break
                viol = max(viol, -sl)
        if not hard_ok:
            continue
        cost = (y0 - yn0) ** 2 + (y1 - yn1) ** 2
        if best is None or viol < best[0] - 1e-12 or (abs(viol - best[0]) <= 1e-12
                                                     and cost < best[1]):
            best = (viol, cost, y0, y1)
    if best is None:                         # hard rows infeasible: keep the nominal
        return np.asarray(z_nom, np.float64).copy(), False
    return np.array([best[2] / s0, best[3] / s1]), best[0] <= tol


@dataclass
class CbfInfo:
    """What :class:`LookaheadCBF` did on its last call (for logs and plots).

    Attributes
    ----------
    h0, hl : float
        Clearance barrier at the robot and at the look-ahead point, m.
    feasible : bool
        False if the constraints couldn't all hold (only possible with ``h < 0``).
    braked, steered : bool
        The filter lowered ``v`` / changed ``omega`` from the nominal command.
    """

    h0: float = math.inf
    hl: float = math.inf
    feasible: bool = True
    braked: bool = False
    steered: bool = False


@dataclass
class LookaheadCBF:
    """CBF-QP on clearance at the robot and ``lookahead_m`` ahead (see the module notes).

    Attributes
    ----------
    lookahead_m : float
        ``l``, m: how far ahead of the robot the steering barrier looks.
    alpha : float
        Class-K gain, 1/s: ``dh/dt >= -alpha h``. Larger lets the robot approach
        obstacles faster.
    kappa : float
        Weight of yaw-rate changes relative to speed changes (both normalised by their
        limits); below 1 the filter prefers steering to braking.
    last : CbfInfo
        Diagnostics of the latest call.
    """

    lookahead_m: float = 0.5
    alpha: float = 1.0
    kappa: float = 0.25
    name: str = "cbf"
    last: CbfInfo = field(default_factory=CbfInfo)

    def h(self, s: npt.NDArray[np.float64], fld: ObstacleField) -> float:
        """Combined barrier ``min(h0, hl)`` at state ``s``, m; >= 0 is safe."""
        c, sn = math.cos(s[2]), math.sin(s[2])
        return min(fld.h(s[0], s[1]),
                   fld.h(s[0] + self.lookahead_m * c, s[1] + self.lookahead_m * sn))

    def __call__(self, s: npt.NDArray[np.float64], v_nom: float, omega_nom: float,
                 field: ObstacleField, lim: GlideLimits) -> tuple[float, float]:
        """Safe ``(v, omega)``; see :class:`SafetyFilter` and the module notes."""
        x, y, th = float(s[0]), float(s[1]), float(s[2])
        c, sn = math.cos(th), math.sin(th)
        qx, qy = x + self.lookahead_m * c, y + self.lookahead_m * sn
        h0, hl = field.h(x, y), field.h(qx, qy)
        gx0, gy0 = field.grad(x, y)
        gxl, gyl = field.grad(qx, qy)
        g0 = gx0 * c + gy0 * sn                       # grad d(p) . u_hat
        gl = gxl * c + gyl * sn                       # grad d(q) . u_hat
        gn = -gxl * sn + gyl * c                      # grad d(q) . n_hat
        v_hi = max(0.0, min(v_nom, lim.v_max))
        w_nom = max(-lim.w_max, min(lim.w_max, omega_nom))
        a = np.array([[g0, 0.0],                      # CBF at the robot (soft only if h<0)
                      [gl, self.lookahead_m * gn],    # CBF at the look-ahead point
                      [1.0, 0.0], [-1.0, 0.0],        # 0 <= v <= v_hi
                      [0.0, 1.0], [0.0, -1.0]])       # |omega| <= w_max
        b = np.array([-self.alpha * h0, -self.alpha * hl,
                      0.0, -v_hi, -lim.w_max, -lim.w_max])
        wts = np.array([1.0 / max(lim.v_max, 1e-6) ** 2,
                        self.kappa / max(lim.w_max, 1e-6) ** 2])
        z, ok = qp2(np.array([v_hi, w_nom]), wts, a, b, n_soft=2)
        v = float(min(max(z[0], 0.0), v_hi))
        w = float(min(max(z[1], -lim.w_max), lim.w_max))
        self.last = CbfInfo(h0, hl, ok, v < v_hi - 1e-6 or v_nom > lim.v_max,
                            abs(w - w_nom) > 1e-6)
        return v, w


FILTERS: dict[str, type] = {"noop": NoOpFilter, "cbf": LookaheadCBF}


def make_filter(name: str, **params: float) -> SafetyFilter:
    """Filter by name (``"noop"``, ``"cbf"``); new filters register in :data:`FILTERS`.

    Parameters
    ----------
    name : str
    **params : float
        Passed to the filter's constructor, e.g. ``make_filter("cbf", lookahead_m=1.0)``.

    Raises
    ------
    KeyError
        Unknown name.
    """
    return FILTERS[name](**params)


def clearance_text(h: float) -> str:
    """Short label for a barrier value, e.g. ``"h = +0.42 m"``."""
    return "h = n/a" if not math.isfinite(h) else f"h = {h:+.2f} m"
