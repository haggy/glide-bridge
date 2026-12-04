"""Navigation function on a costmap: Dijkstra cost-to-goal field + downhill heading.

Builds ``D`` = the cost of the cheapest path from every cell to a goal set (one
multi-source Dijkstra from the goals), then steers by following ``-grad D`` a short
distance ahead of the robot. ``D`` has no local minima: every reachable non-goal cell
has a neighbour with a smaller value, so going downhill always reaches a goal. This is
the idea behind Nav2's NavFn, written for our costmaps and the Glide's yaw-rate Twist.

Examples
--------
::

    uv run python demos/navfn_demo.py            # dev sample: field, arrows, heading
    # from code:
    cost = step_costs(occupancy)
    goals = seat_goals(occupancy == HEAT_PLACEHOLDER_VAL, cost, resolution)
    D = cost_to_goal(cost, goals, resolution)
    cmd = steer(D, origin, resolution, pose)    # cmd.angular_z -> Twist

Notes
-----
Grid conventions (as ``nav_msgs/OccupancyGrid``): ``occupancy[row, col]``, row = odom y,
col = odom x, cell ``(r, c)`` spans ``[origin + (c, r) * res, origin + (c + 1, r + 1) * res)``.
Internally positions are *centre coordinates* ``u = (x - origin_x) / res - 0.5``,
``v = (y - origin_y) / res - 0.5``, so cell ``(r, c)``'s centre is ``(u, v) = (c, r)``.

Step cost between 8-connected neighbours ``n -> m``:
``res * |n - m| * (cost[n] + cost[m]) / 2`` with ``|n - m|`` = 1 or sqrt(2) cells and
``cost`` from :func:`step_costs` (>= 1; inf = blocked). ``D`` is therefore in
"cost-weighted metres": equal to path length in metres on free cells (cost 1). The
8-neighbour metric overestimates straight-line distances off the 8 directions by up to
~8 %.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

LETHAL: int = 99            # OccupancyGrid >= this: blocked (99 inscribed, 100 lethal)
UNKNOWN_COST: float = 1.0   # unknown (-1) cells count as free until the Glide costmap is fixed
_NEIGHBOURS: tuple[tuple[int, int, float], ...] = tuple(
    (dr, dc, math.hypot(dr, dc)) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if dr or dc)


def step_costs(
        occupancy: npt.NDArray[np.int8],
        cost_scale: float = 4.0,
        unknown: float = UNKNOWN_COST,
        lethal: int = LETHAL,
    ) -> npt.NDArray[np.float64]:
    """Per-cell traversal cost multiplier from OccupancyGrid values.

    Parameters
    ----------
    occupancy : np.ndarray
        (H, W) int8: -1 unknown, 0 free .. 100 lethal. Any other negative value (e.g.
        ``bev2costmap``'s ``HEAT_PLACEHOLDER_VAL`` seat cells) is blocked.
    cost_scale : float
        Extra cost at occupancy 98: ``cost = 1 + cost_scale * occ / 100``, so inflated
        cells near obstacles are avoided when there's room, but still usable.
    unknown : float
        Cost of unknown (-1) cells. Default :data:`UNKNOWN_COST` = 1 treats them as free
        space: the Glide's costmap currently leaves most cells unknown (RB-9, under
        investigation). ``> 1`` makes the path prefer known-free cells, ``inf`` blocks
        unknown cells entirely.
    lethal : int
        Occupancy at or above this is blocked.

    Returns
    -------
    np.ndarray
        (H, W) float64, >= 1, ``inf`` where blocked.
    """
    occ: npt.NDArray[np.float64] = occupancy.astype(np.float64)
    cost: npt.NDArray[np.float64] = 1.0 + cost_scale * np.clip(occ, 0, 100) / 100.0
    cost[occupancy == -1] = unknown
    cost[(occupancy < -1) | (occupancy >= lethal)] = np.inf
    return cost


def cost_to_goal(
        cost: npt.NDArray[np.float64],
        goals: npt.NDArray[np.bool_],
        resolution: float,
        seed_values: npt.NDArray[np.float64] | None = None,
    ) -> npt.NDArray[np.float64]:
    """Multi-source Dijkstra: cheapest path cost from every cell to the goal set.

    Parameters
    ----------
    cost : np.ndarray
        (H, W) per-cell cost from :func:`step_costs` (inf = blocked).
    goals : np.ndarray
        (H, W) bool goal cells; blocked ones are ignored.
    resolution : float
        Cell size, m.
    seed_values : np.ndarray, optional
        (H, W) starting value of each goal cell (default 0). Used to seed the window edge
        with an estimate of the remaining distance when the real goal is off the map
        (:func:`edge_goals`).

    Returns
    -------
    np.ndarray
        (H, W) float64 ``D``, cost-weighted metres; 0 on goals, ``inf`` where no goal is
        reachable.

    Notes
    -----
    ``D[m] = min over neighbours n of D[n] + res * |n - m| * (cost[n] + cost[m]) / 2``.
    O(N log N) with a binary heap; ~20k cells for a 140x140 costmap.
    """
    h, w = cost.shape
    cost_l: list[float] = cost.ravel().tolist()
    dist: list[float] = [math.inf] * (h * w)
    heap: list[tuple[float, int]] = []
    seeds = np.flatnonzero(goals.ravel() & np.isfinite(cost.ravel()))
    init = seed_values.ravel() if seed_values is not None else None
    for i in seeds.tolist():
        d0 = float(init[i]) if init is not None else 0.0
        dist[i] = d0
        heap.append((d0, i))
    heapq.heapify(heap)
    while heap:
        d, i = heapq.heappop(heap)
        if d > dist[i]:
            continue                                    # stale entry
        r, c = divmod(i, w)
        ci = cost_l[i]
        for dr, dc, step in _NEIGHBOURS:
            rr, cc = r + dr, c + dc
            if 0 <= rr < h and 0 <= cc < w:
                j = rr * w + cc
                cj = cost_l[j]
                if cj == math.inf:
                    continue
                nd = d + resolution * step * 0.5 * (ci + cj)
                if nd < dist[j]:
                    dist[j] = nd
                    heapq.heappush(heap, (nd, j))
    return np.asarray(dist, np.float64).reshape(h, w)


def seat_goals(
        seats: npt.NDArray[np.bool_],
        cost: npt.NDArray[np.float64],
        resolution: float,
        reach_m: float = 1.0,
    ) -> npt.NDArray[np.bool_]:
    """Goal cells: passable cells within ``reach_m`` (path distance) of a seat cell.

    Seat cells themselves are obstacles, so the goal is the free space in reach of them
    (the "safe reaching distance" target), not the seat.

    Parameters
    ----------
    seats : np.ndarray
        (H, W) bool seat cells, e.g. ``altered == HEAT_PLACEHOLDER_VAL``.
    cost : np.ndarray
        (H, W) costs from :func:`step_costs`; goal cells must be finite.
    resolution : float
        Cell size, m.
    reach_m : float
        Radius, m, measured as 8-neighbour distance through any cells (it may cross
        obstacles: you can reach over a table edge).

    Returns
    -------
    np.ndarray
        (H, W) bool.
    """
    near = cost_to_goal(np.ones_like(cost), seats, resolution) <= reach_m
    return near & np.isfinite(cost) & ~seats


def edge_goals(
        cost: npt.NDArray[np.float64],
        origin: npt.NDArray[np.float64],
        resolution: float,
        goal_xy: tuple[float, float],
    ) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.float64]]:
    """Seed the window border for a goal outside the costmap.

    Parameters
    ----------
    cost : np.ndarray
        (H, W) costs from :func:`step_costs`.
    origin : np.ndarray
        (2,) odom position of the corner of cell [0, 0], m.
    resolution : float
        Cell size, m.
    goal_xy : tuple of float
        Goal in odom, m.

    Returns
    -------
    goals : np.ndarray
        (H, W) bool: passable border cells.
    seed_values : np.ndarray
        (H, W) float: straight-line distance from each border cell to the goal, m. Pass
        both to :func:`cost_to_goal`; the field then leads to the border point with the
        best (path to border + straight line beyond) total.
    """
    h, w = cost.shape
    border = np.zeros((h, w), bool)
    border[[0, -1], :] = True
    border[:, [0, -1]] = True
    rows, cols = np.indices((h, w))
    x: npt.NDArray[np.float64] = origin[0] + (cols + 0.5) * resolution
    y: npt.NDArray[np.float64] = origin[1] + (rows + 0.5) * resolution
    seed: npt.NDArray[np.float64] = np.hypot(x - goal_xy[0], y - goal_xy[1])
    return border & np.isfinite(cost), seed


def gradient(D: npt.NDArray[np.float64]) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Per-cell gradient ``(dD/du, dD/dv)`` in D-units per cell, robust to ``inf``.

    Central difference where both neighbours are finite, one-sided where only one is,
    0 where neither (or the cell itself is inf). Axis u = columns (x), v = rows (y).
    """
    def axis_grad(a: npt.NDArray[np.float64], axis: int) -> npt.NDArray[np.float64]:
        fwd = np.full_like(a, np.nan)
        bwd = np.full_like(a, np.nan)
        sl = [slice(None)] * 2
        sl_lo, sl_hi = sl.copy(), sl.copy()
        sl_lo[axis], sl_hi[axis] = slice(0, -1), slice(1, None)
        with np.errstate(invalid="ignore"):
            fwd[tuple(sl_lo)] = a[tuple(sl_hi)] - a[tuple(sl_lo)]       # a[i+1] - a[i]
            bwd[tuple(sl_hi)] = a[tuple(sl_hi)] - a[tuple(sl_lo)]       # a[i] - a[i-1]
        fwd[~np.isfinite(fwd)] = np.nan
        bwd[~np.isfinite(bwd)] = np.nan
        g = np.where(np.isnan(fwd), bwd, np.where(np.isnan(bwd), fwd, 0.5 * (fwd + bwd)))
        g[np.isnan(g) | ~np.isfinite(a)] = 0.0
        return g

    return axis_grad(D, 1), axis_grad(D, 0)


def _downhill(
        D: npt.NDArray[np.float64],
        gu: npt.NDArray[np.float64],
        gv: npt.NDArray[np.float64],
        u: float,
        v: float,
    ) -> tuple[float, float] | None:
    """Unit descent direction at centre coords (u, v): bilinear ``-grad D``, falling back
    to the lowest neighbour (next hop) on plateaus or ridges. None at a goal/dead end."""
    h, w = D.shape
    c0, r0 = int(math.floor(u)), int(math.floor(v))
    fu, fv = u - c0, v - r0
    du = dv = wsum = 0.0
    for dr, dc, wt in ((0, 0, (1 - fu) * (1 - fv)), (0, 1, fu * (1 - fv)),
                       (1, 0, (1 - fu) * fv), (1, 1, fu * fv)):
        r, c = r0 + dr, c0 + dc
        if 0 <= r < h and 0 <= c < w and np.isfinite(D[r, c]) and wt > 0:
            du -= wt * gu[r, c]
            dv -= wt * gv[r, c]
            wsum += wt
    n = math.hypot(du, dv)
    if wsum > 0 and n > 1e-9:
        return du / n, dv / n
    r, c = min(max(int(round(v)), 0), h - 1), min(max(int(round(u)), 0), w - 1)
    best, here = None, D[r, c]
    for dr, dc, step in _NEIGHBOURS:
        rr, cc = r + dr, c + dc
        if 0 <= rr < h and 0 <= cc < w and D[rr, cc] < here:
            here, best = D[rr, cc], (dc / step, dr / step)
    return best


def trace(
        D: npt.NDArray[np.float64],
        start_uv: tuple[float, float],
        length_cells: float,
        step_cells: float = 0.5,
        grad: tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]] | None = None,
    ) -> npt.NDArray[np.float64]:
    """Follow ``-grad D`` from ``start_uv`` for ``length_cells``; stops early at a goal.

    Parameters
    ----------
    D : np.ndarray
        (H, W) field from :func:`cost_to_goal`.
    start_uv : tuple of float
        Start, centre coordinates (u = col, v = row).
    length_cells : float
        Arc length to follow, cells.
    step_cells : float
        Integration step, cells.
    grad : tuple of np.ndarray, optional
        Precomputed :func:`gradient` of ``D``.

    Returns
    -------
    np.ndarray
        (K, 2) float (u, v) points, starting with ``start_uv``.
    """
    gu, gv = grad if grad is not None else gradient(D)
    h, w = D.shape
    u, v = start_uv
    pts: list[tuple[float, float]] = [(u, v)]
    for _ in range(int(math.ceil(length_cells / step_cells))):
        r, c = int(round(v)), int(round(u))
        if not (0 <= r < h and 0 <= c < w) or D[r, c] == 0.0:
            break
        d = _downhill(D, gu, gv, u, v)
        if d is None:
            break
        u, v = u + step_cells * d[0], v + step_cells * d[1]
        pts.append((u, v))
    return np.asarray(pts)


@dataclass
class Steer:
    """One steering decision; angles in rad (odom frame, CCW from +x), positions in m."""

    angular_z: float          # yaw-rate command, rad/s, + = left (diff_drive's meaning)
    heading_des: float        # direction to the lookahead point
    heading_error: float      # wrap(heading_des - yaw)
    cost_here: float          # D at the robot (inf: no goal reachable)
    arrived: bool             # cost_here <= arrive_m
    path_xy: npt.NDArray[np.float64]       # (K, 2) traced lookahead path, odom m


def steer(
        D: npt.NDArray[np.float64],
        origin: npt.NDArray[np.float64],
        resolution: float,
        pose: npt.NDArray[np.float64],
        lookahead_m: float = 0.8,
        k: float = 1.0,
        w_max: float = 0.6,
        arrive_m: float = 0.05,
        grad: tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]] | None = None,
    ) -> Steer:
    """Yaw-rate command that turns the robot towards the field's downhill path.

    Parameters
    ----------
    D : np.ndarray
        (H, W) field from :func:`cost_to_goal`.
    origin : np.ndarray
        (2,) odom position of the corner of cell [0, 0], m.
    resolution : float
        Cell size, m.
    pose : np.ndarray
        (3,) robot x, y (m), yaw (rad) in the costmap's frame.
    lookahead_m : float
        How far along the downhill path to aim, m. Longer = smoother, cuts corners more.
    k : float
        Proportional gain, (rad/s) per rad of heading error.
    w_max : float
        Yaw-rate limit, rad/s (diff_drive's default ``--w-max`` is 0.6).
    arrive_m : float
        ``arrived`` when ``D`` at the robot is at most this.
    grad : tuple of np.ndarray, optional
        Precomputed :func:`gradient` of ``D`` (reuse it between ticks of one costmap).

    Returns
    -------
    Steer

    Notes
    -----
    ``heading_des = atan2(y_ahead - y, x_ahead - x)``, ``e = wrap(heading_des - yaw)``,
    ``angular_z = clip(k * e, -w_max, w_max)``. 0 when arrived, when no goal is
    reachable, or when the robot is off the map.
    """
    x, y, yaw = (float(t) for t in pose[:3])
    u = (x - origin[0]) / resolution - 0.5
    v = (y - origin[1]) / resolution - 0.5
    h, w = D.shape
    r, c = int(round(v)), int(round(u))
    here = float(D[r, c]) if 0 <= r < h and 0 <= c < w else math.inf
    pts_uv = trace(D, (u, v), lookahead_m / resolution, grad=grad)
    path_xy: npt.NDArray[np.float64] = (
        (pts_uv + 0.5) * resolution + np.asarray(origin, np.float64)[None, :])
    if not math.isfinite(here) or here <= arrive_m or len(path_xy) < 2:
        return Steer(0.0, yaw, 0.0, here, math.isfinite(here) and here <= arrive_m, path_xy)
    hx, hy = path_xy[-1]
    heading = math.atan2(hy - y, hx - x)
    err = math.atan2(math.sin(heading - yaw), math.cos(heading - yaw))
    return Steer(max(-w_max, min(w_max, k * err)), heading, err, here, False, path_xy)
