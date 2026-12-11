"""Goal region from the affordance model: free cells within reach of a hot (seat) cell.

The goal is a region, not a point: any position the robot can stand at within
``reach_m`` of a sittable cell (``bev2costmap``'s ``HEAT_PLACEHOLDER_VAL`` cells) with
non-negative clearance. Same rule as :func:`src.nav.navfn.seat_goals`, which this reuses,
plus the barrier check.

Notes
-----
"Facing the seat" (the proposal's goal also fixes the heading) isn't enforced yet; the
cells are positions only.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from src.nav.navfn import seat_goals, step_costs

from .safety import ObstacleField

REACH_M: float = 1.0      # m, as navfn_demo.py --reach (the "safe reaching distance")
# Seat-cell value written by src.model.bev.bev2costmap (its HEAT_PLACEHOLDER_VAL). Copied,
# not imported: src.model.bev pulls in mcap, and this package must run with numpy,
# matplotlib and OpenCV only (the paper's code ZIP). demos/cbf/export_frames.py checks
# that the two agree.
HEAT_PLACEHOLDER_VAL: int = -100


def hot_cells(occupancy: npt.NDArray[np.int8]) -> npt.NDArray[np.bool_]:
    """(H, W) bool seat cells marked by ``bev2costmap``."""
    return occupancy == HEAT_PLACEHOLDER_VAL


def goal_region(occupancy: npt.NDArray[np.int8], field: ObstacleField,
                reach_m: float = REACH_M) -> npt.NDArray[np.bool_]:
    """Goal cells for the planner.

    Parameters
    ----------
    occupancy : np.ndarray
        (H, W) int8 costmap after ``bev2costmap`` (seat cells = ``HEAT_PLACEHOLDER_VAL``).
    field : ObstacleField
        Clearance of the same costmap.
    reach_m : float
        Radius around seat cells, m (8-neighbour distance, may cross obstacles).

    Returns
    -------
    np.ndarray
        (H, W) bool: within ``reach_m`` of a seat, passable, and ``h >= 0`` at the cell
        centre (``dist_m >= margin``).
    """
    seats = hot_cells(occupancy)
    if not seats.any():
        return np.zeros_like(seats)
    goals: npt.NDArray[np.bool_] = seat_goals(seats, step_costs(occupancy), field.resolution,
                                              reach_m=reach_m)
    return goals & (field.dist_m >= field.margin)


def cell_of(field: ObstacleField, x: float, y: float) -> tuple[int, int] | None:
    """(row, col) of the cell containing a point, or None off the map."""
    h, w = field.shape
    c = int(np.floor((x - field.origin[0]) / field.resolution))
    r = int(np.floor((y - field.origin[1]) / field.resolution))
    return (r, c) if 0 <= r < h and 0 <= c < w else None


def in_goal(goals: npt.NDArray[np.bool_], field: ObstacleField, x: float, y: float) -> bool:
    """True if the point lies in a goal cell."""
    rc = cell_of(field, x, y)
    return rc is not None and bool(goals[rc])


def cell_centres(mask: npt.NDArray[np.bool_], field: ObstacleField) -> npt.NDArray[np.float64]:
    """(N, 2) odom x, y (m) of the centres of the ``True`` cells."""
    r, c = np.nonzero(mask)
    return np.column_stack([field.origin[0] + (c + 0.5) * field.resolution,
                            field.origin[1] + (r + 0.5) * field.resolution])
