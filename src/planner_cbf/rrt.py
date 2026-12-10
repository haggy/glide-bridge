"""CBF-RRT (Yang et al. 2019) for the Glide: a tree of filtered, forward-simulated motions.

Each extension rolls the Glide model (:mod:`.glide_model`) out from the nearest tree node
towards a random sample: the nominal command (speed ``v_plan``, the heading controller's
yaw rate) passes through the :class:`~.safety.SafetyFilter` at every step, which may
steer and brake.
So the tree's edges are trajectories the filtered closed loop would actually drive, and
with a real CBF they are safe by construction. The rollout also stops where the barrier
goes negative (``h < 0``) and keeps the safe prefix: with :class:`~.safety.NoOpFilter`
that check is what keeps the tree collision-free (plain kinodynamic RRT).

Notes
-----
- Sampling: with probability ``goal_bias`` a random goal cell centre, else a uniform
  point on the map.
- Nearest node: Euclidean distance in (x, y) plus ``heading_weight * |heading change
  needed|`` (m per rad), so nodes already pointing at the sample are preferred.
- Rollout: ``dt`` steps, at most ``edge_s`` seconds, stop within ``reach_tol`` of the
  sample, or once the filter has braked below ``min_speed`` (the edge would stall). An edge shorter than ``min_edge_m`` is dropped.
- Stop: the first node inside the goal region (CBF-RRT is not asymptotically optimal;
  LQR-CBF-RRT* would rewire), or ``max_iter`` / ``time_budget_s``.
- If the robot starts with ``h < 0`` (inside the inflated band), edges may not go
  below the start's ``h``, so the tree can still leave it.
- The branch's dense rollout states (:attr:`RRTResult.path`) are the path the robot
  follows; there is no smoothing step, so the path keeps the tree's clearance.
- :attr:`RRTResult.clearance_stops` counts the rollouts that the ``h`` check cut short
  (out of :attr:`RRTResult.rollouts`): with no filter, every near-collision the check
  prevented; with the CBF, the cases where the filter alone did not keep ``h`` up
  (sample-and-hold, or a start inside the band).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from .glide_model import GlideLimits, heading_control, step, wrap
from .goals import cell_centres, in_goal
from .safety import ObstacleField, SafetyFilter


@dataclass(frozen=True)
class RRTParams:
    """Tuning of :func:`plan_rrt` (see the module notes)."""

    max_iter: int = 600
    time_budget_s: float = 0.25
    goal_bias: float = 0.2
    dt: float = 0.1                # s
    edge_s: float = 1.6            # s, longest rollout (0.8 m at 0.5 m/s)
    reach_tol: float = 0.1         # m
    min_edge_m: float = 0.1        # m
    heading_weight: float = 0.3    # m per rad
    k_heading: float = 1.5         # (rad/s) / rad, nominal controller gain
    min_speed: float = 0.05        # m/s, a rollout braked below this ends
    seed: int = 0


@dataclass
class Tree:
    """The search tree; node 0 is the start.

    Attributes
    ----------
    states : list of np.ndarray
        (3,) per node: x (m), y (m), theta (rad).
    parent : list of int
        Parent index per node (-1 for the root).
    edges : list of np.ndarray
        (K, 3) rollout states from the parent to each node (empty for the root).
    omegas : list of np.ndarray
        (K-1,) filtered yaw rates applied along each edge, rad/s.
    omegas_nom : list of np.ndarray
        (K-1,) nominal (unfiltered) yaw rates along each edge, rad/s.
    speeds : list of np.ndarray
        (K-1,) filtered speeds along each edge, m/s (``v_plan`` unless it braked).
    """

    states: list[npt.NDArray[np.float64]] = field(default_factory=list)
    parent: list[int] = field(default_factory=list)
    edges: list[npt.NDArray[np.float64]] = field(default_factory=list)
    omegas: list[npt.NDArray[np.float64]] = field(default_factory=list)
    omegas_nom: list[npt.NDArray[np.float64]] = field(default_factory=list)
    speeds: list[npt.NDArray[np.float64]] = field(default_factory=list)

    def add(self, s: npt.NDArray[np.float64], parent: int, edge: npt.NDArray[np.float64],
            om: npt.NDArray[np.float64], om_nom: npt.NDArray[np.float64],
            vs: npt.NDArray[np.float64]) -> int:
        """Append a node; returns its index."""
        self.states.append(s)
        self.parent.append(parent)
        self.edges.append(edge)
        self.omegas.append(om)
        self.omegas_nom.append(om_nom)
        self.speeds.append(vs)
        return len(self.states) - 1

    def branch(self, i: int) -> list[int]:
        """Node indices from the root to node ``i``."""
        out: list[int] = []
        while i >= 0:
            out.append(i)
            i = self.parent[i]
        return out[::-1]


@dataclass
class RRTResult:
    """Outcome of :func:`plan_rrt`.

    Attributes
    ----------
    tree : Tree
    goal_node : int
        Index of the node that reached the goal region, -1 if none did.
    path : np.ndarray
        (K, 3) dense rollout states root -> goal node (empty (0, 3) if no goal).
    waypoints : np.ndarray
        (M, 3) node states root -> goal node.
    path_omega : np.ndarray
        (K-1,) filtered yaw rates along ``path``, rad/s.
    path_omega_nom : np.ndarray
        (K-1,) nominal yaw rates along ``path``, rad/s.
    path_v : np.ndarray
        (K-1,) filtered speeds along ``path``, m/s.
    iterations : int
    elapsed_s : float
    rollouts : int
        Rollouts simulated (one per iteration that reached :func:`_rollout`).
    clearance_stops : int
        Rollouts cut short because the next state had ``h`` below the floor.
    """

    tree: Tree
    goal_node: int
    path: npt.NDArray[np.float64]
    waypoints: npt.NDArray[np.float64]
    path_omega: npt.NDArray[np.float64]
    path_omega_nom: npt.NDArray[np.float64]
    path_v: npt.NDArray[np.float64]
    iterations: int
    elapsed_s: float
    rollouts: int = 0
    clearance_stops: int = 0

    @property
    def success(self) -> bool:
        """True if a branch reached the goal region."""
        return self.goal_node >= 0


def _rollout(s0: npt.NDArray[np.float64], target: npt.NDArray[np.float64],
             fld: ObstacleField, safety: SafetyFilter, lim: GlideLimits, p: RRTParams,
             h_floor: float
             ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64],
                        npt.NDArray[np.float64], npt.NDArray[np.float64], bool]:
    """Filtered closed-loop rollout towards ``target``.

    Returns (states, omegas, omegas_nom, speeds, clearance_stop). Stops at ``edge_s``,
    within ``reach_tol`` of the target, on leaving the map, when the filter brakes below
    ``min_speed``, or before the first state with ``h < h_floor`` (not kept;
    ``clearance_stop`` is then True).
    """
    states: list[npt.NDArray[np.float64]] = [s0]
    om: list[float] = []
    om_nom: list[float] = []
    vs: list[float] = []
    s = s0
    cut = False
    for _ in range(int(round(p.edge_s / p.dt))):
        w_nom = heading_control(s, target, p.k_heading, lim.w_max)
        v, w = safety(s, lim.v_plan, w_nom, fld, lim)
        if v < p.min_speed:
            break
        nxt = step(s, v, w, p.dt)
        if not fld.inside(nxt[0], nxt[1]):
            break
        if fld.h(nxt[0], nxt[1]) < h_floor:
            cut = True
            break
        states.append(nxt)
        om.append(w)
        om_nom.append(w_nom)
        vs.append(v)
        s = nxt
        if math.hypot(target[0] - s[0], target[1] - s[1]) < p.reach_tol:
            break
    return np.array(states), np.array(om), np.array(om_nom), np.array(vs), cut


def plan_rrt(start: npt.NDArray[np.float64], goals: npt.NDArray[np.bool_], fld: ObstacleField,
             safety: SafetyFilter, lim: GlideLimits = GlideLimits(),
             params: RRTParams = RRTParams()) -> RRTResult:
    """Grow a CBF-RRT tree from ``start`` until a node lands in the goal region.

    Parameters
    ----------
    start : np.ndarray
        (3,) robot x (m), y (m), yaw (rad) in the costmap's frame.
    goals : np.ndarray
        (H, W) bool goal cells (:func:`src.planner_cbf.goals.goal_region`).
    fld : ObstacleField
        Barrier of the same costmap.
    safety : SafetyFilter
        Applied to every rollout step.
    lim : GlideLimits
    params : RRTParams

    Returns
    -------
    RRTResult
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(params.seed)
    tree = Tree()
    start = np.asarray(start, np.float64).copy()
    tree.add(start, -1, np.empty((0, 3)), np.empty(0), np.empty(0), np.empty(0))
    goal_xy = cell_centres(goals, fld)
    x0, x1, y0, y1 = fld.extent()
    h_floor = min(0.0, fld.h(start[0], start[1]))
    goal_node = 0 if in_goal(goals, fld, start[0], start[1]) else -1
    xy: npt.NDArray[np.float64] = np.empty((params.max_iter + 1, 2))
    th: npt.NDArray[np.float64] = np.empty(params.max_iter + 1)
    xy[0], th[0] = start[:2], start[2]
    it = 0
    rollouts = 0
    stops = 0
    while goal_node < 0 and len(goal_xy) and it < params.max_iter:
        if time.perf_counter() - t0 > params.time_budget_s:
            break
        it += 1
        if rng.random() < params.goal_bias:
            target = goal_xy[rng.integers(len(goal_xy))]
        else:
            target = np.array([rng.uniform(x0, x1), rng.uniform(y0, y1)])
        n = len(tree.states)
        d = target[None, :] - xy[:n]
        turn = np.abs(np.arctan2(np.sin(np.arctan2(d[:, 1], d[:, 0]) - th[:n]),
                                 np.cos(np.arctan2(d[:, 1], d[:, 0]) - th[:n])))
        near = int(np.argmin(np.hypot(d[:, 0], d[:, 1]) + params.heading_weight * turn))
        edge, om, om_nom, vs, cut = _rollout(tree.states[near], target, fld, safety, lim,
                                             params, h_floor)
        rollouts += 1
        stops += cut
        if len(edge) < 2:
            continue
        if np.hypot(*np.diff(edge[:, :2], axis=0).T).sum() < params.min_edge_m:
            continue
        # Stop the edge at the first state inside the goal region.
        for k in range(1, len(edge)):
            if in_goal(goals, fld, edge[k, 0], edge[k, 1]):
                edge, om, om_nom, vs = edge[:k + 1], om[:k], om_nom[:k], vs[:k]
                break
        i = tree.add(edge[-1], near, edge, om, om_nom, vs)
        xy[i], th[i] = edge[-1, :2], edge[-1, 2]
        if in_goal(goals, fld, edge[-1, 0], edge[-1, 1]):
            goal_node = i
    if goal_node >= 0:
        br = tree.branch(goal_node)
        parts = [tree.edges[j][1:] for j in br[1:]]
        path = np.vstack([start[None, :], *parts]) if parts else start[None, :]
        w_path = np.concatenate([tree.omegas[j] for j in br[1:]]) if parts else np.empty(0)
        w_nom = np.concatenate([tree.omegas_nom[j] for j in br[1:]]) if parts else np.empty(0)
        v_path = np.concatenate([tree.speeds[j] for j in br[1:]]) if parts else np.empty(0)
        wps = np.array([tree.states[j] for j in br])
    else:
        path, wps = np.empty((0, 3)), np.empty((0, 3))
        w_path, w_nom, v_path = np.empty(0), np.empty(0), np.empty(0)
    th_wrapped = path.copy()
    if len(th_wrapped):
        th_wrapped[:, 2] = [wrap(a) for a in th_wrapped[:, 2]]
    return RRTResult(tree, goal_node, th_wrapped, wps, w_path, w_nom, v_path, it,
                     time.perf_counter() - t0, rollouts, stops)
