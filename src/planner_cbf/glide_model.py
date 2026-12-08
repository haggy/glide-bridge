"""Glide kinematics: a unicycle whose speed the person sets and whose yaw rate we set.

Notes
-----
State ``s = (x, y, theta)``: position in the costmap's frame (odom), m, and heading,
rad, CCW from +x. Inputs: ``omega`` (yaw rate, rad/s, + = left, the planner's control,
as ``angular.z`` in ``diff_drive``'s differential mode) and ``v`` (forward speed, m/s,
chosen by the person; the planner only knows ``0 <= v <= v_max``)::

    x' = v cos(theta)
    y' = v sin(theta)
    theta' = omega

:func:`step` integrates this exactly for constant ``(v, omega)`` over ``dt`` (an arc of
radius ``v / omega``, or a straight segment when ``omega ~ 0``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

W_MAX: float = 0.6        # rad/s, diff_drive's default --w-max
V_MAX: float = 1.2        # m/s, brisk walking pace: the bound the CBF must hold for
V_PLAN: float = 0.5       # m/s, nominal speed for rolling out tree edges


@dataclass(frozen=True)
class GlideLimits:
    """Bounds of the Glide model.

    Attributes
    ----------
    w_max : float
        Yaw-rate limit, rad/s.
    v_max : float
        Highest walking speed the safety condition must hold for, m/s.
    v_plan : float
        Speed used to roll out planner motions, m/s. The path geometry the tree finds
        depends on it (turn radius ``v_plan / w_max``).
    """

    w_max: float = W_MAX
    v_max: float = V_MAX
    v_plan: float = V_PLAN


def wrap(a: float) -> float:
    """Angle wrapped to ``(-pi, pi]``, rad."""
    return math.atan2(math.sin(a), math.cos(a))


def step(s: npt.NDArray[np.float64], v: float, omega: float, dt: float
         ) -> npt.NDArray[np.float64]:
    """Advance the state by ``dt`` with constant speed and yaw rate.

    Parameters
    ----------
    s : np.ndarray
        (3,) x (m), y (m), theta (rad).
    v : float
        Forward speed, m/s.
    omega : float
        Yaw rate, rad/s.
    dt : float
        Time step, s.

    Returns
    -------
    np.ndarray
        (3,) next state; theta is not wrapped.

    Notes
    -----
    For ``|omega| > 1e-6``: ``x+ = x + v/omega (sin(theta + omega dt) - sin theta)``,
    ``y+ = y - v/omega (cos(theta + omega dt) - cos theta)``; otherwise the Euler step.
    """
    x, y, th = float(s[0]), float(s[1]), float(s[2])
    th2 = th + omega * dt
    if abs(omega) > 1e-6:
        r = v / omega
        return np.array([x + r * (math.sin(th2) - math.sin(th)),
                         y - r * (math.cos(th2) - math.cos(th)), th2])
    return np.array([x + v * dt * math.cos(th), y + v * dt * math.sin(th), th2])


def heading_control(s: npt.NDArray[np.float64], target_xy: npt.NDArray[np.float64],
                    k: float = 1.5, w_max: float = W_MAX) -> float:
    """Nominal yaw rate that turns towards a point (proportional on heading error).

    Parameters
    ----------
    s : np.ndarray
        (3,) state.
    target_xy : np.ndarray
        (2,) point to head for, m.
    k : float
        Gain, (rad/s) per rad.
    w_max : float
        Yaw-rate limit, rad/s.

    Returns
    -------
    float
        ``clip(k * wrap(atan2(dy, dx) - theta), -w_max, w_max)``, rad/s.
    """
    err = wrap(math.atan2(target_xy[1] - s[1], target_xy[0] - s[0]) - s[2])
    return max(-w_max, min(w_max, k * err))
