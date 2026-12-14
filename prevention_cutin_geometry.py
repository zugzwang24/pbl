"""Use the current PREVENTION lane fit for adjacent-vehicle and cut-in geometry."""

from dataclasses import dataclass

import numpy as np


ORIGIN_WIDTH_M = (3.0, 4.4)
PROJECTED_WIDTH_M = (2.8, 4.7)
CURRENT_FIT_LIMIT_M = 45.0
# Predictions are in the fixed current ego frame, so 3 s of forward travel can
# place an entry well beyond the vehicle's current range from the moving ego.
PREDICTED_FIT_LIMIT_M = 150.0
MAX_EDGE_SLOPE = 1.0
INFERRED_WIDTH_M = 3.5
ONE_EDGE_AMBIGUITY_M = 0.25

LaneEdge = tuple[float, float, float, float]


def _lateral(edge: LaneEdge, forward: float | np.ndarray) -> float | np.ndarray:
    return np.polynomial.polynomial.polyval(forward, edge)


def _slope(edge: LaneEdge, forward: float | np.ndarray) -> float | np.ndarray:
    return _lateral((edge[1], 2 * edge[2], 3 * edge[3]), forward)


@dataclass(frozen=True)
class ObservedEgoLane:
    """Detected or recently maintained lane fits in the current frame's ego coordinates."""

    left: LaneEdge
    right: LaneEdge
    outer_left: LaneEdge | None = None
    outer_right: LaneEdge | None = None

    def _bounds(self, forward: float | np.ndarray):
        right = _lateral(self.right, forward)
        left = _lateral(self.left, forward)
        width = left - right
        usable = (
            (0 <= forward) & (forward <= PREDICTED_FIT_LIMIT_M)
            & (PROJECTED_WIDTH_M[0] <= width) & (width <= PROJECTED_WIDTH_M[1])
            & (np.abs(_slope(self.left, forward)) <= MAX_EDGE_SLOPE)
            & (np.abs(_slope(self.right, forward)) <= MAX_EDGE_SLOPE)
        )
        return right, left, usable

    def bounds_at(self, forward: float) -> tuple[float, float] | None:
        """Return (right, left) lateral coordinates in meters at the given x."""
        right, left, usable = self._bounds(forward)
        return (float(right), float(left)) if usable else None

    def signed_clearances(self, points: np.ndarray, side: int) -> np.ndarray:
        """Measure observed points against the same boundary, positive outside."""
        forward, lateral = points.T
        right, left, usable = self._bounds(forward)
        boundary = left if side == 1 else right
        return np.where(usable, side * (lateral - boundary), np.nan)

    def adjacent_side(self, forward: float, lateral: float) -> int | None:
        """Return +1 for the adjacent left lane and -1 for the adjacent right lane."""
        bounds = self.bounds_at(forward)
        if bounds is None or not np.isfinite(lateral):
            return None
        right, left = bounds
        if right <= lateral <= left:
            return None
        side = 1 if lateral > left else -1
        inner = left if side == 1 else right
        outer = self.outer_left if side == 1 else self.outer_right
        width = left - right
        if outer is not None:
            measured_width = side * (_lateral(outer, forward) - inner)
            if PROJECTED_WIDTH_M[0] <= measured_width <= PROJECTED_WIDTH_M[1]:
                width = measured_width
        return side if side * (lateral - inner) < width else None

    def first_entry_step(self, future: np.ndarray) -> int | None:
        """Find the first in-lane step before the observed fit becomes implausible.

        Future points must be in the fixed current ego frame. The current fit is
        extrapolated along that frame; this does not estimate future lane lines.
        """
        future = np.asarray(future, dtype=float)
        if future.ndim != 2 or future.shape[1] != 2:
            raise ValueError("Expected an N×2 array of forward and lateral positions.")
        forward, lateral = future.T
        right, left, usable = self._bounds(forward)
        valid_prefix = np.logical_and.accumulate(usable & np.isfinite(lateral))
        inside = np.flatnonzero(valid_prefix & (right <= lateral) & (lateral <= left))
        return int(inside[0]) if len(inside) else None


def _outer_edge(edges: list[LaneEdge], inner: LaneEdge, side: int, forward: float) -> LaneEdge | None:
    candidates = [
        edge for edge in edges
        if ORIGIN_WIDTH_M[0] <= side * (edge[0] - inner[0]) <= ORIGIN_WIDTH_M[1]
        and PROJECTED_WIDTH_M[0] <= side * (_lateral(edge, forward) - _lateral(inner, forward)) <= PROJECTED_WIDTH_M[1]
        and abs(_slope(edge, forward)) <= MAX_EDGE_SLOPE
    ]
    return min(candidates, key=lambda edge: abs(edge[0] - inner[0]), default=None)


def observed_ego_lane(rows: np.ndarray, target_x: float) -> ObservedEgoLane | None:
    """Select an observed pair enclosing the ego with a plausible lane width.

    Rows use the official nine-column lanes.txt format. Both ego boundaries
    must be detected or marked permanent in the current row set. If the next
    outer boundary is unavailable, adjacent reach uses the observed ego width.
    """
    if not 0 <= target_x <= CURRENT_FIT_LIMIT_M:
        return None
    rows = np.asarray(rows, dtype=float)
    if rows.ndim != 2 or rows.shape[1] != 9:
        raise ValueError("Expected an N×9 array of PREVENTION lane rows.")
    usable = np.isfinite(rows[:, 2:8]).all(axis=1) & ((rows[:, 6] > 0) | (rows[:, 7] > 0))
    edges = [tuple(row) for row in rows[usable, 2:6]]
    pairs = [
        ObservedEgoLane(left, right)
        for left in edges for right in edges
        if left[0] > 0 > right[0] and ORIGIN_WIDTH_M[0] <= left[0] - right[0] <= ORIGIN_WIDTH_M[1]
    ]
    plausible = [pair for pair in pairs if pair.bounds_at(target_x) is not None]
    if not plausible:
        return None
    pair = min(plausible, key=lambda pair: abs(pair.left[0] + pair.right[0]))
    return ObservedEgoLane(
        pair.left, pair.right,
        outer_left=_outer_edge(edges, pair.left, 1, target_x),
        outer_right=_outer_edge(edges, pair.right, -1, target_x),
    )


def infer_ego_lane_from_one_edge(rows: np.ndarray, target_x: float) -> ObservedEgoLane | None:
    """Infer the missing edge 3.5 m from a single detected, permanent boundary.

    The observed edge sets the direction and shape of both edges. A reliable
    two-edge fit takes precedence, and nearly equidistant observations on
    opposite sides are too ambiguous for a one-edge estimate.
    """
    if not 0 <= target_x <= CURRENT_FIT_LIMIT_M or observed_ego_lane(rows, target_x) is not None:
        return None
    rows = np.asarray(rows, dtype=float)
    reliable = np.isfinite(rows[:, 2:8]).all(axis=1) & (rows[:, 6] > 0) & (rows[:, 7] > 0)
    edges = [tuple(row) for row in rows[reliable, 2:6]]
    candidates = [
        edge for edge in edges
        if abs(edge[0]) < INFERRED_WIDTH_M
        and abs(_slope(edge, 0.0)) <= MAX_EDGE_SLOPE
        and abs(_slope(edge, target_x)) <= MAX_EDGE_SLOPE
    ]
    if not candidates:
        return None
    measured = min(candidates, key=lambda edge: abs(edge[0]))
    if measured[0] == 0 or any(
        edge[0] * measured[0] < 0
        and abs(edge[0]) - abs(measured[0]) <= ONE_EDGE_AMBIGUITY_M
        for edge in candidates
    ):
        return None

    shift = -INFERRED_WIDTH_M if measured[0] > 0 else INFERRED_WIDTH_M
    estimated = (measured[0] + shift, *measured[1:])
    left, right = (measured, estimated) if measured[0] > 0 else (estimated, measured)
    return ObservedEgoLane(
        left, right,
        outer_left=_outer_edge(edges, left, 1, target_x),
        outer_right=_outer_edge(edges, right, -1, target_x),
    )
