"""Causal direction estimates from PREVENTION tracks and lane markings."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from av2_lane_features import causal_motion_headings


def load_lane_boundaries(path: Path) -> np.ndarray:
    """Index official lanes.txt rows by camera frame and lane ID."""
    rows = np.loadtxt(path, ndmin=2)
    if (
        rows.shape[1] != 9
        or not np.isfinite(rows).all()
        or (rows[:, :2] < 0).any()
        or not np.equal(rows[:, :2], np.floor(rows[:, :2])).all()
    ):
        raise ValueError("Expected nine finite PREVENTION lane columns and nonnegative integer IDs.")
    ids = rows[:, :2].astype(np.int64)
    if len(np.unique(ids, axis=0)) != len(ids):
        raise ValueError("Duplicate PREVENTION lane ID in the same frame.")

    shape = (int(ids[:, 0].max()) + 1, int(ids[:, 1].max()) + 1, rows.shape[1])
    boundaries = np.full(shape, np.nan, dtype=np.float64)
    boundaries[ids[:, 0], ids[:, 1]] = rows
    return boundaries


def _lane_tangent(rows: np.ndarray, x: float, y: float) -> float | None:
    if not 0 <= x <= 45 or not np.isfinite(y):
        return None
    available = rows[(rows[:, 6] > 0) | (rows[:, 7] > 0), 2:6]
    left = available[available[:, 0] > 0]
    right = available[available[:, 0] < 0]

    # The pair must enclose the ego at its origin and remain one lane wide at x.
    pair = None
    best_score = np.inf
    for left_coefficients in left:
        for right_coefficients in right:
            width_at_origin = left_coefficients[0] - right_coefficients[0]
            if not 3.0 <= width_at_origin <= 4.4:
                continue
            y_left = np.polynomial.polynomial.polyval(x, left_coefficients)
            y_right = np.polynomial.polynomial.polyval(x, right_coefficients)
            if not 2.8 <= y_left - y_right <= 4.7:
                continue
            score = abs(left_coefficients[0] + right_coefficients[0])
            if score < best_score:
                pair = (left_coefficients, right_coefficients, y_left, y_right)
                best_score = score
    if pair is None:
        return None

    left_coefficients, right_coefficients, y_left, y_right = pair
    coefficients = left_coefficients if y >= (y_left + y_right) * 0.5 else right_coefficients
    _, c1, c2, c3 = coefficients
    slope = c1 + 2 * c2 * x + 3 * c3 * x * x
    return float(np.arctan(slope)) if abs(slope) <= 1 else None


def prevention_lane_angle_features(
    observed: np.ndarray,
    ego_relative: np.ndarray,
    poses: np.ndarray,
    frames: np.ndarray,
    boundaries: np.ndarray,
) -> np.ndarray:
    """Return sin/cos of motion minus lane heading, and a validity flag.

    Observed positions are in the last ego frame. Ego-relative points and lane
    polynomials are in each row's own ego frame. Missing angle rows are zero;
    directions use only the history through the row being computed.
    """
    observed = np.asarray(observed, dtype=np.float64)
    ego_relative = np.asarray(ego_relative, dtype=np.float64)
    poses = np.asarray(poses, dtype=np.float64)
    frames = np.asarray(frames)
    size = len(observed)
    if (
        observed.shape != (size, 2)
        or ego_relative.shape != (size, 2)
        or poses.shape != (size, 3)
        or frames.shape != (size,)
        or not np.issubdtype(frames.dtype, np.integer)
        or np.any(np.diff(frames) < 0)
        or boundaries.ndim != 3
        or boundaries.shape[2] != 9
    ):
        raise ValueError("Expected matching PREVENTION observations, ego poses, and nondecreasing frame IDs.")
    features = np.zeros((size, 3), dtype=np.float32)
    if size == 0:
        return features
    reference_yaw = poses[-1, 2]
    motion_headings = causal_motion_headings(observed)
    for index in np.flatnonzero(np.isfinite(motion_headings)):
        frame = frames[index]
        if not 0 <= frame < len(boundaries):
            continue
        tangent = _lane_tangent(boundaries[frame], *ego_relative[index])
        if tangent is None:
            continue

        lane_heading = tangent + poses[index, 2] - reference_yaw
        delta = motion_headings[index] - lane_heading
        if np.isfinite(delta):
            features[index] = (np.sin(delta), np.cos(delta), 1.0)
    return features
