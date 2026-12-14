from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
import json
from itertools import islice
from math import cos, sin
from pathlib import Path

import numpy as np
import polars as pl

from av2_trajectory_windows import AV2_SAMPLE_HZ
from train_surrounding_gru import observation_inputs


MOTION_YAW_LOOKBACK = 5
MOTION_YAW_MIN_DISPLACEMENT_M = 0.25
LANE_SEARCH_RADIUS_M = 4.0
LANE_GRID_CELL_M = 8.0
SCENES_PER_BATCH = 256


def causal_motion_headings(positions: np.ndarray) -> np.ndarray:
    """Estimate yaw from the last 0.5 seconds of the provided 10 Hz history."""
    headings = np.full(len(positions), np.nan)
    delta = positions[MOTION_YAW_LOOKBACK:] - positions[:-MOTION_YAW_LOOKBACK]
    moving = np.linalg.norm(delta, axis=1) >= MOTION_YAW_MIN_DISPLACEMENT_M
    headings[MOTION_YAW_LOOKBACK:][moving] = np.arctan2(delta[moving, 1], delta[moving, 0])
    return headings


def _xy(points: list[dict]) -> np.ndarray:
    return np.array([(point["x"], point["y"]) for point in points], dtype=float).reshape(-1, 2)


def _centerline(lane: dict) -> np.ndarray:
    if lane.get("centerline"):
        return _xy(lane["centerline"])

    left = _xy(lane.get("left_lane_boundary", []))
    right = _xy(lane.get("right_lane_boundary", []))
    if min(len(left), len(right)) < 2:
        return np.empty((0, 2))
    if np.linalg.norm(left[0] - right[-1]) < np.linalg.norm(left[0] - right[0]):
        right = right[::-1]

    # Boundaries can have different vertex counts. Interpolate by arc length.
    sample_locations = np.linspace(0, 1, max(len(left), len(right)))
    boundaries = []
    for points in (left, right):
        distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        if not np.isfinite(distance[-1]) or distance[-1] < 1e-6:
            return np.empty((0, 2))
        keep = np.r_[True, np.diff(distance) > 1e-6]
        boundaries.append(np.column_stack([
            np.interp(sample_locations, distance[keep] / distance[-1], points[keep, axis])
            for axis in range(2)
        ]))
    return (boundaries[0] + boundaries[1]) / 2


class LaneTangents:
    """Nearest compatible centerline tangents in the map coordinate frame."""

    def __init__(self, lane_segments: dict) -> None:
        centerlines = [
            _centerline(lane) for lane in lane_segments.values() if lane["lane_type"] == "VEHICLE"
        ]
        centerlines = [line for line in centerlines if len(line) >= 2]
        self.starts = np.concatenate([line[:-1] for line in centerlines]) if centerlines else np.empty((0, 2))
        ends = np.concatenate([line[1:] for line in centerlines]) if centerlines else np.empty((0, 2))
        offsets = ends - self.starts
        lengths = np.linalg.norm(offsets, axis=1)
        keep = np.isfinite(lengths) & (lengths > 1e-6)
        self.starts = self.starts[keep]
        self.offsets = offsets[keep]
        self.lengths_squared = lengths[keep] ** 2
        self.directions = self.offsets / lengths[keep, None]

        lower = np.floor((np.minimum(self.starts, ends[keep]) - LANE_SEARCH_RADIUS_M) / LANE_GRID_CELL_M)
        upper = np.floor((np.maximum(self.starts, ends[keep]) + LANE_SEARCH_RADIUS_M) / LANE_GRID_CELL_M)
        cells = defaultdict(list)
        for index, ((x0, y0), (x1, y1)) in enumerate(zip(lower.astype(int), upper.astype(int))):
            for x in range(x0, x1 + 1):
                for y in range(y0, y1 + 1):
                    cells[x, y].append(index)
        self.cells = {cell: np.asarray(indices) for cell, indices in cells.items()}

    def heading_features(self, positions: np.ndarray, headings: np.ndarray) -> np.ndarray:
        output = np.zeros((len(positions), 3), dtype=np.float32)
        rows = np.flatnonzero(np.isfinite(headings))
        if not len(rows):
            return output

        point_cells = np.floor(positions[rows] / LANE_GRID_CELL_M).astype(int)
        cells, group_ids, counts = np.unique(point_cells, axis=0, return_inverse=True, return_counts=True)
        groups = np.split(rows[np.argsort(group_ids)], np.cumsum(counts)[:-1])
        for (x, y), group in zip(cells, groups):
            indices = self.cells.get((x, y))
            if indices is None:
                continue

            starts = self.starts[indices]
            offsets = self.offsets[indices]
            directions = self.directions[indices]
            relative = positions[group, None, :] - starts
            projection = (relative * offsets).sum(axis=2) / self.lengths_squared[indices]
            displacement = relative - np.clip(projection, 0, 1)[..., None] * offsets
            distance_squared = (displacement * displacement).sum(axis=2)

            # Avoid opposite-direction lanes and sharp, ambiguous intersection matches.
            cosine = np.cos(headings[group])
            sine = np.sin(headings[group])
            aligned = cosine[:, None] * directions[:, 0] + sine[:, None] * directions[:, 1]
            distance_squared[(aligned < 0.5) | (distance_squared > LANE_SEARCH_RADIUS_M ** 2)] = np.inf
            nearest = np.argmin(distance_squared, axis=1)
            nearest_distance = distance_squared[np.arange(len(group)), nearest]
            nearest_direction = directions[nearest]
            similar_distance = distance_squared <= (np.sqrt(nearest_distance)[:, None] + 0.35) ** 2
            dissimilar_heading = nearest_direction @ directions.T < np.sqrt(3) / 2
            ambiguous = np.any(similar_distance & dissimilar_heading, axis=1)
            valid = np.isfinite(nearest_distance) & ~ambiguous

            output[group[valid], 0] = (sine * nearest_direction[:, 0] - cosine * nearest_direction[:, 1])[valid]
            output[group[valid], 1] = aligned[np.arange(len(group)), nearest][valid]
            output[group[valid], 2] = 1.0
        return output


def load_av2_lane_arrays(
    scenario_dirs: Iterable[Path],
    obs_len: int,
    pred_len: int,
    stride: int = 10,
    *,
    use_motion_proxy: bool = False,
    motion_proxy_fraction: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Add sine, cosine and validity of lane-relative yaw to each observed step."""
    if min(obs_len, pred_len, stride) < 1:
        raise ValueError("Observation length, prediction length and stride must be positive")
    if not 0 <= motion_proxy_fraction <= 1:
        raise ValueError("Motion proxy fraction must be between zero and one")

    fraction = 1.0 if use_motion_proxy else motion_proxy_fraction
    rng = np.random.default_rng(42)
    directories = iter(scenario_dirs)
    batches = []
    processed = 0
    while paths := list(islice(directories, SCENES_PER_BATCH)):
        batches.append(_load_av2_lane_batch(paths, obs_len, pred_len, stride, fraction, rng))
        processed += len(paths)
        if processed % 4096 == 0:
            print(f"  Processed {processed:,} scenarios", flush=True)

    if not batches:
        return _load_av2_lane_batch([], obs_len, pred_len, stride, fraction, rng)
    if len(batches) == 1:
        return batches[0]
    features, targets, cv_predictions = zip(*batches)
    return np.concatenate(features), np.concatenate(targets), np.concatenate(cv_predictions)


def _load_av2_lane_batch(
    scenario_dirs: list[Path], obs_len: int, pred_len: int, stride: int,
    fraction: float, rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    window_len = obs_len + pred_len
    dt = 1 / AV2_SAMPLE_HZ
    features, targets, cv_predictions = [], [], []

    for directory in scenario_dirs:
        tracks = pl.read_parquet(
            directory / f"scenario_{directory.name}.parquet",
            columns=["track_id", "object_type", "timestep", "position_x", "position_y", "heading"],
        ).filter(
            pl.col("timestep").is_not_null(),
            pl.col("position_x").is_finite(),
            pl.col("position_y").is_finite(),
        )
        ego = tracks.filter(pl.col("track_id") == "AV", pl.col("heading").is_finite())
        ego_poses = {
            timestep: (x, y, heading)
            for timestep, x, y, heading in ego.select("timestep", "position_x", "position_y", "heading").iter_rows()
        }
        candidates = tracks.filter(
            pl.col("track_id") != "AV", pl.col("object_type").is_in(["vehicle", "bus"])
        ).sort("track_id", "timestep").with_row_index()
        positions = candidates.select("position_x", "position_y").to_numpy()
        windows = []
        native_rows = np.zeros(len(candidates), dtype=bool)
        proxy_rows = np.zeros(len(candidates), dtype=bool)
        proxy_headings = np.full(len(candidates), np.nan)

        # Keep the same track order, gap handling and stride as load_av2_windows.
        for track in candidates.partition_by("track_id"):
            if len(track) < window_len:
                continue
            offset = int(track["index"][0])
            timesteps = track["timestep"].to_numpy()
            boundaries = [0, *(np.flatnonzero(np.diff(timesteps) != 1) + 1), len(track)]
            for start, stop in zip(boundaries, boundaries[1:]):
                proxy_used = False
                for left in range(start, stop - window_len + 1, stride):
                    ego_pose = ego_poses.get(int(timesteps[left + obs_len - 1]))
                    if ego_pose is None:
                        continue
                    left_row = left + offset
                    obs_stop = left_row + obs_len
                    proxy = fraction > 0 and rng.random() < fraction
                    windows.append((left_row, ego_pose, proxy))
                    if proxy:
                        proxy_rows[left_row + MOTION_YAW_LOOKBACK:obs_stop] = True
                        proxy_used = True
                    else:
                        native_rows[left_row:obs_stop] = True
                if proxy_used:
                    segment = slice(start + offset, stop + offset)
                    proxy_headings[segment] = causal_motion_headings(positions[segment])

        if not windows:
            continue
        map_path = directory / f"log_map_archive_{directory.name}.json"
        lanes = LaneTangents(json.loads(map_path.read_text(encoding="utf-8"))["lane_segments"])
        native_features = np.zeros((len(candidates), 3), dtype=np.float32)
        native_features[native_rows] = lanes.heading_features(
            positions[native_rows], candidates["heading"].to_numpy()[native_rows]
        )
        proxy_features = np.zeros_like(native_features)
        proxy_features[proxy_rows] = lanes.heading_features(positions[proxy_rows], proxy_headings[proxy_rows])

        for left, (ego_x, ego_y, heading), proxy in windows:
            cosine, sine = cos(heading), sin(heading)
            city_from_ego_rotation = np.array([[cosine, -sine], [sine, cosine]])
            ego_positions = (positions[left:left + window_len] - (ego_x, ego_y)) @ city_from_ego_rotation
            ego_positions = ego_positions.astype(np.float32)
            observed = ego_positions[:obs_len]
            inputs, cv = observation_inputs(observed, dt, pred_len)
            extra = (proxy_features if proxy else native_features)[left:left + obs_len].copy()
            if proxy:
                extra[:MOTION_YAW_LOOKBACK] = 0
            features.append(np.concatenate((inputs, extra), axis=1))
            targets.append(ego_positions[obs_len:] - observed[-1])
            cv_predictions.append(cv)

    return (
        np.asarray(features, dtype=np.float32).reshape(-1, obs_len, 7),
        np.asarray(targets, dtype=np.float32).reshape(-1, pred_len, 2),
        np.asarray(cv_predictions, dtype=np.float32).reshape(-1, pred_len, 2),
    )
