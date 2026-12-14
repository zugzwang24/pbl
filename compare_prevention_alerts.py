from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch

from prevention_cutin_geometry import ObservedEgoLane

from benchmark_trajectory_models import TransformerResidualPredictor
from prevention_cutin_events import (
    DIRECTION_SPEED_WINDOW_STEPS,
    OPPOSITE_SPEED_MPS,
    confirm_two_frame_alerts,
    group_cutin_alerts,
    suppress_repeated_maneuver_notifications,
)
from train_surrounding_gru import observation_inputs, predict


@dataclass(frozen=True)
class Case:
    name: str
    track_id: int
    start_frame: int
    end_frame: int
    crossing_frame: int | None = None
    scored: bool = True


CASES = (
    Case("white_van_cut_in", 35, 4532, 4557, crossing_frame=4557),
    Case("green_car_pass", 51, 6080, 6150),
)

SAMPLE_HZ = 10.0
LANE_WIDTH_M = 3.5
FORWARD_LIMIT_M = 30.0
EGO_MOTION_LOOKBACK_S = 0.5
MAX_RECENT_IPM_SPEED_MPS = 65.0
RECENT_IPM_STEPS = 5
LANE_LOOKBACK_FRAMES = 5
CROSSING_WARNING_HORIZON_S = 2.5
LANE_BOUNDARY_MARGIN_M = 0.10
BASELINE_APPROACH_WINDOW_S = 0.5
BASELINE_MIN_APPROACH_MPS = 0.2
MIN_ROBUST_FORWARD_SPEED_MPS = 1.5
MOTION_SPEED_BLOCK_FRAMES = 5
MIN_MOTION_HISTORY_SPAN_S = 0.8
MOTION_CLEARANCE_WINDOW_FRAMES = 9
MAX_LANE_REFERENCE_JUMP_M = 0.60
MAX_CLEARANCE_RESIDUAL_M = 0.45
MIN_CONSISTENT_RETREAT_MPS = 0.35
METHODS = ("transformer_residual", "last_position", "rule_based")


def ego_frame_rotation(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s], [s, c]])


def align_history(history: np.ndarray, poses: np.ndarray) -> np.ndarray:
    """Express each ego-local point in the fixed ego frame at the final observation."""
    scene = np.stack([
        pose[:2] + point @ ego_frame_rotation(pose[2]).T
        for point, pose in zip(history, poses)
    ])
    return ((scene - poses[-1, :2]) @ ego_frame_rotation(poses[-1, 2])).astype(np.float32)


def median_recent_forward_speed_mps(
    frame: int, track: Mapping[int, np.ndarray],
    ego_poses: Mapping[int, tuple[float, float, float]], sensor_times: Mapping[int, float],
) -> float | None:
    """Measure recent world motion along the ego heading at each step's endpoint."""
    indices = range(frame - DIRECTION_SPEED_WINDOW_STEPS, frame + 1)
    if not all(index in track and index in ego_poses and index in sensor_times for index in indices):
        return None
    points = np.array([track[index] for index in indices], dtype=np.float64)
    poses = np.array([ego_poses[index] for index in indices], dtype=np.float64)
    times = np.array([sensor_times[index] for index in indices], dtype=np.float64)
    if not (np.isfinite(points).all() and np.isfinite(poses).all() and np.isfinite(times).all()):
        return None
    elapsed = np.diff(times)
    if np.any(elapsed <= 0):
        return None

    cosine, sine = np.cos(poses[:, 2]), np.sin(poses[:, 2])
    x, y = points.T
    world = poses[:, :2] + np.column_stack((x * cosine - y * sine, x * sine + y * cosine))
    forward = np.column_stack((cosine[1:], sine[1:]))
    speed = np.einsum("ij,ij->i", np.diff(world, axis=0), forward) / elapsed
    return float(np.median(speed)) if np.isfinite(speed).all() else None


def first_entry_s(future: np.ndarray, side: float) -> float | None:
    indices = np.flatnonzero(side * future[:, 1] <= LANE_WIDTH_M / 2)
    return (int(indices[0]) + 1) / SAMPLE_HZ if len(indices) else None


def forward_distance_at_entry(
    entry_point: np.ndarray, entry_s: float, poses: np.ndarray, pose_times: np.ndarray
) -> float:
    """Express the predicted entry point in the extrapolated ego pose at entry time."""
    earlier = max(0, int(np.searchsorted(pose_times, -EGO_MOTION_LOOKBACK_S, side="right")) - 1)
    elapsed_s = pose_times[-1] - pose_times[earlier]
    anchor = poses[-1]
    motion = anchor - poses[earlier]
    yaw_change = np.arctan2(np.sin(motion[2]), np.cos(motion[2]))
    scale = entry_s / elapsed_s
    predicted_yaw = anchor[2] + yaw_change * scale
    remaining_world = entry_point @ ego_frame_rotation(anchor[2]).T - motion[:2] * scale
    return float((remaining_world @ ego_frame_rotation(predicted_yaw))[0])


def lane_reference_at(frame, point, ego_poses, boundaries):
    """Find a current or recent lane observation and a transform into its frame."""
    from prevention_cutin_geometry import infer_ego_lane_from_one_edge, observed_ego_lane

    current_pose = np.array(ego_poses[frame])
    current_rotation = ego_frame_rotation(current_pose[2])
    for prior_frame in range(frame, max(-1, frame - LANE_LOOKBACK_FRAMES - 1), -1):
        if prior_frame not in ego_poses:
            break
        if prior_frame >= len(boundaries):
            continue
        prior_pose = np.array(ego_poses[prior_frame])
        prior_rotation = ego_frame_rotation(prior_pose[2])
        rotation = current_rotation.T @ prior_rotation
        offset = (current_pose[:2] - prior_pose[:2]) @ prior_rotation
        projected = point @ rotation + offset
        lane = observed_ego_lane(boundaries[prior_frame], projected[0])
        if lane is None:
            continue
        ego_bounds = lane.bounds_at(offset[0])
        target_bounds = lane.bounds_at(projected[0])
        if ego_bounds is None or target_bounds is None or not ego_bounds[0] < offset[1] < ego_bounds[1]:
            continue
        source = "measured" if prior_frame == frame else "recent_measured"
        return lane, rotation, offset, projected, target_bounds, prior_frame, source
    if frame < len(boundaries):
        lane = infer_ego_lane_from_one_edge(boundaries[frame], point[0])
        if lane is not None and (bounds := lane.bounds_at(point[0])) is not None:
            return lane, np.eye(2), np.zeros(2), point, bounds, frame, "one_edge_width_estimate"
    return None


def lane_approach_speed(rows: list[dict], side: str) -> float | None:
    """Estimate recent motion toward the lane edge from observed clearances only."""
    clearance = f"{side}_clearance_m"
    recent = [(row["frame"], row[clearance]) for row in rows[-RECENT_IPM_STEPS - 1:] if row[clearance] is not None]
    if len(recent) < 4 or recent[-1][0] != rows[-1]["frame"]:
        return None
    frames, distances = np.array(recent).T
    time = (frames - frames.mean()) / SAMPLE_HZ
    return float(-(time @ distances) / (time @ time))


def _median_clearance_slope(clearance: np.ndarray, times: np.ndarray, separation: int) -> float:
    first, last = np.triu_indices(len(clearance), k=separation)
    return float(np.median((clearance[last] - clearance[first]) / (times[last] - times[first])))


def warning_motion_evidence(
    observed: np.ndarray, times: np.ndarray, frames: range, blocked: set[int], lane: ObservedEgoLane,
    rotation: np.ndarray, offset: np.ndarray, side: int, rows: list[dict],
) -> dict:
    """Check a raw warning candidate using only observed, ego-aligned motion."""
    usable = np.array([frame not in blocked for frame in frames], dtype=bool)
    time = times[usable]
    forward = observed[usable, 0]
    block = MOTION_SPEED_BLOCK_FRAMES
    evidence = dict(motion_evidence="stable", robust_forward_speed_mps=None,
                    lane_reference_jump_m=None, clearance_fit_residual_m=None)
    if len(time) >= 2 * block and time[-1] - time[0] >= MIN_MOTION_HISTORY_SPAN_S:
        dt = np.median(time[-block:]) - np.median(time[:block])
        if dt > 0:
            speed = float((np.median(forward[-block:]) - np.median(forward[:block])) / dt)
            evidence["robust_forward_speed_mps"] = speed
            if speed < MIN_ROBUST_FORWARD_SPEED_MPS:
                evidence["motion_evidence"] = "insufficient_forward_motion"
                return evidence

    window = MOTION_CLEARANCE_WINDOW_FRAMES
    fixed = lane.signed_clearances(observed[-window:] @ rotation + offset, side)
    fixed[~usable[-window:]] = np.nan
    time = times[-window:]
    key = "left_clearance_m" if side == 1 else "right_clearance_m"
    # The same point is measured twice, once against its frame's boundary
    # and once against a fixed boundary, so their difference isolates fit jumps.
    tail = min(len(fixed), len(rows), RECENT_IPM_STEPS + 1)
    if tail >= 2:
        changing = np.asarray([row[key] for row in rows[-tail:]], dtype=float)
        jumps = np.abs(np.diff(changing - fixed[-tail:]))
        if np.isfinite(jumps).any():
            jump = float(np.nanmax(jumps))
            evidence["lane_reference_jump_m"] = jump
            if jump > MAX_LANE_REFERENCE_JUMP_M:
                evidence["motion_evidence"] = "unstable_lane_reference"
                return evidence

    missing = np.flatnonzero(~np.isfinite(fixed))
    start = int(missing[-1]) + 1 if len(missing) else 0
    fixed, time = fixed[start:], time[start:]
    if len(fixed) < RECENT_IPM_STEPS + 1:
        return evidence
    trend = _median_clearance_slope(fixed, time, separation=3)
    residuals = fixed - trend * time
    residual = float(np.max(np.abs(residuals - np.median(residuals))))
    evidence["clearance_fit_residual_m"] = residual
    if residual > MAX_CLEARANCE_RESIDUAL_M:
        evidence["motion_evidence"] = "unstable_target_clearance"
    elif (
        _median_clearance_slope(fixed[-4:], time[-4:], separation=2) > MIN_CONSISTENT_RETREAT_MPS
        and _median_clearance_slope(fixed[-6:], time[-6:], separation=2) > MIN_CONSISTENT_RETREAT_MPS
    ):
        evidence["motion_evidence"] = "consistent_retreat"
    return evidence


def read_ego_poses(path: Path) -> tuple[dict[int, tuple[float, float, float]], dict[int, float]]:
    poses = {}
    sensor_times = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            frame = int(row["frame"])
            pose = tuple(float(row[key]) for key in ("x_m", "y_m", "yaw_rad"))
            if frame in poses or not np.isfinite(pose).all():
                raise ValueError(f"Invalid or repeated ego pose at frame {frame}.")
            poses[frame] = pose
            if row.get("sensor_time_s"):
                sensor_times[frame] = float(row["sensor_time_s"])
    return poses, sensor_times


def read_cases(path: Path) -> tuple[Case, ...]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        cases = []
        for row in csv.DictReader(handle):
            scored = row.get("scored", "1")
            if scored not in ("0", "1"):
                raise ValueError(f"Invalid scored flag for {row['case']}.")
            cases.append(Case(
                row["case"], int(row["track_id"]), int(row["start_frame"]), int(row["end_frame"]),
                int(row["crossing_frame"]) if row["crossing_frame"] else None, scored == "1",
            ))
    if not cases or len({case.name for case in cases}) != len(cases):
        raise ValueError("Expected at least one case and a distinct name for each case.")
    for case in cases:
        if case.start_frame < 0 or case.end_frame <= case.start_frame:
            raise ValueError(f"Invalid evaluation frame range for {case.name}.")
        if case.crossing_frame is not None and case.end_frame != case.crossing_frame:
            raise ValueError(f"Positive case {case.name} must end at its crossing frame (exclusive).")
    return tuple(cases)


def evaluate_case(
    case: Case,
    track: dict[int, np.ndarray],
    ego_poses: dict[int, tuple[float, float, float]],
    model: TransformerResidualPredictor,
    checkpoint: dict,
    sensor_times: dict[int, float] | None = None,
    lane_boundaries: np.ndarray | None = None,
    *,
    transformer_range_at_entry: bool = False,
    observed_lane_rule: bool = False,
    clipped_frames: set[int] | None = None,
    opposite_direction_filter: bool = False,
    confirmed_direction_rule: bool = False,
    deduplicate_maneuvers: bool = False,
    stable_motion_filter: bool = False,
    direction_sensor_times: Mapping[int, float] | None = None,
) -> tuple[list[dict], dict]:
    if observed_lane_rule and (lane_boundaries is None or not transformer_range_at_entry):
        raise ValueError("The observed-lane rule needs lane observations and the crossing-distance check.")
    filter_direction = opposite_direction_filter or confirmed_direction_rule
    if filter_direction and not observed_lane_rule:
        raise ValueError("The opposite-direction filter needs the observed-lane rule.")
    if deduplicate_maneuvers and not observed_lane_rule:
        raise ValueError("Maneuver deduplication needs the observed-lane rule.")
    if stable_motion_filter and not observed_lane_rule:
        raise ValueError("The stable-motion filter needs the observed-lane rule.")
    motion_sensor_times = direction_sensor_times if direction_sensor_times is not None else (sensor_times or {})
    obs_len = checkpoint["obs_len"]
    pred_len = checkpoint["pred_len"]
    horizon_s = pred_len / SAMPLE_HZ
    history_grid = np.arange(1 - obs_len, 1) / SAMPLE_HZ
    blocked_frames = clipped_frames or frozenset()
    rows = []
    for frame in range(case.start_frame, case.end_frame):
        row = dict(case=case.name, track_id=case.track_id, frame=frame, time_s=frame / SAMPLE_HZ)
        row.update({key: None for key in (
            "history_status", "eligible", "x_m", "y_m", "approach_mps",
            "transformer_entry_in_s", "last_position_entry_in_s", "rule_entry_in_s",
            "valid_angle_steps", "anchor_angle_deg", *METHODS,
        )})
        if transformer_range_at_entry:
            row["transformer_entry_x_m"] = None
        rows.append(row)
        lane_reference = None
        if observed_lane_rule:
            row.update(left_clearance_m=None, right_clearance_m=None, source_side=None, lane_source_frame=None,
                       lane_geometry=None, ipm_quality=None, lane_approach_mps=None, entry_source=None)
            point = track.get(frame)
            if point is not None and 0 < point[0] <= 45 and frame in ego_poses and frame not in blocked_frames:
                lane_reference = lane_reference_at(frame, point, ego_poses, lane_boundaries)
                if lane_reference is not None:
                    _, _, _, projected, (right, left), prior_frame, source = lane_reference
                    row.update(left_clearance_m=float(projected[1] - left),
                               right_clearance_m=float(right - projected[1]), lane_source_frame=prior_frame,
                               lane_geometry=source)
        start = frame - obs_len + 1
        if sensor_times is not None:
            if frame not in sensor_times:
                row["history_status"] = "missing_ego_history"
                continue
            start = frame
            minimum_time = sensor_times[frame] + history_grid[0]
            while start in sensor_times and sensor_times[start] > minimum_time:
                start -= 1
            if not all(index in sensor_times for index in range(start, frame + 1)):
                row["history_status"] = "missing_ego_history"
                continue
        indices = range(start, frame + 1)
        if not all(index in track for index in indices):
            row["history_status"] = "missing_track_history"
            continue
        if not all(index in ego_poses for index in indices):
            row["history_status"] = "missing_ego_history"
            continue

        vehicle_relative = np.stack([track[index] for index in indices])
        x, y = map(float, vehicle_relative[-1])
        adjacent_lane = LANE_WIDTH_M / 2 < abs(y) < 1.5 * LANE_WIDTH_M
        current_range_ok = 0 < x <= FORWARD_LIMIT_M
        lane_side = None
        if lane_reference is not None:
            lane_side = lane_reference[0].adjacent_side(*lane_reference[3])
        if observed_lane_rule:
            if lane_side is None and lane_reference is not None:
                for sign, name in ((1, "left"), (-1, "right")):
                    clearance = f"{name}_clearance_m"
                    if -LANE_BOUNDARY_MARGIN_M <= row[clearance] <= 0 and any(
                        previous[clearance] is not None and previous[clearance] > LANE_BOUNDARY_MARGIN_M
                        for previous in rows[-RECENT_IPM_STEPS - 1:-1]
                    ):
                        lane_side = sign
                        break
            lane_side_name = None if lane_side is None else "left" if lane_side == 1 else "right"
            approach_speed = lane_approach_speed(rows, lane_side_name) if lane_side_name is not None else None
            row.update(source_side=lane_side_name, lane_approach_mps=approach_speed)
            eligible = current_range_ok and approach_speed is not None and approach_speed >= BASELINE_MIN_APPROACH_MPS
            if any(index in blocked_frames for index in range(frame - RECENT_IPM_STEPS + 1, frame + 1)):
                row["ipm_quality"] = "clipped_box"
                eligible = False
        else:
            eligible = adjacent_lane and x > 0 and (transformer_range_at_entry or current_range_ok)
        row.update(history_status="complete", eligible=int(eligible), x_m=x, y_m=y)
        row.update({method: 0 for method in METHODS})
        if not eligible:
            continue

        poses = np.array([ego_poses[index] for index in indices])
        aligned_history = align_history(vehicle_relative, poses)
        observed = aligned_history
        sample_indices = np.arange(len(poses))
        pose_times = history_grid
        if sensor_times is not None:
            pose_times = np.array([sensor_times[index] - sensor_times[frame] for index in indices])
            if np.any(np.diff(pose_times) <= 0):
                raise ValueError(f"Non-increasing camera timestamps in history ending at frame {frame}.")
            observed = np.column_stack([
                np.interp(history_grid, pose_times, observed[:, axis]) for axis in range(2)
            ]).astype(np.float32)
            sample_indices = np.searchsorted(pose_times, history_grid, side="right") - 1
            old_y = float(np.interp(-BASELINE_APPROACH_WINDOW_S, pose_times, vehicle_relative[:, 1]))
        else:
            lookback = round(BASELINE_APPROACH_WINDOW_S * SAMPLE_HZ)
            old_y = float(vehicle_relative[-1 - lookback, 1])
        if observed_lane_rule:
            speed = np.linalg.norm(np.diff(observed[-RECENT_IPM_STEPS - 1:], axis=0), axis=1) * SAMPLE_HZ
            if np.any(speed > MAX_RECENT_IPM_SPEED_MPS):
                row.update(ipm_quality="unstable_motion", eligible=0)
                continue
            row["ipm_quality"] = "ok"
        inputs, cv = observation_inputs(observed, 1 / SAMPLE_HZ, pred_len)
        if lane_boundaries is not None:
            from prevention_lane_angles import prevention_lane_angle_features

            angles = prevention_lane_angle_features(
                observed, vehicle_relative[sample_indices], poses[sample_indices],
                np.array(indices)[sample_indices], lane_boundaries,
            )
            row["valid_angle_steps"] = int(angles[:, 2].sum())
            if angles[-1, 2]:
                row["anchor_angle_deg"] = float(np.degrees(np.arctan2(angles[-1, 0], angles[-1, 1])))
            inputs = np.column_stack((inputs, angles))
        normalized = (inputs.astype(np.float32)[None] - checkpoint["feature_mean"].numpy()) / checkpoint["feature_std"].numpy()
        offsets = predict(model, normalized, cv.astype(np.float32)[None], torch.device("cpu"))[0]
        side = float(np.sign(y))
        future = observed[-1] + offsets
        if observed_lane_rule:
            lane, lane_rotation, lane_offset, _, _, _, _ = lane_reference
            step = lane.first_entry_step(future @ lane_rotation + lane_offset)
            entry_s = (step + 1) / SAMPLE_HZ if step is not None else None
            row["entry_source"] = "model_crossing" if entry_s is not None else None
            if row["lane_geometry"] == "one_edge_width_estimate" and (entry_s is None or entry_s > CROSSING_WARNING_HORIZON_S):
                clearance = row[f"{lane_side_name}_clearance_m"]
                observed_entry = max(1, int(np.ceil(clearance / approach_speed * SAMPLE_HZ))) / SAMPLE_HZ
                if observed_entry <= CROSSING_WARNING_HORIZON_S:
                    entry_s = observed_entry
                    row["entry_source"] = "observed_lateral_motion"
            if entry_s is not None and entry_s > CROSSING_WARNING_HORIZON_S:
                entry_s = None
        else:
            entry_s = first_entry_s(future, side)
        row["transformer_entry_in_s"] = entry_s
        if entry_s is not None:
            if transformer_range_at_entry:
                step = round(entry_s * SAMPLE_HZ) - 1
                entry_x = forward_distance_at_entry(future[step], entry_s, poses, pose_times)
                row["transformer_entry_x_m"] = entry_x
                plausible = not observed_lane_rule or (
                    np.linalg.norm(future[step] - observed[-1]) / entry_s <= MAX_RECENT_IPM_SPEED_MPS
                )
                row["transformer_residual"] = int(plausible and 0 < entry_x <= FORWARD_LIMIT_M)
            else:
                row["transformer_residual"] = 1

        if stable_motion_filter and row["transformer_residual"] == 1:
            motion_frames = indices[-obs_len:]
            actual_times = np.array([motion_sensor_times.get(index, np.nan) for index in motion_frames])
            if not np.isfinite(actual_times).all() or np.any(np.diff(actual_times) <= 0):
                actual_times = np.asarray(motion_frames, dtype=float) / SAMPLE_HZ
            row.update(warning_motion_evidence(
                aligned_history[-len(motion_frames):], actual_times, motion_frames, blocked_frames,
                lane, lane_rotation, lane_offset, lane_side, rows,
            ))

        if not current_range_ok:
            continue
        last_position = np.repeat(observed[-1][None], pred_len, axis=0)
        row["last_position_entry_in_s"] = first_entry_s(last_position, side)
        row["last_position"] = int(row["last_position_entry_in_s"] is not None)

        approach = side * (old_y - y) / BASELINE_APPROACH_WINDOW_S
        row["approach_mps"] = approach
        if approach + 1e-9 >= BASELINE_MIN_APPROACH_MPS:
            t_entry = (abs(y) - LANE_WIDTH_M / 2) / approach
            row["rule_entry_in_s"] = t_entry
            row["rule_based"] = int(t_entry <= horizon_s + 1e-9)

    if observed_lane_rule:
        for row in rows:
            row["raw_alert"] = row["transformer_residual"]
        candidate_key = "raw_alert"
        if filter_direction:
            direction_times = direction_sensor_times if direction_sensor_times is not None else (sensor_times or {})
            for row in rows:
                candidate = row["raw_alert"]
                median_forward = (
                    median_recent_forward_speed_mps(row["frame"], track, ego_poses, direction_times)
                    if candidate == 1 else None
                )
                row["median_forward_speed_mps"] = median_forward
                row["direction_filtered_alert"] = (
                    0 if median_forward is not None and median_forward <= OPPOSITE_SPEED_MPS else candidate
                )
            candidate_key = "direction_filtered_alert"
        if stable_motion_filter:
            for row in rows:
                candidate = row[candidate_key]
                row["motion_filtered_alert"] = (
                    0 if candidate == 1 and row["motion_evidence"] != "stable" else candidate
                )
            candidate_key = "motion_filtered_alert"
        if confirmed_direction_rule:
            confirmed = confirm_two_frame_alerts(rows, candidate_key=candidate_key)
            for row, candidate in zip(rows, confirmed, strict=True):
                row["confirmed_alert"] = candidate
            candidate_key = "confirmed_alert"
        rows, _ = group_cutin_alerts(rows, sample_hz=SAMPLE_HZ, candidate_key=candidate_key)
        if deduplicate_maneuvers:
            suppress_repeated_maneuver_notifications(rows, sample_hz=SAMPLE_HZ, candidate_key=candidate_key)
        for row in rows:
            row["transformer_residual"] = row["notification"] if row["raw_alert"] is not None else None

    result = {
        "track_id": case.track_id,
        "scored": case.scored,
        "frames": [case.start_frame, case.end_frame],
        "crossing_frame": case.crossing_frame,
        "complete_observation_frames": sum(row["history_status"] == "complete" for row in rows),
        "eligible_frames": sum(row["eligible"] == 1 for row in rows),
        "methods": {},
    }
    for method in METHODS:
        alerts = [row["frame"] for row in rows if row[method] == 1]
        first = alerts[0] if alerts else None
        lead_s = None
        if case.crossing_frame is not None and first is not None:
            lead_s = (case.crossing_frame - first) / SAMPLE_HZ
            if sensor_times is not None:
                lead_s = round(sensor_times[case.crossing_frame] - sensor_times[first], 6)
        result["methods"][method] = {
            "warning_frames": len(alerts),
            "first_warning_frame": first,
            "first_warning_time_s": first / SAMPLE_HZ if first is not None else None,
            "lead_time_s": lead_s,
        }
    return rows, result


def summarize_cases(results: dict[str, dict]) -> dict:
    positives = [
        result for result in results.values()
        if result.get("scored", True) and result["crossing_frame"] is not None and result["complete_observation_frames"] > 0
    ]
    negatives = [
        result for result in results.values()
        if result.get("scored", True) and result["crossing_frame"] is None and result["eligible_frames"] > 0
    ]
    scores = {}
    for method in METHODS:
        leads = [
            case["methods"][method]["lead_time_s"] for case in positives
            if case["methods"][method]["lead_time_s"] is not None
        ]
        scores[method] = {
            "detected_positive_cases": len(leads),
            "missed_positive_cases": len(positives) - len(leads),
            "median_lead_time_s_on_detected_cases": float(np.median(leads)) if leads else None,
            "negative_cases_with_alarm": sum(case["methods"][method]["warning_frames"] > 0 for case in negatives),
        }
    audit_cases = sum(not result.get("scored", True) for result in results.values())
    return {
        "scored_positive_cases": len(positives),
        "scored_negative_cases": len(negatives),
        "audit_only_cases": audit_cases,
        "excluded_cases_without_required_observations": len(results) - audit_cases - len(positives) - len(negatives),
        "methods": scores,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare warnings on PREVENTION Record 1 Drive 1 cases.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--trajectories", type=Path, required=True)
    parser.add_argument("--ego-poses", type=Path, required=True, help="CSV with frame,x_m,y_m,yaw_rad.")
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--time-basis", choices=("video", "sensor"), default="video")
    parser.add_argument("--cases", type=Path, help="CSV with case,track_id,start_frame,end_frame,crossing_frame.")
    parser.add_argument("--lanes", type=Path, help="Official front lanes.txt for a lane-angle checkpoint.")
    args = parser.parse_args()

    torch.set_num_threads(2)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if (checkpoint["obs_len"], checkpoint["pred_len"], checkpoint["sample_hz"], checkpoint["position_units"]) != (20, 25, SAMPLE_HZ, "meters"):
        raise ValueError("Expected the 20-step/25-step checkpoint using meters at 10 Hz.")
    input_size = checkpoint.get("input_size", 4)
    lane_boundaries = None
    if input_size == 7 and args.lanes is not None and checkpoint.get("lane_angle_features"):
        from prevention_lane_angles import load_lane_boundaries

        lane_boundaries = load_lane_boundaries(args.lanes)
    elif input_size != 4 or args.lanes is not None:
        raise ValueError("Provide --lanes for a lane-angle checkpoint and omit it for the original checkpoint.")
    model = TransformerResidualPredictor(checkpoint["obs_len"], checkpoint["pred_len"], input_size=input_size)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    calibration = json.loads(args.calibration.read_text(encoding="utf-8"))
    vehicle_from_lidar = np.asarray(calibration["vehicle_from_lidar_translation_m"][:2])
    tracks = np.loadtxt(args.trajectories, usecols=(0, 1, 7, 8), ndmin=2)
    ego_poses, timestamps = read_ego_poses(args.ego_poses)
    sensor_times = timestamps if args.time_basis == "sensor" else None
    cases = read_cases(args.cases) if args.cases else CASES
    if sensor_times is not None:
        adjusted = []
        for case in cases:
            if case.crossing_frame is not None:
                if case.crossing_frame not in sensor_times:
                    raise ValueError(f"Sensor time of the annotated crossing is missing for {case.name}.")
                cutoff = sensor_times[case.crossing_frame] - checkpoint["pred_len"] / SAMPLE_HZ
                start = min(frame for frame in sensor_times if frame <= case.crossing_frame and sensor_times[frame] >= cutoff)
                case = replace(case, start_frame=start)
            adjusted.append(case)
        cases = tuple(adjusted)
    trace = []
    report = {
        "source": "PREVENTION Record 1 Drive 1, official front vehicle trajectories",
        "checkpoint": str(args.checkpoint.resolve()),
        "model_input_size": input_size,
        "angle_source": "Past compensated motion relative to observed lane tangent" if lane_boundaries is not None else None,
        "ego_poses": str(args.ego_poses.resolve()),
        "trajectories": str(args.trajectories.resolve()),
        "case_manifest": str(args.cases.resolve()) if args.cases else None,
        "time_basis": "Sensor trigger timestamps at 10 Hz after interpolation" if sensor_times is not None else "Video frame index / 10 Hz",
        "first_warning_time_s_basis": "Video frame index / 10 Hz",
        "end_frame_convention": "exclusive; the positive case measures pre-crossing warnings",
        "observation_steps": checkpoint["obs_len"],
        "prediction_steps": checkpoint["pred_len"],
        "lane_width_m": LANE_WIDTH_M,
        "current_forward_limit_m": FORWARD_LIMIT_M,
        "baseline_min_approach_mps": BASELINE_MIN_APPROACH_MPS,
        "baseline_approach_window_s": BASELINE_APPROACH_WINDOW_S,
        "cases": {},
    }
    for case in cases:
        relevant = tracks[tracks[:, 1] == case.track_id]
        points = {int(frame): np.array([x, y]) + vehicle_from_lidar for frame, _, x, y in relevant}
        rows, result = evaluate_case(case, points, ego_poses, model, checkpoint, sensor_times, lane_boundaries)
        trace.extend(rows)
        report["cases"][case.name] = result
    report["aggregate"] = summarize_cases(report["cases"])

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "warnings_by_frame.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=trace[0].keys())
        writer.writeheader()
        writer.writerows(trace)
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
