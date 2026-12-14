"""Replay the 3-second Transformer on all manual PREVENTION cases with video-derived IPM coordinates."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Mapping

import numpy as np
import torch

from benchmark_trajectory_models import TransformerResidualPredictor
from compare_prevention_alerts import (
    EGO_MOTION_LOOKBACK_S, FORWARD_LIMIT_M, SAMPLE_HZ, Case, evaluate_case, read_ego_poses,
)
from evaluate_prevention_ipm_pilot import read_csv, write_csv
from prevention_two_stage_alerts import EVENT_FIELDS, build_two_stage_events


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs"
DEFAULT_RUN = OUTPUT / "prevention_ipm_manual_full"
DEFAULT_CHECKPOINT = OUTPUT / "av2_transformer_residual_p25_3s" / "transformer_residual.pt"
LABEL_DIR = OUTPUT / "prevention_label_comparison"
SOURCE_STEM = "prevention_record1_drive1_camera1"


def load_points(rows: list[dict], frame_key: str) -> dict[int, dict[int, np.ndarray]]:
    tracks = defaultdict(dict)
    for row in rows:
        if row.get("ipm_status", "ok") != "ok":
            continue
        track_id, frame = int(row["track_id"]), int(row[frame_key])
        point = np.array([float(row["x_m"]), float(row["y_m"])])
        if frame in tracks[track_id] or not np.isfinite(point).all():
            raise ValueError(f"Invalid or repeated track point {track_id} at frame {frame}")
        tracks[track_id][frame] = point
    return dict(tracks)


def clipped_detection_frames(path: Path) -> dict[int, set[int]]:
    clipped = defaultdict(set)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            left, right, bottom = (float(row[key]) for key in ("x1", "x2", "y2"))
            if left <= 0.5 or right >= int(row["frame_width"]) - 0.5 or bottom >= int(row["frame_height"]) - 1:
                clipped[int(row["track_id"])].add(int(row["frame_idx"]))
    return dict(clipped)


def replay_ipm(
    tracks, poses, model, checkpoint, *, range_at_entry: bool = False, lane_boundaries: np.ndarray | None = None,
    observed_lane_rule: bool = False, clipped_frames_by_track: dict[int, set[int]] | None = None,
    opposite_direction_filter: bool = False,
    confirmed_direction_rule: bool = False, deduplicate_maneuvers: bool = False,
    stable_motion_filter: bool = False,
    direction_sensor_times: Mapping[int, float] | None = None,
) -> dict[int, dict[int, dict]]:
    replay = {}
    for track_id, points in tracks.items():
        window = Case(f"track_{track_id}", track_id, min(points), max(points) + 1)
        rows, _ = evaluate_case(
            window, points, poses, model, checkpoint,
            lane_boundaries=lane_boundaries, transformer_range_at_entry=range_at_entry,
            observed_lane_rule=observed_lane_rule, clipped_frames=(clipped_frames_by_track or {}).get(track_id),
            opposite_direction_filter=opposite_direction_filter,
            confirmed_direction_rule=confirmed_direction_rule, deduplicate_maneuvers=deduplicate_maneuvers,
            stable_motion_filter=stable_motion_filter,
            direction_sensor_times=direction_sensor_times,
        )
        replay[track_id] = {row["frame"]: row for row in rows}
    return replay


def consecutive_alerts(replay: dict[int, dict[int, dict]]) -> list[tuple[int, int, int]]:
    episodes = []
    for track_id, rows in replay.items():
        warning_frames = [frame for frame, row in rows.items() if row["transformer_residual"] == 1]
        if not warning_frames:
            continue
        start = previous = warning_frames[0]
        for frame in warning_frames[1:]:
            if frame > previous + 1:
                episodes.append((track_id, start, previous))
                start = frame
            previous = frame
        episodes.append((track_id, start, previous))
    return sorted(episodes, key=lambda item: (item[1], item[0]))


def classification(label: dict) -> str:
    if label["match_evidence"] == "duplicate":
        return "duplicate_label"
    if not label["track_id"]:
        return "unknown_official_track"
    if label["eligible_cut_in_30m"] == "1":
        return "cut_in_30m"
    if label["kind"] == "cut_in":
        return "cut_in_outside_30m"
    return "confirmed_nonentry"


def associations_for(row: dict) -> tuple[int, ...]:
    # More than one independently verified ID can be listed for a tracker switch.
    # Each ID's replay was already computed independently, without joining its history.
    ids = row.get("verified_detector_track_ids") or row["detector_track_id"]
    return tuple(dict.fromkeys(int(value) for value in ids.split("|") if value.strip()))


def warning_lead(first: int | None, crossing: int | None) -> float | None:
    if first is None or crossing is None:
        return None
    return round((crossing - first) / SAMPLE_HZ, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--ego-poses", type=Path, default=DEFAULT_RUN / "ego_poses.csv")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--lanes", type=Path, help="Official front lanes.txt for the lane-angle model input.")
    parser.add_argument("--distance-at", choices=("crossing", "current"), default="crossing",
                        help="Apply the 30 m cap at predicted entry or at the warning frame.")
    parser.add_argument("--observed-lane-rule", action="store_true", help="Use observed lane geometry and one notification per maneuver.")
    direction_rule = parser.add_mutually_exclusive_group()
    direction_rule.add_argument("--opposite-direction-filter", action="store_true",
                                help="Reject opposite-direction motion and warn on the first eligible candidate.")
    direction_rule.add_argument("--confirmed-direction-rule", action="store_true",
                                help="Reject opposite-direction motion and require two consecutive warning candidates.")
    parser.add_argument("--deduplicate-maneuvers", action="store_true",
                        help="Allow a new notification for the same track after a measured maneuver reset.")
    parser.add_argument("--stable-motion-filter", action="store_true",
                        help="Suppress insufficient forward motion and unstable lane or vehicle position evidence.")
    parser.add_argument("--two-stage-alerts", action="store_true",
                        help="Export silent previews and sounds triggered by observed entry.")
    parser.add_argument("--direction-ego-poses", type=Path,
                        help="Ego pose CSV with sensor timestamps for the direction filter, if separate from --ego-poses.")
    parser.add_argument("--output", type=Path, help="Destination for the case, episode, and summary results.")
    args = parser.parse_args()
    range_at_entry = args.distance_at == "crossing"
    if args.observed_lane_rule and (not range_at_entry or args.lanes is None):
        parser.error("The observed-lane rule needs --lanes and --distance-at crossing.")
    filter_direction = args.opposite_direction_filter or args.confirmed_direction_rule
    if filter_direction and not args.observed_lane_rule:
        parser.error("Direction filtering needs --observed-lane-rule.")
    if args.deduplicate_maneuvers and not args.observed_lane_rule:
        parser.error("--deduplicate-maneuvers needs --observed-lane-rule.")
    if args.stable_motion_filter and not args.observed_lane_rule:
        parser.error("--stable-motion-filter needs --observed-lane-rule.")
    if args.two_stage_alerts and not args.observed_lane_rule:
        parser.error("--two-stage-alerts needs --observed-lane-rule.")
    suffix = "_crossing_range" if range_at_entry else ""
    if args.lanes is not None:
        suffix += "_lane_angle"
    if args.observed_lane_rule:
        suffix += "_events"
    if args.confirmed_direction_rule:
        suffix += "_confirmed_direction"
    elif args.opposite_direction_filter:
        suffix += "_direction_filter"
    if args.deduplicate_maneuvers:
        suffix += "_deduplicated"
    if args.stable_motion_filter:
        suffix += "_stable_motion"
    if args.two_stage_alerts:
        suffix += "_two_stage"
    output = args.output or args.run.with_name(f"{args.run.name}{suffix}")

    labels = read_csv(LABEL_DIR / f"{SOURCE_STEM}_manual_labels.csv")
    cases = {row["case"]: row for row in read_csv(OUTPUT / "prevention_manual_labels_v2" / "cases.csv")}
    matches = {row["case"]: row for row in read_csv(args.run / "track_matches.csv")}
    if len(labels) != 54 or len(cases) != len(labels) or set(cases) != set(matches):
        raise ValueError("Expected one case window and track-match row for each of the 54 manual labels")

    official = load_points(read_csv(LABEL_DIR / f"{SOURCE_STEM}_trajectories.csv"), "frame")
    ipm = load_points(read_csv(args.run / "ipm_tracks.csv"), "frame_idx")
    poses, sensor_times = read_ego_poses(args.ego_poses)
    if args.direction_ego_poses is not None:
        _, sensor_times = read_ego_poses(args.direction_ego_poses)
    if filter_direction and not sensor_times:
        parser.error("The direction rule needs a pose CSV with sensor_time_s.")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    signature = (checkpoint["obs_len"], checkpoint["pred_len"], checkpoint["sample_hz"])
    if signature != (20, 30, SAMPLE_HZ):
        raise ValueError(f"Expected the AV2 2-second observation and 3-second forecast model, got {signature}")
    input_size = checkpoint["input_size"]
    has_lane_angle = input_size == 7 and bool(checkpoint.get("lane_angle_features"))
    if input_size != 4 and not has_lane_angle:
        raise ValueError(f"Unsupported Transformer feature layout for input size {input_size}")
    if has_lane_angle != (args.lanes is not None):
        parser.error("Provide --lanes for a lane-angle checkpoint and omit it for a position-only checkpoint.")
    lane_boundaries = None
    if args.lanes is not None:
        from prevention_lane_angles import load_lane_boundaries

        lane_boundaries = load_lane_boundaries(args.lanes)
    torch.set_num_threads(1)
    model = TransformerResidualPredictor(obs_len=20, pred_len=30, input_size=input_size)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)

    clipped = clipped_detection_frames(args.run / "tracks.csv") if args.observed_lane_rule else {}
    replay = replay_ipm(
        ipm, poses, model, checkpoint, range_at_entry=range_at_entry, lane_boundaries=lane_boundaries,
        observed_lane_rule=args.observed_lane_rule,
        clipped_frames_by_track=clipped,
        opposite_direction_filter=args.opposite_direction_filter,
        confirmed_direction_rule=args.confirmed_direction_rule, deduplicate_maneuvers=args.deduplicate_maneuvers,
        stable_motion_filter=args.stable_motion_filter,
        direction_sensor_times=sensor_times,
    )
    episodes = consecutive_alerts(replay)
    episode_matches = defaultdict(list)
    results = []
    for label in labels:
        key = f"manual_{int(label['label_no']):02d}"
        spec = cases[key]
        match = matches[key]
        group = classification(label)
        verified_ids = associations_for(match)
        start, end = int(spec["start_frame"]), int(spec["end_frame"])
        crossing = int(label["crossing_frame"]) if label["crossing_frame"] else None
        official_id = int(label["track_id"]) if label["track_id"] else None
        case = Case(key, official_id if official_id is not None else -1, start, end, crossing)
        known_rows, known = evaluate_case(
            case, official.get(official_id, {}), poses, model, checkpoint,
            lane_boundaries=lane_boundaries, transformer_range_at_entry=range_at_entry,
            observed_lane_rule=args.observed_lane_rule,
            opposite_direction_filter=args.opposite_direction_filter,
            confirmed_direction_rule=args.confirmed_direction_rule, deduplicate_maneuvers=args.deduplicate_maneuvers,
            stable_motion_filter=args.stable_motion_filter,
            direction_sensor_times=sensor_times,
        )
        known_alert = known["methods"]["transformer_residual"]["first_warning_frame"]
        paired = {}
        target_rows = []
        for track_id in verified_ids:
            target_rows.extend(row for frame, row in replay.get(track_id, {}).items() if start <= frame < end)
            for frame, point in ipm.get(track_id, {}).items():
                if start <= frame < end + (crossing is not None) and frame in official.get(official_id, {}):
                    paired.setdefault(frame, point - official[official_id][frame])
            for index, (episode_id, begin, finish) in enumerate(episodes):
                if episode_id == track_id and begin < end and finish >= start and group in (
                    "cut_in_30m", "cut_in_outside_30m", "confirmed_nonentry"
                ):
                    episode_matches[index].append((key, group))

        first_row = min(
            (row for row in target_rows if row["transformer_residual"] == 1),
            key=lambda row: row["frame"], default=None,
        )
        first = first_row["frame"] if first_row else None
        stats = np.median(np.abs(np.stack(list(paired.values()))), axis=0) if paired else (None, None)
        ipm_crossing_x = round(float(official[official_id][crossing][0] + paired[crossing][0]), 3) if crossing in paired else None
        result = {
            "case": key, "kind": label["kind"], "scoring_group": group, "official_track_id": official_id,
            "detector_track_ids": "|".join(map(str, verified_ids)), "association_status": match["match_status"],
            "scoring_start_frame": start, "scoring_end_frame_exclusive": end,
            "crossing_frame": crossing, "official_crossing_x_m": label["crossing_x_m"],
            "ipm_crossing_x_m": ipm_crossing_x,
            "ipm_frames_with_complete_history": len({row["frame"] for row in target_rows if row["history_status"] == "complete"}),
            "ipm_eligible_frames": len({row["frame"] for row in target_rows if row["eligible"] == 1}),
            "official_eligible_frames": known["eligible_frames"],
            "ipm_first_warning_frame": first, "ipm_lead_s": warning_lead(first, crossing),
            "official_first_warning_frame": known_alert, "official_lead_s": warning_lead(known_alert, crossing),
            "paired_position_frames": len(paired),
            "median_abs_longitudinal_difference_m": stats[0], "median_abs_lateral_difference_m": stats[1],
        }
        if range_at_entry:
            result["ipm_first_warning_predicted_entry_x_m"] = (
                round(first_row["transformer_entry_x_m"], 3) if first_row else None
            )
            result["official_first_warning_predicted_entry_x_m"] = (
                round(known_rows[known_alert - start]["transformer_entry_x_m"], 3) if known_alert is not None else None
            )
        results.append(result)

    episode_rows = []
    for index, (track_id, start, end) in enumerate(episodes):
        matched_cases = episode_matches[index]
        groups = {group for _, group in matched_cases}
        if "cut_in_30m" in groups:
            state = "true_target_warning"
        elif "confirmed_nonentry" in groups:
            state = "warning_on_nonentry"
        elif "cut_in_outside_30m" in groups:
            state = "warning_outside_target_distance"
        else:
            state = "unreviewed"
        episode_rows.append({
            "track_id": track_id, "start_frame": start, "end_frame_inclusive": end,
            "start_time_s": start / SAMPLE_HZ, "end_time_s": end / SAMPLE_HZ,
            "case_matches": "|".join(key for key, _ in matched_cases), "assessment": state,
        })

    output.mkdir(parents=True, exist_ok=True)
    if args.two_stage_alerts:
        events = build_two_stage_events(replay, ipm, clipped, forward_limit_m=FORWARD_LIMIT_M)
        with (output / "events.csv").open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=EVENT_FIELDS)
            writer.writeheader()
            writer.writerows(events)
    write_csv(output / "case_results.csv", results)
    with (output / "warning_episodes.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=(
            "track_id", "start_frame", "end_frame_inclusive", "start_time_s", "end_time_s", "case_matches", "assessment",
        ))
        writer.writeheader()
        writer.writerows(episode_rows)
    groups = ("cut_in_30m", "cut_in_outside_30m", "confirmed_nonentry", "duplicate_label", "unknown_official_track")
    summary = {"manual_label_rows": len(results), "case_results": {}}
    if args.observed_lane_rule:
        summary["notification_rule"] = "one notification per maneuver using observed lane geometry and current and predicted entry range"
    if args.deduplicate_maneuvers:
        summary["maneuver_notification_reset"] = "measured entry then departure, or measured approach then sustained retreat"
    if args.stable_motion_filter:
        summary["stable_motion_filter"] = "robust forward motion and clearance consistency against a fixed observed boundary"
    if args.two_stage_alerts:
        summary["two_stage_events"] = {
            "preview_events": len(events),
            "confirmation_events": sum(event["confirmation_frame"] is not None for event in events),
        }
    if filter_direction:
        from prevention_cutin_events import CONFIRMATION_FRAMES, DIRECTION_SPEED_WINDOW_STEPS, OPPOSITE_SPEED_MPS

        summary["candidate_gate"] = {
            "consecutive_frames": CONFIRMATION_FRAMES if args.confirmed_direction_rule else 1,
            "direction_lookback_steps": DIRECTION_SPEED_WINDOW_STEPS,
            "opposite_forward_speed_mps": OPPOSITE_SPEED_MPS,
        }
    if args.lanes is not None:
        summary["lane_angle_input"] = {
            "checkpoint": str(args.checkpoint.resolve()),
            "lanes": str(args.lanes.resolve()),
            "direction": "past compensated vehicle motion relative to the observed lane tangent",
        }
    if range_at_entry:
        summary["forward_distance_rule"] = {
            "at": "first predicted lane boundary crossing",
            "limit_m": FORWARD_LIMIT_M,
            "ego_motion_lookback_s": EGO_MOTION_LOOKBACK_S,
            "ego_motion": "constant world velocity and yaw rate, estimated before the warning",
        }
    for group in groups:
        rows = [row for row in results if row["scoring_group"] == group]
        summary["case_results"][group] = {
            "cases": len(rows),
            "with_verified_video_track": sum(bool(row["detector_track_ids"]) for row in rows),
            "with_eligible_video_frames": sum(row["ipm_eligible_frames"] > 0 for row in rows),
            "ipm_warning_cases": sum(row["ipm_first_warning_frame"] is not None for row in rows),
            "official_warning_cases": sum(row["official_first_warning_frame"] is not None for row in rows),
        }
    summary["video_warning_episodes"] = {
        state: sum(row["assessment"] == state for row in episode_rows)
        for state in ("true_target_warning", "warning_on_nonentry", "warning_outside_target_distance", "unreviewed")
    }
    report = json.dumps(summary, indent=2, allow_nan=False)
    (output / "summary.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
