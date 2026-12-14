"""Replay the two three-second lane-angle checkpoints on PREVENTION R3D1 IPM tracks."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from benchmark_trajectory_models import TransformerResidualPredictor
from compare_prevention_alerts import (
    EGO_MOTION_LOOKBACK_S, FORWARD_LIMIT_M, MAX_CLEARANCE_RESIDUAL_M, MAX_LANE_REFERENCE_JUMP_M,
    MIN_CONSISTENT_RETREAT_MPS, MIN_ROBUST_FORWARD_SPEED_MPS, SAMPLE_HZ, read_ego_poses,
)
from evaluate_prevention_ipm_manual import clipped_detection_frames, consecutive_alerts, load_points, replay_ipm
from evaluate_prevention_ipm_pilot import read_csv
from prevention_lane_angles import load_lane_boundaries
from prevention_two_stage_alerts import (
    EVENT_FIELDS, INSIDE_CONFIRMATION_FRAMES, INSIDE_MARGIN_M, MAX_CROSSING_STEP_M,
    MAX_LANE_GAP_FRAMES, MIN_DEADLINE_APPROACH_M, NEAR_BOUNDARY_GRACE_FRAMES,
    NEAR_BOUNDARY_M, PREVIEW_HORIZON_FRAMES, build_two_stage_events,
)


OUTPUT = Path(__file__).resolve().parent / "outputs"
RUN = OUTPUT / "prevention_new_manual"
FRAME_COLUMNS = (
    "track_id", "frame", "time_s", "ipm_status", "history_status", "history_complete", "eligible", "alert",
    "x_m", "y_m", "predicted_entry_in_s", "predicted_entry_x_m", "valid_angle_steps",
)
EPISODE_COLUMNS = (
    "track_id", "start_frame", "end_frame_inclusive", "start_time_s", "end_time_s", "warning_frames",
)
LANE_EVENT_COLUMNS = ("raw_alert", "notification", "episode_active", "episode_start_frame", "lane_source_frame",
                      "lane_geometry", "left_clearance_m", "right_clearance_m", "lane_approach_mps", "entry_source",
                      "ipm_quality")
MOTION_EVENT_COLUMNS = ("motion_evidence", "robust_forward_speed_mps", "lane_reference_jump_m",
                        "clearance_fit_residual_m", "motion_filtered_alert")


def load_lane_angle_model(path: Path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    signature = (
        checkpoint["obs_len"], checkpoint["pred_len"], checkpoint["sample_hz"],
        checkpoint["input_size"], checkpoint["position_units"],
    )
    if signature != (20, 30, SAMPLE_HZ, 7, "meters") or not checkpoint.get("lane_angle_features"):
        raise ValueError(f"Expected a 20-to-30-step, 7-input lane-angle checkpoint in meters at 10 Hz: {path}")
    model = TransformerResidualPredictor(obs_len=20, pred_len=30, input_size=7)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    return model, checkpoint


def export_replay(
    output: Path, name: str, replay: dict, tracks: dict, observation_status: dict, *,
    lane_events: bool = False, stable_motion: bool = False,
) -> dict:
    counts = dict(frame_rows=0, history_complete_frames=0, eligible_frames=0, alert_frames=0)
    if lane_events:
        counts["raw_alert_frames"] = 0
    extra_columns = LANE_EVENT_COLUMNS if lane_events else ()
    if stable_motion:
        extra_columns += MOTION_EVENT_COLUMNS
    with (output / f"{name}_frames.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=FRAME_COLUMNS + extra_columns)
        writer.writeheader()
        for track_id, ipm_rows in sorted(observation_status.items()):
            scores = replay.get(track_id, {})
            points = tracks.get(track_id, {})
            for frame in sorted(ipm_rows.keys() | scores.keys()):
                row = scores.get(frame, {})
                history = row.get("history_status", "missing_track_history")
                complete = history == "complete"
                eligible = row.get("eligible")
                alert = row.get("transformer_residual")
                x, y = points.get(frame, (None, None))
                result = dict(
                    track_id=track_id, frame=frame, time_s=frame / SAMPLE_HZ,
                    ipm_status=ipm_rows.get(frame, "not_observed"), history_status=history,
                    history_complete=int(complete), eligible=eligible, alert=alert, x_m=x, y_m=y,
                    predicted_entry_in_s=row.get("transformer_entry_in_s"),
                    predicted_entry_x_m=row.get("transformer_entry_x_m"),
                    valid_angle_steps=row.get("valid_angle_steps"),
                )
                if lane_events:
                    result.update({key: row.get(key) for key in extra_columns})
                    counts["raw_alert_frames"] += row.get("raw_alert") == 1
                writer.writerow(result)
                counts["frame_rows"] += 1
                counts["history_complete_frames"] += complete
                counts["eligible_frames"] += eligible == 1
                counts["alert_frames"] += alert == 1

    episodes = consecutive_alerts(replay)
    with (output / f"{name}_warning_episodes.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(EPISODE_COLUMNS)
        writer.writerows(
            (track, start, end, start / SAMPLE_HZ, end / SAMPLE_HZ, end - start + 1)
            for track, start, end in episodes
        )
    if counts["alert_frames"] != sum(end - start + 1 for _, start, end in episodes):
        raise ValueError(f"Episode lengths do not reconcile to frame alerts for {name}.")
    return dict(counts, warning_episodes=len(episodes))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracks", type=Path, default=RUN / "ipm_tracks.csv")
    parser.add_argument("--raw-boxes", type=Path, default=RUN / "tracks.csv")
    parser.add_argument("--ego-poses", type=Path, default=RUN / "source" / "ego_poses.csv")
    parser.add_argument("--lanes", type=Path, default=RUN / "source" / "lanes.txt")
    parser.add_argument("--av2-checkpoint", type=Path, default=OUTPUT / "av2_transformer_lane_angle_p25_3s" / "transformer_residual.pt")
    parser.add_argument("--finetuned-checkpoint", type=Path, default=OUTPUT / "prevention_record1_finetuned_lane_angle" / "transformer_residual.pt")
    parser.add_argument("--observed-lane-rule", action="store_true", help="Use observed boundaries and one warning per maneuver.")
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
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    filter_direction = args.opposite_direction_filter or args.confirmed_direction_rule
    if filter_direction and not args.observed_lane_rule:
        parser.error("Direction filtering needs --observed-lane-rule.")
    if args.deduplicate_maneuvers and not args.observed_lane_rule:
        parser.error("--deduplicate-maneuvers needs --observed-lane-rule.")
    if args.stable_motion_filter and not args.observed_lane_rule:
        parser.error("--stable-motion-filter needs --observed-lane-rule.")
    if args.two_stage_alerts and not args.observed_lane_rule:
        parser.error("--two-stage-alerts needs --observed-lane-rule.")
    default_name = "replay_lane_events" if args.observed_lane_rule else "replay"
    if args.confirmed_direction_rule:
        default_name += "_confirmed_direction"
    elif args.opposite_direction_filter:
        default_name += "_direction_filter"
    if args.deduplicate_maneuvers:
        default_name += "_deduplicated"
    if args.stable_motion_filter:
        default_name += "_stable_motion"
    if args.two_stage_alerts:
        default_name += "_two_stage"
    args.output = args.output or RUN / default_name
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")

    rows = read_csv(args.tracks)
    if not rows:
        raise ValueError(f"No IPM rows in {args.tracks}.")
    observation_status: dict[int, dict[int, str]] = defaultdict(dict)
    for row in rows:
        frame, track = int(row["frame_idx"]), int(row["track_id"])
        if frame < 0 or frame in observation_status[track]:
            raise ValueError(f"Invalid or repeated original frame {frame} for track {track}.")
        observation_status[track][frame] = row["ipm_status"]
    tracks = load_points(rows, "frame_idx")
    del rows
    if not tracks:
        raise ValueError(f"No valid IPM points in {args.tracks}.")

    poses, sensor_times = read_ego_poses(args.ego_poses)
    if filter_direction and not sensor_times:
        parser.error("The direction rule needs a pose CSV with sensor_time_s.")
    boundaries = load_lane_boundaries(args.lanes)
    clipped = clipped_detection_frames(args.raw_boxes) if args.observed_lane_rule else None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    results = {}
    with TemporaryDirectory(prefix=".prevention-replay-", dir=args.output.parent) as directory:
        pending = Path(directory) / "replay"
        pending.mkdir()
        for name, path in (
            ("av2_lane_angle", args.av2_checkpoint), ("prevention_finetuned", args.finetuned_checkpoint),
        ):
            print(f"Replaying {name} on {len(tracks):,} IPM tracks", flush=True)
            model, checkpoint = load_lane_angle_model(path)
            with torch.inference_mode():
                replay = replay_ipm(
                    tracks, poses, model, checkpoint, range_at_entry=True, lane_boundaries=boundaries,
                    observed_lane_rule=args.observed_lane_rule, clipped_frames_by_track=clipped,
                    opposite_direction_filter=args.opposite_direction_filter,
                    confirmed_direction_rule=args.confirmed_direction_rule,
                    deduplicate_maneuvers=args.deduplicate_maneuvers, stable_motion_filter=args.stable_motion_filter,
                    direction_sensor_times=sensor_times,
                )
            results[name] = dict(
                checkpoint=str(path.resolve()),
                **export_replay(pending, name, replay, tracks, observation_status,
                                lane_events=args.observed_lane_rule, stable_motion=args.stable_motion_filter),
            )
            if args.two_stage_alerts:
                events = build_two_stage_events(replay, tracks, clipped, forward_limit_m=FORWARD_LIMIT_M)
                with (pending / f"{name}_two_stage_events.csv").open("w", newline="", encoding="utf-8-sig") as handle:
                    writer = csv.DictWriter(handle, fieldnames=EVENT_FIELDS)
                    writer.writeheader()
                    writer.writerows(events)
                results[name].update(
                    preview_events=len(events),
                    confirmation_events=sum(event["confirmation_frame"] is not None for event in events),
                )
            del replay
            print(name, results[name], flush=True)

        report = dict(
            source="PREVENTION Record 3 Drive 1 Camera 1",
            tracks=str(args.tracks.resolve()), ego_poses=str(args.ego_poses.resolve()), lanes=str(args.lanes.resolve()),
            time_basis="Original video frame / 10 Hz", observation_steps=20, prediction_steps=30,
            forward_distance_rule=dict(at="first predicted lane boundary crossing", limit_m=FORWARD_LIMIT_M,
                                       ego_motion_lookback_s=EGO_MOTION_LOOKBACK_S),
            models=results,
        )
        if args.observed_lane_rule:
            report["notification_rule"] = "one notification per maneuver using observed lane geometry and current and predicted entry range"
            report["raw_boxes"] = str(args.raw_boxes.resolve())
        if args.deduplicate_maneuvers:
            report["maneuver_notification_reset"] = "measured entry then departure, or measured approach then sustained retreat"
        if args.stable_motion_filter:
            report["stable_motion_filter"] = dict(
                min_robust_forward_speed_mps=MIN_ROBUST_FORWARD_SPEED_MPS,
                max_lane_reference_jump_m=MAX_LANE_REFERENCE_JUMP_M,
                max_clearance_residual_m=MAX_CLEARANCE_RESIDUAL_M,
                min_consistent_retreat_mps=MIN_CONSISTENT_RETREAT_MPS,
            )
        if args.two_stage_alerts:
            report["two_stage_alerts"] = dict(
                preview_horizon_frames=PREVIEW_HORIZON_FRAMES,
                near_boundary_grace_frames=NEAR_BOUNDARY_GRACE_FRAMES,
                near_boundary_m=NEAR_BOUNDARY_M,
                min_deadline_approach_m=MIN_DEADLINE_APPROACH_M,
                max_lane_gap_frames=MAX_LANE_GAP_FRAMES,
                max_crossing_step_m=MAX_CROSSING_STEP_M,
                inside_confirmation_frames=INSIDE_CONFIRMATION_FRAMES,
                inside_margin_m=INSIDE_MARGIN_M,
                forward_limit_m=FORWARD_LIMIT_M,
            )
        if filter_direction:
            from prevention_cutin_events import CONFIRMATION_FRAMES, DIRECTION_SPEED_WINDOW_STEPS, OPPOSITE_SPEED_MPS

            report["candidate_gate"] = dict(
                consecutive_frames=CONFIRMATION_FRAMES if args.confirmed_direction_rule else 1,
                direction_lookback_steps=DIRECTION_SPEED_WINDOW_STEPS,
                opposite_forward_speed_mps=OPPOSITE_SPEED_MPS,
            )
        (pending / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        pending.rename(args.output)
    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
