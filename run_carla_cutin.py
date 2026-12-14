"""Run the existing PREVENTION perception and alert pipeline on CARLA camera clips."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from dataclasses import asdict
from itertools import count
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from compare_prevention_alerts import FORWARD_LIMIT_M, SAMPLE_HZ, read_ego_poses
from evaluate_prevention_ipm_manual import clipped_detection_frames, load_points, replay_ipm
from evaluate_prevention_ipm_pilot import read_csv
from extract_prevention_manual_tracks import detect_frame
from extract_tracks import Detection, VEHICLE_CLASS_IDS
from make_ipm_bev import load_planes
from prevention_lane_angles import load_lane_boundaries
from prevention_two_stage_alerts import EVENT_FIELDS, build_two_stage_events
from project_ipm_tracks import OUTPUT_COLUMNS, project_bottom_centers
from replay_prevention_holdout import export_replay, load_lane_angle_model


ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "outputs" / "prevention_record1_finetuned_lane_angle" / "transformer_residual.pt"
YOLO_WEIGHTS = ROOT / "yolo26s.pt"
CASES = (("cutin_25m", "near_cut_in"), ("retreat_25m", "abort"), ("cutin_35m", "outside_30m"))


def write_csv(path: Path, fields, rows) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def camera_rows(clip: Path) -> list[dict]:
    rows = read_csv(clip / "ground_truth.csv")
    frames = [int(row["source_frame"]) for row in rows]
    if not rows or frames != list(range(len(rows))):
        raise ValueError(f"Expected consecutive CARLA camera frames starting at 0 for {clip.name}")
    return rows


def check_case_geometry(clip: Path, rows: list[dict]) -> None:
    """Check that CARLA generated the requested maneuver before running perception."""
    crossings = [i for i, row in enumerate(rows) if int(row["center_crossing"])]
    nominal_distance = 35 if clip.name == "cutin_35m" else 25
    if clip.name == "retreat_25m":
        retreats = [i for i, row in enumerate(rows) if int(row["retreat_done"])]
        touches = [i for i, row in enumerate(rows) if int(row["body_touches_ego"])]
        if crossings or len(retreats) != 1 or not touches or retreats[0] <= touches[-1]:
            raise ValueError("Expected an approach over the boundary with the vehicle body, followed by a retreat.")
        check_frames = touches
    else:
        if len(crossings) != 1 or len(rows) - crossings[0] < SAMPLE_HZ:
            raise ValueError(f"Expected one center crossing and at least a second of continued observation in {clip.name}")
        if not all(int(row["center_inside"]) for row in rows[crossings[0]:crossings[0] + int(SAMPLE_HZ)]):
            raise ValueError(f"Target did not stay in the ego lane after crossing in {clip.name}")
        check_frames = crossings
    if any(abs(float(rows[i]["target_forward_m"]) - nominal_distance) > 0.1 for i in check_frames):
        raise ValueError(f"The CARLA target was not {nominal_distance} m ahead during the maneuver in {clip.name}")


def track_clip(clip: Path, rows: list[dict], calibration: dict, detector, options: dict) -> list[dict]:
    if detector.predictor is not None:
        detector.predictor.trackers[0].reset()
    local_to_global, ids = {}, count(1)
    width, height = calibration["image_size"]
    source = dict(run_id=clip.name, video_id=clip.name, source_video=str(clip),
                  fps=SAMPLE_HZ, frame_width=width, frame_height=height)
    detections = []
    for frame, row in enumerate(rows):
        path = clip / row["image_file"]
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None or image.shape[:2] != (height, width):
            raise ValueError(f"Missing CARLA camera image or camera size mismatch: {path}")
        result = detector.track(image, **options)[0]
        seconds = frame / SAMPLE_HZ
        common = dict(source, frame_idx=frame, frame_number=frame + 1, clip_frame_idx=frame,
                      timestamp_s=seconds, clip_time_s=seconds)
        detections.extend(asdict(item) for item in detect_frame(result, local_to_global, ids, common))
    return detections


def project_clip(clip: Path, frame_count: int, detections: list[dict], calibration: dict) -> list[dict]:
    if not detections:
        return []
    planes, missing = load_planes(clip / "ground_planes.txt", frame_count)
    if missing:
        raise ValueError(f"Expected a road plane for each CARLA frame in {clip.name}")
    pixels = np.asarray([[row["bottom_center_x"], row["bottom_center_y"]] for row in detections])
    frames = np.asarray([row["frame_idx"] for row in detections])
    positions, statuses = project_bottom_centers(pixels, planes[frames], calibration)
    rows = []
    for detection, (x, y), status in zip(detections, positions, statuses, strict=True):
        row = {key: detection[key] for key in OUTPUT_COLUMNS[:-3]}
        row.update(x_m=float(x) if status == "ok" else "", y_m=float(y) if status == "ok" else "",
                   ipm_status=str(status))
        rows.append(row)
    return rows


def associate_target(tracks: dict, truth: list[dict]) -> int | None:
    """Match the displayed target for scoring after detection and rule execution."""
    best = []
    for track, points in tracks.items():
        errors = [float(np.linalg.norm(point - np.array([
            float(truth[frame]["target_forward_m"]), float(truth[frame]["target_left_m"]),
        ]))) for frame, point in points.items()]
        overlap = sum(error <= 5 for error in errors)
        if overlap:
            best.append((-overlap, float(np.median(errors)), track))
    return min(best)[2] if best else None


def combine_for_video(clip: Path, name: str, truth: list[dict], detections: list[dict], ipm: list[dict],
                      events: list[dict], target: int | None) -> list[dict]:
    projected = {(r["frame_idx"], r["track_id"]): (r["x_m"], r["y_m"])
                 for r in ipm if r["ipm_status"] == "ok"}
    boxes_by_frame = defaultdict(list)
    for row in detections:
        frame, track = row["frame_idx"], row["track_id"]
        point = projected.get((frame, track))
        if point is not None:
            boxes_by_frame[frame].append({
                "track_id": track, "x_m": point[0], "y_m": point[1],
                "bbox": [row[key] for key in ("x1", "y1", "x2", "y2")],
            })
    rows = []
    for frame, row in enumerate(truth):
        previews = [e["track_id"] for e in events if e["preview_start_frame"] <= frame < e["preview_end_frame_exclusive"]]
        confirmations = [e["track_id"] for e in events if e["confirmation_frame"] == frame]
        rows.append(dict(
            case=name, source_frame=frame, image_file=str(Path(clip.name) / row["image_file"]),
            preview=int(bool(previews)), confirmation=int(bool(confirmations)),
            preview_track_ids=previews, confirmation_track_ids=confirmations,
            manual_crossing=int(row["center_crossing"]), abort=int(row["retreat_done"]),
            truth_x_m=float(row["target_forward_m"]), truth_y_m=float(row["target_left_m"]),
            lane_left_m=float(row["ego_lane_left_m"]), lane_right_m=float(row["ego_lane_right_m"]),
            target_track_id=target, tracks=boxes_by_frame[frame],
        ))
    return rows


def run_case(clip: Path, name: str, output: Path, detector, options: dict, model, checkpoint):
    truth = camera_rows(clip)
    check_case_geometry(clip, truth)
    calibration = json.loads((clip / "ipm_calibration.json").read_text(encoding="utf-8-sig"))
    detections = track_clip(clip, truth, calibration, detector, options)
    ipm = project_clip(clip, len(truth), detections, calibration)
    output.mkdir(parents=True, exist_ok=True)
    raw_boxes = output / "tracks.csv"
    write_csv(raw_boxes, Detection.__dataclass_fields__, detections)
    write_csv(output / "ipm_tracks.csv", OUTPUT_COLUMNS, ipm)

    tracks = load_points(ipm, "frame_idx")
    poses, times = read_ego_poses(clip / "ego_poses.csv")
    if set(poses) != set(range(len(truth))) or set(times) != set(poses):
        raise ValueError(f"Expected ego pose and synchronized timestamps for every RGB frame: {clip.name}")
    lanes = load_lane_boundaries(clip / "lanes.txt")
    if len(lanes) != len(truth):
        raise ValueError(f"Lane frame count differs from camera frame count: {clip.name}")
    clipped = clipped_detection_frames(raw_boxes)
    with torch.inference_mode():
        replay = replay_ipm(
            tracks, poses, model, checkpoint, range_at_entry=True, lane_boundaries=lanes,
            observed_lane_rule=True, clipped_frames_by_track=clipped, opposite_direction_filter=True,
            deduplicate_maneuvers=True, stable_motion_filter=True, direction_sensor_times=times,
        )
    events = build_two_stage_events(replay, tracks, clipped, forward_limit_m=FORWARD_LIMIT_M)
    write_csv(output / "events.csv", EVENT_FIELDS, events)
    observation = defaultdict(dict)
    for row in ipm:
        observation[row["track_id"]][row["frame_idx"]] = row["ipm_status"]
    stats = export_replay(output, "prevention_finetuned", replay, tracks, observation,
                          lane_events=True, stable_motion=True)

    target = associate_target(tracks, truth)
    video_rows = combine_for_video(clip, name, truth, detections, ipm, events, target)
    truth_at_crossing = [{"frame": i, "time_s": i / SAMPLE_HZ, "distance_m": r["truth_x_m"]}
                         for i, r in enumerate(video_rows) if r["manual_crossing"]]
    summary = dict(
        case=clip.name, camera_frames=len(truth), vehicle_detections=len(detections),
        associated_target_track_id=target, truth_crossings=truth_at_crossing,
        truth_retreat_frames=[i for i, r in enumerate(video_rows) if r["abort"]],
        target_preview_frames=[e["preview_start_frame"] for e in events if e["track_id"] == target],
        target_confirmation_frames=[e["confirmation_frame"] for e in events
                                    if e["track_id"] == target and e["confirmation_frame"] is not None],
        preview_events=len(events), confirmation_events=sum(e["status"] == "confirmed" for e in events),
        events=events, **stats,
    )
    write_json(output / "summary.json", summary)
    return video_rows, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "carla_cutin" / "results")
    parser.add_argument("--device", default="0")
    parser.add_argument("--no-video", action="store_true", help="Keep the full model and rule results in CSV and JSON.")
    args = parser.parse_args()
    torch.set_num_threads(1)
    model, checkpoint = load_lane_angle_model(CHECKPOINT)
    detector = YOLO(str(YOLO_WEIGHTS))
    track_options = dict(
        persist=True, tracker="botsort.yaml", classes=VEHICLE_CLASS_IDS, conf=0.25, iou=0.4,
        imgsz=960, device=args.device, quantize=16 if args.device != "cpu" else False,
        agnostic_nms=True, nms=True, verbose=False,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    timeline, cases = [], []
    for capture_name, video_name in CASES:
        print(f"Running PREVENTION on CARLA {capture_name}", flush=True)
        rows, summary = run_case(args.capture / capture_name, video_name, args.output / capture_name,
                                 detector, track_options, model, checkpoint)
        timeline.extend(rows)
        cases.append(summary)
    write_json(args.output / "timeline.json", timeline)
    write_json(args.output / "summary.json", dict(
        source="CARLA RGB camera, with CARLA map lane geometry and virtual camera calibration",
        time_basis="10 Hz camera frames with zero-based case-local frame index",
        checkpoint_sha256=hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest(),
        yolo_sha256=hashlib.sha256(YOLO_WEIGHTS.read_bytes()).hexdigest(),
        track_options=track_options, forward_limit_m=FORWARD_LIMIT_M,
        observed_lane_rule=True, opposite_direction_filter=True,
        deduplicate_maneuvers=True, stable_motion_filter=True, two_stage_alerts=True, cases=cases,
    ))
    if not args.no_video:
        from render_carla_cutin import render_carla_replay

        render_carla_replay(timeline, args.capture, args.output / "prevention_carla_cutin.mp4")
    for result in cases:
        print(f'{result["case"]}: previews {result["preview_events"]}, confirmations {result["confirmation_events"]}')


if __name__ == "__main__":
    main()
