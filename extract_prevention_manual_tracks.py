"""Run YOLO and BoT-SORT once over the union of PREVENTION manual scoring windows."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass, field
from itertools import count
from pathlib import Path

import cv2
from ultralytics import YOLO, __version__ as ultralytics_version

from extract_tracks import Detection, VEHICLE_CLASS_IDS, suppress_nested_detections


@dataclass
class Interval:
    start_frame: int
    end_frame_exclusive: int
    cases: list[str] = field(default_factory=list)


def scoring_intervals(cases_path: Path, frame_count: int, prehistory: int, tail: int, merge_gap: int) -> list[Interval]:
    with cases_path.open(encoding="utf-8-sig", newline="") as handle:
        cases = list(csv.DictReader(handle))
    spans = []
    for row in cases:
        start = int(row["start_frame"])
        stop = int(row["end_frame"])
        if not 0 <= start < stop <= frame_count:
            raise ValueError(f"Scoring window for {row['case']} falls outside the source video.")
        spans.append((max(0, start - prehistory), min(frame_count, stop + tail), row["case"]))
    if not spans or len({case for _, _, case in spans}) != len(spans):
        raise ValueError("Expected a nonempty case file with distinct case names.")

    intervals: list[Interval] = []
    for start, stop, name in sorted(spans):
        if intervals and start <= intervals[-1].end_frame_exclusive + merge_gap:
            intervals[-1].end_frame_exclusive = max(intervals[-1].end_frame_exclusive, stop)
            intervals[-1].cases.append(name)
        else:
            intervals.append(Interval(start, stop, [name]))
    return intervals


def detect_frame(result, local_to_global: dict[int, int], global_ids, common: dict) -> list[Detection]:
    boxes = result.boxes
    if boxes is None or boxes.id is None:
        return []
    width_px, height_px = common["frame_width"], common["frame_height"]
    detections = []
    for coordinates, confidence, class_value, track_value in zip(
        boxes.xyxy.detach().cpu().tolist(), boxes.conf.detach().cpu().tolist(),
        boxes.cls.detach().cpu().tolist(), boxes.id.detach().cpu().tolist(), strict=True,
    ):
        x1, y1, x2, y2 = coordinates
        cls, local_id = int(class_value), int(track_value)
        if local_id not in local_to_global:
            local_to_global[local_id] = next(global_ids)
        bbox_width = max(0.0, x2 - x1)
        bbox_height = max(0.0, y2 - y1)
        center_x = (x1 + x2) / 2
        detections.append(Detection(
            **common, track_id=local_to_global[local_id], class_id=cls,
            class_name=str(result.names[cls]), object_group="vehicle", confidence=confidence,
            x1=x1, y1=y1, x2=x2, y2=y2, center_x=center_x, center_y=(y1 + y2) / 2,
            bottom_center_x=center_x, bottom_center_y=y2,
            bbox_width=bbox_width, bbox_height=bbox_height, bbox_area=bbox_width * bbox_height,
            x1_norm=x1 / width_px, y1_norm=y1 / height_px, x2_norm=x2 / width_px, y2_norm=y2 / height_px,
            bottom_center_x_norm=center_x / width_px, bottom_center_y_norm=y2 / height_px,
        ))
    return suppress_nested_detections(detections)[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--cases", type=Path, default=Path("outputs/prevention_manual_labels_v2/cases.csv"))
    parser.add_argument("--output", type=Path, default=Path("outputs/prevention_ipm_manual_full"))
    parser.add_argument("--model", type=Path, default=Path("yolo26s.pt"))
    parser.add_argument("--device", default="0")
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.40)
    parser.add_argument("--tracker", default="botsort.yaml")
    parser.add_argument("--prehistory", type=int, default=35, help="Frames before each window for history and warmup")
    parser.add_argument("--tail", type=int, default=3, help="Frames to track after each scoring window")
    parser.add_argument("--merge-gap", type=int, default=5, help="Merge expanded intervals across gaps up to this size")
    args = parser.parse_args()
    if args.prehistory < 20 or args.tail < 0 or args.merge_gap < 0:
        parser.error("Use at least 20 prehistory frames and nonnegative tail and merge gap values.")

    source = args.source.resolve(strict=True)
    model_path = args.model.resolve(strict=True)
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {source}")

    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if abs(fps - 10.0) > 0.001 or min(width, height, frame_count) <= 0:
            raise ValueError("Expected a 10 Hz source video matching the PREVENTION case frame indices.")
        intervals = scoring_intervals(args.cases, frame_count, args.prehistory, args.tail, args.merge_gap)
        args.output.mkdir(parents=True, exist_ok=True)
        final_csv = args.output / "tracks.csv"
        pending_csv = args.output / "tracks.partial.csv"
        manifest_path = args.output / "tracking_manifest.json"
        requested_frames = sum(interval.end_frame_exclusive - interval.start_frame for interval in intervals)
        print(f"Tracking {requested_frames:,} frames in {len(intervals)} intervals", flush=True)

        model = YOLO(str(model_path))
        track_options = dict(
            persist=True, tracker=args.tracker, classes=VEHICLE_CLASS_IDS, conf=args.conf,
            iou=args.iou, imgsz=args.imgsz, device=args.device,
            quantize=16 if args.device != "cpu" else False, agnostic_nms=True, nms=True, verbose=False,
        )
        source_columns = dict(
            run_id=args.output.name, video_id=source.stem, source_video=str(source),
            fps=fps, frame_width=width, frame_height=height,
        )
        fields = [*Detection.__dataclass_fields__, "interval_id"]
        global_ids = count(1)
        interval_report = []
        with pending_csv.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for interval_id, interval in enumerate(intervals, start=1):
                if interval_id > 1:
                    model.predictor.trackers[0].reset()
                track_ids: dict[int, int] = {}
                rows_written = 0
                first, stop = interval.start_frame, interval.end_frame_exclusive
                if not capture.set(cv2.CAP_PROP_POS_FRAMES, first) or int(capture.get(cv2.CAP_PROP_POS_FRAMES)) != first:
                    raise RuntimeError(f"Could not seek to original frame {first}.")
                for frame_idx in range(first, stop):
                    ok, image = capture.read()
                    if not ok:
                        raise RuntimeError(f"Could not decode original video frame {frame_idx}.")
                    result = model.track(image, **track_options)[0]
                    clip_idx = frame_idx - first
                    common = dict(
                        source_columns, frame_idx=frame_idx, frame_number=frame_idx + 1,
                        clip_frame_idx=clip_idx, timestamp_s=frame_idx / fps, clip_time_s=clip_idx / fps,
                    )
                    for detection in detect_frame(result, track_ids, global_ids, common):
                        writer.writerow({**asdict(detection), "interval_id": interval_id})
                        rows_written += 1
                interval_report.append(dict(interval_id=interval_id, **asdict(interval), tracks_rows=rows_written))
                print(f"[{interval_id:02d}/{len(intervals):02d}] frames {first}–{stop - 1}: {rows_written} boxes", flush=True)

        pending_csv.replace(final_csv)
        manifest = dict(
            source=str(source), cases=str(args.cases.resolve()), model=str(model_path),
            fps=fps, width=width, height=height, source_frame_count=frame_count,
            prehistory=args.prehistory, tail=args.tail, merge_gap=args.merge_gap,
            ultralytics_version=ultralytics_version, opencv_version=cv2.__version__,
            track_options=track_options, case_count=sum(len(interval.cases) for interval in intervals),
            decoded_frames=requested_frames, tracks_rows=sum(entry["tracks_rows"] for entry in interval_report),
            intervals=interval_report,
        )
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"{final_csv}: {manifest['tracks_rows']:,} rows", flush=True)
    finally:
        capture.release()


if __name__ == "__main__":
    main()
