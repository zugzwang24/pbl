from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np


def load_planes(path: Path, frame_count: int) -> tuple[np.ndarray, int]:
    rows = np.loadtxt(path, ndmin=2)
    frames = rows[:, 0]
    if (
        rows.shape[1] != 5
        or not np.isfinite(rows).all()
        or np.any(frames != frames.astype(int))
        or np.any(np.diff(frames) <= 0)
        or np.any(rows[:, 3] <= 0)
    ):
        raise ValueError("Expected increasing frame numbers and planes a*x+b*y+c*z+d=0 with c > 0.")

    target_frames = np.arange(frame_count)
    planes = np.column_stack(
        [np.interp(target_frames, frames, rows[:, col]) for col in range(1, 5)]
    )
    measured = np.count_nonzero((frames >= 0) & (frames < frame_count))
    return planes, frame_count - int(measured)


def rectification_maps(
    intrinsic: np.ndarray, distortion: np.ndarray, width: int, height: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Render a smaller undistorted image in the same calibrated field of view.
    rectified = intrinsic.copy()
    rectified[:2] *= 0.75
    rectified[0, 1] = 0
    u, v = np.meshgrid(np.arange(round(width * 0.75)), np.arange(round(height * 0.75)))
    x = (u - rectified[0, 2]) / rectified[0, 0]
    y = (v - rectified[1, 2]) / rectified[1, 1]
    k1, k2, p1, p2, k3 = distortion
    radius2 = x * x + y * y
    radial = 1 + radius2 * (k1 + radius2 * (k2 + radius2 * k3))
    xd = x * radial + 2 * p1 * x * y + p2 * (radius2 + 2 * x * x)
    yd = y * radial + p1 * (radius2 + 2 * y * y) + 2 * p2 * x * y
    map_u = intrinsic[0, 0] * xd + intrinsic[0, 1] * yd + intrinsic[0, 2]
    map_v = intrinsic[1, 1] * yd + intrinsic[1, 2]
    map1, map2 = cv2.convertMaps(map_u.astype(np.float32), map_v.astype(np.float32), cv2.CV_16SC2)
    return rectified, map1, map2


def project_road(
    image: np.ndarray,
    plane: np.ndarray,
    camera_from_lidar: np.ndarray,
    rectified_k: np.ndarray,
    lidar_xy_from_bev: np.ndarray,
    output_size: tuple[int, int],
    output_columns: np.ndarray,
    output_rows: np.ndarray,
) -> np.ndarray:
    a, b, c, d = plane
    lidar_xyz_from_xy = np.array([[1, 0, 0], [0, 1, 0], [-a / c, -b / c, -d / c]])
    camera_from_xy = camera_from_lidar[:, :3] @ lidar_xyz_from_xy
    camera_from_xy[:, 2] += camera_from_lidar[:, 3]
    camera_from_bev = camera_from_xy @ lidar_xy_from_bev
    bev = cv2.warpPerspective(
        image,
        rectified_k @ camera_from_bev,
        output_size,
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
    )
    # Homogeneous projection can map points behind the camera onto valid image pixels.
    depth_u, depth_v, depth_offset = camera_from_bev[2]
    if depth_v >= 0:
        raise ValueError("Camera orientation is incompatible with the forward-facing BEV grid.")
    depth_across_top = depth_u * output_columns + depth_offset
    first_invalid_row = max(0, int(np.ceil((depth_across_top.min() - 0.01) / -depth_v)))
    if first_invalid_row < output_size[1]:
        depth = depth_v * output_rows[first_invalid_row:, None] + depth_across_top
        bev[first_invalid_row:][depth <= 0.01] = 0
    return bev


def open_writer(path: Path, fps: float, size: tuple[int, int]) -> cv2.VideoWriter:
    codec = cv2.VideoWriter_fourcc(*"avc1")
    for backend in (cv2.CAP_MSMF, cv2.CAP_FFMPEG):
        writer = cv2.VideoWriter(str(path), backend, codec, fps, size)
        if writer.isOpened():
            return writer
        writer.release()
    raise RuntimeError("Could not open an H.264 encoder with OpenCV.")


def timecode(seconds: float) -> str:
    tenths = round(seconds * 10)
    minutes, remaining = divmod(tenths, 600)
    return f"{minutes:02d}:{remaining / 10:04.1f}"


REVIEW_SIZE = (1160, 648)


def render_review(
    frame: np.ndarray,
    bev: np.ndarray,
    seconds: float,
    events: list[dict[str, str]],
    forward_range: tuple[float, float],
) -> np.ndarray:
    preview = np.full((REVIEW_SIZE[1], REVIEW_SIZE[0], 3), (23, 22, 20), np.uint8)
    original_width = 875
    original_height = round(original_width * frame.shape[0] / frame.shape[1])
    original_top = 120
    preview[original_top : original_top + original_height, 22 : 22 + original_width] = cv2.resize(
        frame, (original_width, original_height), interpolation=cv2.INTER_AREA
    )
    bev_height = 579
    bev_width = round(bev_height * bev.shape[1] / bev.shape[0])
    bev_left, bev_top = REVIEW_SIZE[0] - 18 - bev_width, 53
    bev_preview = cv2.resize(bev, (bev_width, bev_height), interpolation=cv2.INTER_AREA)
    preview[bev_top : bev_top + bev_height, bev_left : bev_left + bev_width] = bev_preview

    def caption(value: str, point: tuple[int, int], size: float, color: tuple[int, int, int]) -> None:
        cv2.putText(preview, value, point, cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)

    caption("PREVENTION / Camera 1", (22, 35), 0.82, (245, 241, 232))
    caption(f"Original video   {timecode(seconds)}", (22, 105), 0.66, (221, 229, 237))
    caption("Ground-plane IPM", (bev_left, 35), 0.73, (245, 241, 232))
    x_min, x_max = forward_range
    for distance in range(5, round(x_max), 5):
        if distance <= x_min:
            continue
        y = bev_top + round((x_max - distance) / (x_max - x_min) * bev_height)
        accent = (140, 214, 247) if distance == 30 else (148, 153, 158)
        marker_end = bev_left + bev_width if distance == 30 else bev_left
        cv2.line(preview, (bev_left - 6, y), (marker_end, y), accent, 1, cv2.LINE_AA)
        caption(f"{distance} m", (bev_left - 42, y + 4), 0.38, accent)
    for i, event in enumerate(events):
        side = event["source_side"].upper()
        description = event["observation"].replace("_", " ")
        if event["turn_signal"] != "unknown":
            description += f" / signal: {event['turn_signal']}"
        label = f"#{event['event_id']}  {timecode(float(event['start_s']))}-{timecode(float(event['end_s']))}  {side}  {description}"
        caption(label, (22, 450 + 33 * i), 0.60, (162, 224, 255))
    caption("Black regions are outside the camera view.", (22, 590), 0.54, (181, 188, 194))
    return preview


def verify_video(path: Path, size: tuple[int, int], frames: int, fps: float) -> None:
    capture = cv2.VideoCapture(str(path))
    try:
        actual_size = (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        if (
            not capture.isOpened()
            or actual_size != size
            or int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) != frames
            or abs(capture.get(cv2.CAP_PROP_FPS) - fps) > 0.001
        ):
            raise RuntimeError(f"Unexpected output metadata in {path}.")
    finally:
        capture.release()


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a ground-plane BEV from a calibrated PREVENTION video.")
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--calibration", required=True, type=Path)
    parser.add_argument("--ground-planes", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--events", type=Path, help="CSV of original-video review intervals.")
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--stop-frame", type=int, help="First frame to exclude.")
    args = parser.parse_args()

    config = json.loads(args.calibration.read_text(encoding="utf-8"))
    capture = cv2.VideoCapture(str(args.source))
    if not capture.isOpened():
        raise RuntimeError(f"Could not read {args.source}.")
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = capture.get(cv2.CAP_PROP_FPS)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    stop = frame_count if args.stop_frame is None else args.stop_frame
    if fps <= 0 or not 0 <= args.start_frame < stop <= frame_count:
        raise ValueError("Invalid source FPS or requested frame range.")
    if [width, height] != config["image_size"]:
        raise ValueError(f"Calibration image size does not match the input ({width}×{height}).")

    planes, interpolated_frames = load_planes(args.ground_planes, frame_count)
    camera_from_lidar = np.asarray(config["camera_from_lidar"], dtype=np.float64)
    rectified_k, map1, map2 = rectification_maps(
        np.asarray(config["camera_intrinsic"], dtype=np.float64),
        np.asarray(config["distortion_opencv"], dtype=np.float64),
        width,
        height,
    )
    scale = config["pixels_per_meter"]
    x_max = config["forward_range_m"][1]
    y_max = config["left_range_m"][1]
    size = (
        round((y_max - config["left_range_m"][0]) * scale),
        round((x_max - config["forward_range_m"][0]) * scale),
    )
    lidar_origin_x, lidar_origin_y = config["vehicle_from_lidar_translation_m"][:2]
    # The BEV raster has x-forward up and y-left to the left, relative to the vehicle origin.
    lidar_xy_from_bev = np.array(
        [[0, -1 / scale, x_max - 0.5 / scale - lidar_origin_x],
         [-1 / scale, 0, y_max - 0.5 / scale - lidar_origin_y],
         [0, 0, 1]],
        dtype=np.float64,
    )
    columns, rows = np.arange(size[0]), np.arange(size[1])
    review_frames: dict[int, list[dict[str, str]]] = {}
    if args.events:
        with args.events.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                start = round(float(row["start_s"]) * fps)
                end = round(float(row["end_s"]) * fps)
                if not 0 <= start < end <= frame_count:
                    raise ValueError(f"Event {row['event_id']} is outside the source timeline.")
                for number in range(max(start, args.start_frame), min(end, stop)):
                    review_frames.setdefault(number, []).append(row)

    args.output.mkdir(parents=True, exist_ok=True)
    temporary_bev = args.output / "prevention_bev.partial.mp4"
    temporary_review = args.output / "event_review.partial.mp4"
    writer = open_writer(temporary_bev, fps, size)
    review = None
    rendered_review = 0
    try:
        if review_frames:
            review = open_writer(temporary_review, fps, REVIEW_SIZE)
        capture.set(cv2.CAP_PROP_POS_FRAMES, args.start_frame)
        for number in range(args.start_frame, stop):
            success, frame = capture.read()
            if not success:
                raise RuntimeError(f"Could not decode input frame {number}.")
            rectified = cv2.remap(frame, map1, map2, cv2.INTER_LINEAR)
            bev = project_road(rectified, planes[number], camera_from_lidar, rectified_k, lidar_xy_from_bev, size, columns, rows)
            writer.write(bev)
            current_events = review_frames.get(number)
            if review is not None and current_events:
                review_frame = render_review(frame, bev, number / fps, current_events, tuple(config["forward_range_m"]))
                review.write(review_frame)
                rendered_review += 1
            if (number - args.start_frame + 1) % 3000 == 0:
                print(f"Rendered {number - args.start_frame + 1:,}/{stop - args.start_frame:,} frames", flush=True)
    finally:
        capture.release()
        writer.release()
        if review is not None:
            review.release()

    verify_video(temporary_bev, size, stop - args.start_frame, fps)
    if review_frames:
        verify_video(temporary_review, REVIEW_SIZE, rendered_review, fps)
        temporary_review.replace(args.output / "event_review.mp4")
    temporary_bev.replace(args.output / "prevention_bev.mp4")
    summary = {
        "source_name": args.source.name,
        "source_frame_range": [args.start_frame, stop],
        "frames": stop - args.start_frame,
        "frame_rate_hz": fps,
        "duration_s": (stop - args.start_frame) / fps,
        "bev_size": list(size),
        "review_frames": rendered_review,
        "full_source_estimated_ground_planes": interpolated_frames,
    }
    (args.output / "render_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
