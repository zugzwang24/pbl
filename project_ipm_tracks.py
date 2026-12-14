"""Back-project raw image track boxes onto the measured PREVENTION road plane."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np

from make_ipm_bev import load_planes


TRACK_COLUMNS = (
    "frame_idx", "track_id", "timestamp_s", "class_id", "confidence", "bottom_center_x", "bottom_center_y",
)
OUTPUT_COLUMNS = (*TRACK_COLUMNS, "x_m", "y_m", "ipm_status")


def project_bottom_centers(
    pixels: np.ndarray, ground_planes: np.ndarray, calibration: dict,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (x-forward, y-left) in meters and a status per raw-image pixel.

    The planes are in LiDAR coordinates, with coefficients for a*x+b*y+c*z+d=0.
    NaN planes mark frames with no ground-plane coverage.
    """
    pixels = np.asarray(pixels, dtype=np.float64)
    ground_planes = np.asarray(ground_planes, dtype=np.float64)
    if pixels.ndim != 2 or pixels.shape[1] != 2 or ground_planes.shape != (len(pixels), 4):
        raise ValueError("Expected N×2 pixels and N×4 corresponding ground planes.")

    width, height = calibration["image_size"]
    positions = np.full((len(pixels), 2), np.nan)
    status = np.full(len(pixels), "invalid_bottom_center", dtype="<U32")
    finite = np.isfinite(pixels).all(axis=1)
    inside = finite & (pixels >= 0).all(axis=1) & (pixels < (width, height)).all(axis=1)
    status[finite & ~inside] = "bottom_out_of_frame"
    # A box clipped at the last image row does not show its contact with the road.
    clipped = inside & (pixels[:, 1] >= height - 1)
    status[clipped] = "bottom_on_image_edge"
    inside &= ~clipped

    has_plane = np.isfinite(ground_planes).all(axis=1) & (ground_planes[:, 2] > 0)
    status[inside & ~has_plane] = "missing_ground_plane"
    row_indices = np.flatnonzero(inside & has_plane)
    if not len(row_indices):
        return positions, status

    intrinsic = np.asarray(calibration["camera_intrinsic"], dtype=np.float64)
    coeffs = np.asarray(calibration["distortion_opencv"], dtype=np.float64)
    camera_from_lidar = np.asarray(calibration["camera_from_lidar"], dtype=np.float64)
    vehicle_from_lidar = np.asarray(calibration["vehicle_from_lidar_translation_m"][:2], dtype=np.float64)
    if intrinsic.shape != (3, 3) or camera_from_lidar.shape != (3, 4) or vehicle_from_lidar.shape != (2,):
        raise ValueError("Invalid intrinsic matrix, camera-from-LiDAR transform, or ego origin.")

    # Explicitly invert K before OpenCV to account for the calibration's pixel skew.
    homogeneous_pixels = np.column_stack((pixels[row_indices], np.ones(len(row_indices))))
    distorted_rays = homogeneous_pixels @ np.linalg.inv(intrinsic).T
    distorted_pixels = (distorted_rays[:, :2] / distorted_rays[:, 2:]).reshape(-1, 1, 2)
    identity = np.eye(3)
    criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, 1e-12)
    if hasattr(cv2, "undistortPointsIter"):
        normalized_pixels = cv2.undistortPointsIter(distorted_pixels, identity, coeffs, None, None, criteria)
    else:
        normalized_pixels = cv2.undistortPoints(distorted_pixels, identity, coeffs, criteria=criteria)

    lidar_from_camera = np.linalg.inv(camera_from_lidar[:, :3])
    origin = -lidar_from_camera @ camera_from_lidar[:, 3]
    directions = np.column_stack((normalized_pixels.reshape(-1, 2), np.ones(len(row_indices)))) @ lidar_from_camera.T
    normals = ground_planes[row_indices, :3]
    denominator = np.einsum("ij,ij->i", normals, directions)
    numerator = -(normals @ origin + ground_planes[row_indices, 3])
    parallel = np.abs(denominator) <= 1e-9 * np.linalg.norm(normals, axis=1) * np.linalg.norm(directions, axis=1)
    depth = np.full(len(row_indices), np.nan)
    np.divide(numerator, denominator, out=depth, where=~parallel & np.isfinite(denominator))
    projected = origin[:2] + depth[:, None] * directions[:, :2] + vehicle_from_lidar
    valid = np.isfinite(projected).all(axis=1) & (depth > 0.01)

    status[row_indices] = "invalid_ground_intersection"
    status[row_indices[parallel]] = "ray_parallel_ground"
    status[row_indices[np.isfinite(depth) & (depth <= 0.01)]] = "intersection_behind_camera"
    status[row_indices[valid]] = "ok"
    positions[row_indices[valid]] = projected[valid]
    return positions, status


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracks", required=True, type=Path, help="tracks.csv from extract_tracks.py")
    parser.add_argument("--calibration", required=True, type=Path, help="Calibration JSON used by make_ipm_bev.py")
    parser.add_argument("--ground-planes", required=True, type=Path, help="Official ground_coefficients.txt")
    parser.add_argument("--output", required=True, type=Path, help="Output CSV path")
    args = parser.parse_args()
    if args.output.resolve() in {path.resolve() for path in (args.tracks, args.calibration, args.ground_planes)}:
        parser.error("--output must differ from all input paths")

    calibration = json.loads(args.calibration.read_text(encoding="utf-8-sig"))
    with args.tracks.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"frame_idx", "track_id", "frame_width", "frame_height", "bottom_center_x", "bottom_center_y"}
        if missing := required.difference(reader.fieldnames or ()):
            raise ValueError(f"Missing extract_tracks columns: {', '.join(sorted(missing))}")
        rows = list(reader)

    frames = np.array([int(row["frame_idx"]) for row in rows], dtype=np.int64)
    if np.any(frames < 0):
        raise ValueError("frame_idx must be a nonnegative original-video frame number.")
    sizes = {(int(row["frame_width"]), int(row["frame_height"])) for row in rows}
    if sizes - {tuple(calibration["image_size"])}:
        raise ValueError(f"Tracker image sizes {sorted(sizes)} do not match calibration {calibration['image_size']}.")

    if len(rows):
        pixels = np.array([
            [float(row[key] or "nan") for key in ("bottom_center_x", "bottom_center_y")]
            for row in rows
        ])
        planes, _ = load_planes(args.ground_planes, int(frames.max()) + 1)
        measured_frames = np.loadtxt(args.ground_planes, usecols=(0,), ndmin=1)
        track_planes = planes[frames]
        # Interpolate gaps within measured coverage, but do not extrapolate at either end.
        track_planes[(frames < measured_frames[0]) | (frames > measured_frames[-1])] = np.nan
        positions, status = project_bottom_centers(pixels, track_planes, calibration)
    else:
        positions, status = np.empty((0, 2)), []

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(
            mode="w", newline="", encoding="utf-8-sig", dir=args.output.parent, delete=False,
        ) as handle:
            temporary = Path(handle.name)
            writer = csv.DictWriter(handle, fieldnames=OUTPUT_COLUMNS)
            writer.writeheader()
            for source, (x, y), result in zip(rows, positions, status, strict=True):
                writer.writerow({
                    **{key: source.get(key, "") for key in TRACK_COLUMNS},
                    "x_m": f"{x:.6f}" if result == "ok" else "",
                    "y_m": f"{y:.6f}" if result == "ok" else "",
                    "ipm_status": result,
                })
        temporary.replace(args.output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)

    counts = ", ".join(f"{key}={count}" for key, count in sorted(Counter(status).items()))
    print(f"{args.output}: {len(rows):,} track rows" + (f" ({counts})" if counts else ""))


if __name__ == "__main__":
    main()
