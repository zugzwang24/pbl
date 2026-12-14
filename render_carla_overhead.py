"""Render native CARLA overhead RGB with synchronized recorded cut-in alerts."""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw

from render_carla_cutin import AMBER, BLUE, MUTED, RED, TEXT, VIOLET, _fonts, _time
from render_prevention_two_stage import CONFIRMATION_DISPLAY_FRAMES, FPS, find_ffmpeg, video_size, write_audio


FRAME_COUNT = 90
POSE_TOLERANCE_M = 0.05
IPM_COLOR = "#6CE4CE"
CASES = (
    ("cutin_25m", "near_cut_in", "25m에서 끼어들기"),
    ("retreat_25m", "abort", "25m에서 접근 후 복귀"),
    ("cutin_35m", "outside_30m", "35m에서 끼어들기"),
)


@dataclass(frozen=True)
class OverheadCamera:
    size: tuple[int, int]
    projection: np.ndarray
    lidar_offset: np.ndarray

    @classmethod
    def read(cls, path: Path) -> OverheadCamera:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        intrinsic = np.asarray(data["camera_intrinsic"], dtype=float)
        extrinsic = np.asarray(data["camera_from_lidar"], dtype=float)
        offset = np.asarray(data["vehicle_from_lidar_translation_m"], dtype=float)
        size = tuple(int(value) for value in data["image_size"])
        if (
            intrinsic.shape != (3, 3) or extrinsic.shape != (3, 4) or offset.shape != (3,)
            or len(size) != 2 or any(value < 2 or value % 2 for value in size)
            or not np.isfinite(intrinsic).all() or not np.isfinite(extrinsic).all() or not np.isfinite(offset).all()
            or not np.allclose(data["distortion_opencv"], 0)
        ):
            raise ValueError(f"Invalid overhead camera calibration in {path}.")
        if not np.allclose(extrinsic[2, :3], (0, 0, -1), atol=0.01):
            raise ValueError(f"Expected a downward-facing camera in {path}.")
        camera = cls(size, intrinsic @ extrinsic, offset)
        ego, ahead, left = camera.project([(0, 0), (30, 0), (30, 1.75)])
        if not (ahead[1] < ego[1] and left[0] < ahead[0]):
            raise ValueError(f"Expected image-up to be forward and image-left to be left in {path}.")
        return camera

    def project(self, points: list[tuple[float, float]]) -> np.ndarray:
        xyz = np.column_stack((points, np.zeros(len(points)))) - self.lidar_offset
        xyzw = np.column_stack((xyz, np.ones(len(xyz)))) @ self.projection.T
        if not np.isfinite(xyzw).all() or np.any(xyzw[:, 2] <= 0):
            raise ValueError("Ground point is invalid or behind the overhead camera.")
        return xyzw[:, :2] / xyzw[:, 2, None]

    def visible(self, point) -> bool:
        return 0 <= point[0] < self.size[0] and 0 <= point[1] < self.size[1]


def _load_clips(capture: Path, timeline_path: Path) -> list:
    timeline = json.loads(timeline_path.read_text(encoding="utf-8-sig"))
    expected = [(name, frame) for _, name, _ in CASES for frame in range(FRAME_COUNT)]
    if [(row["case"], row["source_frame"]) for row in timeline] != expected:
        raise ValueError("Expected the original three CARLA clips in order, with 90 timeline frames each.")
    clips = []
    for i, (folder, name, label) in enumerate(CASES):
        directory = capture / folder
        camera = OverheadCamera.read(directory / "ipm_calibration.json")
        with (directory / "ground_truth.csv").open(encoding="utf-8-sig", newline="") as file:
            truth = list(csv.DictReader(file))
        if [int(row["source_frame"]) for row in truth] != list(range(FRAME_COUNT)):
            raise ValueError(f"{name}: expected 90 consecutive overhead frames.")
        paired = []
        saved = timeline[i * FRAME_COUNT:(i + 1) * FRAME_COUNT]
        for actual, prior in zip(truth, saved, strict=True):
            frame = prior["source_frame"]
            x, y = (float(actual[k]) for k in ("target_forward_m", "target_left_m"))
            error = math.hypot(x - float(prior["truth_x_m"]), y - float(prior["truth_y_m"]))
            if not error <= POSE_TOLERANCE_M:
                raise ValueError(f"{name} frame {frame}: target pose differs from alert replay by {error:.3f} m.")
            if not math.isclose(float(actual["timestamp_s"]), frame / FPS, abs_tol=0.001):
                raise ValueError(f"{name} frame {frame}: unexpected camera timestamp.")
            if (
                bool(int(actual["center_crossing"])) != bool(prior["manual_crossing"])
                or bool(int(actual["retreat_done"])) != bool(prior["abort"])
            ):
                raise ValueError(f"{name} frame {frame}: ground truth disagrees with the alert replay.")
            image_file = directory / actual["image_file"]
            if not image_file.is_file():
                raise FileNotFoundError(image_file)
            paired.append((image_file, actual, prior))
        clips.append((label, camera, paired))
    if len({camera.size for _, camera, _ in clips}) != 1:
        raise ValueError("Native overhead image sizes differ between clips.")
    return clips


def _matched(row: dict, kind: str) -> bool:
    target = row.get("target_track_id")
    return row[kind] and target is not None and target in row[f"{kind}_track_ids"]


def _tag(draw: ImageDraw.ImageDraw, x: float, y: float, label: str, color: str, font, *, center=False) -> None:
    width = draw.textlength(label, font) + 18
    if center:
        x -= width / 2
    draw.rounded_rectangle((x, y, x + width, y + 26), 4, fill="#142232")
    draw.text((x + 9, y + 2), label, color, font)


def _actor(draw: ImageDraw.ImageDraw, truth: dict, actor: str, label: str, color: str, font) -> None:
    coords = [truth.get(f"{actor}_{suffix}") for suffix in ("x1", "y1", "x2", "y2")]
    if not all(value not in (None, "") for value in coords):
        return
    x1, y1, x2, y2 = map(float, coords)
    if not all(map(math.isfinite, (x1, y1, x2, y2))) or x2 <= x1 or y2 <= y1:
        return
    draw.rounded_rectangle((x1 - 3, y1 - 3, x2 + 3, y2 + 3), 6, outline="#132032", width=5)
    draw.rounded_rectangle((x1 - 3, y1 - 3, x2 + 3, y2 + 3), 6, outline=color, width=2)
    _tag(draw, (x1 + x2) / 2, y1 - 31, label, color, font, center=True)


def _render_frame(
    filename: Path, truth: dict, prior: dict, camera: OverheadCamera,
    case: str, fonts: dict, confirmed: bool, truth_state: str,
) -> Image.Image:
    with Image.open(filename) as image:
        frame = image.convert("RGB")
    if frame.size != camera.size:
        raise ValueError(f"Image size differs from overhead camera calibration: {filename}")
    width, height = frame.size
    draw = ImageDraw.Draw(frame)
    lane_left, lane_right = (float(truth[k]) for k in ("ego_lane_left_m", "ego_lane_right_m"))
    lane_width = lane_left - lane_right
    if not lane_right < 0 < lane_left:
        raise ValueError("Expected ego center between CARLA lane boundaries.")
    line = camera.project([(30, lane_left + lane_width), (30, lane_right - lane_width)])
    if not all(camera.visible(point) for point in line):
        raise ValueError("The calibrated 30 m line is outside the overhead frame.")
    dashes = np.linspace(*line, num=25)
    for start, stop in zip(dashes[::2], dashes[1::2]):
        xy = (tuple(start), tuple(stop))
        draw.line(xy, "#142232", width=6)
        draw.line(xy, BLUE, width=3)
    x, y = line[1]
    _tag(draw, x + 7, y - 13, "자차 전방 30m", BLUE, fonts["small"])

    preview = _matched(prior, "preview")
    target_color = RED if confirmed else AMBER if preview else TEXT
    _actor(draw, truth, "ego", "자차", BLUE, fonts["small"])
    _actor(draw, truth, "target", "대상 차량", target_color, fonts["small"])
    target = prior.get("target_track_id")
    ipm = next((r for r in prior["tracks"] if r["track_id"] == target), None)
    if ipm is not None:
        point, = camera.project([(float(ipm["x_m"]), float(ipm["y_m"]))])
        if camera.visible(point):
            x, y = point
            draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill=IPM_COLOR, outline="#142232", width=2)

    draw.rounded_rectangle((24, 22, width - 24, 129), 12, fill="#142232")
    draw.text((43, 36), "CARLA 상공 카메라", TEXT, fonts["title"])
    draw.text((44, 91), case, MUTED, fonts["body"])
    time = _time(prior["source_frame"] / FPS)
    draw.text((width - 44, 46), time, TEXT, fonts["heading"], anchor="ra")
    draw.text((width - 44, 92), "● 전방 카메라 IPM", IPM_COLOR, fonts["small"], anchor="ra")
    entries = (
        ("예고", "켜짐 · 무음" if preview else "—", AMBER if preview else MUTED),
        ("진입 확인", "확인 완료" if confirmed else "—", RED if confirmed else MUTED),
        ("시뮬레이션 정답", truth_state or "—", VIOLET if truth_state else MUTED),
    )
    card_width = width // 3 - 54
    left = width - card_width - 24
    for index, (title, value, color) in enumerate(entries):
        top = height - 303 + 97 * index
        draw.rounded_rectangle((left, top, left + card_width, top + 87), 10, fill="#142232")
        draw.text((left + 15, top + 13), title, MUTED, fonts["small"])
        draw.text((left + 15, top + 44), value, color, fonts["heading"])
    return frame


def render(capture: Path, timeline: Path, output: Path) -> None:
    if output.suffix.lower() != ".mp4":
        raise ValueError("Expected an MP4 destination.")
    clips = _load_clips(capture, timeline)
    width, height = clips[0][1].size
    fonts = _fonts()
    confirmations = {
        index * FRAME_COUNT + prior["source_frame"]
        for index, (_, _, frames) in enumerate(clips)
        for _, _, prior in frames if _matched(prior, "confirmation")
    }
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = find_ffmpeg(None)
    with TemporaryDirectory(prefix=".carla-overhead-", dir=output.parent) as temporary:
        folder = Path(temporary)
        wav, mp4 = folder / "confirmation.wav", folder / "overhead.mp4"
        count = len(clips) * FRAME_COUNT
        write_audio(wav, confirmations, 0, count)
        command = [
            str(ffmpeg), "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pixel_format", "rgb24",
            "-video_size", f"{width}x{height}", "-framerate", str(FPS), "-i", "pipe:0", "-i", str(wav),
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-movflags", "+faststart", str(mp4),
        ]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            try:
                for label, camera, rows in clips:
                    confirmation_until = 0
                    truth_state = ""
                    for filename, truth, prior in rows:
                        frame = prior["source_frame"]
                        if _matched(prior, "confirmation"):
                            confirmation_until = frame + CONFIRMATION_DISPLAY_FRAMES
                        time = _time(frame / FPS)
                        if prior["manual_crossing"]:
                            truth_state = f'경계 통과 · {float(truth["target_forward_m"]):.1f}m · {time}'
                        elif prior["abort"]:
                            truth_state = f"진입 철회 · {time}"
                        image = _render_frame(filename, truth, prior, camera, label, fonts,
                                              frame < confirmation_until, truth_state)
                        encoder.stdin.write(image.tobytes())
            finally:
                encoder.stdin.close()
            if encoder.wait() != 0:
                raise RuntimeError("FFmpeg could not encode the overhead CARLA replay.")
        if video_size(mp4) != (width, height, count):
            raise RuntimeError("Encoded overhead replay differs from the expected frame count or resolution.")
        mp4.replace(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", required=True, type=Path, help="Overhead CARLA capture root with three case folders.")
    parser.add_argument("--timeline", required=True, type=Path, help="Recorded front-camera inference timeline JSON.")
    parser.add_argument("--output", required=True, type=Path, help="Destination MP4.")
    args = parser.parse_args()
    render(args.capture, args.timeline, args.output)


if __name__ == "__main__":
    main()
