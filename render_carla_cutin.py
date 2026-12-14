"""Render synchronous CARLA RGB, camera-derived IPM, and alert events at 10 Hz."""

from __future__ import annotations

import math
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw, ImageFont, ImageOps

from render_prevention_two_stage import (
    CONFIRMATION_DISPLAY_FRAMES,
    FPS,
    find_ffmpeg,
    video_size,
    write_audio,
)


SIZE = (1440, 810)
CAMERA = (36, 166, 900, 652)
BEV = (924, 166, 1404, 652)
BEV_EGO = (1157, 610)
LATERAL_SCALE, FORWARD_SCALE = 35, 9.1
TEXT, MUTED = "#F1F5FC", "#A0B1C7"
BLUE, AMBER, RED, VIOLET = "#65ABFF", "#FFD075", "#FF7388", "#D2C3FA"
CASES = {
    "near_cut_in": "25m에서 끼어들기",
    "cutin_25m": "25m에서 끼어들기",
    "abort": "25m에서 접근 후 복귀",
    "retreat_25m": "25m에서 접근 후 복귀",
    "outside_30m": "35m에서 끼어들기",
    "cutin_35m": "35m에서 끼어들기",
}


def _fonts() -> dict:
    folder = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    regular, bold = folder / "malgun.ttf", folder / "malgunbd.ttf"
    return {
        "title": ImageFont.truetype(str(bold), 35),
        "heading": ImageFont.truetype(str(bold), 22),
        "body": ImageFont.truetype(str(regular), 19),
        "small": ImageFont.truetype(str(regular), 16),
    }


def _time(seconds: float) -> str:
    frame = round(seconds * FPS)
    minutes, whole_seconds = divmod(frame // FPS, 60)
    return f"{minutes:02d}:{whole_seconds:02d}.{frame % FPS}"


def _camera(
    image: Image.Image, draw: ImageDraw.ImageDraw, filename: Path,
    tracks: list[dict], target_id: int | None, alert_colors: dict[int, str], font,
) -> None:
    left, top, right, bottom = CAMERA
    with Image.open(filename) as rgb:
        size = rgb.size
        camera_image = ImageOps.contain(rgb.convert("RGB"), (right - left, bottom - top))
    x0 = left + (right - left - camera_image.width) // 2
    y0 = top + (bottom - top - camera_image.height) // 2
    image.paste(camera_image, (x0, y0))
    sx, sy = camera_image.width / size[0], camera_image.height / size[1]
    for track in tracks:
        box = track.get("bbox")
        if box is None:
            continue
        x1, y1, x2, y2 = map(float, box)
        if not all(map(math.isfinite, (x1, y1, x2, y2))):
            continue
        x1, x2 = max(0, x1), min(size[0] - 1, x2)
        y1, y2 = max(0, y1), min(size[1] - 1, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        track_id = int(track["track_id"])
        color = alert_colors.get(track_id, TEXT if track_id == target_id else "#A6B8CB")
        x, y = x0 + x1 * sx, y0 + y1 * sy
        draw.rectangle((x, y, x0 + x2 * sx, y0 + y2 * sy), outline=color, width=3)
        label = f"ID {track_id}"
        width = draw.textlength(label, font)
        tag_x, tag_y = min(x, right - width - 14), max(top + 4, y - 26)
        draw.rounded_rectangle((tag_x, tag_y, tag_x + width + 12, tag_y + 22), 4, fill=color)
        draw.text((tag_x + 6, tag_y + 1), label, "#15202D", font)


def _bev(
    draw: ImageDraw.ImageDraw, row: dict, tracks: list[dict],
    target_id: int | None, alert_colors: dict[int, str], fonts: dict,
) -> None:
    left, top, right, bottom = BEV
    cx, cy = BEV_EGO
    lane_left = float(row.get("lane_left_m", 1.75))
    lane_right = float(row.get("lane_right_m", -1.75))
    if not lane_right < 0 < lane_left:
        lane_left, lane_right = 1.75, -1.75
    lane_width = lane_left - lane_right
    edges = [cx - LATERAL_SCALE * edge for edge in (
        lane_left + lane_width, lane_left, lane_right, lane_right - lane_width,
    )]
    draw.rounded_rectangle(BEV, 12, fill="#1B2735")
    draw.rectangle((edges[0], top + 21, edges[-1], cy + 18), fill="#263445")
    source_left, source_right = edges[1:3]
    y30 = cy - 30 * FORWARD_SCALE
    draw.rectangle((source_left, y30, source_right, cy), fill="#253F55")
    for distance in (10, 20, 30, 40):
        y = cy - distance * FORWARD_SCALE
        color = BLUE if distance == 30 else "#596A7E"
        draw.line((edges[0], y, edges[-1], y), fill=color, width=2 if distance == 30 else 1)
        draw.text((right - 12, y), f"{distance}m", BLUE if distance == 30 else MUTED, fonts["small"], anchor="rm")
    for x in (edges[0], edges[-1]):
        draw.line((x, top + 21, x, cy + 18), fill="#8395A8", width=2)
    for x in edges[1:-1]:
        for y in range(top + 21, cy + 12, 31):
            draw.line((x, y, x, min(cy + 18, y + 15)), fill="#95A7BB", width=2)
    draw.rounded_rectangle((cx - 14, cy - 22, cx + 14, cy + 20), 7, fill=BLUE)
    draw.text((cx, cy + 23), "자차", BLUE, fonts["small"], anchor="ma")
    for track in tracks:
        wide, ahead = float(track["y_m"]), float(track["x_m"])
        x, y = cx - LATERAL_SCALE * wide, cy - FORWARD_SCALE * ahead
        if not left + 13 <= x <= right - 13 or not top + 15 <= y <= bottom - 15:
            continue
        track_id = int(track["track_id"])
        is_target = track_id == target_id
        color = alert_colors.get(track_id, TEXT if is_target else "#B5C6DA")
        radius = 8 if is_target else 5
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color, outline="#111C2A", width=2)
        if is_target:
            label = f"ID {track_id}  ·  {ahead:.1f}m"
            if x < right - 170:
                draw.text((x + 12, y - 12), label, color, fonts["small"])
            else:
                draw.text((x - 12, y - 12), label, color, fonts["small"], anchor="ra")

    truth_x, truth_y = row.get("truth_x_m"), row.get("truth_y_m")
    if truth_x is not None and truth_y is not None:
        x = cx - LATERAL_SCALE * float(truth_y)
        y = cy - FORWARD_SCALE * float(truth_x)
        if left + 13 <= x <= right - 13 and top + 15 <= y <= bottom - 15:
            draw.line(((x - 13, y), (x, y - 13), (x + 13, y), (x, y + 13), (x - 13, y)), fill=VIOLET, width=2)


def _frame(
    row: dict, image_dir: Path, fonts: dict, confirmed: bool, confirmed_ids: list[int], truth: str,
) -> Image.Image:
    image = Image.new("RGB", SIZE, "#111B28")
    draw = ImageDraw.Draw(image)
    draw.text((36, 30), "CARLA 끼어들기 재현", TEXT, fonts["title"])
    draw.text((37, 88), CASES.get(row["case"], str(row["case"])), MUTED, fonts["body"])
    current_s = float(row.get("source_time_s", int(row["source_frame"]) / FPS))
    draw.text((1404, 39), _time(current_s), TEXT, fonts["heading"], anchor="ra")
    draw.text((1404, 85), f'원본 프레임 {row["source_frame"]:04d}', MUTED, fonts["small"], anchor="ra")
    draw.text((36, 126), "전방 카메라", TEXT, fonts["heading"])
    draw.text((924, 126), "IPM으로 추정한 위치", TEXT, fonts["heading"])
    if row.get("truth_x_m") is not None and row.get("truth_y_m") is not None:
        draw.text((1404, 131), "◇ CARLA 정답 위치", VIOLET, fonts["small"], anchor="ra")
    tracks = row.get("tracks", [])
    raw_target = row.get("target_track_id")
    target_id = int(raw_target) if raw_target is not None else None
    preview_ids = row.get("preview_track_ids", [target_id] if row["preview"] else [])
    alert_colors = {track_id: AMBER for track_id in preview_ids}
    if confirmed:
        alert_colors.update({track_id: RED for track_id in confirmed_ids})
    _camera(image, draw, image_dir / row["image_file"], tracks, target_id, alert_colors, fonts["small"])
    _bev(draw, row, tracks, target_id, alert_colors, fonts)
    cards = (
        ("예고", "켜짐 · 무음" if row["preview"] else "—", AMBER if row["preview"] else MUTED),
        ("진입 확인", "확인 완료" if confirmed else "—", RED if confirmed else MUTED),
        ("시뮬레이션 정답", truth or "—", VIOLET if truth else MUTED),
    )
    for i, (name, value, accent) in enumerate(cards):
        x = 36 + 460 * i
        draw.rounded_rectangle((x, 681, x + 448, 778), 11, fill="#1B2735")
        draw.text((x + 17, 695), name, MUTED, fonts["small"])
        draw.text((x + 17, 727), value, accent, fonts["heading"])
    return image


def render_carla_replay(rows: list[dict], image_dir: Path, output: Path) -> None:
    """Render ordered 10 Hz frames. Only routed confirmation pulses make sound.

    Each row has case, source_frame, image_file (relative to image_dir), preview,
    confirmation, manual_crossing and abort. Optional target_track_id identifies
    the warning target. Tracks contain track_id, x_m (ahead), y_m (left) and an
    optional RGB pixel bbox. Measured and ground-truth points use the same
    ego-local axes. Truth flags and optional truth_x_m/truth_y_m are visual only.
    """
    if not rows or output.suffix.lower() != ".mp4":
        raise ValueError("CARLA replay needs input rows and an MP4 destination.")
    confirmations = {i for i, row in enumerate(rows) if row["confirmation"]}
    fonts = _fonts()
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = find_ffmpeg(None)
    with TemporaryDirectory(prefix=".carla-render-", dir=output.parent) as temporary:
        folder = Path(temporary)
        wav, rendered = folder / "confirmation.wav", folder / "replay.mp4"
        write_audio(wav, confirmations, 0, len(rows))
        command = [
            str(ffmpeg), "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pixel_format", "rgb24",
            "-video_size", f"{SIZE[0]}x{SIZE[1]}", "-framerate", str(FPS), "-i", "pipe:0", "-i", str(wav),
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-movflags", "+faststart", str(rendered),
        ]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            case, previous_frame, confirmation_until, truth = None, None, 0, ""
            confirmed_ids = []
            try:
                for i, row in enumerate(rows):
                    frame = int(row["source_frame"])
                    if row["case"] != case or (previous_frame is not None and frame <= previous_frame):
                        case, confirmation_until, truth = row["case"], i, ""
                    previous_frame = frame
                    if row["confirmation"]:
                        confirmation_until = i + CONFIRMATION_DISPLAY_FRAMES
                        confirmed_ids = row.get("confirmation_track_ids", [row.get("target_track_id")])
                    source_s = float(row.get("source_time_s", frame / FPS))
                    if row["manual_crossing"]:
                        truth_x = row.get("truth_x_m")
                        distance = f"  ·  {float(truth_x):.1f}m" if truth_x is not None else ""
                        truth = f"경계 통과{distance}  ·  {_time(source_s)}"
                    elif row["abort"]:
                        truth = f"진입 철회  ·  {_time(source_s)}"
                    image = _frame(row, image_dir, fonts, i < confirmation_until, confirmed_ids, truth)
                    encoder.stdin.write(image.tobytes())
            finally:
                encoder.stdin.close()
            if encoder.wait() != 0:
                raise RuntimeError("FFmpeg could not encode the CARLA replay.")
        _, _, count = video_size(rendered)
        if count != len(rows):
            raise RuntimeError(f"Expected {len(rows)} CARLA replay frames, got {count}.")
        rendered.replace(output)
