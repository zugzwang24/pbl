"""Render silent cut-in previews and audible confirmations on PREVENTION video."""

from __future__ import annotations

import argparse
import csv
import math
import os
import shutil
import subprocess
import tempfile
import wave
from array import array
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2


FPS = 10
CONFIRMATION_DISPLAY_FRAMES = 12
AUDIO_HZ = 24_000
BEEP_SECONDS = 0.20
PREVIEW_COLOR = "4CD6F8"
CONFIRMATION_COLOR = "5860FF"


@dataclass(frozen=True)
class Event:
    track_id: int
    preview_start: int
    preview_end: int
    confirmation: int | None


def read_events(path: Path, frame_count: int) -> list[Event]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        events = []
        for row in reader:
            track = int(row["track_id"])
            start = int(row["preview_start_frame"])
            end = int(row["preview_end_frame_exclusive"])
            observed = row["observed_crossing_frame"].strip()
            observed_frame = int(observed) if observed else None
            confirmation = row["confirmation_frame"].strip()
            confirmation_frame = int(confirmation) if confirmation else None
            if not 0 <= start < end <= frame_count:
                raise ValueError(f"Invalid preview interval for track {track}: {start}, {end}.")
            if observed_frame is not None and not start <= observed_frame < frame_count:
                raise ValueError(f"Invalid observed crossing for track {track}: {observed_frame}.")
            if confirmation_frame is not None and not (
                (start if observed_frame is None else observed_frame) <= confirmation_frame < frame_count
            ):
                raise ValueError(f"Invalid confirmation for track {track}: {confirmation_frame}.")
            events.append(Event(track, start, end, confirmation_frame))
    return events


def build_overlays(events: list[Event], start: int, end: int) -> dict[int, dict[int, bool]]:
    overlays: dict[int, dict[int, bool]] = defaultdict(dict)
    for event in events:
        preview_end = event.preview_end if event.confirmation is None else min(event.preview_end, event.confirmation)
        for frame in range(max(start, event.preview_start), min(end, preview_end)):
            overlays[frame].setdefault(event.track_id, False)
        if event.confirmation is not None:
            limit = min(end, event.confirmation + CONFIRMATION_DISPLAY_FRAMES)
            for frame in range(max(start, event.confirmation), limit):
                overlays[frame][event.track_id] = True
    return overlays


def read_boxes(path: Path, overlays: dict[int, dict[int, bool]], width: int, height: int) -> dict:
    boxes = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            frame = int(row["frame_idx"])
            track = int(row["track_id"])
            if track not in overlays.get(frame, {}):
                continue
            x1, y1, x2, y2 = (round(float(row[key])) for key in ("x1", "y1", "x2", "y2"))
            x1, x2 = max(0, x1), min(width - 1, x2)
            y1, y2 = max(0, y1), min(height - 1, y2)
            if x2 - x1 >= 8 and y2 - y1 >= 8:
                boxes[frame, track] = (x1, y1, x2, y2)
    return boxes


def ass_time(frame: int) -> str:
    minutes, seconds = divmod(frame // FPS, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{seconds:02d}.{frame % FPS:01d}0"


def fill_rect(x1: int, y1: int, x2: int, y2: int) -> str:
    return f"m {x1} {y1} l {x2} {y1} {x2} {y2} {x1} {y2} {x1} {y1}"


def draw_box(coords: tuple[int, int, int, int], color: str) -> str:
    x1, y1, x2, y2 = coords
    w = 4
    bands = (
        fill_rect(x1, y1, x2, y1 + w),
        fill_rect(x1, y2 - w, x2, y2),
        fill_rect(x1, y1 + w, x1 + w, y2 - w),
        fill_rect(x2 - w, y1 + w, x2, y2 - w),
        fill_rect((x1 + x2) // 2 - 4, y2 - 8, (x1 + x2) // 2 + 4, y2),
    )
    return rf"{{\an7\pos(0,0)\bord0\shad0\1c&H{color}&\p1}}" + " ".join(bands) + r"{\p0}"


def write_ass(path: Path, overlays: dict[int, dict[int, bool]], boxes: dict,
              start: int, width: int, height: int) -> None:
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Overlay,Arial,28,&H00FFFFFF,&H000000FF,&H00101820,&H00101820,-1,0,0,0,100,100,0,0,1,3,0,7,0,0,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = [header]
    for frame, states in sorted(overlays.items()):
        interval = f"{ass_time(frame - start)},{ass_time(frame - start + 1)},Overlay,,0,0,0,,"
        for index, (track, confirmed) in enumerate(sorted(states.items(), key=lambda state: (not state[1], state[0]))):
            color = CONFIRMATION_COLOR if confirmed else PREVIEW_COLOR
            state = "CUT-IN CONFIRMED" if confirmed else "CUT-IN CANDIDATE"
            label = rf"{{\an7\pos(24,{20 + 34 * index})\1c&H{color}&}}{state}  |  ID {track}"
            lines.append(f"Dialogue: 2,{interval}{label}\n")
            coords = boxes.get((frame, track))
            if coords is not None:
                lines.append(f"Dialogue: 0,{interval}{draw_box(coords, color)}\n")
                x1, y1, _, _ = coords
                x_label = min(x1 + 5, width - 115)
                y_label = y1 - 26 if y1 >= 26 else y1 + 5
                tag = rf"{{\an7\pos({x_label},{y_label})\fs22\1c&H{color}&}}ID {track}"
                lines.append(f"Dialogue: 1,{interval}{tag}\n")
    path.write_text("".join(lines), encoding="utf-8")


def write_audio(path: Path, confirmations: set[int], start: int, end: int) -> None:
    samples_per_frame = AUDIO_HZ // FPS
    tone_size = round(BEEP_SECONDS * AUDIO_HZ)
    fade_size = round(0.010 * AUDIO_HZ)
    tone = array("h", (
        round(12_000 * math.sin(2 * math.pi * 1000 * sample / AUDIO_HZ)
              * min(1, sample / fade_size, (tone_size - 1 - sample) / fade_size))
        for sample in range(tone_size)
    ))
    # Include any tone that started just before a verification clip's first frame.
    starts = sorted((frame - start) * samples_per_frame for frame in confirmations
                    if frame < end and (frame - start) * samples_per_frame > -tone_size)
    with wave.open(str(path), "wb") as audio:
        audio.setparams((1, 2, AUDIO_HZ, 0, "NONE", "not compressed"))
        total = (end - start) * samples_per_frame
        for block_start in range(0, total, AUDIO_HZ):
            block_end = min(total, block_start + AUDIO_HZ)
            block = array("h", [0]) * (block_end - block_start)
            for pulse in starts:
                left, right = max(pulse, block_start), min(pulse + tone_size, block_end)
                for sample in range(left, right):
                    block[sample - block_start] += tone[sample - pulse]
            audio.writeframesraw(block.tobytes())


def find_ffmpeg(explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit.resolve(strict=True)
    executable = os.environ.get("IMAGEIO_FFMPEG_EXE") or shutil.which("ffmpeg")
    if executable:
        return Path(executable).resolve(strict=True)
    try:
        from imageio_ffmpeg import get_ffmpeg_exe
    except ImportError:
        local_tools = Path(tempfile.gettempdir()) / "prevention_render_tools" / "imageio_ffmpeg" / "binaries"
        local_executable = next(local_tools.glob("ffmpeg*.exe"), None)
        if local_executable is not None:
            return local_executable
        raise RuntimeError("FFmpeg is required. Supply --ffmpeg or install imageio-ffmpeg.") from None
    return Path(get_ffmpeg_exe()).resolve(strict=True)


def encoding_args(ffmpeg: Path, encoder: str, width: int, height: int) -> list[str]:
    if encoder == "auto":
        probe = subprocess.run([
            str(ffmpeg), "-nostdin", "-v", "error", "-f", "lavfi", "-i", f"color=s={width}x{height}:r={FPS}",
            "-frames:v", "1", "-c:v", "h264_nvenc", "-f", "null", "-",
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        encoder = "h264_nvenc" if probe.returncode == 0 else "libx264"
    if encoder == "h264_nvenc":
        return ["-c:v", encoder, "-preset", "p4", "-tune", "hq", "-rc", "vbr", "-cq", "21", "-b:v", "0"]
    return ["-c:v", encoder, "-preset", "veryfast", "-crf", "21"]


def video_size(path: Path) -> tuple[int, int, int]:
    source = cv2.VideoCapture(str(path))
    try:
        if not source.isOpened():
            raise ValueError(f"Could not read {path}.")
        fps = source.get(cv2.CAP_PROP_FPS)
        if not math.isclose(fps, FPS, abs_tol=1e-6):
            raise ValueError(f"Expected original {FPS} fps PREVENTION frames, got {fps:g} fps.")
        return tuple(int(source.get(field)) for field in (
            cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FRAME_COUNT,
        ))
    finally:
        source.release()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("video", "tracks", "events", "output"):
        parser.add_argument(f"--{argument}", required=True, type=Path)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--end-frame", type=int, help="Original video frame, exclusive.")
    parser.add_argument("--ffmpeg", type=Path)
    parser.add_argument("--encoder", choices=("auto", "h264_nvenc", "libx264"), default="auto")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".mp4" or args.output.exists():
        parser.error("--output must be a new .mp4 file.")

    video = args.video.resolve()
    output = args.output.resolve()
    width, height, count = video_size(video)
    start = args.start_frame
    end = count if args.end_frame is None else args.end_frame
    if not 0 <= start < end <= count:
        parser.error(f"Render interval must be inside the {count} original video frames.")

    events = read_events(args.events, count)
    overlays = build_overlays(events, start, end)
    boxes = read_boxes(args.tracks, overlays, width, height)
    confirmations = {event.confirmation for event in events if event.confirmation is not None}
    ffmpeg = find_ffmpeg(args.ffmpeg)
    encoder = encoding_args(ffmpeg, args.encoder, width, height)
    output.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix=".prevention-render-", dir=output.parent) as folder:
        temporary = Path(folder)
        write_ass(temporary / "overlay.ass", overlays, boxes, start, width, height)
        write_audio(temporary / "confirmation.wav", confirmations, start, end)
        print(f"Rendering {end - start:,} frames with {encoder[1]}", flush=True)
        subprocess.run([
            str(ffmpeg), "-nostdin", "-hide_banner", "-loglevel", "warning", "-stats", "-stats_period", "5",
            "-ss", f"{start / FPS:.1f}", "-i", str(video), "-i", "confirmation.wav",
            "-t", f"{(end - start) / FPS:.1f}", "-map", "0:v:0", "-map", "1:a:0", "-vf", "ass=overlay.ass",
            *encoder, "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "64k", "-movflags", "+faststart", "render.mp4",
        ], cwd=temporary, check=True)
        _, _, rendered_count = video_size(temporary / "render.mp4")
        if rendered_count != end - start:
            raise RuntimeError(f"Expected {end - start} rendered frames, got {rendered_count}.")
        (temporary / "render.mp4").rename(output)
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
