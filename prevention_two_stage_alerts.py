"""Turn maneuver predictions into silent previews and causal entry confirmations."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite


PREVIEW_HORIZON_FRAMES = 25
NEAR_BOUNDARY_GRACE_FRAMES = 10
MAX_LANE_GAP_FRAMES = 2
NEAR_BOUNDARY_M = 0.35
MIN_DEADLINE_APPROACH_M = 0.10
MAX_CROSSING_STEP_M = 0.65
INSIDE_MARGIN_M = 0.10
INSIDE_CONFIRMATION_FRAMES = 3
LANE_GEOMETRIES = {"measured", "recent_measured", "one_edge_width_estimate"}
EVENT_FIELDS = (
    "track_id", "preview_start_frame", "preview_end_frame_exclusive",
    "observed_crossing_frame", "confirmation_frame", "crossing_x_m",
    "crossing_lane_geometry", "source_side", "near_boundary_grace", "status",
)


@dataclass(frozen=True)
class _LaneSample:
    frame: int
    source_clearance: float
    other_clearance: float
    forward: float
    geometry: str


def _sample(rows, points, blocked, frame, side) -> _LaneSample | None:
    row = rows.get(frame, {})
    geometry = row.get("lane_geometry")
    if geometry not in LANE_GEOMETRIES or frame not in points or frame in blocked:
        return None
    left = row.get("left_clearance_m")
    right = row.get("right_clearance_m")
    forward = float(points[frame][0])
    if left is None or right is None or not all(isfinite(v) for v in (left, right, forward)):
        return None
    source, other = (left, right) if side == "left" else (right, left)
    return _LaneSample(frame, source, other, forward, geometry)


def _near_and_approaching(rows, points, blocked, frame, side, forward_limit_m) -> bool:
    now = _sample(rows, points, blocked, frame, side)
    earlier = _sample(rows, points, blocked, frame - 4, side)
    return (
        now is not None and earlier is not None
        and 0 < now.forward <= forward_limit_m
        and now.other_clearance < 0
        and 0 < now.source_clearance <= NEAR_BOUNDARY_M
        and earlier.source_clearance - now.source_clearance >= MIN_DEADLINE_APPROACH_M
    )


def _confirmation(rows, points, blocked, preview, stop, side, forward_limit_m) -> dict:
    deadline = min(preview + PREVIEW_HORIZON_FRAMES, stop - 1)
    extended_deadline = min(preview + PREVIEW_HORIZON_FRAMES + NEAR_BOUNDARY_GRACE_FRAMES, stop - 1)
    grace = False
    outside = None
    crossing = None
    inside_frames = 0
    last_observed_frame = None
    result = dict(
        preview_start_frame=preview, source_side=side, observed_crossing_frame=None,
        confirmation_frame=None, crossing_x_m=None, crossing_lane_geometry=None,
    )
    # A preview can begin as the center is reaching the edge. Include only
    # already-observed source-side evidence before its first frame.
    for frame in range(max(0, preview - MAX_LANE_GAP_FRAMES - 1), extended_deadline + 1):
        if frame > deadline:
            break
        sample = _sample(rows, points, blocked, frame, side)
        if sample is None:
            inside_frames = 0
            if frame not in points or frame in blocked:
                outside = crossing = None
            elif last_observed_frame is not None and frame - last_observed_frame > MAX_LANE_GAP_FRAMES:
                crossing = None
        elif sample.source_clearance > 0 or sample.other_clearance > 0:
            crossing = None
            inside_frames = 0
            outside = sample if sample.source_clearance > 0 and sample.other_clearance < 0 else None
        elif frame >= preview:
            if (
                crossing is None and outside is not None
                and frame - outside.frame <= MAX_LANE_GAP_FRAMES + 1
                and outside.source_clearance <= NEAR_BOUNDARY_M
                and outside.source_clearance - sample.source_clearance <= MAX_CROSSING_STEP_M
                and 0 < sample.forward <= forward_limit_m
                and all(i in points and i not in blocked for i in range(outside.frame, frame + 1))
            ):
                crossing = sample
                outside = None
            if crossing is not None:
                inside = max(sample.source_clearance, sample.other_clearance) <= -INSIDE_MARGIN_M
                inside_frames = inside_frames + 1 if inside else 0
                if inside_frames >= INSIDE_CONFIRMATION_FRAMES:
                    return {
                        **result,
                        "observed_crossing_frame": crossing.frame,
                        "confirmation_frame": frame,
                        "crossing_x_m": crossing.forward,
                        "crossing_lane_geometry": crossing.geometry,
                        "preview_end_frame_exclusive": frame,
                        "near_boundary_grace": int(grace),
                        "status": "confirmed",
                    }
        if sample is not None:
            last_observed_frame = frame
        if (
            frame == deadline and deadline < extended_deadline
            and (crossing is not None or _near_and_approaching(rows, points, blocked, frame, side, forward_limit_m))
        ):
            deadline = extended_deadline
            grace = True
    return dict(**result, preview_end_frame_exclusive=deadline + 1, near_boundary_grace=int(grace), status="expired")


def build_two_stage_events(replay, tracks, clipped_by_track, *, forward_limit_m: float) -> list[dict]:
    """Keep all existing predictions as previews; sound only after observed entry."""
    events = []
    for track_id, rows in replay.items():
        points = tracks[track_id]
        blocked = clipped_by_track.get(track_id, set())
        previews = [frame for frame, row in rows.items() if row.get("notification") == 1]
        for preview, stop in zip(previews, [*previews[1:], max(points) + 1]):
            side = rows[preview].get("source_side")
            if side not in {"left", "right"}:
                raise ValueError(f"Missing direction for preview on track {track_id}, frame {preview}.")
            event = _confirmation(rows, points, blocked, preview, stop, side, forward_limit_m)
            events.append(dict(track_id=track_id, **event))
    return sorted(events, key=lambda event: (event["preview_start_frame"], event["track_id"]))
