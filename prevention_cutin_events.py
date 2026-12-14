"""Group a single track's causal cut-in candidates into maneuver notifications."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Literal


Side = Literal["left", "right"]
OPPOSITE = {"left": "right", "right": "left"}
CONFIRMATION_FRAMES = 2
DIRECTION_SPEED_WINDOW_STEPS = 5
OPPOSITE_SPEED_MPS = -2.0
MANEUVER_RESET_STABLE_S = 1.0
MANEUVER_APPROACH_STABLE_S = 0.3
MANEUVER_LANE_MARGIN_M = 0.25
MANEUVER_NEAR_EDGE_M = 0.35
MANEUVER_RETREAT_M = 1.25


@dataclass
class _Episode:
    start: int
    source_side: Side
    last_evidence: int
    repeats: int = 0

    def result(self, end: int, reason: str) -> dict:
        return {
            "start_frame": self.start,
            "end_frame_inclusive": end,
            "end_reason": reason,
            "source_side": self.source_side,
            "continuation_candidate_frames": self.repeats,
        }


@dataclass
class _Evidence:
    inside_frames: int = 0
    outside_frames: int = 0
    outside_side: Side | None = None
    quiet_side: Side | None = None
    quiet_clearances: deque[float] = field(default_factory=deque)

    def observe_inside(self, inside: bool) -> int:
        self.inside_frames = self.inside_frames + 1 if inside else 0
        return self.inside_frames

    def observe_outside(self, side: Side | None) -> int:
        self.outside_frames = self.outside_frames + 1 if side and side == self.outside_side else int(side is not None)
        self.outside_side = side
        return self.outside_frames

    def observe_quiet(
        self, side: Side | None, clearance: float | None, frames: int,
        sample_hz: float, toward_tolerance_mps: float,
    ) -> bool:
        if side is None or side != self.quiet_side:
            self.quiet_clearances.clear()
        self.quiet_side = side
        if side is None or clearance is None:
            return False
        self.quiet_clearances.append(clearance)
        if len(self.quiet_clearances) > frames:
            self.quiet_clearances.popleft()
        if len(self.quiet_clearances) < frames:
            return False
        if frames == 1:
            return True
        # Compare the trend over the full quiet window instead of reacting to
        # any one-frame difference in the measured lane boundary.
        middle = (frames - 1) / 2
        variance = frames * (frames * frames - 1) / 12
        covariance = sum((index - middle) * value for index, value in enumerate(self.quiet_clearances))
        return sample_hz * covariance / variance >= -toward_tolerance_mps


def _number(value: object) -> float | None:
    if value is None or value == "":
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def _candidate(value: object) -> bool | None:
    if value is None or value == "":
        return None
    if value in (0, "0"):
        return False
    if value in (1, "1"):
        return True
    raise ValueError("raw_alert must be 0, 1, or missing")


def confirm_two_frame_alerts(
    rows: Iterable[Mapping], *, candidate_key: str = "raw_alert"
) -> list[int | None]:
    """Confirm a candidate only after two consecutive original frames."""
    confirmed = []
    previous_frame = None
    streak = 0
    for row in rows:
        frame = int(row["frame"])
        candidate = _candidate(row.get(candidate_key))
        if previous_frame != frame - 1 or candidate is not True:
            streak = 0
        streak += candidate is True
        confirmed.append(None if candidate is None else int(streak >= CONFIRMATION_FRAMES))
        previous_frame = frame
    return confirmed


def _outside_side(clearance: dict, margin: float) -> Side | None:
    left = clearance["left"]
    right = clearance["right"]
    if left is not None and left >= margin and (right is None or right < margin):
        return "left"
    if right is not None and right >= margin and (left is None or left < margin):
        return "right"
    return None


def _source_side(row: Mapping, clearances: dict) -> Side:
    side = row.get("source_side")
    if side in ("left", "right"):
        return side
    if side is not None and side != "":
        raise ValueError("source_side must be left or right")
    side = _outside_side(clearances, 1e-9)
    if side is not None:
        return side
    y = _number(row.get("y_m"))
    if y is None or y == 0:
        raise ValueError("A raw cut-in candidate needs its source side or an observed lateral position")
    return "left" if y > 0 else "right"


def _inside(clearance: dict, source_side: Side, margin: float) -> bool:
    source = clearance[source_side]
    opposite = clearance[OPPOSITE[source_side]]
    return source is not None and opposite is not None and source <= -margin and opposite <= 0


@dataclass
class _ManeuverReset:
    source_side: Side
    seen_source: bool
    entered: bool = False
    approached: bool = False
    approach_frames: int = 0
    retreat_frames: int = 0

    def observe(
        self, settled_lane: str | None, source_clearance: float | None, *, quiet: bool,
        consecutive: bool, stable_frames: int, approach_frames: int,
    ) -> bool:
        if not consecutive:
            self.approach_frames = 0
            self.retreat_frames = 0
        if settled_lane == self.source_side:
            self.seen_source = True
        elif settled_lane == "ego" and self.seen_source:
            self.entered = True
        if self.entered and settled_lane in OPPOSITE:
            return True
        if source_clearance is None or not self.seen_source or self.entered:
            self.approach_frames = 0
            self.retreat_frames = 0
            return False
        near_edge = -MANEUVER_LANE_MARGIN_M <= source_clearance <= MANEUVER_NEAR_EDGE_M
        self.approach_frames = self.approach_frames + 1 if near_edge else 0
        self.approached |= self.approach_frames >= approach_frames
        retreated = self.approached and quiet and source_clearance >= MANEUVER_RETREAT_M
        self.retreat_frames = self.retreat_frames + 1 if retreated else 0
        return self.retreat_frames >= stable_frames


def suppress_repeated_maneuver_notifications(
    rows: list[dict], *, candidate_key: str = "raw_alert", sample_hz: float = 10.0,
) -> None:
    """Gate grouped notifications for one track in place without delaying the first pulse.

    Rearm after a measured entry and departure, or after a measured approach
    to the edge followed by a sustained retreat. A prediction dropout, track
    gap, or inferred lane edge alone cannot rearm a notified maneuver.
    """
    stable_frames = max(1, math.ceil(sample_hz * MANEUVER_RESET_STABLE_S - 1e-9))
    approach_frames = max(1, math.ceil(sample_hz * MANEUVER_APPROACH_STABLE_S - 1e-9))
    reset: _ManeuverReset | None = None
    previous_lane: str | None = None
    last_settled_lane: str | None = None
    last_settled_frame = -1
    lane_frames = 0
    previous_frame = -1
    for row in rows:
        frame = row["frame"]
        consecutive = frame == previous_frame + 1
        previous_frame = frame
        clearance = {side: _number(row.get(f"{side}_clearance_m")) for side in OPPOSITE}
        measured = row.get("lane_geometry") == "measured" and all(
            value is not None for value in clearance.values()
        )
        lane = None
        if measured:
            lane = _outside_side(clearance, MANEUVER_LANE_MARGIN_M)
            if lane is None and all(value <= -MANEUVER_LANE_MARGIN_M for value in clearance.values()):
                lane = "ego"
        lane_frames = lane_frames + 1 if consecutive and lane == previous_lane else 1
        previous_lane = lane
        settled_lane = lane if lane_frames >= stable_frames else None
        if settled_lane is not None:
            last_settled_lane = settled_lane
            last_settled_frame = frame
        if reset is not None and reset.observe(
            settled_lane, clearance[reset.source_side] if measured else None,
            quiet=_candidate(row.get(candidate_key)) is False, consecutive=consecutive,
            stable_frames=stable_frames, approach_frames=approach_frames,
        ):
            reset = None
        if row["notification"] != 1:
            continue
        if reset is not None:
            row["notification"] = 0
        else:
            side = _source_side(row, clearance)
            recent_source = last_settled_lane == side and frame - last_settled_frame <= stable_frames
            reset = _ManeuverReset(side, seen_source=recent_source)


def group_cutin_alerts(
    rows: Iterable[Mapping], *, sample_hz: float = 10.0,
    inside_s: float = 1.0, withdrawn_s: float = 1.0, missing_s: float = 1.0, rearm_s: float = 0.3,
    inside_margin_m: float = 0.10, outside_margin_m: float = 0.25, toward_tolerance_mps: float = 0.10,
    candidate_key: str = "raw_alert",
) -> tuple[list[dict], list[dict]]:
    """Return frame copies and closed episode intervals for one detector track.

    Input frames are strictly increasing original frame indices. The first
    positive in the selected candidate column warns immediately. The caller
    can pass raw candidates or candidates that have already been filtered
    and confirmed. Source-side lane clearances are signed in metres, positive
    outside and negative inside. Leave unavailable clearances and candidates
    blank or None.

    Later raw candidates on the active maneuver are suppressed, including
    across short missing spans. Consecutive observations inside both boundaries
    or quiet, stable observations back outside close the episode. A completed
    maneuver needs a measured departure before rearming. After a longer loss,
    require quiet outside evidence or a confirmed inside state before allowing
    another episode for the same ID. Times are converted to whole sample counts.

    `notification` pulses only at the true alert time. `episode_active` remains
    high until the inclusive interval end. Counts on the interval exclude the
    first candidate from `continuation_candidate_frames`.
    """
    durations = (inside_s, withdrawn_s, missing_s, rearm_s)
    margins = (inside_margin_m, outside_margin_m, toward_tolerance_mps)
    if not math.isfinite(sample_hz) or sample_hz <= 0:
        raise ValueError("sample_hz must be finite and positive")
    if any(not math.isfinite(value) or value <= 0 for value in durations):
        raise ValueError("Episode durations must be finite and positive")
    if any(not math.isfinite(value) or value < 0 for value in margins):
        raise ValueError("Episode margins and tolerance must be finite and nonnegative")
    inside_count, withdrawn_count, missing_count, rearm_count = (
        max(1, math.ceil(sample_hz * seconds - 1e-9)) for seconds in durations
    )
    grouped: list[dict] = []
    events: list[dict] = []
    episode: _Episode | None = None
    rearm_state: Literal["depart", "recover"] | None = None
    evidence = _Evidence()
    previous_frame = -1
    for input_row in rows:
        row = dict(input_row)
        frame = int(row["frame"])
        if frame != float(row["frame"]) or frame < 0 or frame <= previous_frame:
            raise ValueError("Expected one track with strictly increasing nonnegative frames")
        if frame != previous_frame + 1:
            evidence = _Evidence()
        previous_frame = frame
        raw = _candidate(row.get(candidate_key))
        clearance = {side: _number(row.get(f"{side}_clearance_m")) for side in ("left", "right")}
        outside = _outside_side(clearance, max(outside_margin_m, 1e-9))
        observed = raw is True or any(value is not None for value in clearance.values())
        row.update(notification=0, episode_active=0, episode_start_frame=None)
        grouped.append(row)

        if episode is not None and frame - episode.last_evidence - int(observed) >= missing_count:
            end = episode.last_evidence + missing_count - 1
            events.append(episode.result(end, "lost_observation"))
            episode = None
            rearm_state = "recover"
            evidence = _Evidence()

        if episode is None:
            if rearm_state == "recover":
                inside = _inside(clearance, "left", inside_margin_m) or _inside(clearance, "right", inside_margin_m)
                if evidence.observe_inside(inside) >= inside_count:
                    rearm_state = "depart"
                    evidence = _Evidence()
                else:
                    # Measured stable geometry can establish recovery while
                    # the predictor rebuilds its observation history.
                    quiet = outside if raw is not True else None
                    if evidence.observe_quiet(
                        quiet, clearance[quiet] if quiet else None, withdrawn_count,
                        sample_hz, toward_tolerance_mps,
                    ):
                        rearm_state = None
            elif rearm_state == "depart" and evidence.observe_outside(outside) >= rearm_count:
                rearm_state = None
            if rearm_state is None and raw is True:
                episode = _Episode(frame, _source_side(row, clearance), frame)
                evidence = _Evidence()
                row.update(notification=1, episode_active=1, episode_start_frame=frame)
            continue

        row.update(episode_active=1, episode_start_frame=episode.start)
        if observed:
            episode.last_evidence = frame
        episode.repeats += raw is True
        inside = _inside(clearance, episode.source_side, inside_margin_m)
        if evidence.observe_inside(inside) >= inside_count:
            events.append(episode.result(frame, "observed_inside"))
            episode = None
            rearm_state = "depart"
            evidence = _Evidence()
            continue
        quiet = outside if raw is False else None
        if evidence.observe_quiet(
            quiet, clearance[quiet] if quiet else None, withdrawn_count,
            sample_hz, toward_tolerance_mps,
        ):
            reason = "stable_withdrawn" if quiet == episode.source_side else "stable_other_side"
            events.append(episode.result(frame, reason))
            episode = None
            evidence = _Evidence()

    if episode is not None:
        events.append(episode.result(previous_frame, "end_of_track"))
    return grouped, events
