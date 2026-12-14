from __future__ import annotations

from collections.abc import Iterable
from math import cos, sin
from pathlib import Path

import numpy as np
import polars as pl

from train_surrounding_gru import WindowSample


AV2_SAMPLE_HZ = 10.0


def load_av2_windows(
    scenario_dirs: Iterable[Path],
    obs_len: int,
    pred_len: int,
    stride: int = 10,
) -> list[WindowSample]:
    """Load contiguous vehicle tracks in metric coordinates with a fixed ego pose.

    Both parts of a window share the ego pose at the last observed timestep.
    The first axis points forward and the second points left. Track IDs are
    unique across the scenarios in this call, including IDs reused by AV2.
    """
    if obs_len < 1 or pred_len < 1 or stride < 1:
        raise ValueError("Observation length, prediction length and stride must be positive")

    window_len = obs_len + pred_len
    samples: list[WindowSample] = []
    next_track_id = 0

    for directory in scenario_dirs:
        parquet = directory / f"scenario_{directory.name}.parquet"
        tracks = pl.read_parquet(
            parquet,
            columns=["track_id", "object_type", "timestep", "position_x", "position_y", "heading"],
        ).filter(
            pl.col("timestep").is_not_null(),
            pl.col("position_x").is_finite(),
            pl.col("position_y").is_finite(),
        )
        ego = tracks.filter(pl.col("track_id") == "AV", pl.col("heading").is_finite())
        ego_poses = {
            timestep: (x, y, heading)
            for timestep, x, y, heading in ego.select("timestep", "position_x", "position_y", "heading").iter_rows()
        }
        candidates = tracks.filter(
            pl.col("track_id") != "AV", pl.col("object_type").is_in(["vehicle", "bus"])
        ).sort("track_id", "timestep")

        for track in candidates.partition_by("track_id"):
            track_id = next_track_id
            next_track_id += 1
            if len(track) < window_len:
                continue

            timesteps = track["timestep"].to_numpy()
            positions = track.select("position_x", "position_y").to_numpy()
            boundaries = [0, *(np.flatnonzero(np.diff(timesteps) != 1) + 1), len(track)]
            for segment_id, (start, stop) in enumerate(zip(boundaries, boundaries[1:])):
                for left in range(start, stop - window_len + 1, stride):
                    right = left + window_len
                    ego_pose = ego_poses.get(int(timesteps[left + obs_len - 1]))
                    if ego_pose is None:
                        continue

                    ego_x, ego_y, heading = ego_pose
                    cosine, sine = cos(heading), sin(heading)
                    city_from_ego_rotation = np.array([[cosine, -sine], [sine, cosine]])
                    ego_positions = (positions[left:right] - (ego_x, ego_y)) @ city_from_ego_rotation
                    ego_positions = ego_positions.astype(np.float32)
                    samples.append(
                        WindowSample(
                            track_id=track_id,
                            segment_id=segment_id,
                            times=timesteps[left:right] / AV2_SAMPLE_HZ,
                            obs=ego_positions[:obs_len],
                            future=ego_positions[obs_len:],
                        )
                    )

    return samples
