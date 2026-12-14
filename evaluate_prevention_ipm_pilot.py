"""Compare image-derived and official trajectories on three reviewed PREVENTION cases."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from benchmark_trajectory_models import TransformerResidualPredictor
from compare_prevention_alerts import Case, evaluate_case, read_ego_poses


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs"
PILOT = OUTPUT / "prevention_ipm_pilot"
# Detector IDs were checked by overlaying the official box on the original video.
MATCHES = (
    ("manual_01", "A01_left_entry", 35, 1),
    ("manual_10", "A10_pass", 51, 20),
    ("manual_36", "A36_right_entry", 140, 2),
)


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_xy(rows: list[dict], track_id: int, frame_key: str) -> dict[int, np.ndarray]:
    points = {}
    for row in rows:
        if int(row["track_id"]) != track_id or row.get("ipm_status", "ok") != "ok":
            continue
        frame = int(row[frame_key])
        point = np.array([float(row["x_m"]), float(row["y_m"])])
        if frame in points or not np.isfinite(point).all():
            raise ValueError(f"Invalid or duplicate point for track {track_id} at frame {frame}")
        points[frame] = point
    return points


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, default=PILOT)
    parser.add_argument("--ego-poses", type=Path, default=PILOT / "ego_poses.csv")
    args = parser.parse_args()
    ego_poses, _ = read_ego_poses(args.ego_poses)
    checkpoint_path = OUTPUT / "av2_transformer_residual_p25_3s" / "transformer_residual.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    signature = (checkpoint["obs_len"], checkpoint["pred_len"], checkpoint["sample_hz"], checkpoint["input_size"])
    if signature != (20, 30, 10.0, 4):
        raise ValueError(f"Expected the AV2 2-second observation and 3-second forecast model, got {signature}")
    torch.set_num_threads(1)
    model = TransformerResidualPredictor(obs_len=20, pred_len=30, input_size=4)
    model.load_state_dict(checkpoint["model_state_dict"])

    case_rows = {row["case"]: row for row in read_csv(OUTPUT / "prevention_manual_labels_v2" / "cases.csv")}
    official_rows = read_csv(
        OUTPUT / "prevention_label_comparison" / "prevention_record1_drive1_camera1_trajectories.csv"
    )
    report = []
    comparison = []
    trace = []
    for key, folder, official_id, detector_id in MATCHES:
        row = case_rows[key]
        if int(row["track_id"]) != official_id:
            raise ValueError(f"Official track mismatch for {key}")
        cross = int(row["crossing_frame"]) if row["crossing_frame"] else None
        case = Case(folder, official_id, int(row["start_frame"]), int(row["end_frame"]), cross)
        official = read_xy(official_rows, official_id, "frame")
        ipm = read_xy(read_csv(args.pilot / folder / "ipm_tracks.csv"), detector_id, "frame_idx")
        # Include the actual crossing for the coordinate check. Warning scoring ends just before it.
        last = cross if cross is not None else case.end_frame - 1
        overlap = [frame for frame in range(case.start_frame, last + 1) if frame in official and frame in ipm]
        if not overlap:
            raise ValueError(f"No shared image-derived and official position samples for {key}")
        deltas = np.stack([ipm[frame] - official[frame] for frame in overlap])
        for frame, (error_x, error_y) in zip(overlap, deltas, strict=True):
            comparison.append({
                "case": folder, "frame": frame, "official_track_id": official_id, "detector_track_id": detector_id,
                "official_x_m": official[frame][0], "official_y_m": official[frame][1],
                "ipm_x_m": ipm[frame][0], "ipm_y_m": ipm[frame][1], "delta_x_m": error_x, "delta_y_m": error_y,
            })

        output_row = {
            "case": folder, "official_track_id": official_id, "detector_track_id": detector_id,
            "scoring_start_frame": case.start_frame, "scoring_end_frame_exclusive": case.end_frame,
            "crossing_frame": cross, "paired_position_frames": len(overlap),
            "median_signed_longitudinal_difference_m": round(float(np.median(deltas[:, 0])), 3),
            "median_absolute_longitudinal_difference_m": round(float(np.median(np.abs(deltas[:, 0]))), 3),
            "median_absolute_lateral_difference_m": round(float(np.median(np.abs(deltas[:, 1]))), 3),
            "official_crossing_x_m": round(float(official[cross][0]), 3) if cross in official else None,
            "ipm_crossing_x_m": round(float(ipm[cross][0]), 3) if cross in ipm else None,
        }
        for name, track in (("official", official), ("ipm", ipm)):
            frames, evaluation = evaluate_case(case, track, ego_poses, model, checkpoint)
            alert = evaluation["methods"]["transformer_residual"]
            output_row.update({
                f"{name}_eligible_frames": evaluation["eligible_frames"],
                f"{name}_first_warning_frame": alert["first_warning_frame"],
                f"{name}_lead_s": alert["lead_time_s"],
            })
            trace.extend({
                "case": folder, "input": name, "frame": frame["frame"], "time_s": frame["time_s"],
                "history_status": frame["history_status"], "eligible": frame["eligible"],
                "x_m": frame["x_m"], "y_m": frame["y_m"],
                "model_entry_in_s": frame["transformer_entry_in_s"], "model_warning": frame["transformer_residual"],
            } for frame in frames)
        report.append(output_row)

    write_csv(args.pilot / "case_results.csv", report)
    write_csv(args.pilot / "paired_positions.csv", comparison)
    write_csv(args.pilot / "warning_timeline.csv", trace)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
