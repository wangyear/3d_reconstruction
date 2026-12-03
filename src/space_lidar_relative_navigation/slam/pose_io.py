from __future__ import annotations

from pathlib import Path

import pandas as pd

from space_lidar_relative_navigation.data_types import ProcessFrame, RegistrationReport
from space_lidar_relative_navigation.transforms import euler_xyz_deg, matrix_to_row


def reports_to_dataframe(reports: list[RegistrationReport]) -> pd.DataFrame:
    rows = []
    for report in reports:
        roll, pitch, yaw = euler_xyz_deg(report.t_lidar_target)
        row = {
            "frame_id": report.frame_id,
            "scan_path": str(report.source_path),
            "timestamp_s": report.timestamp_s,
            "accepted": report.accepted,
            "used_as_keyframe": report.used_as_keyframe,
            "fitness": report.fitness,
            "inlier_rmse": report.inlier_rmse,
            "tx_m": float(report.t_lidar_target[0, 3]),
            "ty_m": float(report.t_lidar_target[1, 3]),
            "tz_m": float(report.t_lidar_target[2, 3]),
            "roll_deg": roll,
            "pitch_deg": pitch,
            "yaw_deg": yaw,
        }
        row.update(matrix_to_row(report.t_lidar_target, "T_L_T"))
        row.update(matrix_to_row(report.t_target_lidar, "T_T_L"))
        rows.append(row)
    return pd.DataFrame(rows)


def save_pose_reports(path: Path, reports: list[RegistrationReport]) -> pd.DataFrame:
    path.parent.mkdir(parents=True, exist_ok=True)
    dataframe = reports_to_dataframe(reports)
    dataframe.to_csv(path, index=False)
    return dataframe


def process_frames_to_dataframe(frames: list[ProcessFrame]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "frame_id": frame.frame_id,
                "raw_points": frame.raw_points,
                "processed_points": frame.processed_points,
                "map_points": frame.map_points,
                "accepted": frame.accepted,
                "used_as_keyframe": frame.used_as_keyframe,
                "fusion_allowed": frame.fusion_allowed,
                "fusion_status": frame.fusion_status,
                "fusion_reason": frame.fusion_reason,
                "fusion_overlap_ratio": frame.fusion_overlap_ratio,
                "fusion_outlier_ratio": frame.fusion_outlier_ratio,
                "fused_points": frame.fused_points,
                "fitness": frame.fitness,
                "inlier_rmse": frame.inlier_rmse,
                "tx_m": frame.tx_m,
                "ty_m": frame.ty_m,
                "tz_m": frame.tz_m,
            }
            for frame in frames
        ]
    )


def save_process_frames(path: Path, frames: list[ProcessFrame]) -> pd.DataFrame:
    path.parent.mkdir(parents=True, exist_ok=True)
    dataframe = process_frames_to_dataframe(frames)
    dataframe.to_csv(path, index=False)
    return dataframe
