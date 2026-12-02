from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from space_lidar_relative_navigation.transforms import invert_transform


def _suffixed_matrix(row: dict[str, float], base_prefix: str, suffix: str) -> np.ndarray:
    return np.array(
        [[row[f"{base_prefix}_{r}{c}{suffix}"] for c in range(4)] for r in range(4)],
        dtype=float,
    )


def _canonicalize_pose_matrix_columns(dataframe: pd.DataFrame) -> pd.DataFrame:
    canonical = dataframe.copy()
    expected_columns = [f"T_L_T_{r}{c}" for r in range(4) for c in range(4)]
    if all(column in canonical.columns for column in expected_columns):
        return canonical

    compact_columns = [f"m{r}{c}" for r in range(4) for c in range(4)]
    if all(column in canonical.columns for column in compact_columns):
        for r in range(4):
            for c in range(4):
                canonical[f"T_L_T_{r}{c}"] = canonical[f"m{r}{c}"]
        return canonical

    missing = [column for column in expected_columns if column not in canonical.columns]
    raise KeyError(
        "Pose CSV must contain either T_L_T_00..T_L_T_33 or m00..m33 matrix columns. "
        f"Missing canonical columns: {missing[:4]}"
    )


def _average_alignment_transform(estimated_transforms: list[np.ndarray], truth_transforms: list[np.ndarray]) -> np.ndarray:
    corrections = [invert_transform(est) @ truth for est, truth in zip(estimated_transforms, truth_transforms)]
    rotations = Rotation.from_matrix([correction[:3, :3] for correction in corrections])
    alignment = np.eye(4, dtype=float)
    alignment[:3, :3] = rotations.mean().as_matrix()
    alignment[:3, 3] = np.mean([correction[:3, 3] for correction in corrections], axis=0)
    return alignment


def evaluate_against_ground_truth(
    estimated_csv: Path,
    ground_truth_csv: Path,
    align_estimated_map_frame: bool = True,
) -> dict[str, float]:
    estimated = pd.read_csv(estimated_csv)
    truth = pd.read_csv(ground_truth_csv)
    return evaluate_pose_dataframes(estimated, truth, align_estimated_map_frame)


def evaluate_pose_dataframes(
    estimated: pd.DataFrame,
    truth: pd.DataFrame,
    align_estimated_map_frame: bool = True,
) -> dict[str, float]:
    error_dataframe = pose_errors_dataframe(estimated, truth, align_estimated_map_frame)
    translation_errors = error_dataframe["translation_error_m"].to_numpy(dtype=float)
    rotation_errors = error_dataframe["rotation_error_deg"].to_numpy(dtype=float)

    return {
        "frames": int(len(error_dataframe)),
        "aligned_estimated_map_frame": bool(align_estimated_map_frame),
        "translation_rmse_m": float(np.sqrt(np.mean(np.square(translation_errors)))),
        "translation_mean_m": float(np.mean(translation_errors)),
        "rotation_rmse_deg": float(np.sqrt(np.mean(np.square(rotation_errors)))),
        "rotation_mean_deg": float(np.mean(rotation_errors)),
    }


def pose_errors_from_csv(
    estimated_csv: Path,
    ground_truth_csv: Path,
    align_estimated_map_frame: bool = True,
) -> pd.DataFrame:
    estimated = pd.read_csv(estimated_csv)
    truth = pd.read_csv(ground_truth_csv)
    return pose_errors_dataframe(estimated, truth, align_estimated_map_frame)


def pose_errors_dataframe(
    estimated: pd.DataFrame,
    truth: pd.DataFrame,
    align_estimated_map_frame: bool = True,
) -> pd.DataFrame:
    estimated = _canonicalize_pose_matrix_columns(estimated)
    truth = _canonicalize_pose_matrix_columns(truth)
    merged = estimated.merge(truth, on="frame_id", suffixes=("_est", "_gt"))
    if merged.empty:
        raise ValueError("No overlapping frame_id values between estimates and ground truth.")

    estimated_transforms = []
    truth_transforms = []
    for _, row in merged.iterrows():
        values = row.to_dict()
        estimated_transforms.append(_suffixed_matrix(values, "T_L_T", "_est"))
        truth_transforms.append(_suffixed_matrix(values, "T_L_T", "_gt"))

    alignment = np.eye(4, dtype=float)
    if align_estimated_map_frame:
        alignment = _average_alignment_transform(estimated_transforms, truth_transforms)

    rows = []
    for row_index, (est, gt) in enumerate(zip(estimated_transforms, truth_transforms)):
        aligned_est = est @ alignment
        delta = invert_transform(gt) @ aligned_est
        translation_error = float(np.linalg.norm(delta[:3, 3]))
        rotation_error = float(np.degrees(Rotation.from_matrix(delta[:3, :3]).magnitude()))
        merged_row = merged.iloc[row_index]
        rows.append(
            {
                "frame_id": int(merged_row["frame_id"]),
                "translation_error_m": translation_error,
                "rotation_error_deg": rotation_error,
                "tx_est_m": float(aligned_est[0, 3]),
                "ty_est_m": float(aligned_est[1, 3]),
                "tz_est_m": float(aligned_est[2, 3]),
                "tx_gt_m": float(gt[0, 3]),
                "ty_gt_m": float(gt[1, 3]),
                "tz_gt_m": float(gt[2, 3]),
                "accepted": bool(merged_row["accepted"]) if "accepted" in merged_row else True,
                "fitness": float(merged_row["fitness"]) if "fitness" in merged_row else np.nan,
                "inlier_rmse": float(merged_row["inlier_rmse"]) if "inlier_rmse" in merged_row else np.nan,
            }
        )
    return pd.DataFrame(rows)
