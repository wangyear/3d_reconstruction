from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(slots=True)
class ScanRecord:
    frame_id: int
    path: Path


@dataclass(slots=True)
class PointCloudFrame:
    frame_id: int
    cloud: object
    source_id: str
    timestamp_s: float | None = None
    point_time_offsets_s: np.ndarray | None = None
    imu_samples: tuple["ImuSample", ...] = ()
    imu_covered: bool = False


@dataclass(frozen=True, slots=True)
class ImuSample:
    """An IMU measurement expressed at one sensor timestamp."""

    timestamp_s: float
    angular_velocity_rps: np.ndarray
    linear_acceleration_mps2: np.ndarray


@dataclass(slots=True)
class RegistrationReport:
    frame_id: int
    source_path: Path | str
    t_target_lidar: np.ndarray
    t_lidar_target: np.ndarray
    fitness: float
    inlier_rmse: float
    accepted: bool
    used_as_keyframe: bool
    timestamp_s: float | None = None


@dataclass(slots=True)
class ProcessFrame:
    frame_id: int
    raw_points: int
    processed_points: int
    map_points: int
    accepted: bool
    used_as_keyframe: bool
    fitness: float
    inlier_rmse: float
    tx_m: float
    ty_m: float
    tz_m: float
    fusion_allowed: bool = True
    fusion_status: str = "fused"
    fusion_reason: str = ""
    fusion_overlap_ratio: float | None = None
    fusion_outlier_ratio: float | None = None
    fused_points: int | None = None
