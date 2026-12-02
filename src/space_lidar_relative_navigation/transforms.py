from __future__ import annotations

import math

import numpy as np
from scipy.spatial.transform import Rotation


def make_transform(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    transform = np.eye(4, dtype=float)
    transform[:3, :3] = np.asarray(rotation, dtype=float).reshape(3, 3)
    transform[:3, 3] = np.asarray(translation, dtype=float).reshape(3)
    return transform


def ensure_se3(transform: np.ndarray, name: str = "transform") -> np.ndarray:
    value = np.asarray(transform, dtype=float)
    if value.shape != (4, 4):
        raise ValueError(f"{name} must be a 4x4 matrix, got {value.shape}.")
    if not np.allclose(value[3], np.array([0.0, 0.0, 0.0, 1.0]), atol=1e-8):
        raise ValueError(f"{name} must have homogeneous last row [0, 0, 0, 1].")
    return value


def invert_transform(transform: np.ndarray) -> np.ndarray:
    transform = ensure_se3(transform)
    inverse = np.eye(4, dtype=float)
    rotation = transform[:3, :3]
    translation = transform[:3, 3]
    inverse[:3, :3] = rotation.T
    inverse[:3, 3] = -rotation.T @ translation
    return inverse


def transform_points(points: np.ndarray, transform: np.ndarray) -> np.ndarray:
    transform = ensure_se3(transform)
    points = np.asarray(points, dtype=float)
    return (transform[:3, :3] @ points.T).T + transform[:3, 3]


def rotation_angle_deg(rotation: np.ndarray) -> float:
    return math.degrees(Rotation.from_matrix(rotation).magnitude())


def relative_pose_delta_deg_m(current: np.ndarray, previous: np.ndarray) -> tuple[float, float]:
    current = ensure_se3(current, "current")
    previous = ensure_se3(previous, "previous")
    delta = invert_transform(previous) @ current
    translation_m = float(np.linalg.norm(delta[:3, 3]))
    rotation_deg = rotation_angle_deg(delta[:3, :3])
    return translation_m, rotation_deg


def matrix_to_row(transform: np.ndarray, prefix: str) -> dict[str, float]:
    transform = ensure_se3(transform)
    row: dict[str, float] = {}
    for r in range(4):
        for c in range(4):
            row[f"{prefix}_{r}{c}"] = float(transform[r, c])
    return row


def row_to_matrix(row: dict[str, float], prefix: str) -> np.ndarray:
    return np.array([[row[f"{prefix}_{r}{c}"] for c in range(4)] for r in range(4)], dtype=float)


def euler_xyz_deg(transform: np.ndarray) -> tuple[float, float, float]:
    transform = ensure_se3(transform)
    return tuple(Rotation.from_matrix(transform[:3, :3]).as_euler("xyz", degrees=True))

