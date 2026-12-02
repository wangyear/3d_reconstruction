from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from space_lidar_relative_navigation.io.open3d_io import import_open3d, write_point_cloud
from space_lidar_relative_navigation.transforms import (
    invert_transform,
    make_transform,
    matrix_to_row,
    transform_points,
)


def _sample_box_surface(size: tuple[float, float, float], count: int, rng: np.random.Generator) -> np.ndarray:
    sx, sy, sz = size
    areas = np.array([sy * sz, sy * sz, sx * sz, sx * sz, sx * sy, sx * sy], dtype=float)
    face_counts = rng.multinomial(count, areas / areas.sum())
    points = []
    for face, n in enumerate(face_counts):
        if n == 0:
            continue
        u = rng.uniform(-0.5, 0.5, n)
        v = rng.uniform(-0.5, 0.5, n)
        if face == 0:
            pts = np.column_stack([np.full(n, sx / 2), u * sy, v * sz])
        elif face == 1:
            pts = np.column_stack([np.full(n, -sx / 2), u * sy, v * sz])
        elif face == 2:
            pts = np.column_stack([u * sx, np.full(n, sy / 2), v * sz])
        elif face == 3:
            pts = np.column_stack([u * sx, np.full(n, -sy / 2), v * sz])
        elif face == 4:
            pts = np.column_stack([u * sx, v * sy, np.full(n, sz / 2)])
        else:
            pts = np.column_stack([u * sx, v * sy, np.full(n, -sz / 2)])
        points.append(pts)
    return np.vstack(points)


def create_spacecraft_model(points: int, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    body = _sample_box_surface((2.2, 1.4, 1.2), int(points * 0.46), rng)

    panel_left = _sample_box_surface((0.08, 2.8, 0.75), int(points * 0.18), rng)
    panel_left[:, 0] -= 1.55
    panel_right = _sample_box_surface((0.08, 2.8, 0.75), int(points * 0.18), rng)
    panel_right[:, 0] += 1.55

    antenna = _sample_box_surface((0.18, 0.18, 1.15), int(points * 0.08), rng)
    antenna[:, 2] += 1.08

    docking = _sample_box_surface((0.62, 0.62, 0.22), int(points * 0.10), rng)
    docking[:, 2] -= 0.72

    return np.vstack([body, panel_left, panel_right, antenna, docking])


def _look_at_target_pose_lidar_from_target(
    lidar_position_target: np.ndarray,
    up_hint: np.ndarray = np.array([0.0, 0.0, 1.0]),
) -> np.ndarray:
    z_axis_target = -lidar_position_target / np.linalg.norm(lidar_position_target)
    x_axis_target = np.cross(up_hint, z_axis_target)
    if np.linalg.norm(x_axis_target) < 1e-8:
        x_axis_target = np.cross(np.array([0.0, 1.0, 0.0]), z_axis_target)
    x_axis_target /= np.linalg.norm(x_axis_target)
    y_axis_target = np.cross(z_axis_target, x_axis_target)
    y_axis_target /= np.linalg.norm(y_axis_target)

    r_target_lidar = np.column_stack([x_axis_target, y_axis_target, z_axis_target])
    r_lidar_target = r_target_lidar.T
    t_lidar_target = -r_lidar_target @ lidar_position_target
    return make_transform(r_lidar_target, t_lidar_target)


def _visible_lidar_points(points_lidar: np.ndarray, max_range: float, fov_deg: float) -> np.ndarray:
    z = points_lidar[:, 2]
    valid_depth = (z > 0.4) & (z < max_range)
    half_fov = math.radians(fov_deg / 2.0)
    horizontal = np.abs(np.arctan2(points_lidar[:, 0], z)) < half_fov
    vertical = np.abs(np.arctan2(points_lidar[:, 1], z)) < half_fov
    return points_lidar[valid_depth & horizontal & vertical]


def generate_demo_dataset(
    output_dir: Path,
    frames: int = 24,
    model_points: int = 16000,
    samples_per_scan: int = 4500,
    radius_m: float = 6.5,
    noise_std_m: float = 0.015,
    fov_deg: float = 72.0,
    seed: int = 7,
) -> dict[str, Path]:
    o3d = import_open3d()
    rng = np.random.default_rng(seed)
    output_dir = Path(output_dir)
    scan_dir = output_dir / "scans"
    scan_dir.mkdir(parents=True, exist_ok=True)

    target_points = create_spacecraft_model(model_points, seed)
    target_cloud = o3d.geometry.PointCloud()
    target_cloud.points = o3d.utility.Vector3dVector(target_points)
    write_point_cloud(output_dir / "target_model_gt.pcd", target_cloud)

    physical_pose_rows = []
    relative_pose_rows = []
    first_t_lidar_target = None
    for frame_id in range(frames):
        theta = 2.0 * math.pi * frame_id / frames
        elevation = 0.35 * math.sin(2.0 * theta)
        lidar_position_target = np.array(
            [
                radius_m * math.cos(theta),
                radius_m * math.sin(theta),
                radius_m * elevation,
            ],
            dtype=float,
        )
        t_lidar_target = _look_at_target_pose_lidar_from_target(lidar_position_target)
        if first_t_lidar_target is None:
            first_t_lidar_target = t_lidar_target
        points_lidar = transform_points(target_points, t_lidar_target)
        visible = _visible_lidar_points(points_lidar, radius_m * 2.2, fov_deg)
        if len(visible) > samples_per_scan:
            visible = visible[rng.choice(len(visible), samples_per_scan, replace=False)]
        noisy = visible + rng.normal(0.0, noise_std_m, visible.shape)

        cloud = o3d.geometry.PointCloud()
        cloud.points = o3d.utility.Vector3dVector(noisy)
        scan_path = scan_dir / f"scan_{frame_id:04d}.pcd"
        write_point_cloud(scan_path, cloud)

        physical_row = {"frame_id": frame_id, "scan_path": str(scan_path)}
        physical_row.update(matrix_to_row(t_lidar_target, "T_L_T"))
        physical_pose_rows.append(physical_row)

        t_lidar_reconstructed_target = t_lidar_target @ invert_transform(first_t_lidar_target)
        relative_row = {"frame_id": frame_id, "scan_path": str(scan_path)}
        relative_row.update(matrix_to_row(t_lidar_reconstructed_target, "T_L_T"))
        relative_pose_rows.append(relative_row)

    ground_truth_path = output_dir / "ground_truth.csv"
    physical_ground_truth_path = output_dir / "ground_truth_physical_target.csv"
    pd.DataFrame(relative_pose_rows).to_csv(ground_truth_path, index=False)
    pd.DataFrame(physical_pose_rows).to_csv(physical_ground_truth_path, index=False)
    return {
        "scan_dir": scan_dir,
        "ground_truth_csv": ground_truth_path,
        "physical_target_ground_truth_csv": physical_ground_truth_path,
        "target_model_gt": output_dir / "target_model_gt.pcd",
    }
