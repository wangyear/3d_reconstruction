from __future__ import annotations

from pathlib import Path

import numpy as np

from space_lidar_relative_navigation.config import EvaluationConfig
from space_lidar_relative_navigation.io.open3d_io import import_open3d, read_point_cloud


def evaluate_map_quality(
    reconstructed_map,
    config: EvaluationConfig,
    reference_model_path: Path | None = None,
) -> dict[str, object]:
    """Evaluate reconstructed map quality with or without a reference CAD/model point cloud."""

    cloud = _prepare_cloud(reconstructed_map, config.map_quality_voxel_size)
    points = np.asarray(cloud.points)
    result: dict[str, object] = {
        "mode": "reference_free",
        "map_points": int(len(points)),
        "voxel_size_m": float(config.map_quality_voxel_size),
        "nearest_neighbor": _nearest_neighbor_metrics(cloud, config),
        "local_thickness": _local_thickness_metrics(points, config),
        "axis_aligned_extent_m": _extent_metrics(points),
    }

    reference_path = reference_model_path or config.reference_model_path
    if reference_path:
        reference_path = Path(reference_path)
        if reference_path.exists():
            reference_cloud = _load_reference_model(reference_path, config)
            result["mode"] = "reference_model"
            result["reference_model_path"] = str(reference_path)
            result["reference_model_points"] = int(len(reference_cloud.points))
            result["reference_model_metrics"] = _reference_model_metrics(
                cloud,
                reference_cloud,
                config.map_quality_distance_threshold_m,
            )
        else:
            result["reference_model_path"] = str(reference_path)
            result["reference_model_error"] = "reference model path does not exist"

    return result


def _load_reference_model(path: Path, config: EvaluationConfig):
    suffix = path.suffix.lower()
    point_cloud_suffixes = {".pcd", ".ply", ".xyz", ".xyzn", ".xyzrgb"}
    mesh_suffixes = {".glb", ".gltf", ".obj", ".stl", ".off"}

    if suffix in point_cloud_suffixes:
        return _prepare_cloud(read_point_cloud(path), config.map_quality_voxel_size)
    if suffix not in mesh_suffixes:
        try:
            return _prepare_cloud(read_point_cloud(path), config.map_quality_voxel_size)
        except Exception:
            pass

    o3d = import_open3d()
    mesh = o3d.io.read_triangle_mesh(str(path))
    if mesh.is_empty() or len(mesh.triangles) == 0:
        raise ValueError(f"Reference model is not a readable point cloud or triangle mesh: {path}")
    if not mesh.has_vertex_normals():
        mesh.compute_vertex_normals()
    sample_count = max(1, int(config.reference_model_sample_points))
    reference_cloud = mesh.sample_points_uniformly(number_of_points=sample_count)
    return _prepare_cloud(reference_cloud, config.map_quality_voxel_size)


def _prepare_cloud(point_cloud, voxel_size: float):
    o3d = import_open3d()
    cloud = o3d.geometry.PointCloud(point_cloud)
    if voxel_size > 0:
        cloud = cloud.voxel_down_sample(voxel_size)
    return cloud


def _sample_indices(count: int, max_points: int) -> np.ndarray:
    if max_points <= 0 or count <= max_points:
        return np.arange(count, dtype=int)
    return np.linspace(0, count - 1, max_points, dtype=int)


def _percentile_dict(values: np.ndarray, prefix: str) -> dict[str, float | int]:
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    if len(finite) == 0:
        return {
            f"{prefix}_count": 0,
            f"{prefix}_mean_m": float("nan"),
            f"{prefix}_median_m": float("nan"),
            f"{prefix}_p90_m": float("nan"),
            f"{prefix}_p95_m": float("nan"),
            f"{prefix}_max_m": float("nan"),
        }
    return {
        f"{prefix}_count": int(len(finite)),
        f"{prefix}_mean_m": float(np.mean(finite)),
        f"{prefix}_median_m": float(np.median(finite)),
        f"{prefix}_p90_m": float(np.percentile(finite, 90)),
        f"{prefix}_p95_m": float(np.percentile(finite, 95)),
        f"{prefix}_max_m": float(np.max(finite)),
    }


def _nearest_neighbor_metrics(point_cloud, config: EvaluationConfig) -> dict[str, float | int]:
    points = np.asarray(point_cloud.points)
    if len(points) < 2:
        return {"point_count": int(len(points)), "outlier_ratio": float("nan")}

    o3d = import_open3d()
    tree = o3d.geometry.KDTreeFlann(point_cloud)
    indices = _sample_indices(len(points), config.map_quality_sample_points)
    distances = []
    for point_index in indices:
        count, _, squared_distances = tree.search_knn_vector_3d(points[point_index], 2)
        if count >= 2:
            distances.append(float(np.sqrt(squared_distances[1])))
    distances = np.asarray(distances, dtype=float)
    metrics = _percentile_dict(distances, "nn_distance")
    if len(distances) > 0:
        limit = np.mean(distances) + config.map_quality_outlier_std_ratio * np.std(distances)
        metrics["outlier_threshold_m"] = float(limit)
        metrics["outlier_ratio"] = float(np.mean(distances > limit))
    else:
        metrics["outlier_threshold_m"] = float("nan")
        metrics["outlier_ratio"] = float("nan")
    return metrics


def _local_thickness_metrics(points: np.ndarray, config: EvaluationConfig) -> dict[str, float | int]:
    if len(points) <= config.map_quality_thickness_neighbors:
        return {"thickness_count": 0}

    o3d = import_open3d()
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points)
    tree = o3d.geometry.KDTreeFlann(cloud)
    indices = _sample_indices(len(points), config.map_quality_sample_points)
    thicknesses = []
    neighbor_count = max(4, config.map_quality_thickness_neighbors)
    for point_index in indices:
        count, neighbor_indices, _ = tree.search_knn_vector_3d(points[point_index], neighbor_count)
        if count < 4:
            continue
        local = points[np.asarray(neighbor_indices, dtype=int)]
        centered = local - local.mean(axis=0)
        covariance = centered.T @ centered / max(len(local) - 1, 1)
        eigenvalues = np.linalg.eigvalsh(covariance)
        thicknesses.append(float(np.sqrt(max(eigenvalues[0], 0.0))))
    return _percentile_dict(np.asarray(thicknesses, dtype=float), "thickness")


def _extent_metrics(points: np.ndarray) -> dict[str, float]:
    if len(points) == 0:
        return {"x_m": 0.0, "y_m": 0.0, "z_m": 0.0, "diagonal_m": 0.0}
    extent = np.ptp(points, axis=0)
    return {
        "x_m": float(extent[0]),
        "y_m": float(extent[1]),
        "z_m": float(extent[2]),
        "diagonal_m": float(np.linalg.norm(extent)),
    }


def _reference_model_metrics(reconstruction, reference, threshold_m: float) -> dict[str, float]:
    recon_to_ref = np.asarray(reconstruction.compute_point_cloud_distance(reference), dtype=float)
    ref_to_recon = np.asarray(reference.compute_point_cloud_distance(reconstruction), dtype=float)

    precision = float(np.mean(recon_to_ref <= threshold_m)) if len(recon_to_ref) else float("nan")
    recall = float(np.mean(ref_to_recon <= threshold_m)) if len(ref_to_recon) else float("nan")
    if precision + recall > 0:
        f_score = 2.0 * precision * recall / (precision + recall)
    else:
        f_score = 0.0

    return {
        "distance_threshold_m": float(threshold_m),
        "accuracy_mean_m": float(np.mean(recon_to_ref)) if len(recon_to_ref) else float("nan"),
        "accuracy_median_m": float(np.median(recon_to_ref)) if len(recon_to_ref) else float("nan"),
        "accuracy_p95_m": float(np.percentile(recon_to_ref, 95)) if len(recon_to_ref) else float("nan"),
        "completeness_mean_m": float(np.mean(ref_to_recon)) if len(ref_to_recon) else float("nan"),
        "completeness_median_m": float(np.median(ref_to_recon)) if len(ref_to_recon) else float("nan"),
        "completeness_p95_m": float(np.percentile(ref_to_recon, 95)) if len(ref_to_recon) else float("nan"),
        "chamfer_mean_m": float(0.5 * (np.mean(recon_to_ref) + np.mean(ref_to_recon)))
        if len(recon_to_ref) and len(ref_to_recon)
        else float("nan"),
        "hausdorff_approx_m": float(max(np.max(recon_to_ref), np.max(ref_to_recon)))
        if len(recon_to_ref) and len(ref_to_recon)
        else float("nan"),
        "precision": precision,
        "recall": recall,
        "f_score": float(f_score),
    }
