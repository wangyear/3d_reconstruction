from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from space_lidar_relative_navigation.config import EvaluationConfig
from space_lidar_relative_navigation.io.open3d_io import import_open3d, read_point_cloud, write_point_cloud
from space_lidar_relative_navigation.slam.map_quality import _load_reference_model, _reference_model_metrics
from space_lidar_relative_navigation.transforms import matrix_to_row


def align_reference_model_to_map(
    map_path: Path,
    reference_model_path: Path,
    output_dir: Path,
    config: EvaluationConfig,
    voxel_size: float | None = None,
    visualize: bool = False,
) -> dict[str, object]:
    o3d = import_open3d()
    output_dir.mkdir(parents=True, exist_ok=True)

    map_cloud = read_point_cloud(map_path)
    reference_cloud = _load_reference_model(reference_model_path, config)
    align_voxel = float(voxel_size if voxel_size is not None else max(config.map_quality_voxel_size, 1e-6))

    map_down = _preprocess_for_alignment(map_cloud, align_voxel)
    reference_down = _preprocess_for_alignment(reference_cloud, align_voxel)

    initial = _global_registration(reference_down, map_down, align_voxel)
    refined = _refine_icp(reference_down, map_down, initial.transformation, align_voxel)

    transform_reference_to_map = np.asarray(refined.transformation, dtype=float)
    aligned_reference = o3d.geometry.PointCloud(reference_cloud)
    aligned_reference.transform(transform_reference_to_map)

    aligned_reference_path = output_dir / 'aligned_reference_model.pcd'
    transform_path = output_dir / 'reference_to_map_transform.json'
    overlay_path = output_dir / 'reference_overlay.ply'

    write_point_cloud(aligned_reference_path, aligned_reference)
    overlay = _make_overlay_cloud(map_cloud, aligned_reference)
    write_point_cloud(overlay_path, overlay)

    metrics = _reference_model_metrics(
        _prepare_quality_cloud(map_cloud, config.map_quality_voxel_size),
        _prepare_quality_cloud(aligned_reference, config.map_quality_voxel_size),
        config.map_quality_distance_threshold_m,
    )

    result: dict[str, object] = {
        'map_path': str(map_path),
        'reference_model_path': str(reference_model_path),
        'aligned_reference_model_pcd': str(aligned_reference_path),
        'overlay_ply': str(overlay_path),
        'transform_json': str(transform_path),
        'alignment_voxel_size_m': align_voxel,
        'global_registration_fitness': float(initial.fitness),
        'global_registration_rmse_m': float(initial.inlier_rmse),
        'icp_fitness': float(refined.fitness),
        'icp_rmse_m': float(refined.inlier_rmse),
        'reference_model_metrics_after_alignment': metrics,
    }
    result.update(matrix_to_row(transform_reference_to_map, 'T_map_ref'))
    transform_path.write_text(json.dumps(result, indent=2), encoding='utf-8')

    if visualize:
        _visualize_alignment(map_cloud, aligned_reference)

    return result


def _preprocess_for_alignment(point_cloud, voxel_size: float):
    o3d = import_open3d()
    cloud = o3d.geometry.PointCloud(point_cloud)
    if voxel_size > 0:
        cloud = cloud.voxel_down_sample(voxel_size)
    radius_normal = max(voxel_size * 2.0, 1e-6)
    cloud.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=radius_normal, max_nn=30)
    )
    return cloud


def _compute_fpfh(point_cloud, voxel_size: float):
    o3d = import_open3d()
    radius_feature = max(voxel_size * 5.0, 1e-6)
    return o3d.pipelines.registration.compute_fpfh_feature(
        point_cloud,
        o3d.geometry.KDTreeSearchParamHybrid(radius=radius_feature, max_nn=100),
    )


def _global_registration(source, target, voxel_size: float):
    o3d = import_open3d()
    source_feature = _compute_fpfh(source, voxel_size)
    target_feature = _compute_fpfh(target, voxel_size)
    distance = max(voxel_size * 2.0, 1e-6)
    return o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
        source,
        target,
        source_feature,
        target_feature,
        True,
        distance,
        o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
        3,
        [
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(distance),
        ],
        o3d.pipelines.registration.RANSACConvergenceCriteria(100000, 0.999),
    )


def _refine_icp(source, target, initial_transform: np.ndarray, voxel_size: float):
    o3d = import_open3d()
    distance = max(voxel_size * 1.5, 1e-6)
    estimator = (
        o3d.pipelines.registration.TransformationEstimationPointToPlane()
        if target.has_normals()
        else o3d.pipelines.registration.TransformationEstimationPointToPoint()
    )
    return o3d.pipelines.registration.registration_icp(
        source,
        target,
        distance,
        initial_transform,
        estimator,
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=120),
    )


def _prepare_quality_cloud(point_cloud, voxel_size: float):
    o3d = import_open3d()
    cloud = o3d.geometry.PointCloud(point_cloud)
    if voxel_size > 0:
        cloud = cloud.voxel_down_sample(voxel_size)
    return cloud


def _make_overlay_cloud(map_cloud, aligned_reference):
    o3d = import_open3d()
    map_part = o3d.geometry.PointCloud(map_cloud)
    ref_part = o3d.geometry.PointCloud(aligned_reference)
    map_part.paint_uniform_color([0.55, 0.58, 0.62])
    ref_part.paint_uniform_color([1.0, 0.72, 0.10])
    return map_part + ref_part


def _visualize_alignment(map_cloud, aligned_reference) -> None:
    o3d = import_open3d()
    map_part = o3d.geometry.PointCloud(map_cloud)
    ref_part = o3d.geometry.PointCloud(aligned_reference)
    map_part.paint_uniform_color([0.55, 0.58, 0.62])
    ref_part.paint_uniform_color([1.0, 0.72, 0.10])
    frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.5)
    o3d.visualization.draw_geometries(
        [map_part, ref_part, frame],
        window_name='Reference model aligned to reconstructed map',
        width=1280,
        height=760,
    )
