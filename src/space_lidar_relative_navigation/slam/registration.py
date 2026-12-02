from __future__ import annotations

from collections.abc import Callable

import numpy as np

from space_lidar_relative_navigation.config import PreprocessConfig, RegistrationConfig
from space_lidar_relative_navigation.io.open3d_io import import_open3d
from space_lidar_relative_navigation.transforms import relative_pose_delta_deg_m


def _estimate_fpfh(point_cloud, voxel_size: float, radius_factor: float):
    o3d = import_open3d()
    radius_normal = max(voxel_size * 2.0, 1e-6)
    radius_feature = max(voxel_size * radius_factor, 1e-6)
    point_cloud.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=radius_normal, max_nn=30)
    )
    return o3d.pipelines.registration.compute_fpfh_feature(
        point_cloud,
        o3d.geometry.KDTreeSearchParamHybrid(radius=radius_feature, max_nn=100),
    )


def coarse_registration(source, target, preprocess: PreprocessConfig, registration: RegistrationConfig):
    o3d = import_open3d()
    source_feature = _estimate_fpfh(source, preprocess.voxel_size, registration.fpfh_radius_factor)
    target_feature = _estimate_fpfh(target, preprocess.voxel_size, registration.fpfh_radius_factor)
    distance = max(preprocess.voxel_size * registration.ransac_distance_factor, 1e-6)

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


def _make_icp_estimator(target, registration: RegistrationConfig):
    o3d = import_open3d()
    if registration.icp_method == "point_to_plane" and target.has_normals():
        return o3d.pipelines.registration.TransformationEstimationPointToPlane()
    elif registration.icp_method in {"point_to_point", "point_to_plane"}:
        return o3d.pipelines.registration.TransformationEstimationPointToPoint()
    raise ValueError("registration.icp_method must be 'point_to_plane' or 'point_to_point'.")


def _run_icp(source, target, initial_transform: np.ndarray, registration: RegistrationConfig, max_iteration: int):
    o3d = import_open3d()
    estimator = _make_icp_estimator(target, registration)

    criteria = o3d.pipelines.registration.ICPConvergenceCriteria(
        max_iteration=max_iteration
    )
    return o3d.pipelines.registration.registration_icp(
        source,
        target,
        registration.max_correspondence_distance,
        initial_transform,
        estimator,
        criteria,
    )


def refine_icp(source, target, initial_transform: np.ndarray, registration: RegistrationConfig):
    return _run_icp(source, target, initial_transform, registration, registration.max_iteration)


def refine_icp_with_trace(
    source,
    target,
    initial_transform: np.ndarray,
    registration: RegistrationConfig,
    trace_steps: int = 12,
    trace_callback: Callable[[np.ndarray, dict[str, float]], None] | None = None,
):
    max_iteration = max(1, registration.max_iteration)
    block_iterations = max(1, int(np.ceil(max_iteration / max(1, trace_steps))))
    current_transform = np.asarray(initial_transform, dtype=float)
    trace = []
    result = None
    completed_iterations = 0

    while completed_iterations < max_iteration:
        step_iterations = min(block_iterations, max_iteration - completed_iterations)
        result = _run_icp(source, target, current_transform, registration, step_iterations)
        current_transform = np.asarray(result.transformation, dtype=float)
        completed_iterations += step_iterations
        trace.append(
            {
                "iteration": completed_iterations,
                "fitness": float(result.fitness),
                "inlier_rmse": float(result.inlier_rmse),
                "tx_m": float(current_transform[0, 3]),
                "ty_m": float(current_transform[1, 3]),
                "tz_m": float(current_transform[2, 3]),
            }
        )
        if trace_callback is not None:
            trace_callback(current_transform, trace[-1])

    if result is None:
        result = _run_icp(source, target, current_transform, registration, 1)
    return result, trace


def register_scan_to_map(
    source_lidar_cloud,
    target_map_cloud,
    initial_t_target_lidar: np.ndarray,
    preprocess: PreprocessConfig,
    registration: RegistrationConfig,
):
    initial = np.asarray(initial_t_target_lidar, dtype=float)
    result, _, _, _, _ = _run_registration_candidates(
        source_lidar_cloud,
        target_map_cloud,
        initial,
        preprocess,
        registration,
    )
    return result


def register_scan_to_map_with_trace(
    source_lidar_cloud,
    target_map_cloud,
    initial_t_target_lidar: np.ndarray,
    preprocess: PreprocessConfig,
    registration: RegistrationConfig,
    trace_callback: Callable[[np.ndarray, dict[str, float]], None] | None = None,
):
    initial = np.asarray(initial_t_target_lidar, dtype=float)
    result, trace, stage, coarse_fitness, coarse_rmse = _run_registration_candidates(
        source_lidar_cloud,
        target_map_cloud,
        initial,
        preprocess,
        registration,
        trace_callback=trace_callback,
    )
    for row in trace:
        row["stage"] = stage
        row["coarse_fitness"] = coarse_fitness
        row["coarse_rmse"] = coarse_rmse
    return result, trace


def _run_registration_candidates(
    source_lidar_cloud,
    target_map_cloud,
    initial_t_target_lidar: np.ndarray,
    preprocess: PreprocessConfig,
    registration: RegistrationConfig,
    trace_callback: Callable[[np.ndarray, dict[str, float]], None] | None = None,
):
    candidates = []
    motion_result, motion_trace = refine_icp_with_trace(
        source_lidar_cloud,
        target_map_cloud,
        initial_t_target_lidar,
        registration,
        trace_callback=trace_callback,
    )
    candidates.append(
        {
            "stage": "motion_prior_icp",
            "result": motion_result,
            "trace": motion_trace,
            "coarse_fitness": None,
            "coarse_rmse": None,
        }
    )

    if registration.use_coarse_fpfh:
        coarse = coarse_registration(source_lidar_cloud, target_map_cloud, preprocess, registration)
        coarse_fitness = float(coarse.fitness)
        coarse_rmse = float(coarse.inlier_rmse)
        if coarse.fitness > 0:
            fpfh_result, fpfh_trace = refine_icp_with_trace(
                source_lidar_cloud,
                target_map_cloud,
                coarse.transformation,
                registration,
            )
            candidates.append(
                {
                    "stage": "fpfh_ransac_icp",
                    "result": fpfh_result,
                    "trace": fpfh_trace,
                    "coarse_fitness": coarse_fitness,
                    "coarse_rmse": coarse_rmse,
                }
            )

    selected = max(candidates, key=lambda candidate: _candidate_score(candidate, initial_t_target_lidar, registration))
    return (
        selected["result"],
        selected["trace"],
        selected["stage"],
        selected["coarse_fitness"],
        selected["coarse_rmse"],
    )


def _candidate_score(candidate: dict, prior_transform: np.ndarray, registration: RegistrationConfig) -> float:
    result = candidate["result"]
    score = float(result.fitness) - float(result.inlier_rmse) / max(registration.max_correspondence_distance, 1e-6)
    if registration.prefer_motion_prior:
        translation_step, rotation_step = relative_pose_delta_deg_m(np.asarray(result.transformation), prior_transform)
        if translation_step > registration.max_translation_step_m:
            score -= 10.0 + translation_step
        if rotation_step > registration.max_rotation_step_deg:
            score -= 10.0 + rotation_step / 10.0
        score -= 0.05 * translation_step + 0.002 * rotation_step
    return score


def is_registration_accepted(
    result,
    registration: RegistrationConfig,
    prior_transform: np.ndarray | None = None,
) -> bool:
    quality_ok = bool(result.fitness >= registration.min_fitness and result.inlier_rmse <= registration.max_rmse)
    if not quality_ok or prior_transform is None:
        return quality_ok

    translation_step, rotation_step = relative_pose_delta_deg_m(
        np.asarray(result.transformation),
        np.asarray(prior_transform),
    )
    return bool(
        translation_step <= registration.max_translation_step_m
        and rotation_step <= registration.max_rotation_step_deg
    )
