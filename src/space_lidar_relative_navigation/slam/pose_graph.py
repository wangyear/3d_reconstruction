from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from space_lidar_relative_navigation.config import BackendConfig
from space_lidar_relative_navigation.io.open3d_io import import_open3d
from space_lidar_relative_navigation.slam.mapping import Keyframe
from space_lidar_relative_navigation.transforms import invert_transform


@dataclass(slots=True)
class PoseGraphOptimizationResult:
    optimized_t_target_lidar: list[np.ndarray]
    odometry_edges: int
    loop_edges: int
    loop_candidates: int


def optimize_keyframe_pose_graph(
    keyframes: list[Keyframe],
    config: BackendConfig,
    progress_callback: Callable[[str, dict], None] | None = None,
) -> PoseGraphOptimizationResult:
    if not config.enable_pose_graph_optimization or len(keyframes) < 3:
        _emit(progress_callback, "skipped", {"keyframes": len(keyframes)})
        return PoseGraphOptimizationResult(
            optimized_t_target_lidar=[keyframe.t_target_lidar for keyframe in keyframes],
            odometry_edges=0,
            loop_edges=0,
            loop_candidates=0,
        )

    _emit(progress_callback, "started", {"keyframes": len(keyframes)})
    o3d = import_open3d()
    pose_graph = o3d.pipelines.registration.PoseGraph()
    for keyframe in keyframes:
        pose_graph.nodes.append(o3d.pipelines.registration.PoseGraphNode(keyframe.t_target_lidar))

    odometry_edges = 0
    for source_id in range(len(keyframes) - 1):
        target_id = source_id + 1
        transform_source_to_target = _relative_keyframe_transform(keyframes[source_id], keyframes[target_id])
        information = _information_matrix(
            keyframes[source_id],
            keyframes[target_id],
            transform_source_to_target,
            config.loop_registration_distance_m,
        )
        pose_graph.edges.append(
            o3d.pipelines.registration.PoseGraphEdge(
                source_id,
                target_id,
                transform_source_to_target,
                information,
                uncertain=False,
            )
        )
        odometry_edges += 1

    loop_candidates = 0
    loop_edges = 0
    for source_id, target_id in _loop_candidates(keyframes, config):
        loop_candidates += 1
        _emit(progress_callback, "loop_candidate", {"source_id": source_id, "target_id": target_id})
        if loop_edges >= config.loop_max_edges:
            break
        initial = _relative_keyframe_transform(keyframes[source_id], keyframes[target_id])
        result = _register_keyframes(keyframes[source_id], keyframes[target_id], initial, config)
        if result.fitness < config.loop_min_fitness or result.inlier_rmse > config.loop_max_rmse:
            _emit(
                progress_callback,
                "loop_rejected",
                {
                    "source_id": source_id,
                    "target_id": target_id,
                    "fitness": float(result.fitness),
                    "rmse": float(result.inlier_rmse),
                },
            )
            continue
        information = _information_matrix(
            keyframes[source_id],
            keyframes[target_id],
            result.transformation,
            config.loop_registration_distance_m,
        )
        pose_graph.edges.append(
            o3d.pipelines.registration.PoseGraphEdge(
                source_id,
                target_id,
                result.transformation,
                information,
                uncertain=True,
            )
        )
        loop_edges += 1
        _emit(
            progress_callback,
            "loop_accepted",
            {
                "source_id": source_id,
                "target_id": target_id,
                "fitness": float(result.fitness),
                "rmse": float(result.inlier_rmse),
            },
        )

    if loop_edges > 0:
        _emit(progress_callback, "optimizing", {"loop_edges": loop_edges, "odometry_edges": odometry_edges})
        criteria = o3d.pipelines.registration.GlobalOptimizationConvergenceCriteria()
        criteria.max_iteration = config.max_iteration
        option = o3d.pipelines.registration.GlobalOptimizationOption(
            max_correspondence_distance=config.loop_registration_distance_m,
            edge_prune_threshold=0.25,
            preference_loop_closure=config.preference_loop_closure,
            reference_node=0,
        )
        o3d.pipelines.registration.global_optimization(
            pose_graph,
            o3d.pipelines.registration.GlobalOptimizationLevenbergMarquardt(),
            criteria,
            option,
        )
        _emit(progress_callback, "optimized", {"loop_edges": loop_edges, "odometry_edges": odometry_edges})
    else:
        _emit(progress_callback, "no_loops", {"loop_candidates": loop_candidates})

    return PoseGraphOptimizationResult(
        optimized_t_target_lidar=[np.asarray(node.pose, dtype=float) for node in pose_graph.nodes],
        odometry_edges=odometry_edges,
        loop_edges=loop_edges,
        loop_candidates=loop_candidates,
    )


def _emit(callback: Callable[[str, dict], None] | None, event: str, payload: dict) -> None:
    if callback is not None:
        callback(event, payload)


def _relative_keyframe_transform(source: Keyframe, target: Keyframe) -> np.ndarray:
    return invert_transform(target.t_target_lidar) @ source.t_target_lidar


def _loop_candidates(keyframes: list[Keyframe], config: BackendConfig) -> list[tuple[int, int]]:
    candidates = []
    positions = np.array([keyframe.t_target_lidar[:3, 3] for keyframe in keyframes], dtype=float)
    for source_id in range(len(keyframes)):
        max_target = source_id - config.loop_min_keyframe_separation
        if max_target < 0:
            continue
        distances = np.linalg.norm(positions[: max_target + 1] - positions[source_id], axis=1)
        for target_id in np.where(distances <= config.loop_search_distance_m)[0]:
            candidates.append((source_id, int(target_id)))
    candidates.sort(key=lambda pair: abs(pair[0] - pair[1]), reverse=True)
    return candidates


def _register_keyframes(source: Keyframe, target: Keyframe, initial_transform: np.ndarray, config: BackendConfig):
    o3d = import_open3d()
    estimator = (
        o3d.pipelines.registration.TransformationEstimationPointToPlane()
        if target.cloud_lidar.has_normals()
        else o3d.pipelines.registration.TransformationEstimationPointToPoint()
    )
    criteria = o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=40)
    return o3d.pipelines.registration.registration_icp(
        source.cloud_lidar,
        target.cloud_lidar,
        config.loop_registration_distance_m,
        initial_transform,
        estimator,
        criteria,
    )


def _information_matrix(source: Keyframe, target: Keyframe, transform: np.ndarray, distance: float) -> np.ndarray:
    o3d = import_open3d()
    try:
        return o3d.pipelines.registration.get_information_matrix_from_point_clouds(
            source.cloud_lidar,
            target.cloud_lidar,
            distance,
            transform,
        )
    except RuntimeError:
        return np.eye(6, dtype=float)
