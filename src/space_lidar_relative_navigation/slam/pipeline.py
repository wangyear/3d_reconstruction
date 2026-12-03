from __future__ import annotations

import json
import os
from pathlib import Path
import webbrowser

import numpy as np
import pandas as pd
from tqdm import tqdm

from space_lidar_relative_navigation.config import AppConfig
from space_lidar_relative_navigation.data_types import ProcessFrame, RegistrationReport
from space_lidar_relative_navigation.io.open3d_io import (
    import_open3d,
    write_point_cloud,
)
from space_lidar_relative_navigation.io.scan_source import (
    ScanSource,
    close_scan_source,
    create_scan_source,
    iter_scan_source,
    scan_source_stats,
    scan_source_total,
)
from space_lidar_relative_navigation.slam.evaluation import evaluate_against_ground_truth
from space_lidar_relative_navigation.slam.map_quality import evaluate_map_quality
from space_lidar_relative_navigation.slam.mapping import IncrementalTargetMap
from space_lidar_relative_navigation.slam.pose_graph import optimize_keyframe_pose_graph
from space_lidar_relative_navigation.slam.pose_io import save_pose_reports, save_process_frames
from space_lidar_relative_navigation.slam.preprocessing import copy_transformed, preprocess_point_cloud
from space_lidar_relative_navigation.slam.registration import (
    is_registration_accepted,
    register_scan_to_map_with_trace,
)
from space_lidar_relative_navigation.transforms import (
    euler_xyz_deg,
    invert_transform,
    matrix_to_row,
    relative_pose_delta_deg_m,
)
from space_lidar_relative_navigation.visualization import (
    LiveMappingVisualizer,
    save_mapping_process_html,
    save_registration_quality_plot,
    save_trajectory_plot,
)


def _open_process_visualization(path: Path) -> bool:
    resolved = path.resolve()
    try:
        os.startfile(resolved)  # type: ignore[attr-defined]
        return True
    except (AttributeError, OSError):
        return webbrowser.open(resolved.as_uri())


def _registration_rejection_reason(result, config: AppConfig, t_target_lidar: np.ndarray, prior: np.ndarray) -> str:
    reasons = []
    if result.fitness < config.registration.min_fitness:
        reasons.append(f"fitness {result.fitness:.3f} < {config.registration.min_fitness:.3f}")
    if result.inlier_rmse > config.registration.max_rmse:
        reasons.append(f"rmse {result.inlier_rmse:.3f} > {config.registration.max_rmse:.3f}")
    translation_step, rotation_step = relative_pose_delta_deg_m(t_target_lidar, prior)
    if translation_step > config.registration.max_translation_step_m:
        reasons.append(
            f"translation step {translation_step:.3f}m > {config.registration.max_translation_step_m:.3f}m"
        )
    if rotation_step > config.registration.max_rotation_step_deg:
        reasons.append(f"rotation step {rotation_step:.2f}deg > {config.registration.max_rotation_step_deg:.2f}deg")
    return "; ".join(reasons) if reasons else "registration rejected by quality gate"


def _fusion_gate(result, config: AppConfig, t_target_lidar: np.ndarray, prior: np.ndarray) -> tuple[bool, str]:
    reasons = []
    if result.fitness < config.mapping.min_fusion_fitness:
        reasons.append(f"fitness {result.fitness:.3f} < {config.mapping.min_fusion_fitness:.3f}")
    if result.inlier_rmse > config.mapping.max_fusion_rmse:
        reasons.append(f"rmse {result.inlier_rmse:.3f} > {config.mapping.max_fusion_rmse:.3f}")
    translation_step, rotation_step = relative_pose_delta_deg_m(t_target_lidar, prior)
    if translation_step > config.mapping.max_fusion_translation_step_m:
        reasons.append(
            f"translation step {translation_step:.3f}m > {config.mapping.max_fusion_translation_step_m:.3f}m"
        )
    if rotation_step > config.mapping.max_fusion_rotation_step_deg:
        reasons.append(f"rotation step {rotation_step:.2f}deg > {config.mapping.max_fusion_rotation_step_deg:.2f}deg")
    return (len(reasons) == 0, "; ".join(reasons))


def _filter_fusion_cloud_by_map_consistency(
    scan_lidar_cloud,
    t_target_lidar: np.ndarray,
    map_cloud,
    config: AppConfig,
    keyframe_count: int,
):
    stats = {
        "allowed": True,
        "reason": "consistency check not active",
        "overlap_ratio": None,
        "outlier_ratio": None,
        "fused_points": len(scan_lidar_cloud.points),
    }
    mapping = config.mapping
    if (
        not mapping.enable_fusion_consistency_check
        or keyframe_count < mapping.fusion_consistency_min_keyframes
        or len(map_cloud.points) == 0
        or len(scan_lidar_cloud.points) == 0
    ):
        return scan_lidar_cloud, stats

    o3d = import_open3d()
    aligned_scan = copy_transformed(scan_lidar_cloud, t_target_lidar)
    aligned_points = np.asarray(aligned_scan.points)
    kdtree = o3d.geometry.KDTreeFlann(map_cloud)
    threshold = max(mapping.fusion_overlap_distance_m, 1e-6)
    threshold_sq = threshold * threshold
    consistent_indices: list[int] = []

    for point_index, point in enumerate(aligned_points):
        count, _, squared_distances = kdtree.search_knn_vector_3d(point, 1)
        if count > 0 and squared_distances[0] <= threshold_sq:
            consistent_indices.append(point_index)

    total_points = len(aligned_points)
    overlap_ratio = len(consistent_indices) / max(total_points, 1)
    outlier_ratio = 1.0 - overlap_ratio
    stats["overlap_ratio"] = overlap_ratio
    stats["outlier_ratio"] = outlier_ratio
    stats["fused_points"] = len(consistent_indices) if mapping.filter_fusion_outliers else total_points

    if overlap_ratio < mapping.min_fusion_overlap_ratio:
        stats["allowed"] = False
        stats["reason"] = (
            f"map overlap {overlap_ratio:.3f} < {mapping.min_fusion_overlap_ratio:.3f} "
            f"within {threshold:.3f}m"
        )
        stats["fused_points"] = 0
        return scan_lidar_cloud, stats

    if not mapping.filter_fusion_outliers:
        stats["reason"] = (
            f"map overlap {overlap_ratio:.3f}; outlier filtering disabled"
        )
        return scan_lidar_cloud, stats

    if len(consistent_indices) < mapping.min_filtered_fusion_points:
        stats["allowed"] = False
        stats["reason"] = (
            f"filtered points {len(consistent_indices)} < {mapping.min_filtered_fusion_points}"
        )
        stats["fused_points"] = 0
        return scan_lidar_cloud, stats

    filtered_cloud = scan_lidar_cloud.select_by_index(consistent_indices)
    stats["reason"] = (
        f"kept {len(consistent_indices)}/{total_points} points near map "
        f"(overlap={overlap_ratio:.3f}, outliers={outlier_ratio:.3f})"
    )
    return filtered_cloud, stats


def run_pipeline(
    config: AppConfig,
    scan_source: ScanSource | None = None,
) -> dict[str, Path | dict[str, float] | int]:
    output_dir = config.output.directory
    output_dir.mkdir(parents=True, exist_ok=True)

    scan_source = scan_source or create_scan_source(config.input)
    scan_total = scan_source_total(scan_source, config.runtime.max_frames)
    target_map = IncrementalTargetMap(config.mapping)
    reports: list[RegistrationReport] = []
    process_frames: list[ProcessFrame] = []
    optimization_rows: list[dict[str, float | int | str | None]] = []
    visualization_frames: list[dict[str, object]] = []
    previous_t_target_lidar = np.eye(4)
    consecutive_non_fused = 0
    registration_rejected_frames = 0
    fusion_rejected_frames = 0
    fusion_filtered_points_removed = 0
    live_visualizer = (
        LiveMappingVisualizer(
            auto_fit_camera=config.runtime.live_auto_fit_camera,
            max_map_points=config.runtime.live_max_map_points,
            map_voxel_size=config.runtime.live_map_voxel_size,
        )
        if config.runtime.live_visualization
        else None
    )
    if live_visualizer is not None:
        live_visualizer.start()

    try:
        for index, scan in tqdm(
            iter_scan_source(scan_source, config.runtime.max_frames),
            desc="LiDAR SLAM",
            total=scan_total,
        ):
            raw_cloud = scan.cloud
            processed_cloud = preprocess_point_cloud(raw_cloud, config.preprocess)
            raw_points = len(raw_cloud.points)
            processed_points = len(processed_cloud.points)

            if index == 0:
                t_target_lidar = np.eye(4)
                t_lidar_target = np.eye(4)
                target_map.initialize(processed_cloud, t_target_lidar, frame_id=scan.frame_id)
                report = RegistrationReport(
                    frame_id=scan.frame_id,
                    source_path=scan.source_id,
                    t_target_lidar=t_target_lidar,
                    t_lidar_target=t_lidar_target,
                    fitness=1.0,
                    inlier_rmse=0.0,
                    accepted=True,
                    used_as_keyframe=True,
                    timestamp_s=scan.timestamp_s,
                )
                reports.append(report)
                process_frames.append(
                    ProcessFrame(
                        frame_id=scan.frame_id,
                        raw_points=raw_points,
                        processed_points=processed_points,
                        map_points=len(target_map.cloud.points),
                        accepted=True,
                        used_as_keyframe=True,
                        fitness=1.0,
                        inlier_rmse=0.0,
                        tx_m=float(t_lidar_target[0, 3]),
                        ty_m=float(t_lidar_target[1, 3]),
                        tz_m=float(t_lidar_target[2, 3]),
                        fusion_allowed=True,
                        fusion_status="fused_keyframe",
                        fusion_reason="first frame",
                        fusion_overlap_ratio=1.0,
                        fusion_outlier_ratio=0.0,
                        fused_points=processed_points,
                    )
                )
                if config.runtime.save_process_html:
                    visualization_frames.append(
                        {
                            "frame_id": scan.frame_id,
                            "accepted": True,
                            "used_as_keyframe": True,
                            "fitness": 1.0,
                            "inlier_rmse": 0.0,
                            "raw_points": raw_points,
                            "processed_points": processed_points,
                            "map_points": len(target_map.cloud.points),
                            "scan_lidar": np.asarray(processed_cloud.points),
                            "aligned_scan": np.asarray(copy_transformed(processed_cloud, t_target_lidar).points),
                            "map": np.asarray(target_map.cloud.points),
                        }
                    )
                if live_visualizer is not None:
                    live_visualizer.update(
                        np.asarray(processed_cloud.points),
                        np.asarray(copy_transformed(processed_cloud, t_target_lidar).points),
                        np.asarray(target_map.cloud.points),
                    )
                continue

            registration_target = target_map.local_submap

            def _live_trace_callback(t_target_lidar: np.ndarray, _trace_row: dict[str, float]) -> None:
                if live_visualizer is None:
                    return
                live_visualizer.update(
                    np.asarray(processed_cloud.points),
                    np.asarray(copy_transformed(processed_cloud, t_target_lidar).points),
                    np.asarray(target_map.cloud.points),
                )

            result, optimization_trace = register_scan_to_map_with_trace(
                processed_cloud,
                registration_target,
                previous_t_target_lidar,
                config.preprocess,
                config.registration,
                trace_callback=_live_trace_callback,
            )
            for trace_row in optimization_trace:
                row = {"frame_id": scan.frame_id}
                row.update(trace_row)
                optimization_rows.append(row)

            t_target_lidar = np.asarray(result.transformation, dtype=float)
            accepted = is_registration_accepted(result, config.registration, previous_t_target_lidar)
            fusion_allowed = False
            fusion_status = "rejected"
            fusion_reason = ""
            if not accepted:
                registration_rejected_frames += 1
                fusion_reason = _registration_rejection_reason(
                    result,
                    config,
                    t_target_lidar,
                    previous_t_target_lidar,
                )
                consecutive_non_fused += 1
                print(
                    f"[front-end] Frame {scan.frame_id} rejected and not fused: {fusion_reason}"
                )
                if live_visualizer is not None:
                    live_visualizer.show_backend_event("registration_rejected", scan.frame_id)
                if config.runtime.fail_on_bad_registration:
                    raise RuntimeError(
                        f"Registration rejected for frame {scan.frame_id}: "
                        f"fitness={result.fitness:.3f}, rmse={result.inlier_rmse:.3f}"
                    )
                t_target_lidar = previous_t_target_lidar

            t_lidar_target = invert_transform(t_target_lidar)
            used_as_keyframe = False
            fusion_overlap_ratio = None
            fusion_outlier_ratio = None
            fused_points = 0
            if accepted:
                fusion_allowed, fusion_reason = _fusion_gate(
                    result,
                    config,
                    t_target_lidar,
                    previous_t_target_lidar,
                )
                previous_t_target_lidar = t_target_lidar
                if fusion_allowed:
                    fusion_cloud, consistency = _filter_fusion_cloud_by_map_consistency(
                        processed_cloud,
                        t_target_lidar,
                        target_map.cloud,
                        config,
                        len(target_map.keyframes),
                    )
                    fusion_allowed = bool(consistency["allowed"])
                    fusion_overlap_ratio = consistency["overlap_ratio"]
                    fusion_outlier_ratio = consistency["outlier_ratio"]
                    fused_points = int(consistency["fused_points"] or 0)
                    if not fusion_allowed:
                        fusion_rejected_frames += 1
                        fusion_status = "tracked_not_fused"
                        fusion_reason = str(consistency["reason"])
                        consecutive_non_fused += 1
                        print(
                            f"[front-end] Frame {scan.frame_id} tracked but not fused into map: {fusion_reason}"
                        )
                        if live_visualizer is not None:
                            live_visualizer.show_backend_event("fusion_rejected", scan.frame_id)
                    else:
                        removed_points = processed_points - fused_points
                        if removed_points > 0:
                            fusion_filtered_points_removed += removed_points
                            print(
                                f"[front-end] Frame {scan.frame_id} fusion filtered: "
                                f"{consistency['reason']}"
                            )
                        used_as_keyframe = target_map.integrate(fusion_cloud, t_target_lidar, frame_id=scan.frame_id)
                    if used_as_keyframe:
                        fusion_status = "fused_keyframe"
                        fusion_reason = str(consistency["reason"])
                        consecutive_non_fused = 0
                    elif fusion_allowed:
                        fusion_status = "tracked_not_keyframe"
                        fusion_reason = "below keyframe motion threshold"
                else:
                    fusion_rejected_frames += 1
                    fusion_status = "tracked_not_fused"
                    consecutive_non_fused += 1
                    print(
                        f"[front-end] Frame {scan.frame_id} tracked but not fused into map: {fusion_reason}"
                    )
                    if live_visualizer is not None:
                        live_visualizer.show_backend_event("fusion_rejected", scan.frame_id)

            if (
                config.runtime.warn_after_consecutive_non_fused > 0
                and consecutive_non_fused == config.runtime.warn_after_consecutive_non_fused
            ):
                print(
                    "[front-end] Warning: "
                    f"{consecutive_non_fused} consecutive frames were not fused. "
                    "Map integration is being protected; check mapping_process.csv around this frame."
                )

            reports.append(
                RegistrationReport(
                    frame_id=scan.frame_id,
                    source_path=scan.source_id,
                    t_target_lidar=t_target_lidar,
                    t_lidar_target=t_lidar_target,
                    fitness=float(result.fitness),
                    inlier_rmse=float(result.inlier_rmse),
                    accepted=accepted,
                    used_as_keyframe=used_as_keyframe,
                    timestamp_s=scan.timestamp_s,
                )
            )

            if config.runtime.save_intermediate_maps and used_as_keyframe:
                write_point_cloud(output_dir / f"map_{scan.frame_id:04d}.pcd", target_map.cloud)

            process_frames.append(
                ProcessFrame(
                    frame_id=scan.frame_id,
                    raw_points=raw_points,
                    processed_points=processed_points,
                    map_points=len(target_map.cloud.points),
                    accepted=accepted,
                    used_as_keyframe=used_as_keyframe,
                    fitness=float(result.fitness),
                    inlier_rmse=float(result.inlier_rmse),
                    tx_m=float(t_lidar_target[0, 3]),
                    ty_m=float(t_lidar_target[1, 3]),
                    tz_m=float(t_lidar_target[2, 3]),
                    fusion_allowed=fusion_allowed,
                    fusion_status=fusion_status,
                    fusion_reason=fusion_reason,
                    fusion_overlap_ratio=fusion_overlap_ratio,
                    fusion_outlier_ratio=fusion_outlier_ratio,
                    fused_points=fused_points,
                )
            )
            if config.runtime.save_process_html:
                visualization_frames.append(
                    {
                        "frame_id": scan.frame_id,
                        "accepted": accepted,
                        "used_as_keyframe": used_as_keyframe,
                        "fitness": float(result.fitness),
                        "inlier_rmse": float(result.inlier_rmse),
                        "raw_points": raw_points,
                        "processed_points": processed_points,
                        "map_points": len(target_map.cloud.points),
                        "scan_lidar": np.asarray(processed_cloud.points),
                        "aligned_scan": np.asarray(copy_transformed(processed_cloud, t_target_lidar).points),
                        "map": np.asarray(target_map.cloud.points),
                    }
                )
            if live_visualizer is not None:
                live_visualizer.update(
                    np.asarray(processed_cloud.points),
                    np.asarray(copy_transformed(processed_cloud, t_target_lidar).points),
                    np.asarray(target_map.cloud.points),
                )
    except KeyboardInterrupt:
        print("[runtime] Live mapping stopped by user; saving completed frames.")
    except Exception:
        if live_visualizer is not None:
            live_visualizer.close()
        close_scan_source(scan_source)
        raise

    source_stats = scan_source_stats(scan_source)
    close_scan_source(scan_source)
    if not reports:
        raise RuntimeError("No LiDAR frames were received; no map was written.")

    backend_event_count = 0

    def _backend_progress(event: str, payload: dict) -> None:
        nonlocal backend_event_count
        backend_event_count += 1
        if event == "started":
            print(f"[backend] Pose graph started: keyframes={payload['keyframes']}")
        elif event == "loop_candidate":
            print(f"[backend] Loop candidate: kf {payload['source_id']} -> kf {payload['target_id']}")
        elif event == "loop_accepted":
            print(
                "[backend] Loop accepted: "
                f"kf {payload['source_id']} -> kf {payload['target_id']}, "
                f"fitness={payload['fitness']:.3f}, rmse={payload['rmse']:.3f}"
            )
        elif event == "loop_rejected":
            print(
                "[backend] Loop rejected: "
                f"kf {payload['source_id']} -> kf {payload['target_id']}, "
                f"fitness={payload['fitness']:.3f}, rmse={payload['rmse']:.3f}"
            )
        elif event == "optimizing":
            print(
                "[backend] Global optimization started: "
                f"odometry_edges={payload['odometry_edges']}, loop_edges={payload['loop_edges']}"
            )
        elif event == "optimized":
            print("[backend] Global optimization finished; rebuilding target map.")
        elif event == "no_loops":
            print(f"[backend] No loop edges accepted: candidates={payload['loop_candidates']}")
        elif event == "skipped":
            print(f"[backend] Pose graph skipped: keyframes={payload['keyframes']}")

        if live_visualizer is not None:
            live_visualizer.show_backend_event(event, backend_event_count)

    backend_result = optimize_keyframe_pose_graph(
        target_map.keyframes,
        config.backend,
        progress_callback=_backend_progress,
    )
    if config.backend.enable_pose_graph_optimization and backend_result.loop_edges > 0:
        target_map.rebuild_from_keyframe_poses(backend_result.optimized_t_target_lidar)
        if live_visualizer is not None:
            live_visualizer.update(
                np.empty((0, 3)),
                np.empty((0, 3)),
                np.asarray(target_map.cloud.points),
            )

    pose_csv_path = output_dir / config.output.poses_csv
    save_pose_reports(pose_csv_path, reports)
    optimized_keyframes_path = output_dir / config.output.optimized_keyframes_csv
    _save_optimized_keyframe_poses(
        optimized_keyframes_path,
        target_map.keyframes,
        backend_result.optimized_t_target_lidar,
    )
    process_csv_path = output_dir / config.output.process_csv
    save_process_frames(process_csv_path, process_frames)
    optimization_csv_path = output_dir / config.output.optimization_csv
    pd.DataFrame(optimization_rows).to_csv(optimization_csv_path, index=False)
    map_path = output_dir / config.output.map_pcd
    write_point_cloud(map_path, target_map.cloud)
    map_quality_path = output_dir / config.output.map_quality_json
    map_quality = evaluate_map_quality(target_map.cloud, config.evaluation)
    map_quality_path.write_text(json.dumps(map_quality, indent=2), encoding="utf-8")
    trajectory_path = output_dir / config.output.trajectory_png
    save_trajectory_plot(pose_csv_path, trajectory_path)
    quality_path = output_dir / config.output.quality_png
    save_registration_quality_plot(process_csv_path, quality_path)
    process_html_path = output_dir / config.output.process_html
    if config.runtime.save_process_html:
        save_mapping_process_html(process_html_path, visualization_frames, optimization_rows)
    opened_process_html = False
    if config.runtime.open_process_html and config.runtime.save_process_html:
        opened_process_html = _open_process_visualization(process_html_path)

    summary: dict[str, Path | dict[str, float] | int] = {
        "frames": len(reports),
        "poses_csv": pose_csv_path,
        "optimized_keyframes_csv": optimized_keyframes_path,
        "process_csv": process_csv_path,
        "optimization_csv": optimization_csv_path,
        "map_pcd": map_path,
        "map_quality_json": map_quality_path,
        "trajectory_png": trajectory_path,
        "quality_png": quality_path,
        "keyframes": len(target_map.keyframes),
        "backend_odometry_edges": backend_result.odometry_edges,
        "backend_loop_candidates": backend_result.loop_candidates,
        "backend_loop_edges": backend_result.loop_edges,
        "registration_rejected_frames": registration_rejected_frames,
        "fusion_rejected_frames": fusion_rejected_frames,
        "fusion_filtered_points_removed": fusion_filtered_points_removed,
        "opened_process_html": int(opened_process_html),
    }
    if source_stats:
        summary["source_received_frames"] = int(source_stats["received_frames"])
        summary["source_dropped_frames"] = int(source_stats["dropped_frames"])
        summary["source_received_imu_samples"] = int(source_stats["received_imu_samples"])
    if config.runtime.save_process_html:
        summary["process_html"] = process_html_path

    gt_path = config.input.ground_truth_csv
    if gt_path and Path(gt_path).exists():
        metrics = evaluate_against_ground_truth(
            pose_csv_path,
            Path(gt_path),
            align_estimated_map_frame=config.evaluation.align_estimated_map_frame,
        )
        metrics_path = output_dir / "metrics.json"
        metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        summary["metrics"] = metrics
        summary["metrics_json"] = metrics_path

    if live_visualizer is not None and config.runtime.hold_live_visualization:
        live_visualizer.wait_until_closed()

    return summary


def _save_optimized_keyframe_poses(path: Path, keyframes, optimized_t_target_lidar: list[np.ndarray]) -> None:
    rows = []
    for keyframe_index, (keyframe, t_target_lidar) in enumerate(zip(keyframes, optimized_t_target_lidar)):
        t_lidar_target = invert_transform(t_target_lidar)
        roll, pitch, yaw = euler_xyz_deg(t_lidar_target)
        row = {
            "keyframe_index": keyframe_index,
            "frame_id": keyframe.frame_id,
            "tx_m": float(t_lidar_target[0, 3]),
            "ty_m": float(t_lidar_target[1, 3]),
            "tz_m": float(t_lidar_target[2, 3]),
            "roll_deg": roll,
            "pitch_deg": pitch,
            "yaw_deg": yaw,
        }
        row.update(matrix_to_row(t_lidar_target, "T_L_T"))
        row.update(matrix_to_row(t_target_lidar, "T_T_L"))
        rows.append(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
