from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from space_lidar_relative_navigation.config import AppConfig
from space_lidar_relative_navigation.data_types import ProcessFrame, RegistrationReport
from space_lidar_relative_navigation.io.open3d_io import import_open3d, read_point_cloud
from space_lidar_relative_navigation.io.scan_source import (
    ScanSource,
    close_scan_source,
    create_scan_source,
    iter_scan_source,
    scan_source_stats,
    scan_source_total,
)
from space_lidar_relative_navigation.slam.evaluation import evaluate_against_ground_truth, pose_errors_from_csv
from space_lidar_relative_navigation.slam.pose_io import save_pose_reports, save_process_frames
from space_lidar_relative_navigation.slam.preprocessing import copy_transformed, preprocess_point_cloud
from space_lidar_relative_navigation.slam.registration import is_registration_accepted, register_scan_to_map_with_trace
from space_lidar_relative_navigation.transforms import invert_transform
from space_lidar_relative_navigation.visualization import LiveMappingVisualizer, save_registration_quality_plot, save_trajectory_plot


def run_localization(
    config: AppConfig,
    map_path: Path,
    scan_source: ScanSource | None = None,
) -> dict[str, Path | int]:
    output_dir = config.output.directory
    output_dir.mkdir(parents=True, exist_ok=True)

    target_map = read_point_cloud(map_path)
    if config.mapping.local_submap_voxel_size > 0:
        target_map = target_map.voxel_down_sample(config.mapping.local_submap_voxel_size)
    if config.preprocess.estimate_normals:
        radius = max(config.preprocess.voxel_size * config.preprocess.normal_radius_factor, 1e-6)
        o3d = import_open3d()
        target_map.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(
                radius=radius,
                max_nn=config.preprocess.max_nn,
            )
        )

    scan_source = scan_source or create_scan_source(config.input)
    scan_total = scan_source_total(scan_source, config.runtime.max_frames)

    reports: list[RegistrationReport] = []
    process_frames: list[ProcessFrame] = []
    optimization_rows: list[dict[str, float | int | str | None]] = []
    previous_t_target_lidar = np.eye(4)
    live_visualizer = (
        LiveMappingVisualizer(
            window_name="LiDAR localization on reconstructed map",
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
        for _, scan in tqdm(
            iter_scan_source(scan_source, config.runtime.max_frames),
            desc="LiDAR localization",
            total=scan_total,
        ):
            raw_cloud = scan.cloud
            processed_cloud = preprocess_point_cloud(raw_cloud, config.preprocess)
            raw_points = len(raw_cloud.points)
            processed_points = len(processed_cloud.points)

            def _live_trace_callback(t_target_lidar: np.ndarray, _trace_row: dict[str, float]) -> None:
                if live_visualizer is None:
                    return
                live_visualizer.update(
                    np.asarray(processed_cloud.points),
                    np.asarray(copy_transformed(processed_cloud, t_target_lidar).points),
                    np.asarray(target_map.points),
                )

            result, optimization_trace = register_scan_to_map_with_trace(
                processed_cloud,
                target_map,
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
            if not accepted:
                if config.runtime.fail_on_bad_registration:
                    raise RuntimeError(
                        f"Localization rejected for frame {scan.frame_id}: "
                        f"fitness={result.fitness:.3f}, rmse={result.inlier_rmse:.3f}"
                    )
                t_target_lidar = previous_t_target_lidar

            t_lidar_target = invert_transform(t_target_lidar)
            if accepted:
                previous_t_target_lidar = t_target_lidar

            reports.append(
                RegistrationReport(
                    frame_id=scan.frame_id,
                    source_path=scan.source_id,
                    t_target_lidar=t_target_lidar,
                    t_lidar_target=t_lidar_target,
                    fitness=float(result.fitness),
                    inlier_rmse=float(result.inlier_rmse),
                    accepted=accepted,
                    used_as_keyframe=False,
                    timestamp_s=scan.timestamp_s,
                )
            )
            process_frames.append(
                ProcessFrame(
                    frame_id=scan.frame_id,
                    raw_points=raw_points,
                    processed_points=processed_points,
                    map_points=len(target_map.points),
                    accepted=accepted,
                    used_as_keyframe=False,
                    fitness=float(result.fitness),
                    inlier_rmse=float(result.inlier_rmse),
                    tx_m=float(t_lidar_target[0, 3]),
                    ty_m=float(t_lidar_target[1, 3]),
                    tz_m=float(t_lidar_target[2, 3]),
                    fusion_allowed=False,
                    fusion_status="localization_only",
                    fusion_reason="fixed map localization mode",
                )
            )
            if live_visualizer is not None:
                live_visualizer.update(
                    np.asarray(processed_cloud.points),
                    np.asarray(copy_transformed(processed_cloud, t_target_lidar).points),
                    np.asarray(target_map.points),
                )
    except KeyboardInterrupt:
        print("[runtime] Live localization stopped by user; saving completed frames.")
    except Exception:
        if live_visualizer is not None:
            live_visualizer.close()
        close_scan_source(scan_source)
        raise

    source_stats = scan_source_stats(scan_source)
    close_scan_source(scan_source)
    if not reports:
        raise RuntimeError("No LiDAR frames were received; no localization result was written.")

    pose_csv_path = output_dir / config.output.poses_csv
    save_pose_reports(pose_csv_path, reports)
    process_csv_path = output_dir / config.output.process_csv
    save_process_frames(process_csv_path, process_frames)
    optimization_csv_path = output_dir / config.output.optimization_csv
    pd.DataFrame(optimization_rows).to_csv(optimization_csv_path, index=False)
    trajectory_path = output_dir / config.output.trajectory_png
    save_trajectory_plot(pose_csv_path, trajectory_path)
    quality_path = output_dir / config.output.quality_png
    save_registration_quality_plot(process_csv_path, quality_path)

    summary: dict[str, Path | int | dict[str, float]] = {
        "frames": len(reports),
        "map_pcd": Path(map_path),
        "poses_csv": pose_csv_path,
        "process_csv": process_csv_path,
        "optimization_csv": optimization_csv_path,
        "trajectory_png": trajectory_path,
        "quality_png": quality_path,
    }
    if source_stats:
        summary["source_received_frames"] = int(source_stats["received_frames"])
        summary["source_dropped_frames"] = int(source_stats["dropped_frames"])
        summary["source_received_imu_samples"] = int(source_stats["received_imu_samples"])

    gt_path = config.input.ground_truth_csv
    if gt_path and Path(gt_path).exists():
        pose_errors_path = output_dir / config.output.pose_errors_csv
        pose_errors = pose_errors_from_csv(
            pose_csv_path,
            Path(gt_path),
            align_estimated_map_frame=config.evaluation.align_estimated_map_frame,
        )
        pose_errors.to_csv(pose_errors_path, index=False)
        metrics = evaluate_against_ground_truth(
            pose_csv_path,
            Path(gt_path),
            align_estimated_map_frame=config.evaluation.align_estimated_map_frame,
        )
        metrics_path = output_dir / "metrics.json"
        metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        summary["pose_errors_csv"] = pose_errors_path
        summary["metrics"] = metrics
        summary["metrics_json"] = metrics_path

    if live_visualizer is not None and config.runtime.hold_live_visualization:
        live_visualizer.wait_until_closed()

    return summary
