from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(slots=True)
class Ros2InputConfig:
    """Optional live ROS 2 point-cloud input. ROS packages are imported only at runtime."""

    lidar_topic: str = "/livox/lidar"
    imu_topic: str = "/livox/imu"
    point_message_type: str = "livox_custom"
    point_timestamp_field: str = "timestamp"
    point_time_reference: str = "offset"
    node_name: str = "space_lidar_live_input"
    queue_size: int = 2
    use_imu: bool = True
    ros_domain_id: int | None = None
    timestamp_unit: str = "ns"
    point_time_unit: str = "ns"
    imu_buffer_seconds: float = 2.0


@dataclass(slots=True)
class InputConfig:
    source: str = "file"
    scan_dir: Path = Path("data/demo/scans")
    scan_glob: str = "*.pcd"
    ground_truth_csv: Path | None = Path("data/demo/ground_truth.csv")
    ros2: Ros2InputConfig = field(default_factory=Ros2InputConfig)


@dataclass(slots=True)
class OutputConfig:
    directory: Path = Path("outputs/demo")
    poses_csv: str = "poses_T_L_T.csv"
    map_pcd: str = "target_map.pcd"
    trajectory_png: str = "trajectory_xy.png"
    process_csv: str = "mapping_process.csv"
    optimization_csv: str = "optimization_trace.csv"
    optimized_keyframes_csv: str = "optimized_keyframe_poses.csv"
    pose_errors_csv: str = "pose_errors.csv"
    quality_png: str = "registration_quality.png"
    map_quality_json: str = "map_quality.json"
    process_html: str = "mapping_process.html"


@dataclass(slots=True)
class PreprocessConfig:
    voxel_size: float = 0.08
    remove_outliers: bool = True
    nb_neighbors: int = 20
    std_ratio: float = 2.0
    estimate_normals: bool = True
    normal_radius_factor: float = 3.0
    max_nn: int = 30


@dataclass(slots=True)
class RegistrationConfig:
    icp_method: str = "point_to_plane"
    max_correspondence_distance: float = 0.35
    max_iteration: int = 60
    use_coarse_fpfh: bool = True
    prefer_motion_prior: bool = True
    fpfh_radius_factor: float = 5.0
    ransac_distance_factor: float = 1.5
    min_fitness: float = 0.18
    max_rmse: float = 0.45
    max_translation_step_m: float = 2.5
    max_rotation_step_deg: float = 45.0


@dataclass(slots=True)
class MappingConfig:
    integrate_first_frame: bool = True
    keyframe_translation_m: float = 0.15
    keyframe_rotation_deg: float = 4.0
    map_voxel_size: float = 0.05
    local_submap_keyframes: int = 8
    local_submap_voxel_size: float = 0.08
    min_fusion_fitness: float = 0.35
    max_fusion_rmse: float = 0.16
    max_fusion_translation_step_m: float = 0.80
    max_fusion_rotation_step_deg: float = 20.0
    enable_fusion_consistency_check: bool = True
    fusion_consistency_min_keyframes: int = 30
    fusion_overlap_distance_m: float = 0.12
    min_fusion_overlap_ratio: float = 0.55
    filter_fusion_outliers: bool = True
    min_filtered_fusion_points: int = 200


@dataclass(slots=True)
class BackendConfig:
    enable_pose_graph_optimization: bool = True
    loop_min_keyframe_separation: int = 25
    loop_search_distance_m: float = 1.0
    loop_max_edges: int = 40
    loop_registration_distance_m: float = 0.25
    loop_min_fitness: float = 0.25
    loop_max_rmse: float = 0.20
    preference_loop_closure: float = 0.1
    max_iteration: int = 80


@dataclass(slots=True)
class RuntimeConfig:
    fail_on_bad_registration: bool = False
    save_intermediate_maps: bool = False
    max_frames: int | None = None
    warn_after_consecutive_non_fused: int = 5
    live_visualization: bool = True
    live_auto_fit_camera: bool = False
    live_max_map_points: int = 50000
    live_map_voxel_size: float = 0.10
    hold_live_visualization: bool = True
    open_process_html: bool = False
    save_process_html: bool = True


@dataclass(slots=True)
class EvaluationConfig:
    align_estimated_map_frame: bool = True
    reference_model_path: Path | None = None
    reference_model_sample_points: int = 100000
    map_quality_sample_points: int = 30000
    map_quality_distance_threshold_m: float = 0.10
    map_quality_voxel_size: float = 0.05
    map_quality_outlier_std_ratio: float = 2.5
    map_quality_thickness_neighbors: int = 24


@dataclass(slots=True)
class AppConfig:
    input: InputConfig = field(default_factory=InputConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    registration: RegistrationConfig = field(default_factory=RegistrationConfig)
    mapping: MappingConfig = field(default_factory=MappingConfig)
    backend: BackendConfig = field(default_factory=BackendConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)


def _as_path(value: str | None) -> Path | None:
    if value in (None, ""):
        return None
    return Path(value)


def _section(data: dict[str, Any], name: str) -> dict[str, Any]:
    value = data.get(name, {})
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise TypeError(f"Config section '{name}' must be a mapping.")
    return value


def load_config(path: str | Path) -> AppConfig:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}

    input_raw = _section(raw, "input")
    ros2_raw = _section(input_raw, "ros2")
    output_raw = _section(raw, "output")
    preprocess_raw = _section(raw, "preprocess")
    registration_raw = _section(raw, "registration")
    mapping_raw = _section(raw, "mapping")
    backend_raw = _section(raw, "backend")
    runtime_raw = _section(raw, "runtime")
    evaluation_raw = _section(raw, "evaluation")

    input_default = InputConfig()
    output_default = OutputConfig()
    evaluation_values = {**asdict(EvaluationConfig()), **evaluation_raw}
    evaluation_values["reference_model_path"] = _as_path(evaluation_values.get("reference_model_path"))

    return AppConfig(
        input=InputConfig(
            source=str(input_raw.get("source", input_default.source)),
            scan_dir=Path(input_raw.get("scan_dir", input_default.scan_dir)),
            scan_glob=input_raw.get("scan_glob", input_default.scan_glob),
            ground_truth_csv=_as_path(input_raw.get("ground_truth_csv", str(input_default.ground_truth_csv))),
            ros2=Ros2InputConfig(**{**asdict(Ros2InputConfig()), **ros2_raw}),
        ),
        output=OutputConfig(
            directory=Path(output_raw.get("directory", output_default.directory)),
            poses_csv=output_raw.get("poses_csv", output_default.poses_csv),
            map_pcd=output_raw.get("map_pcd", output_default.map_pcd),
            trajectory_png=output_raw.get("trajectory_png", output_default.trajectory_png),
            process_csv=output_raw.get("process_csv", output_default.process_csv),
            optimization_csv=output_raw.get("optimization_csv", output_default.optimization_csv),
            optimized_keyframes_csv=output_raw.get(
                "optimized_keyframes_csv",
                output_default.optimized_keyframes_csv,
            ),
            pose_errors_csv=output_raw.get("pose_errors_csv", output_default.pose_errors_csv),
            quality_png=output_raw.get("quality_png", output_default.quality_png),
            map_quality_json=output_raw.get("map_quality_json", output_default.map_quality_json),
            process_html=output_raw.get("process_html", output_default.process_html),
        ),
        preprocess=PreprocessConfig(**{**asdict(PreprocessConfig()), **preprocess_raw}),
        registration=RegistrationConfig(**{**asdict(RegistrationConfig()), **registration_raw}),
        mapping=MappingConfig(**{**asdict(MappingConfig()), **mapping_raw}),
        backend=BackendConfig(**{**asdict(BackendConfig()), **backend_raw}),
        runtime=RuntimeConfig(**{**asdict(RuntimeConfig()), **runtime_raw}),
        evaluation=EvaluationConfig(**evaluation_values),
    )
