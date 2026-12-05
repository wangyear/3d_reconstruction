from __future__ import annotations

import argparse
from pathlib import Path

from space_lidar_relative_navigation.config import load_config
from space_lidar_relative_navigation.simulation.spacecraft import generate_demo_dataset
from space_lidar_relative_navigation.slam.localization import run_localization
from space_lidar_relative_navigation.slam.pipeline import run_pipeline
from space_lidar_relative_navigation.slam.reference_alignment import align_reference_model_to_map


def _apply_input_overrides(config, args: argparse.Namespace) -> None:
    if getattr(args, "source", None):
        config.input.source = args.source
        if args.source in {"livox_ros2", "pointcloud2_ros2"} and not getattr(args, "ground_truth_csv", None):
            # Never compare a live stream against the unrelated replay-dataset truth by accident.
            config.input.ground_truth_csv = None
    if getattr(args, "lidar_topic", None):
        config.input.ros2.lidar_topic = args.lidar_topic
    if getattr(args, "imu_topic", None):
        config.input.ros2.imu_topic = args.imu_topic
    if getattr(args, "ros_domain_id", None) is not None:
        config.input.ros2.ros_domain_id = args.ros_domain_id
    if getattr(args, "no_imu", False):
        config.input.ros2.use_imu = False


def _cmd_generate_demo(args: argparse.Namespace) -> None:
    paths = generate_demo_dataset(
        output_dir=Path(args.output),
        frames=args.frames,
        model_points=args.model_points,
        samples_per_scan=args.samples_per_scan,
        radius_m=args.radius,
        noise_std_m=args.noise,
        fov_deg=args.fov,
        seed=args.seed,
    )
    print("Generated demo dataset:")
    for key, value in paths.items():
        print(f"  {key}: {value}")


def _cmd_run(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    _apply_input_overrides(config, args)
    if args.scan_dir:
        config.input.scan_dir = Path(args.scan_dir)
    if args.output:
        config.output.directory = Path(args.output)
    if args.ground_truth_csv:
        config.input.ground_truth_csv = Path(args.ground_truth_csv)
    if args.reference_model:
        config.evaluation.reference_model_path = Path(args.reference_model)
    if args.max_frames is not None:
        config.runtime.max_frames = args.max_frames
    if args.no_live:
        config.runtime.live_visualization = False
    if args.no_hold:
        config.runtime.hold_live_visualization = False

    summary = run_pipeline(config)
    print("Pipeline finished:")
    for key, value in summary.items():
        print(f"  {key}: {value}")


def _cmd_localize(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    _apply_input_overrides(config, args)
    if args.scan_dir:
        config.input.scan_dir = Path(args.scan_dir)
    if args.output:
        config.output.directory = Path(args.output)
    if args.max_frames is not None:
        config.runtime.max_frames = args.max_frames
    if args.no_live:
        config.runtime.live_visualization = False
    if args.no_hold:
        config.runtime.hold_live_visualization = False

    summary = run_localization(config, Path(args.map))
    print("Localization finished:")
    for key, value in summary.items():
        print(f"  {key}: {value}")


def _cmd_align_reference(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    if args.sample_points is not None:
        config.evaluation.reference_model_sample_points = args.sample_points
    if args.distance_threshold is not None:
        config.evaluation.map_quality_distance_threshold_m = args.distance_threshold

    summary = align_reference_model_to_map(
        map_path=Path(args.map),
        reference_model_path=Path(args.reference_model),
        output_dir=Path(args.output),
        config=config.evaluation,
        voxel_size=args.voxel_size,
        visualize=args.visualize,
    )
    print("Reference alignment finished:")
    for key, value in summary.items():
        print(f"  {key}: {value}")


def _cmd_desktop(args: argparse.Namespace) -> None:
    from space_lidar_relative_navigation.desktop import cli_main

    cli_main(args)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="space-lidar-nav",
        description="LiDAR-only spacecraft reconstruction and relative navigation.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    demo = subparsers.add_parser("generate-demo", help="Generate synthetic spacecraft LiDAR scans.")
    demo.add_argument("--output", default="data/demo", help="Output dataset directory.")
    demo.add_argument("--frames", type=int, default=24, help="Number of LiDAR frames.")
    demo.add_argument("--model-points", type=int, default=16000, help="Full target model point count.")
    demo.add_argument("--samples-per-scan", type=int, default=4500, help="Max points per local scan.")
    demo.add_argument("--radius", type=float, default=6.5, help="Fly-around radius in meters.")
    demo.add_argument("--noise", type=float, default=0.015, help="Gaussian range noise std in meters.")
    demo.add_argument("--fov", type=float, default=72.0, help="Square LiDAR field of view in degrees.")
    demo.add_argument("--seed", type=int, default=7, help="Random seed.")
    demo.set_defaults(func=_cmd_generate_demo)

    run = subparsers.add_parser("run", help="Run reconstruction and relative pose estimation.")
    run.add_argument("--config", default="configs/default.yaml", help="YAML config path.")
    run.add_argument("--scan-dir", default=None, help="Override input scan directory.")
    run.add_argument("--output", default=None, help="Override output directory.")
    run.add_argument("--ground-truth-csv", default=None, help="Override ground-truth CSV for evaluation.")
    run.add_argument("--reference-model", default=None, help="Optional CAD/reference point cloud for map quality evaluation.")
    run.add_argument("--source", choices=("file", "livox_ros2", "pointcloud2_ros2"), default=None, help="Override input source.")
    run.add_argument("--lidar-topic", default=None, help="ROS 2 point-cloud topic override.")
    run.add_argument("--imu-topic", default=None, help="ROS 2 IMU topic override.")
    run.add_argument("--ros-domain-id", type=int, default=None, help="Override ROS 2 domain ID for this process.")
    run.add_argument("--no-imu", action="store_true", help="Do not subscribe to the ROS 2 IMU topic.")
    run.add_argument("--max-frames", type=int, default=None, help="Limit scans; required to stop a live run automatically.")
    run.add_argument("--no-live", action="store_true", help="Disable the Open3D live visualization window.")
    run.add_argument("--no-hold", action="store_true", help="Do not keep the live visualization open after finishing.")
    run.set_defaults(func=_cmd_run)

    map_parser = subparsers.add_parser("map", help="Build a target map from a sequence of local LiDAR scans.")
    map_parser.add_argument("--config", default="configs/default.yaml", help="YAML config path.")
    map_parser.add_argument("--scan-dir", default=None, help="Override input scan directory.")
    map_parser.add_argument("--output", default=None, help="Override output directory.")
    map_parser.add_argument("--ground-truth-csv", default=None, help="Override ground-truth CSV for evaluation.")
    map_parser.add_argument("--reference-model", default=None, help="Optional CAD/reference point cloud for map quality evaluation.")
    map_parser.add_argument("--source", choices=("file", "livox_ros2", "pointcloud2_ros2"), default=None, help="Override input source.")
    map_parser.add_argument("--lidar-topic", default=None, help="ROS 2 point-cloud topic override.")
    map_parser.add_argument("--imu-topic", default=None, help="ROS 2 IMU topic override.")
    map_parser.add_argument("--ros-domain-id", type=int, default=None, help="Override ROS 2 domain ID for this process.")
    map_parser.add_argument("--no-imu", action="store_true", help="Do not subscribe to the ROS 2 IMU topic.")
    map_parser.add_argument("--max-frames", type=int, default=None, help="Limit scans; required to stop a live run automatically.")
    map_parser.add_argument("--no-live", action="store_true", help="Disable the Open3D live visualization window.")
    map_parser.add_argument("--no-hold", action="store_true", help="Do not keep the live visualization open after finishing.")
    map_parser.set_defaults(func=_cmd_run)


    align_reference = subparsers.add_parser(
        "align-reference",
        help="Align a CAD/reference model to a reconstructed target_map.pcd and visualize the overlay.",
    )
    align_reference.add_argument("--config", default="configs/default.yaml", help="YAML config path.")
    align_reference.add_argument("--map", required=True, help="Reconstructed target_map.pcd path.")
    align_reference.add_argument("--reference-model", required=True, help="CAD mesh or reference point cloud path.")
    align_reference.add_argument("--output", default="outputs/reference_alignment", help="Alignment output directory.")
    align_reference.add_argument("--voxel-size", type=float, default=None, help="Alignment voxel size in meters.")
    align_reference.add_argument("--sample-points", type=int, default=None, help="Number of points sampled from mesh reference models.")
    align_reference.add_argument("--distance-threshold", type=float, default=None, help="Distance threshold for F-score metrics.")
    align_reference.add_argument("--visualize", action="store_true", help="Open an Open3D overlay window after alignment.")
    align_reference.set_defaults(func=_cmd_align_reference)

    desktop = subparsers.add_parser("desktop", help="Open the native desktop control interface.")
    desktop.add_argument("--config", default="configs/default.yaml", help="Initial YAML config path.")
    desktop.set_defaults(func=_cmd_desktop)

    localize = subparsers.add_parser("localize", help="Estimate T_L_T for new local scans against a fixed target map.")
    localize.add_argument("--config", default="configs/default.yaml", help="YAML config path.")
    localize.add_argument("--map", required=True, help="Reconstructed target map PCD/PLY path.")
    localize.add_argument("--scan-dir", default=None, help="Directory containing new local LiDAR scans.")
    localize.add_argument("--source", choices=("file", "livox_ros2", "pointcloud2_ros2"), default=None, help="Override input source.")
    localize.add_argument("--lidar-topic", default=None, help="ROS 2 point-cloud topic override.")
    localize.add_argument("--imu-topic", default=None, help="ROS 2 IMU topic override.")
    localize.add_argument("--ros-domain-id", type=int, default=None, help="Override ROS 2 domain ID for this process.")
    localize.add_argument("--no-imu", action="store_true", help="Do not subscribe to the ROS 2 IMU topic.")
    localize.add_argument(
        "--output",
        default=None,
        help="Override localization output directory (defaults to output.directory in the YAML config).",
    )
    localize.add_argument("--max-frames", type=int, default=None, help="Limit scans for a quick run.")
    localize.add_argument("--no-live", action="store_true", help="Disable the Open3D live visualization window.")
    localize.add_argument("--no-hold", action="store_true", help="Do not keep the live visualization open after finishing.")
    localize.set_defaults(func=_cmd_localize)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
