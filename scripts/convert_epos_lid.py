from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation


def _matrix_to_row(transform: np.ndarray, prefix: str) -> dict[str, float]:
    return {
        f"{prefix}_{row}{col}": float(transform[row, col])
        for row in range(4)
        for col in range(4)
    }


def _load_pose(path: Path) -> tuple[float, np.ndarray]:
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(lines) < 3:
        raise ValueError(f"Pose file must contain timestamp, translation, and quaternion: {path}")

    timestamp_s = float(lines[0].split()[0])
    translation = np.fromstring(lines[1], sep=" ", dtype=float)
    quaternion_wxyz = np.fromstring(lines[2], sep=" ", dtype=float)
    if translation.shape != (3,) or quaternion_wxyz.shape != (4,):
        raise ValueError(f"Invalid pose vector shape in {path}")

    rotation = Rotation.from_quat(
        [
            quaternion_wxyz[1],
            quaternion_wxyz[2],
            quaternion_wxyz[3],
            quaternion_wxyz[0],
        ]
    ).as_matrix()
    transform = np.eye(4, dtype=float)
    transform[:3, :3] = rotation
    transform[:3, 3] = translation
    return timestamp_s, transform


def _write_ascii_pcd(path: Path, points: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        handle.write("# .PCD v0.7 - Point Cloud Data file format\n")
        handle.write("VERSION 0.7\n")
        handle.write("FIELDS x y z\n")
        handle.write("SIZE 4 4 4\n")
        handle.write("TYPE F F F\n")
        handle.write("COUNT 1 1 1\n")
        handle.write(f"WIDTH {len(points)}\n")
        handle.write("HEIGHT 1\n")
        handle.write("VIEWPOINT 0 0 0 1 0 0 0\n")
        handle.write(f"POINTS {len(points)}\n")
        handle.write("DATA ascii\n")
        np.savetxt(handle, points, fmt="%.8f %.8f %.8f")


def convert_epos_lid(input_dir: Path, output_dir: Path) -> dict[str, Path | int]:
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    scan_output_dir = output_dir / "scans"
    scan_files = sorted(
        path
        for path in input_dir.glob("*.3d")
        if path.stem.lower() != "target_model"
    )
    if not scan_files:
        raise FileNotFoundError(f"No .3d files found in {input_dir}")

    rows = []
    for frame_id, scan_path in enumerate(scan_files):
        points = np.loadtxt(scan_path, dtype=float)
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        pcd_path = scan_output_dir / f"scan_{frame_id:06d}.pcd"
        _write_ascii_pcd(pcd_path, points)

        pose_path = scan_path.with_suffix(".pose")
        row = {
            "frame_id": frame_id,
            "source_id": scan_path.stem,
            "scan_path": str(pcd_path),
        }
        if pose_path.exists():
            timestamp_s, t_lidar_target = _load_pose(pose_path)
            row["timestamp_s"] = timestamp_s
            row.update(_matrix_to_row(t_lidar_target, "T_L_T"))
        rows.append(row)

    ground_truth_path = output_dir / "ground_truth.csv"
    pd.DataFrame(rows).to_csv(ground_truth_path, index=False)
    return {
        "frames": len(scan_files),
        "scan_dir": scan_output_dir,
        "ground_truth_csv": ground_truth_path,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Convert EPOS-Lid .3d/.pose files into project input format.")
    parser.add_argument("--input", required=True, help="Directory containing EPOS-Lid .3d and optional .pose files.")
    parser.add_argument("--output", required=True, help="Output directory for scans/ and ground_truth.csv.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    summary = convert_epos_lid(Path(args.input), Path(args.output))
    print("EPOS-Lid conversion finished:")
    for key, value in summary.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
