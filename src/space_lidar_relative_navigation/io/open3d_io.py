from __future__ import annotations

from pathlib import Path
import re

from space_lidar_relative_navigation.data_types import ScanRecord


def import_open3d():
    try:
        import open3d as o3d
    except ImportError as exc:
        raise RuntimeError(
            "Open3D is required for point-cloud IO. Install the Conda environment "
            "with `conda env create -f environment.yml` or run `pip install -r requirements.txt`."
        ) from exc
    return o3d


def discover_scans(scan_dir: Path, pattern: str) -> list[ScanRecord]:
    paths = sorted(Path(scan_dir).glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No scans found in {scan_dir} with pattern {pattern!r}.")
    return [ScanRecord(frame_id=_frame_id_from_path(path, index), path=path) for index, path in enumerate(paths)]


def _frame_id_from_path(path: Path, fallback: int) -> int:
    matches = re.findall(r"\d+", path.stem)
    if not matches:
        return fallback
    return int(matches[-1])


def read_point_cloud(path: Path):
    o3d = import_open3d()
    point_cloud = o3d.io.read_point_cloud(str(path))
    if point_cloud.is_empty():
        raise ValueError(f"Point cloud is empty or unreadable: {path}")
    return point_cloud


def write_point_cloud(path: Path, point_cloud) -> None:
    o3d = import_open3d()
    path.parent.mkdir(parents=True, exist_ok=True)
    ok = o3d.io.write_point_cloud(str(path), point_cloud)
    if not ok:
        raise IOError(f"Failed to write point cloud: {path}")
