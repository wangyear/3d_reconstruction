from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Protocol

from space_lidar_relative_navigation.data_types import PointCloudFrame
from space_lidar_relative_navigation.io.open3d_io import discover_scans, read_point_cloud


class ScanSource(Protocol):
    """Stream local LiDAR point clouds from files, simulators, or a live sensor."""

    def __iter__(self) -> Iterator[PointCloudFrame]:
        ...


class FileScanSource:
    def __init__(self, scan_dir: Path, pattern: str):
        self.records = discover_scans(scan_dir, pattern)

    def __len__(self) -> int:
        return len(self.records)

    def __iter__(self) -> Iterator[PointCloudFrame]:
        for record in self.records:
            yield PointCloudFrame(
                frame_id=record.frame_id,
                cloud=read_point_cloud(record.path),
                source_id=str(record.path),
            )


def scan_source_total(source: ScanSource, max_frames: int | None) -> int | None:
    try:
        total = len(source)  # type: ignore[arg-type]
    except TypeError:
        total = None
    if total is None:
        return max_frames
    if max_frames is None:
        return total
    return min(total, max(0, max_frames))


def iter_scan_source(source: ScanSource, max_frames: int | None = None) -> Iterator[tuple[int, PointCloudFrame]]:
    for index, frame in enumerate(source):
        if max_frames is not None and index >= max(0, max_frames):
            break
        yield index, frame
