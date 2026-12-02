from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from space_lidar_relative_navigation.config import MappingConfig
from space_lidar_relative_navigation.io.open3d_io import import_open3d
from space_lidar_relative_navigation.slam.preprocessing import copy_transformed
from space_lidar_relative_navigation.transforms import relative_pose_delta_deg_m


@dataclass(slots=True)
class Keyframe:
    frame_id: int
    cloud_lidar: object
    t_target_lidar: np.ndarray


class IncrementalTargetMap:
    def __init__(self, config: MappingConfig):
        self.config = config
        self._cloud = None
        self._keyframes: list[Keyframe] = []
        self._last_keyframe_t_target_lidar: np.ndarray | None = None

    @property
    def cloud(self):
        if self._cloud is None:
            raise RuntimeError("Target map has not been initialized.")
        return self._cloud

    def initialize(self, first_scan_lidar_cloud, t_target_lidar: np.ndarray, frame_id: int = 0) -> None:
        first_keyframe = copy_transformed(first_scan_lidar_cloud, t_target_lidar)
        self._keyframes = [
            Keyframe(
                frame_id=frame_id,
                cloud_lidar=import_open3d().geometry.PointCloud(first_scan_lidar_cloud),
                t_target_lidar=np.asarray(t_target_lidar, dtype=float),
            )
        ]
        self._cloud = first_keyframe
        self._last_keyframe_t_target_lidar = np.asarray(t_target_lidar, dtype=float)
        self._downsample()

    @property
    def keyframes(self) -> list[Keyframe]:
        return list(self._keyframes)

    @property
    def local_submap(self):
        if not self._keyframes:
            return self.cloud

        o3d = import_open3d()
        selected_keyframes = self._keyframes[-max(1, self.config.local_submap_keyframes):]
        submap = o3d.geometry.PointCloud()
        for keyframe in selected_keyframes:
            submap += copy_transformed(keyframe.cloud_lidar, keyframe.t_target_lidar)
        if self.config.local_submap_voxel_size > 0:
            submap = submap.voxel_down_sample(self.config.local_submap_voxel_size)
        if submap.has_normals():
            submap.normalize_normals()
        return submap

    def should_integrate(self, t_target_lidar: np.ndarray) -> bool:
        if self._last_keyframe_t_target_lidar is None:
            return True
        translation, rotation = relative_pose_delta_deg_m(
            t_target_lidar,
            self._last_keyframe_t_target_lidar,
        )
        return (
            translation >= self.config.keyframe_translation_m
            or rotation >= self.config.keyframe_rotation_deg
        )

    def integrate(self, scan_lidar_cloud, t_target_lidar: np.ndarray, frame_id: int | None = None) -> bool:
        if not self.should_integrate(t_target_lidar):
            return False
        o3d = import_open3d()
        scan_target_cloud = copy_transformed(scan_lidar_cloud, t_target_lidar)
        self._keyframes.append(
            Keyframe(
                frame_id=len(self._keyframes) if frame_id is None else frame_id,
                cloud_lidar=o3d.geometry.PointCloud(scan_lidar_cloud),
                t_target_lidar=np.asarray(t_target_lidar, dtype=float),
            )
        )
        self._cloud = self.cloud + scan_target_cloud
        self._last_keyframe_t_target_lidar = np.asarray(t_target_lidar, dtype=float)
        self._downsample()
        if self.cloud.has_normals():
            self.cloud.normalize_normals()
        return True

    def rebuild_from_keyframe_poses(self, optimized_t_target_lidar: list[np.ndarray]) -> None:
        if len(optimized_t_target_lidar) != len(self._keyframes):
            raise ValueError("Optimized pose count must match keyframe count.")
        o3d = import_open3d()
        rebuilt = o3d.geometry.PointCloud()
        updated_keyframes = []
        for keyframe, pose in zip(self._keyframes, optimized_t_target_lidar):
            pose = np.asarray(pose, dtype=float)
            rebuilt += copy_transformed(keyframe.cloud_lidar, pose)
            updated_keyframes.append(
                Keyframe(
                    frame_id=keyframe.frame_id,
                    cloud_lidar=keyframe.cloud_lidar,
                    t_target_lidar=pose,
                )
            )
        self._keyframes = updated_keyframes
        self._cloud = rebuilt
        if self._keyframes:
            self._last_keyframe_t_target_lidar = self._keyframes[-1].t_target_lidar
        self._downsample()

    def _downsample(self) -> None:
        if self.config.map_voxel_size > 0 and self._cloud is not None:
            self._cloud = self._cloud.voxel_down_sample(self.config.map_voxel_size)
