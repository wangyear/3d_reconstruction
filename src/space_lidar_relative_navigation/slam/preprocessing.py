from __future__ import annotations

from space_lidar_relative_navigation.config import PreprocessConfig
from space_lidar_relative_navigation.io.open3d_io import import_open3d


def preprocess_point_cloud(point_cloud, config: PreprocessConfig):
    o3d = import_open3d()
    processed = o3d.geometry.PointCloud(point_cloud)

    if config.voxel_size > 0:
        processed = processed.voxel_down_sample(config.voxel_size)

    if config.remove_outliers and len(processed.points) >= config.nb_neighbors:
        processed, _ = processed.remove_statistical_outlier(
            nb_neighbors=config.nb_neighbors,
            std_ratio=config.std_ratio,
        )

    if config.estimate_normals:
        radius = max(config.voxel_size * config.normal_radius_factor, 1e-6)
        processed.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(
                radius=radius,
                max_nn=config.max_nn,
            )
        )
        if len(processed.points) > config.max_nn:
            try:
                processed.orient_normals_consistent_tangent_plane(config.max_nn)
            except RuntimeError:
                processed.normalize_normals()

    return processed


def copy_transformed(point_cloud, transform):
    o3d = import_open3d()
    copied = o3d.geometry.PointCloud(point_cloud)
    copied.transform(transform)
    return copied
