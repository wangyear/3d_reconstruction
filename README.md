# Space_Lidar_Relative_Navigation

面向非合作航天器的 LiDAR-only 三维重建与相对位姿估计工程原型。

系统假设服务星携带激光雷达绕飞目标星，连续获得目标星的局部点云切片。工程目标是：

- 自主配准多帧局部 LiDAR 点云；
- 增量重建目标星三维点云模型；
- 输出每一帧目标星相对 LiDAR 的 6DoF 位姿；
- 在重建完成后，支持用固定重建模型对新的局部点云进行定位。

输出位姿定义为：

```text
T_L_T: Target frame -> LiDAR frame
p_L = T_L_T * p_T
```

即 4x4 SE(3) 矩阵：

```text
[ R  t ]
[ 0  1 ]
```

其中 `t` 是目标星坐标系原点在 LiDAR 坐标系下的位置，`R` 是目标星坐标系到 LiDAR 坐标系的旋转。

## 当前能力

- Windows 11 + Conda + Python 3.10 直接运行；
- 离线文件回放不依赖 ROS、CUDA、Linux；Jetson 实时输入可选使用 ROS 2；
- 支持 Open3D 可读取的点云格式，例如 `.pcd/.ply/.xyz/.xyzn/.xyzrgb`；
- 支持 EPOS-Lid `.3d/.pose` 数据转换；
- 建图模式：局部点云序列配准、关键帧融合、目标点云地图输出；
- 定位模式：使用已重建 `target_map.pcd`，对新局部点云解算 `T_L_T`；
- 前端配准：运动先验 ICP + 可选 FPFH/RANSAC 粗配准 + ICP 精配准；
- 局部子地图配准，降低大地图冗余对 ICP 的影响；
- 后端 pose graph 优化，支持回环候选检测、回环边验证和全局优化；
- 建图污染保护：融合门控、地图一致性检查、离群点裁剪；
- Open3D 实时可视化：灰色地图、黄色当前配准点云、蓝色 LiDAR 局部点云；
- Open3D 中按 `Y` 可显示/隐藏黄色配准点云；
- 输出建图过程 CSV、ICP 优化轨迹 CSV、轨迹图、质量图和误差评估。

## 安装

```powershell
conda env create -f environment.yml
conda activate space_lidar_nav
pip install -e .
```

如果环境已经存在：

```powershell
conda activate space_lidar_nav
pip install -r requirements.txt
pip install -e .
```

## EPOS-Lid 数据准备

EPOS-Lid 中：

- `.3d` 是文本点云，每行 `x y z`；
- 普通 scan 的点坐标在 LiDAR 坐标系；
- `target_model.3d` 是 CAD/模型生成的完整目标点云，坐标在 Target 坐标系；
- `.pose` 是真值，包含时间戳、目标相对 LiDAR 的平移和四元数；
- 本项目建图不依赖 `target_model.3d`，只读取局部 scan。

转换命令示例：

```powershell
python scripts\convert_epos_lid.py `
  --input data\EPOS-Lid\epos_dataset_i `
  --output data\EPOS-LiO
```

转换后建议目录：

```text
data/EPOS-LiO/
  scans/
    scan_000000.pcd
    scan_000001.pcd
    ...
  ground_truth.csv
```

`ground_truth.csv` 只用于误差评估，不参与建图配准。

## 建图模式

默认配置位于 `configs/default.yaml`，当前默认输入是：

```yaml
input:
  scan_dir: data/EPOS-LiO/scans/
  scan_glob: "*.pcd"
  ground_truth_csv: data/EPOS-LiO/ground_truth.csv
```

运行建图：

```powershell
python -m space_lidar_relative_navigation.cli run --config configs/default.yaml
```

也可以使用别名：

```powershell
python -m space_lidar_relative_navigation.cli map --config configs/default.yaml
```

覆盖输入输出目录：

```powershell
python -m space_lidar_relative_navigation.cli map `
  --config configs/default.yaml `
  --scan-dir data\EPOS-LiO\scans `
  --output outputs\epos_map
```

建图输出默认在 `outputs/demo/`：

- `poses_T_L_T.csv`：每帧估计位姿、配准质量和矩阵；
- `optimized_keyframe_poses.csv`：后端优化后的关键帧位姿；
- `mapping_process.csv`：每帧建图过程状态；
- `optimization_trace.csv`：ICP 每段迭代过程；
- `target_map.pcd`：最终重建目标点云地图；
- `trajectory_xy.png`：估计轨迹图；
- `registration_quality.png`：配准质量曲线；
- `metrics.json`：存在真值时生成总体误差。

## 定位模式

建图完成并得到 `target_map.pcd` 后，可以对新的局部点云序列进行定位。定位模式不会更新地图，也不会做回环优化，只解算每帧 `T_L_T`。

```powershell
python -m space_lidar_relative_navigation.cli localize `
  --config configs/default.yaml `
  --map outputs\01star4\target_map.pcd `
  --scan-dir data\01star4\pointcloud `
  --output outputs\01star4\localization
```

常用参数：

- `--map`：固定目标点云地图，通常是建图输出的 `target_map.pcd`；
- `--scan-dir`：新的局部 LiDAR 点云目录；
- `--output`：定位结果输出目录；
- `--max-frames`：只跑前 N 帧，方便快速测试；不限制帧数时不要写这个参数，`--max-frames 0` 表示处理 0 帧；
- `--no-live`：关闭 Open3D 实时可视化窗口，只在后台计算和保存结果；
- `--no-hold`：如果打开了 Open3D 窗口，程序结束后不继续停留等待关闭窗口。

定位模式输出：

- `poses_T_L_T.csv`：每帧定位位姿；
- `pose_errors.csv`：如果有真值，则输出每帧平移误差和旋转误差；
- `metrics.json`：总体 RMSE 和 mean 误差；
- `registration_quality.png`：定位质量曲线。

## Jetson / Orin Nano 定位部署

如果后期只在 Jetson 上运行定位模式，不需要把 PC 上所有建图中间结果都复制过去。最小运行文件包括：

- 项目源码：`src/space_lidar_relative_navigation/`；
- 配置文件：`configs/default.yaml`；
- Python 工程文件：`pyproject.toml` 或用于安装包的等价文件；
- 已经重建好的地图：例如 `outputs/01star4/target_map.pcd`；
- 新的局部 LiDAR 点云输入目录，或后期实现的传感器 `ScanSource` 接口；
- Python 依赖：`open3d`、`numpy`、`scipy`、`pandas`、`matplotlib`、`pyyaml`、`tqdm`。

Jetson 上建议关闭 Open3D 窗口，使用固定地图做后台定位：

```bash
python -m space_lidar_relative_navigation.cli localize \
  --config configs/default.yaml \
  --map outputs/01star4/target_map.pcd \
  --scan-dir data/incoming_scans \
  --output outputs/localization \
  --no-live \
  --no-hold
```

其中：

- `--no-live` 用于关闭实时 Open3D 可视化，节省 Jetson 的 CPU/GPU 和窗口系统资源；
- `--no-hold` 用于避免程序结束后还停在可视化窗口等待人工关闭；
- 如果已经使用 `--no-live`，通常也可以继续保留 `--no-hold`，它不会影响定位结果。

## Livox HAP ROS 2 实时输入

实时模式保留文件回放模式，并通过 `input.source` 选择输入来源：

- `file`：默认模式，读取 `scan_dir` 中的 PCD/PLY 等点云文件；
- `livox_ros2`：订阅 `livox_ros_driver2/msg/CustomMsg`；适用于官方 Livox ROS 驱动；
- `pointcloud2_ros2`：订阅标准 `sensor_msgs/msg/PointCloud2`，适用于 Nano 当前的 HAP 驱动。

当前 Nano 的 `lidar_node` 在 `ROS_DOMAIN_ID=14` 发布 `/sensors/lidar/points_raw`，类型为 `sensor_msgs/msg/PointCloud2`，字段为 `x/y/z/intensity/tag/timestamp`。本项目的 `pointcloud2_ros2` 输入保留该逐点 `timestamp` 字段；它不是已经去畸变的点云。当前版本仍未启用 IMU 去畸变，配准仍使用既有的点云 ICP 前端。

实际配置示例位于 `configs/hap_ros2.yaml`。实时运行前应让项目进程加载 ROS 2 环境，并使用正确的域号：

```bash
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID=14

# 建图：Ctrl+C 后保存已完成帧的结果；--max-frames 可用于台架测试。
python -m space_lidar_relative_navigation.cli map \
  --config configs/hap_ros2.yaml \
  --source pointcloud2_ros2 \
  --lidar-topic /sensors/lidar/points_raw \
  --ros-domain-id 14 \
  --output outputs/hap_map \
  --no-live \
  --no-hold

# 固定地图实时定位。
python -m space_lidar_relative_navigation.cli localize \
  --config configs/hap_ros2.yaml \
  --map outputs/hap_map/target_map.pcd \
  --source pointcloud2_ros2 \
  --lidar-topic /sensors/lidar/points_raw \
  --ros-domain-id 14 \
  --output outputs/hap_localization \
  --no-live \
  --no-hold
```

实时运行前，在 Nano 上先执行：

```bash
export ROS_DOMAIN_ID=14
ros2 topic list -t | grep -E 'lidar|point'
ros2 topic info -v /sensors/lidar/points_raw
ros2 topic echo --once /sensors/lidar/points_raw --field fields
```

确认点云话题类型为 `sensor_msgs/msg/PointCloud2`，并保留 `timestamp` 字段。`/lidar/points_roi` 与 `/lidar/target_cloud` 是下游处理结果，已经不含逐点时间，不能作为本项目的原始建图输入。接收器使用长度为 `input.ros2.queue_size` 的最新帧队列；当处理速度跟不上 HAP 数据时会丢弃过期帧，并在运行总结中输出接收帧数、丢帧数和 IMU 样本数。

## 本地桌面控制台

项目提供 Tkinter 原生桌面界面，不使用网页 GUI。它适合在 Windows 工作站上进行参数调节、文件回放、启动 Livox 测试、查看实时日志，并控制现有 Open3D 原生三维窗口：

```powershell
python -m space_lidar_relative_navigation.cli desktop `
  --config configs/default.yaml
```

也可以使用安装后的命令：

```powershell
space-lidar-nav-ui
```

界面可设置建图/定位模式、文件或 Livox ROS 2 输入、输入输出路径、HAP 话题名、关键 ICP 参数、关键帧阈值、队列长度和 Open3D 实时显示。点击 `Start` 后，算法会在独立子进程中运行，避免桌面窗口和 Open3D 争用窗口上下文；`Stop` 会发送中断信号并保存已完成帧的结果。

桌面控制台不是机载运行界面。Nano 通常采用无 GUI 的 ROS 2 节点运行，负责订阅 HAP、执行建图或定位，并向其他机载节点发布位姿和状态；Windows GUI 用于台架调试、参数生成和离线分析。

## 可视化说明

建图或定位时，如果 `runtime.live_visualization: true`，会弹出 Open3D 窗口。

颜色含义：

- 灰色：已融合的目标三维点云地图；
- 黄色：当前帧经过配准后放到地图坐标系中的点云；
- 蓝色：当前 LiDAR 坐标系下的局部点云预览；
- 红色状态点：当前帧配准被拒绝；
- 橙色状态点：当前帧跟踪成功，但未允许融合进地图；
- 绿色/紫色/蓝色状态点：后端回环、优化相关事件。

交互：

- 鼠标左键拖动旋转视角；
- 鼠标滚轮缩放；
- 鼠标右键平移；
- 按 `Y` 显示或隐藏黄色点云，方便单独观察灰色重建模型。

## 回环与后端优化

建图结束后会基于关键帧构建 pose graph：

- odometry edge：相邻关键帧之间的前端里程计约束；
- loop candidate：根据关键帧估计位置接近、且间隔足够远筛出的回环候选；
- loop edge：候选经过 ICP 验证后，fitness 和 RMSE 达标才加入；
- global optimization：如果存在回环边，则执行全局位姿图优化并重建地图。

运行结束 summary 中的字段：

- `keyframes`：进入地图的关键帧数量；
- `backend_odometry_edges`：相邻关键帧约束数量，通常约为 `keyframes - 1`；
- `backend_loop_candidates`：检测到的回环候选数量；
- `backend_loop_edges`：最终接受的回环边数量；
- `registration_rejected_frames`：前端配准被拒绝的帧数；
- `fusion_rejected_frames`：配准通过但禁止融合的帧数；
- `fusion_filtered_points_removed`：融合前被地图一致性过滤裁掉的点数。

命令行会输出类似：

```text
[backend] Loop candidate: kf 42 -> kf 31
[backend] Loop accepted: kf 42 -> kf 31, fitness=0.981, rmse=0.069
[backend] Global optimization started: odometry_edges=99, loop_edges=14
[backend] Global optimization finished; rebuilding target map.
```

## 建图污染保护

从约第 170 帧之后，如果新配准点云局部污染地图，当前版本会使用两层保护：

1. 配准质量门控：fitness、RMSE、平移步长、旋转步长；
2. 地图一致性过滤：检查新点到已有地图的最近邻距离，裁掉远离地图的离群点。

相关配置：

```yaml
mapping:
  min_fusion_fitness: 0.35
  max_fusion_rmse: 0.16
  max_fusion_translation_step_m: 0.80
  max_fusion_rotation_step_deg: 20.0
  enable_fusion_consistency_check: true
  fusion_consistency_min_keyframes: 30
  fusion_overlap_distance_m: 0.10
  min_fusion_overlap_ratio: 0.55
  filter_fusion_outliers: true
  min_filtered_fusion_points: 200
```

如果仍有少量污染，可以继续收紧：

```yaml
fusion_overlap_distance_m: 0.08
```

如果误删了真实新结构，可以放宽：

```yaml
fusion_overlap_distance_m: 0.12
```

检查第 170 帧附近的融合状态：

```powershell
Import-Csv outputs\demo\mapping_process.csv |
  Where-Object { [int]$_.frame_id -ge 160 } |
  Select-Object frame_id,used_as_keyframe,fusion_status,fusion_reason,fusion_overlap_ratio,fusion_outlier_ratio,fused_points,fitness,inlier_rmse
```


## 三维重建模型质量评估

建图结束后会自动生成 `map_quality.json`，用于评估 `target_map.pcd` 的几何质量。该评估只在建图完成后运行，不参与前端配准、地图融合或回环优化。

### 非合作目标：无 CAD / 无参考模型

如果没有 CAD 或真值模型，`map_quality.json` 的 `mode` 为 `reference_free`。此时评估的是点云自洽性：

- `nearest_neighbor`：最近邻距离分布，用于观察点云密度、稀疏区域和离群点；
- `local_thickness`：局部 PCA 厚度，表面越厚通常说明有重影、错层或污染；
- `axis_aligned_extent_m`：重建点云包围盒尺寸；
- `outlier_ratio`：基于最近邻距离的粗略离群比例。

### 合作目标：有 CAD / 参考点云模型

如果有 CAD 模型，可以直接传入参考点云 `.pcd/.ply/.xyz`，也可以传入网格模型 `.glb/.gltf/.obj/.stl`。网格模型会在评估时自动采样成点云，不参与建图。

```yaml
evaluation:
  reference_model_path: data/reference/target_model.glb
  reference_model_sample_points: 100000
  map_quality_distance_threshold_m: 0.10
```

或命令行传入：

```powershell
python -m space_lidar_relative_navigation.cli map `
  --config configs/default.yaml `
  --reference-model data/reference/target_model.glb
```

此时 `map_quality.json` 的 `mode` 为 `reference_model`，并额外输出：

- `accuracy_mean_m`：重建点到 CAD/参考模型的平均距离，越小越好；
- `completeness_mean_m`：CAD/参考模型到重建点云的平均距离，越小表示覆盖越完整；
- `chamfer_mean_m`：双向平均距离；
- `hausdorff_approx_m`：近似最坏距离，对局部严重偏差敏感；
- `precision`：重建点中有多少比例落在阈值内；
- `recall`：参考模型中有多少比例被重建覆盖；
- `f_score`：precision 和 recall 的综合指标，越接近 1 越好。

注意：如果建图坐标系由第一帧定义，而 CAD 模型在真实目标坐标系下，二者需要先处于同一坐标系，否则几何距离指标没有物理意义。当前 `reference_model_path` 只用于评估，不会参与建图算法。


### CAD/GLB 与重建点云坐标系对齐

如果 `map_quality.json` 中 CAD 距离误差很大，通常说明 CAD 模型坐标系和重建地图坐标系没有对齐。可以使用独立命令先把 CAD/GLB 采样点云配准到 `target_map.pcd`：

```powershell
python -m space_lidar_relative_navigation.cli align-reference `
  --config configs/default.yaml `
  --map outputs/01star4/target_map.pcd `
  --reference-model data/ref_models/target.glb `
  --output outputs/01star4/reference_alignment `
  --visualize
```

输出文件：

- `aligned_reference_model.pcd`：已经变换到重建地图坐标系下的 CAD 采样点云；
- `reference_to_map_transform.json`：`T_map_ref`，表示 reference/CAD 坐标系到重建 map 坐标系的 4x4 变换；
- `reference_overlay.ply`：灰色重建点云 + 黄色对齐 CAD 点云的叠加结果。

Open3D 可视化中，灰色是重建点云，黄色是对齐后的 CAD/参考点云。

## 坐标系约定

Open3D 配准输出的 transformation 表示：

```text
source -> target
```

本工程中：

- source：当前 LiDAR 局部点云，坐标系为 `L`；
- target：重建地图坐标系，记为 `T`；
- ICP 结果：`T_T_L`，即 LiDAR frame -> Target/map frame；
- 项目输出：`T_L_T = inverse(T_T_L)`。

注意：纯 LiDAR-only 建图没有 CAD 或标志点时，重建地图坐标系 `T` 默认由第一帧初始化决定。若与 EPOS 真值的物理 target frame 比较，评估模块会按配置执行固定 SE(3) 对齐：

```yaml
evaluation:
  align_estimated_map_frame: true
```

## 真实 LiDAR 接入

当前版本已经预留传感器接口，不再只绑定文件目录。默认仍使用 `FileScanSource` 从目录读取点云；后期实际雷达只需要实现一个 `ScanSource`，持续产出 `PointCloudFrame`。

接口位置：

- `src/space_lidar_relative_navigation/data_types.py`
- `src/space_lidar_relative_navigation/io/scan_source.py`

示例：

```python
import numpy as np

from space_lidar_relative_navigation.data_types import PointCloudFrame
from space_lidar_relative_navigation.io.open3d_io import import_open3d
from space_lidar_relative_navigation.slam.pipeline import run_pipeline


def xyz_to_open3d_cloud(xyz):
    o3d = import_open3d()
    xyz = np.asarray(xyz, dtype=float).reshape(-1, 3)
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(xyz)
    return cloud


def sensor_source(lidar):
    frame_id = 0
    while True:
        xyz = lidar.read_xyz_points()  # N x 3, unit: meter, frame: LiDAR
        yield PointCloudFrame(
            frame_id=frame_id,
            cloud=xyz_to_open3d_cloud(xyz),
            source_id="real_lidar",
            timestamp_s=getattr(lidar, "timestamp_s", None),
        )
        frame_id += 1


summary = run_pipeline(config, scan_source=sensor_source(lidar))
```

实际接入要求：

- 每帧必须是局部点云，不是完整目标模型；
- 坐标必须在 LiDAR 坐标系；
- 单位统一为米；
- 当前最低要求只需要 `x y z`；
- 强度、ring、逐点时间戳可以后续扩展到 `PointCloudFrame`。

定位模式也支持同样接口：

```python
summary = run_localization(config, map_path, scan_source=sensor_source(lidar))
```

## 主要配置

```yaml
preprocess:
  voxel_size: 0.08

registration:
  icp_method: point_to_plane
  max_correspondence_distance: 0.35
  min_fitness: 0.18
  max_rmse: 0.45
  prefer_motion_prior: true

mapping:
  keyframe_translation_m: 0.15
  keyframe_rotation_deg: 4.0
  map_voxel_size: 0.05
  local_submap_keyframes: 8

backend:
  enable_pose_graph_optimization: true
  loop_min_keyframe_separation: 10
  loop_search_distance_m: 1.0
  loop_min_fitness: 0.25
  loop_max_rmse: 0.20

runtime:
  max_frames: 500
  live_visualization: true
  hold_live_visualization: true
  save_process_html: false
```

## 工程结构

```text
Space_Lidar_Relative_Navigation/
  configs/
    default.yaml
  data/
    EPOS-LiO/
      scans/
      ground_truth.csv
  outputs/
    demo/
  scripts/
    convert_epos_lid.py
  src/
    space_lidar_relative_navigation/
      cli.py
      config.py
      data_types.py
      transforms.py
      visualization.py
      io/
        open3d_io.py
        scan_source.py
      simulation/
        spacecraft.py
      slam/
        preprocessing.py
        registration.py
        mapping.py
        pose_graph.py
        pose_io.py
        pipeline.py
        localization.py
        evaluation.py
  tests/
```

## 当前限制

- 第一帧默认定义重建地图坐标系，因此 LiDAR-only 建图结果与物理 target frame 存在一个固定坐标规范自由度；
- 目前不依赖 CAD 模型，`target_model.3d` 只可用于外部对照，不参与算法；
- 回环检测当前基于估计轨迹的空间接近关系，后续可加入 Scan Context、FPFH place recognition 或学习式地点识别；
- 当前后端优化在建图流程结束后执行，后续可改成在线滑窗/增量 pose graph；
- 真实传感器接入接口已预留，但具体 SDK、UDP、串口或硬件同步逻辑需要按实际雷达型号实现。
