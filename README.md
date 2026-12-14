# WAM-V 无人艇自主导航 · A* 全局规划与 DWA 局部避障

面向 ROS 2 Jazzy 和 Gazebo Harmonic 的 Python 功能包 `wamv_py_pkg`。在 RViz2 中点选目标后，无人艇利用 GPS、IMU 和激光雷达建立局部水域地图，规划全局路径，并根据实时扫描调整航速和转向。

## 导航流程

```text
GPS + IMU → map_tf_pub → TF 与地图原点
LiDAR → pointcloud_to_laserscan → /wamv/scan
TF + /wamv/scan → grid_mapper → /map 和 /costmap
TF + /costmap + /goal_pose → global_planner → /global_path
GPS + IMU + 地图原点 + /wamv/scan + /global_path → dwa_planner → 左右推进器推力
```

| 模块 | 方法 |
| --- | --- |
| [定位](wamv_py_pkg/map_tf_pub.py) | 经纬度转局部平面坐标、天线高度补偿、平面 TF |
| [建图](wamv_py_pkg/grid_mapper.py) | Log-Odds 栅格更新、欧氏距离变换、硬禁行区和软代价区 |
| [全局规划](wamv_py_pkg/global_planner.py) | 代价感知八邻域 A*、路径抽稀、重采样、平滑和自动重规划 |
| [局部避障与控制](wamv_py_pkg/dwa_planner.py) | 动态窗口采样、5 秒惯性轨迹预测、船体三圆碰撞检测、前馈与 PI 控制 |

主导航链路不订阅仿真真值里程计。独立对比节点 [los_pid.py](wamv_py_pkg/los_pid.py) 默认优先使用真值速度，不随主导航启动。

## 运行环境

开发环境为 Ubuntu 24.04、ROS 2 Jazzy、Gazebo Harmonic 和 [VRX](https://github.com/osrf/vrx)。需要已正常运行的 VRX 工作空间，以及 NumPy、SciPy、`pointcloud_to_laserscan`、RViz2 和 `rviz_satellite`。

仓库只提供导航功能包。原开发环境对工作空间中的 `vrx_gz` 和 `vrx_urdf` 做过本地修改，这些改动未随包发布。使用上游原版时，请先确认 WAM-V 的传感器话题、TF 和世界加载参数。下面的命令基于已有的 VRX 工作空间。

## 编译

将本包放在工作空间的 `src` 目录下，确保工作空间中只存在一份 `wamv_py_pkg`。

```bash
cd ~/vrx_ws
source /opt/ros/jazzy/setup.bash
source install/setup.bash
colcon build --packages-select wamv_py_pkg --merge-install --symlink-install
```

## 仿真演示

在终端 1 启动 [障碍测试场景](worlds/obstacle_avoidance.sdf)。

```bash
source ~/vrx_ws/install/setup.bash
ros2 launch wamv_py_pkg obstacle_world.launch.py
```

在终端 2 启动 [完整导航系统](launch/autonomy.launch.py)。

```bash
source ~/vrx_ws/install/setup.bash
ros2 launch wamv_py_pkg autonomy.launch.py
```

在 RViz2 中选择 **2D Goal Pose**，在地图上指定目标。观察 `/costmap`、`/global_path`、`/dwa/trajectories` 和 `/los/actual_path`。也可以在第二条启动命令末尾加上 `default_goal_x:=80.0 default_goal_y:=-20.0` 来预设目标，坐标单位为米。

## 当前限制

本项目用于仿真研究。未知区域在障碍膨胀范围外按零代价处理。雷达数据超时后，局部控制器会清空障碍点，重规划失败后仍可能跟踪旧路径。请勿直接用于实船自主航行。

## 许可

[Apache-2.0](LICENSE)
