#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
一键启动 WAM-V 完整自主导航系统 (含 RViz2 卫星底图 + 2D Goal Pose 下发目标):
    map_tf_pub + pointcloud_to_laserscan + grid_mapper + global_planner + dwa_planner + rviz2

用法:
    # 1. 先在终端 1 启动仿真世界 (任选其一):
    #    (a) 轻量避障测试关卡:
    ros2 launch wamv_py_pkg obstacle_world.launch.py
    #    (b) 真实悉尼赛艇湖岸线场景 (与卫星底图湖岸线严格对齐):
    ros2 launch vrx_gz competition.launch.py world:=sydney_regatta

    # 2. 在终端 2 启动完整自主导航 (在 RViz2 卫星地图上用 "2D Goal Pose" 点击下发目标):
    ros2 launch wamv_py_pkg autonomy.launch.py

    # 3. 启动时直接指定自动目标点, 或为实艇指定固定场地原点:
    ros2 launch wamv_py_pkg autonomy.launch.py default_goal_x:=80.0 default_goal_y:=-20.0
    ros2 launch wamv_py_pkg autonomy.launch.py origin_lat:=-33.724223 origin_lon:=150.679736
"""

import math
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    pkg_share = get_package_share_directory('wamv_py_pkg')
    default_rviz = os.path.join(pkg_share, 'config', 'autonomy_rviz.rviz')

    use_sim_time = ParameterValue(LaunchConfiguration('use_sim_time'), value_type=bool)
    speed_ref = ParameterValue(LaunchConfiguration('speed_ref'), value_type=float)
    default_goal_x = ParameterValue(LaunchConfiguration('default_goal_x'), value_type=float)
    default_goal_y = ParameterValue(LaunchConfiguration('default_goal_y'), value_type=float)
    origin_lat = ParameterValue(LaunchConfiguration('origin_lat'), value_type=float)
    origin_lon = ParameterValue(LaunchConfiguration('origin_lon'), value_type=float)
    use_rviz = LaunchConfiguration('use_rviz')
    run_dwa = LaunchConfiguration('run_dwa')
    rviz_config = LaunchConfiguration('rviz_config')

    return LaunchDescription([
        DeclareLaunchArgument(
            'use_sim_time',
            default_value='true',
            description='Use simulation (Gazebo) clock if true',
        ),
        DeclareLaunchArgument(
            'use_rviz',
            default_value='true',
            description='Launch RViz2 if true',
        ),
        DeclareLaunchArgument(
            'run_dwa',
            default_value='true',
            description='Launch dwa_planner node if true',
        ),
        DeclareLaunchArgument(
            'rviz_config',
            default_value=default_rviz,
            description='Path to RViz2 config file',
        ),
        DeclareLaunchArgument(
            'speed_ref',
            default_value='1.2',
            description='Target max cruise speed (m/s)',
        ),
        DeclareLaunchArgument(
            'default_goal_x',
            default_value='nan',
            description='Optional startup goal X in map frame (nan = wait for RViz2 2D Goal Pose)',
        ),
        DeclareLaunchArgument(
            'default_goal_y',
            default_value='nan',
            description='Optional startup goal Y in map frame (nan = wait for RViz2 2D Goal Pose)',
        ),
        DeclareLaunchArgument(
            'origin_lat',
            default_value='0.0',
            description='Optional fixed map origin latitude (0.0 = auto-lock on first GPS)',
        ),
        DeclareLaunchArgument(
            'origin_lon',
            default_value='0.0',
            description='Optional fixed map origin longitude (0.0 = auto-lock on first GPS)',
        ),
        # 1. TF、统一地图原点与卫星底图锚点发布 (map -> base_link + /wamv/map_origin + /wamv/satellite_fix)
        Node(
            package='wamv_py_pkg',
            executable='map_tf_pub',
            name='map_tf_pub',
            output='screen',
            parameters=[{
                'use_sim_time': use_sim_time,
                'origin_lat': origin_lat,
                'origin_lon': origin_lon,
            }],
        ),
        # 2. 官方 pointcloud_to_laserscan: 3D 点云 -> base_link 系 2D LaserScan (/wamv/scan)
        Node(
            package='pointcloud_to_laserscan',
            executable='pointcloud_to_laserscan_node',
            name='pointcloud_to_laserscan',
            output='screen',
            remappings=[
                ('cloud_in', '/wamv/sensors/lidars/lidar_wamv_sensor/points'),
                ('scan', '/wamv/scan'),
            ],
            parameters=[{
                'use_sim_time': use_sim_time,
                'target_frame': 'wamv/wamv/base_link',
                'transform_tolerance': 1.0,
                'min_height': 0.40,
                'max_height': 5.0,
                'angle_min': -math.pi,
                'angle_max': math.pi,
                'angle_increment': math.radians(1.0),
                'scan_time': 0.1,
                'range_min': 1.5,
                'range_max': 28.0,
                'use_inf': True,
                'inf_epsilon': 1.0,
            }],
        ),
        # 3. 实时 2D 占据栅格建图与两层欧氏膨胀 (/map + /costmap)
        Node(
            package='wamv_py_pkg',
            executable='grid_mapper',
            name='grid_mapper',
            output='screen',
            parameters=[{
                'use_sim_time': use_sim_time,
                'scan_topic': '/wamv/scan',
            }],
        ),
        # 4. 代价感知 8 邻域 A* 全局规划与自动重规划 (/goal_pose + /costmap -> /global_path)
        Node(
            package='wamv_py_pkg',
            executable='global_planner',
            name='global_planner',
            output='screen',
            parameters=[{
                'use_sim_time': use_sim_time,
                'default_goal_x': default_goal_x,
                'default_goal_y': default_goal_y,
            }],
        ),
        # 5. 升级版 DWA 局部避障与密集路径跟踪 (订阅 /global_path + /wamv/scan)
        Node(
            package='wamv_py_pkg',
            executable='dwa_planner',
            name='dwa_local_planner',
            output='screen',
            parameters=[{
                'use_sim_time': use_sim_time,
                'speed_ref': speed_ref,
                'scan_topic': '/wamv/scan',
                'path_topic': '/global_path',
                'wait_for_path': True,
                'dwa_lookahead': 12.0,
            }],
            condition=IfCondition(run_dwa),
        ),
        # 6. RViz2 可视化与 2D Goal Pose 交互界面
        Node(
            package='rviz2',
            executable='rviz2',
            name='rviz2',
            output='screen',
            arguments=['-d', rviz_config],
            parameters=[{'use_sim_time': use_sim_time}],
            condition=IfCondition(use_rviz),
        ),
    ])
