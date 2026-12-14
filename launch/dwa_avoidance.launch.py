#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
一键启动 WAM-V DWA 局部实时避障可视化环境:
    map_tf_pub + pointcloud_to_laserscan + rviz2 + dwa_planner
用法:
    # 1. 先在终端 1 启动避障场景:
    ros2 launch wamv_py_pkg obstacle_world.launch.py
    # 2. 再在终端 2 启动 DWA 避障与 RViz2:
    ros2 launch wamv_py_pkg dwa_avoidance.launch.py
    # 若想先看 RViz2 不立即开船, 传入 run_dwa:=false:
    ros2 launch wamv_py_pkg dwa_avoidance.launch.py run_dwa:=false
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
    default_rviz = os.path.join(pkg_share, 'config', 'dwa_rviz.rviz')

    use_sim_time = ParameterValue(LaunchConfiguration('use_sim_time'), value_type=bool)
    speed_ref = ParameterValue(LaunchConfiguration('speed_ref'), value_type=float)
    loop_waypoints = ParameterValue(LaunchConfiguration('loop_waypoints'), value_type=bool)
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
            'loop_waypoints',
            default_value='false',
            description='Loop waypoints continuously if true',
        ),
        Node(
            package='wamv_py_pkg',
            executable='map_tf_pub',
            name='map_tf_pub',
            output='screen',
            parameters=[{'use_sim_time': use_sim_time}],
        ),
        # 官方 pointcloud_to_laserscan 节点: 将 3D 雷达点云转成 base_link 系 2D LaserScan (/wamv/scan)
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
                'angle_increment': math.radians(1.0),  # 360 线 (每 1 度一格, 细柱轮廓更清晰)
                'scan_time': 0.1,
                'range_min': 1.5,
                'range_max': 28.0,
                'use_inf': True,
                'inf_epsilon': 1.0,
            }],
        ),
        Node(
            package='wamv_py_pkg',
            executable='dwa_planner',
            name='dwa_local_planner',
            output='screen',
            parameters=[{
                'use_sim_time': use_sim_time,
                'speed_ref': speed_ref,
                'loop_waypoints': loop_waypoints,
                'scan_topic': '/wamv/scan',
            }],
            condition=IfCondition(run_dwa),
        ),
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
