#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
一键启动 WAM-V 局部实时避障测试场景 (obstacle_avoidance.sdf)
用法:
    ros2 launch wamv_py_pkg obstacle_world.launch.py
可选参数:
    headless:=true              # 无界面纯后台仿真
    paused:=true                # 启动时暂停
    wsl_software_rendering:=true
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    wamv_pkg_share = get_package_share_directory('wamv_py_pkg')
    vrx_gz_share = get_package_share_directory('vrx_gz')

    world_path = os.path.join(wamv_pkg_share, 'worlds', 'obstacle_avoidance.sdf')

    headless_arg = DeclareLaunchArgument(
        'headless',
        default_value='False',
        description='True to run Gazebo headless (no GUI).',
    )
    paused_arg = DeclareLaunchArgument(
        'paused',
        default_value='False',
        description='True to start Gazebo paused.',
    )
    wsl_sw_arg = DeclareLaunchArgument(
        'wsl_software_rendering',
        default_value='false',
        description='WSLg rendering mode: false (GPU), true (CPU), auto.',
    )
    extra_gz_arg = DeclareLaunchArgument(
        'extra_gz_args',
        default_value='--render-engine ogre',
        description='Extra arguments forwarded to gz sim.',
    )

    competition_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(vrx_gz_share, 'launch', 'competition.launch.py')
        ),
        launch_arguments={
            'world': world_path,
            'headless': LaunchConfiguration('headless'),
            'paused': LaunchConfiguration('paused'),
            'wsl_software_rendering': LaunchConfiguration('wsl_software_rendering'),
            'extra_gz_args': LaunchConfiguration('extra_gz_args'),
        }.items(),
    )

    return LaunchDescription([
        headless_arg,
        paused_arg,
        wsl_sw_arg,
        extra_gz_arg,
        competition_launch,
    ])
