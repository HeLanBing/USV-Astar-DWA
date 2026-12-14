#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""一键启动 WAM-V 可视化与路径跟随环境: map_tf_pub + rviz2 (+ 可选 los_pid, 默认 run_los:=false)。"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():#launch入口，配合return LaunchDescription[]
    pkg_share = get_package_share_directory('wamv_py_pkg')
    default_rviz = os.path.join(pkg_share, 'config', 'los_rviz.rviz')

    use_sim_time = ParameterValue(LaunchConfiguration('use_sim_time'), value_type=bool)
    speed_ref = ParameterValue(LaunchConfiguration('speed_ref'), value_type=float)#launchconfiguration的作用是获取输入参数的取值，得到的原始数据都是字符串所以要用ParameterValue来声明值的类型
    loop_waypoints = ParameterValue(LaunchConfiguration('loop_waypoints'), value_type=bool)
    use_rviz = LaunchConfiguration('use_rviz')
    run_los = LaunchConfiguration('run_los')
    rviz_config = LaunchConfiguration('rviz_config')

    return LaunchDescription([
        DeclareLaunchArgument(#DeclareLaunchArgument声明参数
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
            'run_los',
            default_value='false',
            description='Launch los_pid controller if true (default: false)',
        ),
        DeclareLaunchArgument(
            'rviz_config',
            default_value=default_rviz,
            description='Path to RViz2 config file',
        ),
        DeclareLaunchArgument(
            'speed_ref',
            default_value='1.0',
            description='Target cruise speed (m/s)',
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
        Node(
            package='wamv_py_pkg',
            executable='los_pid',
            name='los_follower',
            output='screen',
            parameters=[{
                'use_sim_time': use_sim_time,
                'speed_ref': speed_ref,
                'loop_waypoints': loop_waypoints,
            }],
            condition=IfCondition(run_los),#IfCondition为启动开关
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
# LaunchDescription 就是交给 ros2 launch 执行的一张“启动清单”，它唯一需要的就是一个装满各种“动作（Action）”的列表 [...]
# 列表里最常放的 5 类动作：
# 1. DeclareLaunchArgument（声明命令行参数）：
#    定义用户在终端可传的参数（如 key:=value）、默认值与说明，配合 LaunchConfiguration 读取取值。
# 2. Node（启动节点，最常用）：
#    启动具体的 ROS 2 节点，可配置 parameters（参数）、remappings（话题重映射）、condition（条件开关如 IfCondition）。
# 3. IncludeLaunchDescription（套娃调用其他 launch 文件）：
#    复用已有的 launch 文件并传入参数（例如 obstacle_world.launch.py 调用 competition.launch.py）。
# 4. OpaqueFunction（动态执行 Python 逻辑）：
#    需要在启动时把参数取出为真实字符串（.perform(context)）来做 if/else 判断、读文件等，再动态返回动作列表时使用。
# 5. 其他常用辅助动作（按需选用）：
#    - SetEnvironmentVariable：设置环境变量
#    - ExecuteProcess：直接执行普通终端命令
#    - GroupAction / PushRosNamespace：打包一组动作并统一加命名空间
#    - TimerAction / RegisterEventHandler：延时启动，或监听事件/进程退出后触发下一步动作
