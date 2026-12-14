#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
WAM-V 位姿重置 ROS 2 服务端节点
===============================
- 提供服务: /reset_wamv (std_srvs/srv/Trigger)
- 调用后:
    1. 将左右推进器推力清零
    2. 调用 Gazebo /world/<world>/set_pose 服务, 将 wamv 重置到目标坐标与航向
       默认: (x=0.0, y=0.0, z=0.0), yaw=0.0 rad (正东 +X 方向)
"""

import math
import subprocess

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64
from std_srvs.srv import Trigger


class ResetWamvServer(Node):
    def __init__(self):
        super().__init__('reset_wamv_server')

        self.declare_parameter('world', 'sydney_regatta')
        self.declare_parameter('model_name', 'wamv')
        self.declare_parameter('x', 0.0)
        self.declare_parameter('y', 0.0)
        self.declare_parameter('z', 0.0)
        self.declare_parameter('yaw', 0.0)  # rad, 0.0 = 正东 (+X)
        self.declare_parameter('service_name', '/reset_wamv')
        self.declare_parameter('left_cmd_topic', '/wamv/thrusters/left/thrust')
        self.declare_parameter('right_cmd_topic', '/wamv/thrusters/right/thrust')

        self.world = str(self.get_parameter('world').value)
        self.model_name = str(self.get_parameter('model_name').value)
        self.x = float(self.get_parameter('x').value)
        self.y = float(self.get_parameter('y').value)
        self.z = float(self.get_parameter('z').value)
        self.yaw = float(self.get_parameter('yaw').value)
        service_name = str(self.get_parameter('service_name').value)
        left_topic = str(self.get_parameter('left_cmd_topic').value)
        right_topic = str(self.get_parameter('right_cmd_topic').value)

        self.left_pub = self.create_publisher(Float64, left_topic, 10)
        self.right_pub = self.create_publisher(Float64, right_topic, 10)
        self.srv = self.create_service(Trigger, service_name, self.handle_reset)

        self.get_logger().info(
            f'重置服务已就绪: {service_name} -> '
            f'world={self.world}, model={self.model_name}, '
            f'pos=({self.x}, {self.y}, {self.z}), yaw={math.degrees(self.yaw):.1f}deg'
        )

    def handle_reset(self, _request, response):
        # 1. 先把左右推进器推力清零
        self.left_pub.publish(Float64(data=0.0))
        self.right_pub.publish(Float64(data=0.0))

        # 2. 调用 Gazebo 的 set_pose 服务瞬移船体
        qz = math.sin(self.yaw * 0.5)
        qw = math.cos(self.yaw * 0.5)
        gz_service = f'/world/{self.world}/set_pose'
        req_str = (
            f"name: '{self.model_name}', "
            f"position: {{x: {self.x}, y: {self.y}, z: {self.z}}}, "
            f"orientation: {{x: 0.0, y: 0.0, z: {qz:.6f}, w: {qw:.6f}}}"
        )

        cmd = [
            'gz', 'service',
            '-s', gz_service,
            '--reqtype', 'gz.msgs.Pose',
            '--reptype', 'gz.msgs.Boolean',
            '--timeout', '3000',
            '--req', req_str,
        ]

        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=5.0)
        except Exception as exc:
            response.success = False
            response.message = f'调用 gz service 异常: {exc}'
            self.get_logger().error(response.message)
            return response

        if res.returncode == 0 and 'true' in res.stdout.lower():
            response.success = True
            response.message = (
                f'已将 {self.model_name} 重置到 ({self.x}, {self.y}, {self.z}), '
                f'yaw={math.degrees(self.yaw):.1f}deg (正东为 0deg)'
            )
            self.get_logger().info(response.message)
        else:
            response.success = False
            err_detail = (res.stderr or res.stdout).strip()
            response.message = f'重置失败 (code={res.returncode}): {err_detail}'
            self.get_logger().error(response.message)

        return response


def main(args=None):
    rclpy.init(args=args)
    node = ResetWamvServer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
