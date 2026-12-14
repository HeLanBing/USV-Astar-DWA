#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""TF 与地图原点发布节点:
- 发布 map -> wamv/wamv/base_link (20 Hz):
    * 默认采用 2D 平面化姿态 (仅保留水平航向 yaw, 剥离波浪引起的横摇 Roll / 纵摇 Pitch)
    * 补偿 GPS 天线高置杆臂 (z = 1.3 m) 在波浪摇摆时的水平摆动, 并做轻量低通平滑
    * 避免 RViz2 中船模随波浪剧烈摇摆或原地晃动, 同时提升 2D 建图清晰度
- 锁存发布 /wamv/map_origin (TRANSIENT_LOCAL, 供规划/控制节点统一坐标系原点)
- 定时发布 /wamv/satellite_fix (1 Hz, 锚定在 map 原点, 供 rviz_satellite 显示无抖动卫星底图)
"""

import math

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
import tf2_ros
from geometry_msgs.msg import Quaternion, TransformStamped
from sensor_msgs.msg import Imu, NavSatFix, NavSatStatus


def normalize_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


class MapTfPub(Node):
    def __init__(self):
        super().__init__('map_tf_pub')
        # 可选固定场地原点 (实艇或固定湖区可显式指定; 保持 0.0 则自动锁定首帧 GPS)
        self.declare_parameter('origin_lat', 0.0)
        self.declare_parameter('origin_lon', 0.0)
        # 2D 平面化 TF 与防波浪晃动参数
        self.declare_parameter('planar_tf', True)          # True: 仅发布纯 yaw 水平姿态, 消除波浪横纵摇
        self.declare_parameter('gps_antenna_z', 1.3)       # GPS 天线相对 base_link 高度 (m), 用于扣除摇摆摆幅
        self.declare_parameter('pos_smooth_alpha', 0.45)   # GPS 位置一阶低通系数 (20Hz 下滞后 <0.1s, 滤除小抖动)
        self.declare_parameter('yaw_smooth_alpha', 0.45)   # 航向角一阶低通系数

        init_lat = float(self.get_parameter('origin_lat').value)
        init_lon = float(self.get_parameter('origin_lon').value)
        self.planar_tf = bool(self.get_parameter('planar_tf').value)
        self.gps_antenna_z = float(self.get_parameter('gps_antenna_z').value)
        self.pos_alpha = max(0.05, min(1.0, float(self.get_parameter('pos_smooth_alpha').value)))
        self.yaw_alpha = max(0.05, min(1.0, float(self.get_parameter('yaw_smooth_alpha').value)))

        self.origin = None
        self.origin_alt = 0.0
        self.pos = None
        self.raw_quat = None
        self.yaw = None

        latched_qos = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        self.origin_pub = self.create_publisher(NavSatFix, '/wamv/map_origin', latched_qos)
        self.sat_fix_pub = self.create_publisher(NavSatFix, '/wamv/satellite_fix', 10)
        self.tf_br = tf2_ros.TransformBroadcaster(self)

        if abs(init_lat) > 1e-9 or abs(init_lon) > 1e-9:
            self._lock_origin(init_lat, init_lon, 0.0, source='固定参数')

        self.create_subscription(
            NavSatFix, '/wamv/sensors/gps/gps/fix', self.gps_cb, qos_profile_sensor_data
        )
        self.create_subscription(
            Imu, '/wamv/sensors/imu/imu/data', self.imu_cb, qos_profile_sensor_data
        )
        self.create_timer(0.05, self.timer_cb)      # 20 Hz TF
        self.create_timer(1.0, self.sat_timer_cb)   # 1 Hz rviz_satellite 锚点

    def _build_origin_fix(self) -> NavSatFix:
        lat0, lon0 = self.origin
        fix = NavSatFix()
        fix.header.stamp = self.get_clock().now().to_msg()
        fix.header.frame_id = 'map'
        fix.status.status = NavSatStatus.STATUS_FIX
        fix.status.service = NavSatStatus.SERVICE_GPS
        fix.latitude = lat0
        fix.longitude = lon0
        fix.altitude = self.origin_alt
        return fix

    def _lock_origin(self, lat: float, lon: float, alt: float, source: str):
        self.origin = (lat, lon)
        self.origin_alt = alt if math.isfinite(alt) else 0.0
        origin_msg = self._build_origin_fix()
        self.origin_pub.publish(origin_msg)
        self.sat_fix_pub.publish(origin_msg)
        self.get_logger().info(
            f'已锁定并发布 /wamv/map_origin ({source}): '
            f'lat={lat:.7f}, lon={lon:.7f} (planar_tf={self.planar_tf})'
        )

    def gps_cb(self, msg: NavSatFix):
        if not (math.isfinite(msg.latitude) and math.isfinite(msg.longitude)):
            return
        if self.origin is None:
            self._lock_origin(msg.latitude, msg.longitude, msg.altitude, source='首帧 GPS')
        lat0, lon0 = self.origin
        x = 6378137.0 * math.radians(msg.longitude - lon0) * math.cos(math.radians(lat0))
        y = 6378137.0 * math.radians(msg.latitude - lat0)

        # 扣除高置 GPS 天线 (z = gps_antenna_z) 在波浪横摇/纵摇时产生的水平单摆位移:
        # 旋转矩阵第 3 列 (R * [0, 0, 1]^T) 的水平分量为 (2*(xz + wy), 2*(yz - wx))
        if self.raw_quat is not None and self.gps_antenna_z > 0.0:
            q = self.raw_quat
            r02 = 2.0 * (q.x * q.z + q.w * q.y)
            r12 = 2.0 * (q.y * q.z - q.w * q.x)
            x -= self.gps_antenna_z * r02
            y -= self.gps_antenna_z * r12

        if self.pos is None or math.hypot(x - self.pos[0], y - self.pos[1]) > 5.0:
            # 首帧或瞬移重置 (/reset_wamv) 时直接对齐, 不拖尾
            self.pos = (x, y)
        else:
            a = self.pos_alpha
            self.pos = (a * x + (1.0 - a) * self.pos[0], a * y + (1.0 - a) * self.pos[1])

    def imu_cb(self, msg: Imu):
        q = msg.orientation
        self.raw_quat = q
        raw_yaw = math.atan2(
            2.0 * (q.w * q.z + q.x * q.y),
            1.0 - 2.0 * (q.y * q.y + q.z * q.z),
        )
        if self.yaw is None:
            self.yaw = raw_yaw
        else:
            self.yaw = normalize_angle(
                self.yaw + self.yaw_alpha * normalize_angle(raw_yaw - self.yaw)
            )

    def timer_cb(self):
        if self.pos is None or self.yaw is None or self.raw_quat is None:
            return
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = 'map'
        t.child_frame_id = 'wamv/wamv/base_link'
        t.transform.translation.x = self.pos[0]
        t.transform.translation.y = self.pos[1]
        t.transform.translation.z = 0.0
        if self.planar_tf:
            # 仅保留水平航向 yaw, 剥离波浪引起的 Roll/Pitch 摇摆
            q = Quaternion()
            q.x = 0.0
            q.y = 0.0
            q.z = math.sin(0.5 * self.yaw)
            q.w = math.cos(0.5 * self.yaw)
            t.transform.rotation = q
        else:
            t.transform.rotation = self.raw_quat
        self.tf_br.sendTransform(t)

    def sat_timer_cb(self):
        if self.origin is None:
            return
        self.sat_fix_pub.publish(self._build_origin_fix())


def main(args=None):
    rclpy.init(args=args)
    node = MapTfPub()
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
