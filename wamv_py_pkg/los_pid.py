#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
VRX (ROS 2 Jazzy + Gazebo Harmonic) WAM-V 无人艇
基于视线法 (LOS) 的路径跟随控制器 (纯 map 系版本)
=================================================================
- 订阅:
    * IMU 姿态/航向: /wamv/sensors/imu/imu/data (sensor_msgs/msg/Imu)
    * GPS 位置:      /wamv/sensors/gps/gps/fix  (sensor_msgs/msg/NavSatFix)
    * 速度来源:      优先订阅 /wamv/sensors/position/ground_truth_odometry (nav_msgs/msg/Odometry);
                     若未收到里程计消息(如 ground_truth_enabled:=false), 自动回退为 GPS 差分低通滤波估速
- LOS 视线法制导:
      alpha_k = atan2(dy, dx)                              航段方向角
      e = -(x - x_t) * sin(alpha_k) + (y - y_t) * cos(alpha_k)  横向误差 (>0 在航段左侧)
      psi_goal = alpha_k - atan2(e, deta) [- beta]         期望艏向角
      其中 deta = n * L 为可视距离, 兼作航路点切换圆半径
- 航向 PI + 航速 PI:
    * 航向 PI: turn_cmd = kp_heading * e_psi + ki_heading * integral(e_psi)
    * 航速 PI: base_thrust = kp_speed * e_v + ki_speed * integral(e_v) (归一化 [-1, 1])
    * 差速分配: left = base - turn, right = base + turn, 限幅 [-1, 1] 后乘 thrust_scale (单位: N)
- 10 Hz 发布左右推进器推力指令 (/wamv/thrusters/left/thrust, /wamv/thrusters/right/thrust, Float64)
- 所有数据统一在 map 系 (优先同步 map_tf_pub 广播的 /wamv/map_origin, 单独运行时默认取第一次 GPS 定位)
- TF 发布已拆分至独立节点 map_tf_pub (map -> wamv/wamv/base_link)
- 发布目标轨迹 /los/desired_path、实际轨迹 /los/actual_path、制导点 /los/markers、横向误差 /los/cross_track_error
"""

import math

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, Path
from sensor_msgs.msg import Imu, NavSatFix
from std_msgs.msg import Float32, Float64
from visualization_msgs.msg import Marker, MarkerArray


def normalize_angle(angle: float) -> float:
    """角度规范化到 [-pi, pi]"""
    return math.atan2(math.sin(angle), math.cos(angle))


class LOSFollower(Node):
    def __init__(self):
        super().__init__('los_follower')

        # ---------------- 声明并读取控制参数 ----------------
        self.declare_parameter('control_rate', 10.0)        # 控制频率 Hz
        self.declare_parameter('speed_ref', 1.0)            # 目标航速 m/s

        # 视线法参数: 可视距离 deta = n * L; accept_radius <= 0 时默认等于 deta
        self.declare_parameter('los_n', 1.5)                # 可视距离倍数 n (deta = 6.0 m)
        self.declare_parameter('los_L', 4.0)                # 船长 L (m)
        self.declare_parameter('accept_radius', 4.0)        # 航路点切换圆半径 (m, 匹配船体转弯半径)
        self.declare_parameter('use_sideslip_comp', False)  # 是否启用侧滑角 beta 补偿(无海流时建议关闭, 避免负阻尼振荡)

        # 航向 PID 控制器参数 (D 项直接使用 IMU 角速度阻尼, 无微分冲击)
        self.declare_parameter('kp_heading', 1.35)
        self.declare_parameter('ki_heading', 0.0)
        self.declare_parameter('kd_heading', 0.32)
        self.declare_parameter('heading_integral_limit', 1.0)

        # 速度 PI 控制器参数 (输出归一化 [-1, 1])
        self.declare_parameter('kp_speed', 0.4)
        self.declare_parameter('ki_speed', 0.25)
        self.declare_parameter('integral_limit', 3.0)

        # 推力输出缩放 (N):
        # ROS 2 VRX 的 gz-sim-thruster-system 接收单位为牛顿 (N)
        self.declare_parameter('thrust_scale', 500.0)

        # 航路点 (ROS 2 不支持嵌套数组参数, 改为一维交替数组 [x0, y0, x1, y1, ...])
        self.declare_parameter(
            'waypoints',
            [0.0, 0.0, 30.0, 0.0, 60.0, -10.0, 80.0, -20.0],
        )
        self.declare_parameter('loop_waypoints', False)

        # map 系原点: 默认 0.0 表示自动采用第一次 GPS 定位为原点 (0, 0);
        # 若显式填入非零经纬度, 则使用该经纬度作为 map 原点
        self.declare_parameter('origin_lat', 0.0)
        self.declare_parameter('origin_lon', 0.0)

        # 话题名称 (适配当前 VRX Jazzy 桥接话题)
        self.declare_parameter('imu_topic', '/wamv/sensors/imu/imu/data')
        self.declare_parameter('gps_topic', '/wamv/sensors/gps/gps/fix')
        self.declare_parameter('odom_topic', '/wamv/sensors/position/ground_truth_odometry')
        self.declare_parameter('left_cmd_topic', '/wamv/thrusters/left/thrust')
        self.declare_parameter('right_cmd_topic', '/wamv/thrusters/right/thrust')
        self.declare_parameter('origin_topic', '/wamv/map_origin')
        self.declare_parameter('path_topic', '')

        # 坐标系参数 (TF 发布由独立节点 map_tf_pub 负责)
        self.declare_parameter('map_frame', 'map')

        # 读取参数值
        self.rate = float(self.get_parameter('control_rate').value)
        self.v_ref = float(self.get_parameter('speed_ref').value)

        self.los_n = float(self.get_parameter('los_n').value)
        self.los_L = float(self.get_parameter('los_L').value)
        self.lookahead = self.los_n * self.los_L
        accept_r_param = float(self.get_parameter('accept_radius').value)
        self.accept_r = accept_r_param if accept_r_param > 0.0 else self.lookahead
        self.use_sideslip_comp = bool(self.get_parameter('use_sideslip_comp').value)

        self.kp_heading = float(self.get_parameter('kp_heading').value)
        self.ki_heading = float(self.get_parameter('ki_heading').value)
        self.kd_heading = float(self.get_parameter('kd_heading').value)
        self.heading_integral_limit = float(self.get_parameter('heading_integral_limit').value)
        self.heading_integral = 0.0

        self.kp_speed = float(self.get_parameter('kp_speed').value)
        self.ki_speed = float(self.get_parameter('ki_speed').value)
        self.integral_limit = float(self.get_parameter('integral_limit').value)
        self.speed_integral = 0.0

        self.thrust_scale = float(self.get_parameter('thrust_scale').value)

        raw_wps = list(self.get_parameter('waypoints').value)
        if len(raw_wps) < 4 or len(raw_wps) % 2 != 0:
            self.get_logger().warn(
                'waypoints 参数长度应为 >= 4 的偶数 [x0, y0, x1, y1, ...], 将截断多余项'
            )
        self.waypoints = [
            (float(raw_wps[i]), float(raw_wps[i + 1]))
            for i in range(0, len(raw_wps) - 1, 2)
        ]
        if len(self.waypoints) < 2:
            self.waypoints = [(0.0, 0.0), (30.0, 0.0)]

        self.loop_waypoints = bool(self.get_parameter('loop_waypoints').value)

        self.origin_lat = float(self.get_parameter('origin_lat').value)
        self.origin_lon = float(self.get_parameter('origin_lon').value)
        self.origin_given = abs(self.origin_lat) > 1e-9 or abs(self.origin_lon) > 1e-9
        self.origin_set = False

        imu_topic = str(self.get_parameter('imu_topic').value)
        gps_topic = str(self.get_parameter('gps_topic').value)
        odom_topic = str(self.get_parameter('odom_topic').value)
        left_topic = str(self.get_parameter('left_cmd_topic').value)
        right_topic = str(self.get_parameter('right_cmd_topic').value)
        origin_topic = str(self.get_parameter('origin_topic').value)
        self.path_topic = str(self.get_parameter('path_topic').value)

        self.map_frame = str(self.get_parameter('map_frame').value)

        # ---------------- 状态变量 ----------------
        self.yaw = None              # 当前航向 rad (ENU, 逆时针为正: 0=东, pi/2=北)
        self.yaw_rate = 0.0          # 当前偏航角速度 rad/s (绕 z 轴, 逆时针为正)
        self.last_gps_ll = None      # 最近一次 GPS (lat, lon), 用于原点同步后重算位置
        self.pos = None              # 当前位置 (x, y), map 系
        self.prev_gps_pos = None     # 上一次 GPS 位置 (用于无里程计时的差分估速)
        self.prev_gps_time = None    # 上一次 GPS 时间戳 (秒)
        self.odom_received = False   # 是否已收到里程计速度
        self.u = 0.0                 # 船体纵向速度 m/s (向前为正)
        self.v = 0.0                 # 船体横向速度 m/s (向左舷为正)
        self.speed = 0.0             # 当前合速度 m/s
        self.wp_index = 0            # 当前航段起点索引 (wp[i] -> wp[i+1])
        self.finished = False
        self.act_path = Path()       # 实际轨迹缓存

        latched_qos = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
        )

        # ---------------- 订阅 ----------------
        self.create_subscription(Imu, imu_topic, self.imu_cb, qos_profile_sensor_data)
        self.create_subscription(NavSatFix, gps_topic, self.gps_cb, qos_profile_sensor_data)
        if odom_topic:
            self.create_subscription(Odometry, odom_topic, self.odom_cb, qos_profile_sensor_data)
        if origin_topic and not self.origin_given:
            self.create_subscription(NavSatFix, origin_topic, self.origin_cb, latched_qos)

        if self.path_topic:
            self.create_subscription(Path, self.path_topic, self.path_cb, 1)

        # ---------------- 发布 ----------------
        self.left_pub = self.create_publisher(Float64, left_topic, 10)
        self.right_pub = self.create_publisher(Float64, right_topic, 10)
        self.path_des_pub = self.create_publisher(Path, '/los/desired_path', latched_qos)
        self.path_act_pub = self.create_publisher(Path, '/los/actual_path', 10)
        self.marker_pub = self.create_publisher(MarkerArray, '/los/markers', 10)
        self.cte_pub = self.create_publisher(Float32, '/los/cross_track_error', 10)

        # ---------------- 启动 ----------------
        self.publish_desired_path()
        self.last_time = None
        self.last_log_time = None
        self.timer = self.create_timer(1.0 / self.rate, self.control_loop)

        self.get_logger().info(
            f'LOS 控制器启动 ({self.map_frame} 系): 航路点 {len(self.waypoints)} 个, '
            f'期望速度 {self.v_ref:.1f} m/s, 推力缩放 {self.thrust_scale:.1f} N, '
            f'控制频率 {self.rate:.1f} Hz'
        )

    # ==================== 传感器回调 ====================
    def imu_cb(self, msg: Imu):
        q = msg.orientation
        # ENU 航向 (绕 z 轴, 逆时针为正): 0=东, pi/2=北
        self.yaw = math.atan2(
            2.0 * (q.w * q.z + q.x * q.y),
            1.0 - 2.0 * (q.y * q.y + q.z * q.z),
        )
        self.yaw_rate = msg.angular_velocity.z

    def origin_cb(self, msg: NavSatFix):
        if not (math.isfinite(msg.latitude) and math.isfinite(msg.longitude)):
            return
        self.origin_lat = msg.latitude
        self.origin_lon = msg.longitude
        self.origin_given = True
        self.origin_set = True
        if self.last_gps_ll is not None:
            self.pos = self.gps_to_local(*self.last_gps_ll)
            self.prev_gps_pos = None
        self.get_logger().info(
            f'已同步 map_tf_pub 广播的 {self.map_frame} 原点: '
            f'{self.origin_lat:.7f}, {self.origin_lon:.7f}'
        )

    def odom_cb(self, msg: Odometry):
        # VRX 仿真里程计 twist.twist.linear 为船体系速度: x 向前为正, y 向左舷为正
        self.u = msg.twist.twist.linear.x
        self.v = msg.twist.twist.linear.y
        self.speed = math.hypot(self.u, self.v)
        self.odom_received = True

    def gps_cb(self, msg: NavSatFix):
        if not (math.isfinite(msg.latitude) and math.isfinite(msg.longitude)):
            return
        self.last_gps_ll = (msg.latitude, msg.longitude)
        if not self.origin_set:
            if not self.origin_given:
                self.origin_lat = msg.latitude
                self.origin_lon = msg.longitude
                self.get_logger().info(
                    f'{self.map_frame} 原点 = 第一次 GPS 定位: '
                    f'{self.origin_lat:.7f}, {self.origin_lon:.7f}'
                )
            else:
                self.get_logger().info(
                    f'{self.map_frame} 原点 = 指定经纬度: '
                    f'{self.origin_lat:.7f}, {self.origin_lon:.7f}'
                )
            self.origin_set = True

        new_pos = self.gps_to_local(msg.latitude, msg.longitude)

        # 若未收到里程计速度, 则使用 GPS 位置差分 + 一阶低通滤波估算航速
        if not self.odom_received:
            stamp_sec = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            if stamp_sec <= 0.0:
                stamp_sec = self.get_clock().now().nanoseconds * 1e-9
            if self.prev_gps_pos is not None and self.prev_gps_time is not None:
                dt_gps = stamp_sec - self.prev_gps_time
                if 0.01 < dt_gps < 2.0:
                    vx = (new_pos[0] - self.prev_gps_pos[0]) / dt_gps
                    vy = (new_pos[1] - self.prev_gps_pos[1]) / dt_gps
                    raw_speed = math.hypot(vx, vy)
                    alpha = 0.3
                    self.speed = alpha * raw_speed + (1.0 - alpha) * self.speed
                    if self.yaw is not None:
                        c = math.cos(self.yaw)
                        s = math.sin(self.yaw)
                        self.u = vx * c + vy * s
                        self.v = -vx * s + vy * c
            self.prev_gps_pos = new_pos
            self.prev_gps_time = stamp_sec

        self.pos = new_pos

    # ==================== 外部路径回调 ====================
    def path_cb(self, msg: Path):
        """接收外部规划器的 nav_msgs/Path: 替换航点并重置跟踪进度"""
        pts = [(p.pose.position.x, p.pose.position.y) for p in msg.poses]
        if len(pts) < 2:
            self.get_logger().warn('收到的路径航点不足 2 个, 忽略')
            return
        self.waypoints = pts
        self.wp_index = 0
        self.finished = False
        self.heading_integral = 0.0
        self.speed_integral = 0.0
        self.act_path = Path()
        self.publish_desired_path()
        self.get_logger().info(
            f'收到新规划路径: {len(pts)} 个航点, '
            f'({pts[0][0]:.1f}, {pts[0][1]:.1f}) -> ({pts[-1][0]:.1f}, {pts[-1][1]:.1f})'
        )

    # ==================== 坐标换算 ====================
    def gps_to_local(self, lat: float, lon: float):
        """WGS84 经纬度 -> map 系 ENU 米 (x=东, y=北)"""
        r_earth = 6378137.0
        dlat = math.radians(lat - self.origin_lat)
        dlon = math.radians(lon - self.origin_lon)
        x = r_earth * dlon * math.cos(math.radians(self.origin_lat))
        y = r_earth * dlat
        return (x, y)

    # ==================== 推进器发布 ====================
    def publish_thrust(self, left_val: float, right_val: float):
        self.left_pub.publish(Float64(data=float(left_val)))
        self.right_pub.publish(Float64(data=float(right_val)))

    def stop_thrusters(self):
        self.publish_thrust(0.0, 0.0)

    # ==================== 控制主循环 (10 Hz) ====================
    def control_loop(self):
        now = self.get_clock().now()
        if self.last_time is None:
            dt = 1.0 / self.rate
        else:
            dt = (now - self.last_time).nanoseconds * 1e-9
            if dt <= 0.0 or dt > 1.0:
                dt = 1.0 / self.rate
        self.last_time = now

        # 等待传感器就绪或已到达终点
        if self.pos is None or self.yaw is None or self.finished:
            self.stop_thrusters()
            return

        # ---- 1. 航路点切换: 进入以目标航路点为圆心、半径 deta=n*L 的圆即切换 ----
        target = self.waypoints[self.wp_index + 1]
        if (
            (target[0] - self.pos[0]) ** 2 + (target[1] - self.pos[1]) ** 2
            <= self.accept_r ** 2
        ):
            if self.wp_index + 1 < len(self.waypoints) - 1:
                self.wp_index += 1
                self.heading_integral = 0.0
                target = self.waypoints[self.wp_index + 1]
                self.get_logger().info(
                    f'切换至航段 {self.wp_index}/{len(self.waypoints) - 1}, '
                    f'下一目标点: ({target[0]:.1f}, {target[1]:.1f})'
                )
            elif self.loop_waypoints:
                # 闭合回路: wp_index = -1 时 p0 = 末航路点, p1 = 起点航路点
                self.wp_index = -1
                self.heading_integral = 0.0
                target = self.waypoints[0]
                self.get_logger().info('已到达终点, 循环模式: 驶回起点航路点继续跟踪')
            else:
                self.finished = True
                self.stop_thrusters()
                self.get_logger().info('已到达终点, 任务完成')
                return

        # ---- 2. 视线法: 计算期望艏向角 psi_goal ----
        psi_goal, e, los = self.compute_los(self.pos)
        self.cte_pub.publish(Float32(data=float(e)))

        # ---- 3. 航向 PID 控制 (小误差才积分防饱和 + IMU 角速度阻尼抑制超调) ----
        heading_error = normalize_angle(psi_goal - self.yaw)
        if abs(heading_error) < 0.5:
            self.heading_integral += heading_error * dt
            self.heading_integral = max(
                min(self.heading_integral, self.heading_integral_limit),
                -self.heading_integral_limit,
            )
        turn_cmd = (
            self.kp_heading * heading_error
            + self.ki_heading * self.heading_integral
            - self.kd_heading * self.yaw_rate
        )

        # ---- 4. 航速 PI 控制 (输出归一化 [-1, 1]) ----
        speed_error = self.v_ref - self.speed
        self.speed_integral += speed_error * dt
        self.speed_integral = max(
            min(self.speed_integral, self.integral_limit),
            -self.integral_limit,
        )
        base_thrust = self.kp_speed * speed_error + self.ki_speed * self.speed_integral

        # ---- 5. 差速推力分配: 左=base-turn, 右=base+turn ----
        left_thrust = max(min(base_thrust - turn_cmd, 1.0), -1.0) * self.thrust_scale
        right_thrust = max(min(base_thrust + turn_cmd, 1.0), -1.0) * self.thrust_scale
        self.publish_thrust(left_thrust, right_thrust)

        # ---- 6. RViz 可视化 ----
        stamp_msg = now.to_msg()
        self.publish_actual_path(stamp_msg)
        self.publish_markers(stamp_msg, los, target)

        # ---- 7. 节流日志 (每 2 秒打印一次) ----
        if self.last_log_time is None or (now - self.last_log_time).nanoseconds * 1e-9 >= 2.0:
            self.last_log_time = now
            vel_src = 'odom' if self.odom_received else 'gps'
            self.get_logger().info(
                f'pos=({self.pos[0]:.1f}, {self.pos[1]:.1f}) '
                f'yaw={math.degrees(self.yaw):.1f}deg wz={self.yaw_rate:+.2f} '
                f'spd={self.speed:.2f}({vel_src}) '
                f'wp={self.wp_index}/{len(self.waypoints) - 1} e={e:.2f} '
                f'base={base_thrust:.2f} turn={turn_cmd:.2f} '
                f'thr=({left_thrust:.1f}, {right_thrust:.1f})N'
            )

    # ==================== 视线法 (LOS) ====================
    def compute_los(self, pos):
        """视线法导引律:
        alpha_k = atan2(dy, dx)
        e = -(x - x_t) * sin(alpha_k) + (y - y_t) * cos(alpha_k)  (>0 在航段左侧)
        beta = atan2(v, u)  (可选侧滑角补偿)
        psi_goal = alpha_k - atan2(e, deta) [- beta]
        """
        p0 = self.waypoints[self.wp_index]
        p1 = self.waypoints[self.wp_index + 1]

        # 航段方向角
        alpha_k = math.atan2(p1[1] - p0[1], p1[0] - p0[0])

        # 横向误差 (相对航段所在直线, >0 在航段左侧)
        e = -(pos[0] - p1[0]) * math.sin(alpha_k) + (pos[1] - p1[1]) * math.cos(alpha_k)

        # 可选侧滑角补偿 (仅在有前进速度时启用, 防止低速噪声发散)
        beta = 0.0
        if self.use_sideslip_comp and self.u > 0.2:
            beta = max(min(math.atan2(self.v, self.u), 0.35), -0.35)

        # 视线法期望艏向角
        psi_goal = alpha_k - math.atan2(e, self.lookahead) - beta

        # 视线点 (仅 RViz 显示用): 投影点 + 沿航段方向 deta
        ux, uy = math.cos(alpha_k), math.sin(alpha_k)
        t = (pos[0] - p0[0]) * ux + (pos[1] - p0[1]) * uy
        los = (
            p0[0] + ux * (t + self.lookahead),
            p0[1] + uy * (t + self.lookahead),
        )
        return psi_goal, e, los

    # ==================== 可视化 ====================
    def publish_desired_path(self):
        path = Path()
        path.header.stamp = self.get_clock().now().to_msg()
        path.header.frame_id = self.map_frame
        for p in self.waypoints:
            ps = PoseStamped()
            ps.header = path.header
            ps.pose.position.x = p[0]
            ps.pose.position.y = p[1]
            ps.pose.orientation.w = 1.0
            path.poses.append(ps)
        self.path_des_pub.publish(path)

    def publish_actual_path(self, stamp_msg):
        ps = PoseStamped()
        ps.header.stamp = stamp_msg
        ps.header.frame_id = self.map_frame
        ps.pose.position.x = self.pos[0]
        ps.pose.position.y = self.pos[1]
        ps.pose.orientation.w = 1.0
        self.act_path.header = ps.header
        self.act_path.poses.append(ps)
        self.path_act_pub.publish(self.act_path)

    def publish_markers(self, stamp_msg, los, target):
        arr = MarkerArray()

        m = Marker()  # 视线制导点 (蓝球)
        m.header.frame_id = self.map_frame
        m.header.stamp = stamp_msg
        m.ns = 'los'
        m.id = 0
        m.type = Marker.SPHERE
        m.action = Marker.ADD
        m.pose.position.x = float(los[0])
        m.pose.position.y = float(los[1])
        m.pose.orientation.w = 1.0
        m.scale.x = m.scale.y = m.scale.z = 0.6
        m.color.b = 1.0
        m.color.a = 1.0
        arr.markers.append(m)

        m2 = Marker()  # 当前目标航路点 (红球)
        m2.header = m.header
        m2.ns = 'wp'
        m2.id = 1
        m2.type = Marker.SPHERE
        m2.action = Marker.ADD
        m2.pose.position.x = float(target[0])
        m2.pose.position.y = float(target[1])
        m2.pose.orientation.w = 1.0
        m2.scale.x = m2.scale.y = m2.scale.z = 1.0
        m2.color.r = 1.0
        m2.color.a = 1.0
        arr.markers.append(m2)

        self.marker_pub.publish(arr)


def main(args=None):
    rclpy.init(args=args)
    node = LOSFollower()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.stop_thrusters()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
