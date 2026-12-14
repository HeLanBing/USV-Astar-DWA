#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
VRX (ROS 2 Jazzy + Gazebo Harmonic) WAM-V 无人艇
基于 LOS 航路引导 + DWA (动态窗口法) 的局部实时避障规划器
=================================================================
在 los_pid.py 基础上扩展:
- 仅使用真实传感器接口: GPS (/wamv/sensors/gps/gps/fix) + IMU (/wamv/sensors/imu/imu/data) + 2D 激光 (/wamv/scan), 不依赖仿真真值里程计 ground_truth_odometry
    * GPS 位置差分 + 一阶低通滤波估计船体纵向速度 u 与横向侧滑速度 v
    * IMU 四元数提取航向 yaw, 并对航向做差分低通滤波得到无零偏漂移的偏航角速度 yaw_rate
- 2D 激光扫描订阅 (/wamv/scan, 由官方 pointcloud_to_laserscan 节点从 3D 点云转换并滤波得到):
    * 直接读取 base_link 坐标系下的 LaserScan 障碍距离, 不在节点内手动解析 PointCloud2
- 核心局部规划 (DWA):
    1) 动态窗口: 在船体速度极限与加减速约束内采样 (v, w) 候选速度
    2) 前向轨迹预测: 惯性感知向量化推演未来 predict_time 秒的轨迹 (NumPy 加速)
    3) 三圆船体包络碰撞检测: 用船首/船中/船尾三圆贴合 WAM-V 4.9m x 2.45m 船身
    4) 综合评价打分: 目标推进 + 末端朝向 + 障碍安全裕度 + 航线贴合 + 速度与平滑度
- 底层执行 (速度 + 角速度前馈 PI 控制器 + 推力变化率限幅):
    * 将 DWA 最优 (v*, w*) 转换为左右推进器推力 (N), 发布至 /wamv/thrusters/{left,right}/thrust
- RViz2 可视化:
    * /los/desired_path  (期望航线, 绿色)
    * /los/actual_path   (实际轨迹, 橙色)
    * /dwa/trajectories  (DWA 候选扇形弧线 + 最优轨迹 + 局部前瞻目标点 + 当前航路点)
    * /wamv/scan         (pointcloud_to_laserscan 输出的 2D 激光扫描)
"""

import math

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from geometry_msgs.msg import Point, PoseStamped
from nav_msgs.msg import Path
from sensor_msgs.msg import Imu, LaserScan, NavSatFix
from std_msgs.msg import ColorRGBA, Float64
from visualization_msgs.msg import Marker, MarkerArray


def normalize_angle(angle: float) -> float:
    """角度规范化到 [-pi, pi]"""
    return math.atan2(math.sin(angle), math.cos(angle))


class DWALocalPlanner(Node):
    def __init__(self):
        super().__init__('dwa_local_planner')

        # ---------------- 1. 航路与控制频率参数 ----------------
        self.declare_parameter('control_rate', 10.0)        # 规划与控制频率 Hz
        self.declare_parameter('speed_ref', 1.2)            # 期望最大巡航速度 m/s
        self.declare_parameter('waypoints', [0.0, 0.0, 30.0, 0.0, 60.0, -10.0, 80.0, -20.0])#航路点
        self.declare_parameter('loop_waypoints', False)     #是否循环航路
        self.declare_parameter('accept_radius', 4.5)        # 中间航路点切换半径 (m)
        self.declare_parameter('goal_tolerance', 3.0)       # 最终终点到达判定半径 (m)
        self.declare_parameter('dwa_lookahead', 13.0)       # DWA 沿航段前瞻距离 (m, 大于障碍尺寸以防目标落在障碍内)

        # ---------------- 2. DWA 动力学与采样参数 ----------------
        self.declare_parameter('v_min', 0.25)               # 正常前向搜索最小线速度 m/s (全碰撞时自动启用原地脱困)
        self.declare_parameter('w_max', 0.65)               # 最大角速度 rad/s
        self.declare_parameter('max_accel', 0.65)           # 动态窗口最大线加速度 m/s^2
        self.declare_parameter('max_decel', 1.60)           # 动态窗口最大制动力减速度 m/s^2 (允许急弯前快速降速)
        self.declare_parameter('max_yaw_accel', 1.15)       # 动态窗口最大角加速度 rad/s^2
        self.declare_parameter('window_dt', 0.65)           # 动态窗口展望时间步 (s)
        self.declare_parameter('num_v_samples', 6)          # 线速度采样数
        self.declare_parameter('num_w_samples', 25)         # 角速度采样数
        self.declare_parameter('turn_time', 2.2)            # 预测轨迹中保持转向角速度的时长 (s)
        self.declare_parameter('predict_time', 5.0)         # 轨迹总前向预测时域 T (s, 提前发现并绕开宽障碍)
        self.declare_parameter('sim_dt', 0.25)              # 轨迹预测积分步长 (s)

        # ---------------- 3. 船体几何与障碍安全参数 ----------------
        # WAM-V 约 4.9m(全长, 船首+2.5m/船尾-2.4m) x 2.45m(全宽), 用 3 圆 (+1.4, 0.0, -1.3) 贴合包络
        self.declare_parameter('hull_bow_offset', 1.4)      # 船首圆心前移 (m)
        self.declare_parameter('hull_stern_offset', -1.3)   # 船尾圆心后移 (m)
        self.declare_parameter('hull_radius', 2.00)         # 硬碰撞安全半径 (m, 含 GPS/IMU 滤波延迟与侧滑裕度)
        self.declare_parameter('clearance_horizon', 7.0)    # 障碍物安全距离评分封顶值 (m)
        self.declare_parameter('soft_margin', 3.7)          # 软安全边界 (m, 小于该距离额外扣分以保持宽裕水隙)

        # ---------------- 4. DWA 评价函数权重 ----------------
        self.declare_parameter('weight_progress', 2.5)      # 向局部目标推进距离权重
        self.declare_parameter('weight_heading', 1.3)       # 轨迹末端对准目标航向权重
        self.declare_parameter('weight_clearance', 4.6)     # 远离障碍物安全裕度权重 (保证纯 GPS+IMU 下零碰撞)
        self.declare_parameter('weight_path', 0.45)         # 贴近参考航段权重 (无障时归队)
        self.declare_parameter('weight_velocity', 0.80)     # 保持巡航速度权重
        self.declare_parameter('weight_smooth', 0.55)       # 角速度平滑权重 (抑制左右抖动)
        self.declare_parameter('starboard_bias', 0.08)      # 轻微右舷避让偏置 (打破左右对称僵局, 符合 COLREGs)

        # ---------------- 5. 2D 激光扫描参数 (由 pointcloud_to_laserscan 提供) ----------------
        self.declare_parameter('scan_topic', '/wamv/scan')  # pointcloud_to_laserscan 输出话题
        self.declare_parameter('self_box_x', 1.2)           # 仅过滤船体中心传感器立柱区域 (避免盲区吞掉船首近障)
        self.declare_parameter('self_box_y', 0.8)
        self.declare_parameter('max_obstacle_range', 28.0)  # 避障感知半径 (m)
        self.declare_parameter('scan_timeout', 2.0)         # 激光数据超时时间 (s)

        # ---------------- 6. 底层速度/角速度跟踪控制器参数 ----------------
        self.declare_parameter('kp_speed', 0.50)
        self.declare_parameter('ki_speed', 0.22)
        self.declare_parameter('speed_integral_limit', 2.5)
        self.declare_parameter('kp_yaw_rate', 0.90)
        self.declare_parameter('ki_yaw_rate', 0.15)
        self.declare_parameter('yaw_integral_limit', 1.0)
        self.declare_parameter('cmd_smooth_alpha', 0.65)    # (v_cmd, w_cmd) 一阶滤波系数
        self.declare_parameter('max_thrust_rate', 600.0)    # 推进器推力最大变化率 (N/s), 兼顾响应速度与平滑度
        self.declare_parameter('thrust_scale', 600.0)       # 推力缩放 N (VRX 范围 [-1000, +2353])

        # ---------------- 7. 坐标系与话题参数 (与 los_pid.py 一致) ----------------
        self.declare_parameter('origin_lat', 0.0)
        self.declare_parameter('origin_lon', 0.0)
        self.declare_parameter('imu_topic', '/wamv/sensors/imu/imu/data')
        self.declare_parameter('gps_topic', '/wamv/sensors/gps/gps/fix')
        self.declare_parameter('left_cmd_topic', '/wamv/thrusters/left/thrust')
        self.declare_parameter('right_cmd_topic', '/wamv/thrusters/right/thrust')
        self.declare_parameter('origin_topic', '/wamv/map_origin')
        self.declare_parameter('path_topic', '')
        self.declare_parameter('wait_for_path', False)      # True 时原地待命直到收到外部 /global_path
        self.declare_parameter('map_frame', 'map')
        self.declare_parameter('base_frame', 'wamv/wamv/base_link')

        # 读取全部参数
        self.rate = float(self.get_parameter('control_rate').value)
        self.v_max = float(self.get_parameter('speed_ref').value)
        self.v_min = float(self.get_parameter('v_min').value)
        self.w_max = float(self.get_parameter('w_max').value)
        self.max_accel = float(self.get_parameter('max_accel').value)
        self.max_decel = float(self.get_parameter('max_decel').value)
        self.max_yaw_accel = float(self.get_parameter('max_yaw_accel').value)
        self.window_dt = float(self.get_parameter('window_dt').value)
        self.num_v = max(3, int(self.get_parameter('num_v_samples').value))
        self.num_w = max(5, int(self.get_parameter('num_w_samples').value))
        self.turn_time = float(self.get_parameter('turn_time').value)
        self.predict_time = float(self.get_parameter('predict_time').value)
        self.sim_dt = float(self.get_parameter('sim_dt').value)
        self.sim_steps = max(4, int(round(self.predict_time / self.sim_dt)))
        self.recovery_turn_sign = 0.0  # 应急原地脱困时的转向记忆 (+1 左转, -1 右转)
        self.pivot_turn_sign = 0.0     # 目标在船体后方 (>100°) 时的原地掉头转向记忆 (+1 左转, -1 右转)

        self.accept_r = float(self.get_parameter('accept_radius').value)
        self.goal_tol = float(self.get_parameter('goal_tolerance').value)
        self.dwa_lookahead = float(self.get_parameter('dwa_lookahead').value)
        self.loop_waypoints = bool(self.get_parameter('loop_waypoints').value)

        self.hull_bow_offset = float(self.get_parameter('hull_bow_offset').value)
        self.hull_stern_offset = float(self.get_parameter('hull_stern_offset').value)
        self.hull_radius = float(self.get_parameter('hull_radius').value)
        self.clearance_horizon = float(self.get_parameter('clearance_horizon').value)
        self.soft_margin = float(self.get_parameter('soft_margin').value)

        self.w_progress = float(self.get_parameter('weight_progress').value)
        self.w_heading = float(self.get_parameter('weight_heading').value)
        self.w_clearance = float(self.get_parameter('weight_clearance').value)
        self.w_path = float(self.get_parameter('weight_path').value)
        self.w_velocity = float(self.get_parameter('weight_velocity').value)
        self.w_smooth = float(self.get_parameter('weight_smooth').value)
        self.starboard_bias = float(self.get_parameter('starboard_bias').value)

        self.self_box_x = float(self.get_parameter('self_box_x').value)
        self.self_box_y = float(self.get_parameter('self_box_y').value)
        self.max_obs_range = float(self.get_parameter('max_obstacle_range').value)
        self.scan_timeout = float(self.get_parameter('scan_timeout').value)

        self.kp_speed = float(self.get_parameter('kp_speed').value)
        self.ki_speed = float(self.get_parameter('ki_speed').value)
        self.speed_int_lim = float(self.get_parameter('speed_integral_limit').value)
        self.kp_yaw_rate = float(self.get_parameter('kp_yaw_rate').value)
        self.ki_yaw_rate = float(self.get_parameter('ki_yaw_rate').value)
        self.yaw_int_lim = float(self.get_parameter('yaw_integral_limit').value)
        self.cmd_alpha = float(self.get_parameter('cmd_smooth_alpha').value)
        self.max_thrust_rate = float(self.get_parameter('max_thrust_rate').value)
        self.thrust_scale = float(self.get_parameter('thrust_scale').value)
        self.last_left_thrust = 0.0
        self.last_right_thrust = 0.0

        raw_wps = list(self.get_parameter('waypoints').value)
        self.waypoints = [
            (float(raw_wps[i]), float(raw_wps[i + 1]))
            for i in range(0, len(raw_wps) - 1, 2)
        ]
        if len(self.waypoints) < 2:
            self.waypoints = [(0.0, 0.0), (30.0, 0.0)]

        self.origin_lat = float(self.get_parameter('origin_lat').value)
        self.origin_lon = float(self.get_parameter('origin_lon').value)
        self.origin_given = abs(self.origin_lat) > 1e-9 or abs(self.origin_lon) > 1e-9
        self.origin_set = False

        self.map_frame = str(self.get_parameter('map_frame').value)
        self.base_frame = str(self.get_parameter('base_frame').value)

        imu_topic = str(self.get_parameter('imu_topic').value)
        gps_topic = str(self.get_parameter('gps_topic').value)
        scan_topic = str(self.get_parameter('scan_topic').value)
        left_topic = str(self.get_parameter('left_cmd_topic').value)
        right_topic = str(self.get_parameter('right_cmd_topic').value)
        origin_topic = str(self.get_parameter('origin_topic').value)
        path_topic = str(self.get_parameter('path_topic').value)
        self.wait_for_path = bool(self.get_parameter('wait_for_path').value)
        self.has_path = not self.wait_for_path

        # ---------------- 状态变量 ----------------
        self.yaw = None
        self.prev_imu_yaw = None
        self.prev_imu_time = None
        self.yaw_rate = 0.0
        self.last_gps_ll = None
        self.pos = None
        self.prev_gps_pos = None
        self.prev_gps_time = None
        self.vx_filt = 0.0           # map 系滤波后东向速度 m/s (由 GPS 差分估算)
        self.vy_filt = 0.0           # map 系滤波后北向速度 m/s (由 GPS 差分估算)
        self.u = 0.0                 # 船体纵向速度 m/s (向前为正)
        self.v = 0.0                 # 船体横向侧滑速度 m/s (向左舷为正)
        self.speed = 0.0             # 船体合速度 m/s

        self.wp_index = 0
        self.finished = False
        self.speed_integral = 0.0
        self.yaw_integral = 0.0
        self.last_w_cmd = 0.0
        self.last_v_cmd = 0.0

        # 船体坐标系下的 2D 障碍点集 shape=(M, 2), 来自 /wamv/scan
        self.obs_body = np.empty((0, 2), dtype=np.float64)
        self.last_scan_time = None
        self.act_path = Path()

        # 锁存 QoS (Latched QoS): 适用于只发布一次或低频更新的状态/地图/期望路径
        # - depth=1: 队列只保留最新 1 条消息 (默认 HistoryPolicy.KEEP_LAST)
        # - durability=TRANSIENT_LOCAL: 发布者缓存最新消息, 后启动的订阅者(如晚开的 RViz2)也能立刻收到
        # - reliability=RELIABLE: 可靠传输, 丢包会自动重传, 保证关键消息必达
        latched_qos = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
        )

        # ---------------- 订阅 ----------------
        # qos_profile_sensor_data: 传感器专用 QoS (BestEffort 尽力传输 + Volatile 不缓存 + depth=5),
        # 延迟低、不重传旧帧, 且兼容 BestEffort 和 Reliable 两种发布者
        self.create_subscription(Imu, imu_topic, self.imu_cb, qos_profile_sensor_data)
        self.create_subscription(NavSatFix, gps_topic, self.gps_cb, qos_profile_sensor_data)
        self.create_subscription(LaserScan, scan_topic, self.scan_cb, qos_profile_sensor_data)
        if origin_topic and not self.origin_given:
            self.create_subscription(NavSatFix, origin_topic, self.origin_cb, latched_qos)
        if path_topic:
            self.create_subscription(Path, path_topic, self.path_cb, latched_qos)

        # ---------------- 发布 ----------------
        # 传整数 10 等价于默认 QoS: depth=10 + RELIABLE(可靠) + VOLATILE(不缓存历史)
        self.left_pub = self.create_publisher(Float64, left_topic, 10)
        self.right_pub = self.create_publisher(Float64, right_topic, 10)
        self.path_des_pub = self.create_publisher(Path, '/los/desired_path', latched_qos)
        self.path_act_pub = self.create_publisher(Path, '/los/actual_path', 10)
        self.traj_marker_pub = self.create_publisher(MarkerArray, '/dwa/trajectories', 10)

        if self.has_path:
            self.publish_desired_path()
        self.last_time = None
        self.last_log_time = None
        self.timer = self.create_timer(1.0 / self.rate, self.control_loop)

        self.get_logger().info(
            f'DWA 局部避障规划器启动: 航路点 {len(self.waypoints)} 个, '
            f'v_max={self.v_max:.2f} m/s, w_max={self.w_max:.2f} rad/s, '
            f'T={self.predict_time:.1f} s, 船体安全半径={self.hull_radius:.2f} m'
        )

    # ==================== 传感器回调 ====================
    def imu_cb(self, msg: Imu):
        q = msg.orientation
        # ENU 航向角 (绕 Z 轴, 逆时针为正: 0=东, pi/2=北)
        new_yaw = math.atan2(
            2.0 * (q.w * q.z + q.x * q.y),
            1.0 - 2.0 * (q.y * q.y + q.z * q.z),
        )
        # 用 IMU 姿态四元数航向做时间差分 + 一阶低通滤波求偏航角速度:
        # 相比直接读 gyro angular_velocity.z, 可彻底避免 Gazebo IMU 陀螺仪动态零偏漂移
        stamp_sec = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if stamp_sec <= 0.0:
            stamp_sec = self.get_clock().now().nanoseconds * 1e-9
        if self.prev_imu_yaw is not None and self.prev_imu_time is not None:
            dt_imu = stamp_sec - self.prev_imu_time
            if 0.04 <= dt_imu < 1.0:
                raw_wz = normalize_angle(new_yaw - self.prev_imu_yaw) / dt_imu
                if abs(raw_wz) < 3.0:
                    self.yaw_rate = 0.35 * raw_wz + 0.65 * self.yaw_rate
                self.prev_imu_yaw = new_yaw
                self.prev_imu_time = stamp_sec
            elif dt_imu >= 1.0:
                self.prev_imu_yaw = new_yaw
                self.prev_imu_time = stamp_sec
        else:
            self.prev_imu_yaw = new_yaw
            self.prev_imu_time = stamp_sec
        self.yaw = new_yaw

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
            self.origin_set = True

        new_pos = self.gps_to_local(msg.latitude, msg.longitude)

        # 使用 GPS 位置差分 + 一阶低通滤波估算船体速度 (u, v), 不依赖仿真真值里程计
        stamp_sec = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if stamp_sec <= 0.0:
            stamp_sec = self.get_clock().now().nanoseconds * 1e-9
        if self.prev_gps_pos is not None and self.prev_gps_time is not None:
            dt_gps = stamp_sec - self.prev_gps_time
            if 0.04 <= dt_gps < 2.0:
                vx_raw = (new_pos[0] - self.prev_gps_pos[0]) / dt_gps
                vy_raw = (new_pos[1] - self.prev_gps_pos[1]) / dt_gps
                # 过滤异常跳点 (WAM-V 正常航速 < 5 m/s)
                if math.hypot(vx_raw, vy_raw) < 6.0:
                    alpha = 0.40
                    self.vx_filt = alpha * vx_raw + (1.0 - alpha) * self.vx_filt
                    self.vy_filt = alpha * vy_raw + (1.0 - alpha) * self.vy_filt
                    if self.yaw is not None:
                        c, s = math.cos(self.yaw), math.sin(self.yaw)
                        u_gps = self.vx_filt * c + self.vy_filt * s
                        v_gps = -self.vx_filt * s + self.vy_filt * c
                        # GPS 天线安装在 base_link 后方 x=-0.85m 处, 补偿转向时的杆臂横向速度 (-0.85 * wz)
                        self.u = u_gps
                        self.v = max(min(v_gps + 0.85 * self.yaw_rate, 0.8), -0.8)
                        self.speed = math.hypot(self.u, self.v)
                    else:
                        self.speed = math.hypot(self.vx_filt, self.vy_filt)
                self.prev_gps_pos = new_pos
                self.prev_gps_time = stamp_sec
            elif dt_gps >= 2.0:
                self.prev_gps_pos = new_pos
                self.prev_gps_time = stamp_sec
        else:
            self.prev_gps_pos = new_pos
            self.prev_gps_time = stamp_sec

        self.pos = new_pos

    def scan_cb(self, msg: LaserScan):
        """接收 pointcloud_to_laserscan 转换后的 2D 激光扫描 (base_link 系), 提取有效障碍点"""
        ranges = np.asarray(msg.ranges, dtype=np.float64)
        n = ranges.size
        if n == 0:
            self.obs_body = np.empty((0, 2), dtype=np.float64)
            self.last_scan_time = self.get_clock().now()
            return

        r_min = max(0.1, float(msg.range_min))
        r_max = min(float(msg.range_max), self.max_obs_range)
        valid = np.isfinite(ranges) & (ranges >= r_min) & (ranges <= r_max)#返回满足要求的布尔数组

        if np.any(valid):
            idx = np.nonzero(valid)[0]#nonzero找非零元素的位置，即返回所有为True的布尔数组下标，因为返回的是元组，所以用[0]取出来
            r = ranges[idx]#得到所有满足要求的障碍物有效距离
            angles = msg.angle_min + idx * msg.angle_increment#只算出有效射线的角度
            ox = r * np.cos(angles)#转成船体坐标
            oy = r * np.sin(angles)
            # 过滤落入船体包络框内的自身杂点
            keep = ~((np.abs(ox) < self.self_box_x) & (np.abs(oy) < self.self_box_y))
            if np.any(keep):
                self.obs_body = np.column_stack((ox[keep], oy[keep]))#记录船体坐标，合并成一个二维数组
            else:
                self.obs_body = np.empty((0, 2), dtype=np.float64)
        else:
            self.obs_body = np.empty((0, 2), dtype=np.float64)

        self.last_scan_time = self.get_clock().now()

    def path_cb(self, msg: Path):
        """接收外部全局规划器 (如 A*) 发布的 nav_msgs/Path, 支持热更新重规划不顿船。"""
        pts = [(p.pose.position.x, p.pose.position.y) for p in msg.poses]
        if len(pts) < 2:
            return
        # 判断是同一终点的中途重规划, 还是用户指定了全新目标点
        same_goal = (
            self.has_path
            and not self.finished
            and len(self.waypoints) >= 2
            and math.hypot(
                pts[-1][0] - self.waypoints[-1][0],
                pts[-1][1] - self.waypoints[-1][1],
            ) < 2.0
        )
        self.waypoints = pts
        self.wp_index = 0
        self.has_path = True
        self.finished = False
        self.recovery_turn_sign = 0.0
        if not same_goal:
            # 全新目标: 重置控制积分、掉头记忆与历史轨迹
            self.speed_integral = 0.0
            self.yaw_integral = 0.0
            self.pivot_turn_sign = 0.0
            self.act_path = Path()
        self.publish_desired_path()
        tag = '热更新重规划路径' if same_goal else '收到新全局路径'
        self.get_logger().info(
            f'DWA {tag}: {len(pts)} 个航点, 终点 ({pts[-1][0]:.1f}, {pts[-1][1]:.1f})'
        )

    # ==================== 工具函数 ====================
    def gps_to_local(self, lat: float, lon: float):#经纬度转局部坐标系
        r_earth = 6378137.0
        dlat = math.radians(lat - self.origin_lat)
        dlon = math.radians(lon - self.origin_lon)
        x = r_earth * dlon * math.cos(math.radians(self.origin_lat))
        y = r_earth * dlat
        return (x, y)

    def map_to_body(self, mx: float, my: float):#map坐标系转成船体坐标系下的bx，by
        dx = mx - self.pos[0]
        dy = my - self.pos[1]
        c = math.cos(self.yaw)
        s = math.sin(self.yaw)
        return (dx * c + dy * s, -dx * s + dy * c)

    def body_to_map_array(self, bx: np.ndarray, by: np.ndarray):#船体系转map系
        c = math.cos(self.yaw)
        s = math.sin(self.yaw)
        mx = self.pos[0] + bx * c - by * s
        my = self.pos[1] + bx * s + by * c
        return mx, my

    def publish_thrust(self, left_val: float, right_val: float):
        self.left_pub.publish(Float64(data=float(left_val)))
        self.right_pub.publish(Float64(data=float(right_val)))

    def stop_thrusters(self):
        self.publish_thrust(0.0, 0.0)

    # ==================== 航路前瞻引导点计算 (兼容稀疏航点与密集 A* 路径) ====================
    def _is_dense_path(self) -> bool:
        """判断当前航路是否为密集路径 (如 A* 按 ~1m 间距采样的路径)。"""
        if len(self.waypoints) <= 6:
            return False
        # 抽样前几段平均长度, 小于 5m 视为密集路径
        n_chk = min(8, len(self.waypoints) - 1)
        avg_len = sum(
            math.hypot(
                self.waypoints[i + 1][0] - self.waypoints[i][0],
                self.waypoints[i + 1][1] - self.waypoints[i][1],
            )
            for i in range(n_chk)
        ) / n_chk
        return avg_len < 5.0

    def _advance_dense_wp_index(self) -> float:
        """在密集路径上沿前方有限弧长窗口找离船最近的航段, 单调推进 wp_index 并返回剩余路径弧长。"""
        n_segs = len(self.waypoints) - 1
        bx, by = self.pos
        # 仅在当前 wp_index 向前 20 m 弧长窗口内搜索, 防止在 U 形折返路径上误跳到对面分支
        best_i = self.wp_index
        best_d2 = float('inf')
        arc = 0.0
        for i in range(self.wp_index, n_segs):
            p0 = self.waypoints[i]
            p1 = self.waypoints[i + 1]
            dx, dy = p1[0] - p0[0], p1[1] - p0[1]
            seg_len = math.hypot(dx, dy)
            if seg_len > 1e-6:
                t = ((bx - p0[0]) * dx + (by - p0[1]) * dy) / (seg_len * seg_len)
                t = max(0.0, min(1.0, t))
                px, py = p0[0] + dx * t, p0[1] + dy * t
            else:
                px, py = p0
            d2 = (bx - px) ** 2 + (by - py) ** 2
            if d2 < best_d2:
                best_d2 = d2
                best_i = i
            arc += seg_len
            if arc > 20.0:
                break
        self.wp_index = best_i

        # 计算从当前 wp_index 到终点的剩余路径总弧长
        rem_len = 0.0
        for i in range(self.wp_index, n_segs):
            p0 = self.waypoints[i]
            p1 = self.waypoints[i + 1]
            rem_len += math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        return rem_len

    def compute_local_goal(self):
        """沿当前路径向前累计 dwa_lookahead 弧长计算局部前瞻引导点 (位于 map 系)。
        同时兼容稀疏航路点 (每段 20~30 m) 与 A* 密集路径 (每段 ~1 m)。
        """
        n_segs = len(self.waypoints) - 1
        idx = min(self.wp_index, n_segs - 1)
        p0 = self.waypoints[idx]
        p1 = self.waypoints[idx + 1]
        seg_dx = p1[0] - p0[0]
        seg_dy = p1[1] - p0[1]
        seg_len = math.hypot(seg_dx, seg_dy)
        if seg_len < 1e-6:
            return self.waypoints[-1], (p0, self.waypoints[-1])

        ux, uy = seg_dx / seg_len, seg_dy / seg_len
        proj = (self.pos[0] - p0[0]) * ux + (self.pos[1] - p0[1]) * uy
        proj = max(0.0, min(proj, seg_len))
        proj_pt = (p0[0] + ux * proj, p0[1] + uy * proj)

        # 从投影点起沿折线逐段累计弧长, 直到凑满 dwa_lookahead 或抵达终点
        rem = self.dwa_lookahead
        seg_rem = seg_len - proj
        if rem <= seg_rem:
            goal_pt = (p0[0] + ux * (proj + rem), p0[1] + uy * (proj + rem))
        else:
            rem -= seg_rem
            goal_pt = self.waypoints[-1]
            for k in range(idx + 1, n_segs):
                a = self.waypoints[k]
                b = self.waypoints[k + 1]
                kdx, kdy = b[0] - a[0], b[1] - a[1]
                klen = math.hypot(kdx, kdy)
                if klen < 1e-6:
                    continue
                if rem <= klen:
                    goal_pt = (a[0] + (kdx / klen) * rem, a[1] + (kdy / klen) * rem)#循环求得视线点
                    break
                rem -= klen

        # 稀疏航段保留 (p0, p1) 作为参考直线; 密集路径取当前投影点向前 ~5m 的局部弦线段
        if seg_len >= 5.0:
            ref_seg = (p0, p1)
        else:
            tan_end = self.waypoints[-1]
            acc = seg_rem
            for k in range(idx + 1, n_segs):
                a = self.waypoints[k]
                b = self.waypoints[k + 1]
                acc += math.hypot(b[0] - a[0], b[1] - a[1])
                tan_end = b
                if acc >= 5.0:
                    break
            ref_seg = (proj_pt, tan_end)

        return goal_pt, ref_seg

    # ==================== 核心 DWA 规划器 (NumPy 向量化) ====================
    def plan_dwa(self, goal_body, seg_body, v_target_max):
        """在船体坐标系 (base_link) 中执行 DWA 采样、轨迹推演、碰撞过滤与评价打分。
        返回: (v_best, w_best, best_traj_xy, all_trajs_xy, safe_mask, min_obs_dist)
        """
        # 1. 划定前向动态窗口 V_d ∩ V_s (允许较强反向制动减速, 防止高速直冲近障)
        #Vs：硬件极限速度
        #Vd：在当前周期t内，速度只能从当前真实速度增减有限幅度
        v_cur = max(0.0, self.u)       # 当前前向速度 (m/s), 若在倒船(<0)则按 0 起算, 正常窗口只搜索前进速度
        w_cur = self.yaw_rate          # 当前偏航角速度 (rad/s, 左转为正、右转为负)

        # 线速度动态窗口 [v_lo, v_hi] = V_s ∩ V_d
        #   v_lo: 不低于最小巡航速 v_min, 也不低于 window_dt 内按最大减速度 max_decel 能刹到的速度
        #   v_hi: 不高于当前允许最高速 v_target_max (临近终点会自动压低), 也不高于 window_dt 内按最大加速度 max_accel 能加到的速度
        v_lo = max(self.v_min, v_cur - self.max_decel * self.window_dt)#动态窗口的意义是在满足避障的基本要求上使变化尽量平滑
        v_hi = min(v_target_max, max(self.v_min, v_cur + self.max_accel * self.window_dt))
        if v_hi < v_lo:
            # 兜底: 当接近终点导致 v_target_max < v_min 时, 将速度窗口收拢为单一慢速值, 防止上下界倒置
            v_lo = v_hi = min(self.v_min, max(0.2, v_target_max))

        # 角速度动态窗口 [w_lo, w_hi] = [-w_max, +w_max] ∩ [w_cur ± max_yaw_accel * window_dt]
        w_lo = max(-self.w_max, w_cur - self.max_yaw_accel * self.window_dt)
        w_hi = min(self.w_max, w_cur + self.max_yaw_accel * self.window_dt)#将速度和角速度分别限制在当前窗口下的最大和最小值之间

        # 在动态窗口内分别均匀采样 num_v 个线速度、num_w 个角速度
        v_samples = np.linspace(v_lo, v_hi, self.num_v)#把连续的动态窗口离散化成有限个备选速度档位
        w_samples = np.linspace(w_lo, w_hi, self.num_w)#num_v = 6;num_w = 25
        # 确保角速度采样点中包含 0.0 (保向直行), 避免直行时被迫选偏左或偏右的相邻值
        if not np.any(np.abs(w_samples) < 1e-3):
            w_samples = np.sort(np.append(w_samples, 0.0))

        # 将 v_samples 和 w_samples 两两配对生成二维网格 (indexing='ij': 行对应 v, 列对应 w)
        # 6 个线速度和 25 个角速度两两组合(150组)，每组推演出一条未来 5 秒的弧线
        # 从这150组中挑选一组v,w作为这一时刻的控制指令
        # 避障时往哪边拐、拐多大角度比快 0.1 m/s 还是慢 0.1 m/s对能否绕过障碍更敏感，角速度采得密，船才能精确钻过浮标门等窄通道
        vv, ww = np.meshgrid(v_samples, w_samples, indexing='ij')
        cand_v = vv.ravel()   # 展平为一维候选线速度数组, shape=(N,)
        cand_w = ww.ravel()   # 展平为一维候选角速度数组, shape=(N,), 与 cand_v 一一配对
        n_cand = cand_v.size  # 候选 (v, w) 速度对总数 N (如 6×25=150, 补 0.0 后为 156)

        # 2. 向量化惯性感知前向轨迹预测 (计入船体当前速度 u, 侧滑 v 及角速度惯性响应):
        #    - t <= turn_time: 目标角速度为 cand_w (一阶惯性 tau_w=0.45s 过渡, 真实反映转舵延迟与惯性滑行)
        #    - t >  turn_time: 回正角速度目标至 0, 保向直行探测前方通道
        S = self.sim_steps   # 轨迹推演总步数 (默认 predict_time / sim_dt = 5.0 / 0.25 = 20 步)
        dt_s = self.sim_dt   # 每一步推演的时间步长 (默认 0.25 s)
        # 轨迹数组 shape=(N, S+1): 存 N 条候选轨迹在 t=0..S 时刻的 (x, y, psi)
        # 在当前船体坐标系 (base_link) 下推演, 所以第 0 列 (t=0 起点) 全为 0
        x_traj = np.zeros((n_cand, S + 1), dtype=np.float64)
        y_traj = np.zeros((n_cand, S + 1), dtype=np.float64)
        psi = np.zeros((n_cand, S + 1), dtype=np.float64)

        # 为 N 条候选轨迹各自准备当前时刻的真实初速度状态 (shape=(N,))
        u_cur_arr = np.full(n_cand, self.u, dtype=np.float64)          # 纵向前进速度 u (m/s)
        v_sway_arr = np.full(n_cand, self.v, dtype=np.float64)         # 横向侧滑速度 v (m/s)
        w_cur_arr = np.full(n_cand, self.yaw_rate, dtype=np.float64)   # 偏航角速度 w (rad/s)

        # 船体一阶惯性响应离散系数: 模拟水面船加减速/转舵延迟及侧滑水阻衰减
        a_u = 1.0 - math.exp(-dt_s / 0.75)           # 纵速趋近目标 cand_v 的步进比例 (时间常数 0.75s)
        a_w = 1.0 - math.exp(-dt_s / 0.45)           # 角速度趋近目标 w_tgt 的步进比例 (时间常数 0.45s)
        sway_decay = math.exp(-dt_s / 0.85)          # 现有横向侧滑速度随水阻指数衰减的系数 (时间常数 0.85s)
        turn_steps = int(round(self.turn_time / dt_s))  # 转向阶段步数 (前 turn_time 秒转向, 之后回正直行)

        # 逐步前向积分, 每次循环用 NumPy 同时推进全部 N 条轨迹的下一时刻
        for k in range(S):
            # 前 turn_steps 步朝目标角速度 cand_w 转向; 之后目标角速度归 0, 防止 5 秒全程打舵画成 U 型圈
            w_tgt = cand_w if k < turn_steps else 0.0
            # 一阶惯性更新瞬时纵速、角速度和衰减后的侧滑速度
            u_cur_arr = u_cur_arr + a_u * (cand_v - u_cur_arr)#同时让全部 150 条轨迹朝各自的目标速度前进一小步
            w_cur_arr = w_cur_arr + a_w * (w_tgt - w_cur_arr)
            v_sway_arr = v_sway_arr * sway_decay

            # 中点法 (Midpoint) 积分: 取本步中点航向 psi_mid 算位移, 比直接用起点航向更精确
            psi_mid = psi[:, k] + 0.5 * w_cur_arr * dt_s
            c_m = np.cos(psi_mid)
            s_m = np.sin(psi_mid)
            # 将船体速度 (u, v_sway) 按中点航向旋转投影到当前 base_link 坐标轴, 积分得下一步 (x, y, psi)
            x_traj[:, k + 1] = x_traj[:, k] + (u_cur_arr * c_m - v_sway_arr * s_m) * dt_s
            y_traj[:, k + 1] = y_traj[:, k] + (u_cur_arr * s_m + v_sway_arr * c_m) * dt_s
            psi[:, k + 1] = psi[:, k] + w_cur_arr * dt_s

        # 3. 三圆船体包络碰撞检测 (船首 +1.4m / 船中 0.0m / 船尾 -1.3m) 与最小障碍距离计算
        x_fut = x_traj[:, 1:]      # (N, S)
        y_fut = y_traj[:, 1:]      # (N, S)
        psi_fut = psi[:, 1:]       # (N, S)

        obs = self.obs_body
        if obs.shape[0] > 0:
            max_reach = v_target_max * self.predict_time + self.clearance_horizon + 4.0
            near_mask = (obs[:, 0] ** 2 + obs[:, 1] ** 2) <= max_reach ** 2
            obs_near = obs[near_mask]#剔除离船超过 max_reach 的远处障碍点，在未来 5 秒内既不可能撞到，也不会影响障碍安全分
        else:
            obs_near = obs

        eff_radius = self.hull_radius + 0.24 * cand_v
        closest_obs_x = 1.0  # 默认前方

        if obs_near.shape[0] > 0:
            cos_p = np.cos(psi_fut)
            sin_p = np.sin(psi_fut)
            bow_x = x_fut + self.hull_bow_offset * cos_p
            bow_y = y_fut + self.hull_bow_offset * sin_p
            stn_x = x_fut + self.hull_stern_offset * cos_p
            stn_y = y_fut + self.hull_stern_offset * sin_p

            ox = obs_near[:, 0][None, None, :]  # (1, 1, M)
            oy = obs_near[:, 1][None, None, :]

            d2_bow = (bow_x[:, :, None] - ox) ** 2 + (bow_y[:, :, None] - oy) ** 2#第 i 条轨迹在第 k 步时，船首圆心到第 m 个障碍点的距离平方
            d2_mid = (x_fut[:, :, None] - ox) ** 2 + (y_fut[:, :, None] - oy) ** 2
            d2_stn = (stn_x[:, :, None] - ox) ** 2 + (stn_y[:, :, None] - oy) ** 2
            # 每条轨迹对每个障碍点在整个预测时域内的最小距离: shape (N, M)
            d_min_nm = np.sqrt(np.minimum(np.minimum(d2_bow, d2_mid), d2_stn).min(axis=1))#得到每条轨迹全程离每个障碍点的最险距离
            min_dists = d_min_nm.min(axis=1)  # (N,)，再在所有障碍点里取最近 → 得到每条轨迹全程的最小障碍净空

            # 轨迹末端对每个障碍点的三圆最小距离: shape (N, M)
            d_end_nm = np.sqrt(np.minimum(
                np.minimum(d2_bow[:, -1, :], d2_mid[:, -1, :]),
                d2_stn[:, -1, :],
            ))

            # 当前时刻 (t=0) 三圆到每个障碍点的距离: shape (M,)
            d0_bow = np.hypot(self.hull_bow_offset - obs_near[:, 0], -obs_near[:, 1])
            d0_mid = np.hypot(obs_near[:, 0], obs_near[:, 1])
            d0_stn = np.hypot(self.hull_stern_offset - obs_near[:, 0], -obs_near[:, 1])
            d0_m = np.minimum(np.minimum(d0_bow, d0_mid), d0_stn)

            # 逃逸感知安全判定:
            # 若某障碍点当前已略小于 eff_radius (例如刚擦过门柱、柱子已在船尾后方),
            # 只要轨迹始终保持不比当前更近且末端明显远离该障碍, 即允许前向脱离, 不误触发倒车撞柱!
            phys_floor = 1.50
            normal_safe = d_min_nm > eff_radius[:, None]
            escape_safe = (
                (d0_m[None, :] <= eff_radius[:, None])
                & (d_min_nm >= np.minimum(d0_m[None, :] - 0.05, phys_floor))
                & (d_end_nm > d0_m[None, :] + 0.30)
                & (d_min_nm > phys_floor)
            )
            safe_mask = np.all(normal_safe | escape_safe, axis=1)#第 i 条轨迹是不是躲开了周围全部 M 个障碍物

            closest_idx = int(np.argmin(d0_mid))
            cur_min_obs = float(d0_mid[closest_idx])
            closest_obs_x = float(obs_near[closest_idx, 0])
        else:#如果附近 17 m 内一个障碍点都没有（开阔水面），直接跳过全部三维矩阵运算，给 min_dists 全填满分 7.0 m、safe_mask 全标 True
            min_dists = np.full(n_cand, self.clearance_horizon, dtype=np.float64)
            cur_min_obs = float('inf')
            safe_mask = np.ones(n_cand, dtype=bool)

        # 4. 评价函数各项打分
        gx, gy = goal_body#goal_body是本周期局部前瞻目标点在当前船体坐标系下的坐标 
        end_x = x_traj[:, -1]
        end_y = y_traj[:, -1]
        end_psi = psi[:, -1]

        dist_start = math.hypot(gx, gy)#目标推进分，权重 2.5
        dist_end = np.hypot(gx - end_x, gy - end_y)
        max_step_dist = max(self.v_max * self.predict_time, 1.0)
        # (a) 向局部目标推进分 (范围约 [-1, 1])
        score_progress = (dist_start - dist_end) / max_step_dist

        # (b) 轨迹末端朝向目标分 (范围 [0, 1])，末端朝向分，权重 1.3
        goal_ang_from_end = np.arctan2(gy - end_y, gx - end_x)
        heading_diff = np.abs(np.arctan2(
            np.sin(goal_ang_from_end - end_psi),
            np.cos(goal_ang_from_end - end_psi),
        ))
        score_heading = 1.0 - heading_diff / math.pi

        # (c) 障碍物安全裕度分 (范围 [0, 1], 并在软安全边界内加重惩罚)，最高权重 4.6
        clipped_d = np.clip(min_dists, 0.0, self.clearance_horizon)
        score_clear = clipped_d / self.clearance_horizon
        close_pen = np.where(
            min_dists < self.soft_margin,
            ((self.soft_margin - min_dists) / max(self.soft_margin - self.hull_radius, 0.2)) ** 2,
            0.0,
        )
        score_clear = score_clear - 0.8 * close_pen

        # (d) 航线贴合分: 轨迹末端到当前参考直线的垂距越小分越高
        (sx0, sy0), (sx1, sy1) = seg_body
        sdx, sdy = sx1 - sx0, sy1 - sy0
        slen = math.hypot(sdx, sdy)
        if slen > 1e-4:
            cte_end = np.abs((end_x - sx0) * sdy - (end_y - sy0) * sdx) / slen
            score_path = 1.0 - np.clip(cte_end / 10.0, 0.0, 1.0)
        else:
            score_path = np.zeros(n_cand, dtype=np.float64)

        # (e) 速度分与平滑分
        score_vel = cand_v / max(self.v_max, 0.1)
        score_smooth = -np.abs(cand_w - self.last_w_cmd) / max(self.w_max, 0.1)

        # (f) 轻微右舷偏置 (w < 0 为向右舷转向), 打破迎头正中对称
        score_starboard = np.where(cand_w < -0.02, self.starboard_bias, 0.0)

        total_score = (
            self.w_progress * score_progress
            + self.w_heading * score_heading
            + self.w_clearance * score_clear
            + self.w_path * score_path
            + self.w_velocity * score_vel
            + self.w_smooth * score_smooth
            + score_starboard
        )

        # 5. 大角度原地掉头检测 (仅在跟随 A* 无碰撞密集全局路径时启用, 如逃离 U 形陷阱或新目标在船后方 >100°):
        #    仅在周围有足够回旋空间 (cur_min_obs > 3.0m) 且引导点在船后方时刹停并原地对准出口切线,
        #    途中若逼近障碍 (<2.6m) 立即退出交还避障逻辑; 稀疏航点模式完全不启用以保持独立避障行为不变
        goal_ang = math.atan2(gy, gx)
        abs_goal_ang = abs(goal_ang)
        is_dense = self._is_dense_path()
        tan_ang = math.atan2(sdy, sdx) if (is_dense and slen > 1.0) else goal_ang
        abs_tan_ang = abs(tan_ang)
        if not is_dense:
            self.pivot_turn_sign = 0.0
        elif self.pivot_turn_sign != 0.0:
            if cur_min_obs < 2.6 or (
                abs_tan_ang < math.radians(28.0) and abs_goal_ang < math.radians(65.0)
            ):
                self.pivot_turn_sign = 0.0
        elif dist_start > 2.0 and cur_min_obs > 3.0 and abs_goal_ang > math.radians(100.0):
            ref_ang = tan_ang if slen > 1.0 else goal_ang
            self.pivot_turn_sign = 1.0 if ref_ang >= 0.0 else -1.0

        # 6. 选择最优安全前向轨迹; 若全部前向候选均碰撞, 启动原地转向脱困模式
        if self.pivot_turn_sign != 0.0:
            self.recovery_turn_sign = 0.0
            v_best = 0.0
            w_best = self.pivot_turn_sign * min(0.55, self.w_max)
            best_idx = int(np.argmin(np.abs(cand_w - w_best)))
        elif np.any(safe_mask):
            self.recovery_turn_sign = 0.0
            masked_scores = np.where(safe_mask, total_score, -1e9)
            best_idx = int(np.argmax(masked_scores))#找出得分最高的那一条安全轨迹下标 best_idx
            v_best = float(cand_v[best_idx])#查出对应的 (cand_v[best_idx], cand_w[best_idx])，作为本周期最终选定的最优前进速度和角速度
            w_best = float(cand_w[best_idx])
        else:
            # 应急脱困: 选定并锁定更空旷一侧持续原地转向, 直到出现安全前向通道
            if self.recovery_turn_sign == 0.0:
                if obs_near.shape[0] > 0:
                    front_mask = (obs_near[:, 0] > -1.0) & (obs_near[:, 0] < 14.0)
                    left_pts = obs_near[front_mask & (obs_near[:, 1] > 0.0)]
                    right_pts = obs_near[front_mask & (obs_near[:, 1] < 0.0)]
                    left_clr = float(np.min(np.hypot(left_pts[:, 0], left_pts[:, 1]))) if left_pts.size else 20.0
                    right_clr = float(np.min(np.hypot(right_pts[:, 0], right_pts[:, 1]))) if right_pts.size else 20.0
                    # 空间接近时优先右转 (-1.0, 符合右舷避让)
                    self.recovery_turn_sign = 1.0 if left_clr > right_clr + 1.0 else -1.0
                else:
                    self.recovery_turn_sign = -1.0
            # 应急脱困: 若最近障碍在船后方, 切勿倒车撞柱, 改为低速前向远离; 仅障碍在正前方极近时才轻度倒车转向
            if closest_obs_x <= 0.0:
                v_best = 0.45
                w_best = self.recovery_turn_sign * 0.35
            else:
                v_best = 0.0 if cur_min_obs > 2.6 else -0.25
                w_best = self.recovery_turn_sign * 0.55
            best_idx = int(np.argmax(min_dists))

        best_traj = np.column_stack((x_traj[best_idx], y_traj[best_idx]))
        all_trajs = np.stack((x_traj, y_traj), axis=-1)  # (N, S+1, 2)
        return v_best, w_best, best_traj, all_trajs, safe_mask, cur_min_obs

    # ==================== 底层推进器跟踪控制器 ====================
    def track_velocity_to_thrust(self, v_cmd: float, w_cmd: float, dt: float):
        """将 DWA 输出的 (v_cmd, w_cmd) 转换为左右推进器推力 (N)。
        结合 WAM-V 水动力前馈 + PI 反馈, 保证航速与转向角速度快速精准跟随。
        """
        # 1) 纵向速度控制 (水动力阻尼前馈: F_per_side ≈ 50*u + 75*u*|u|)
        speed_err = v_cmd - self.u
        self.speed_integral += speed_err * dt
        self.speed_integral = max(
            min(self.speed_integral, self.speed_int_lim), -self.speed_int_lim
        )
        ff_speed = (50.0 * v_cmd + 75.0 * v_cmd * abs(v_cmd)) / self.thrust_scale
        base_cmd = ff_speed + self.kp_speed * speed_err + self.ki_speed * self.speed_integral

        # 2) 偏航角速度控制 (水动力力矩前馈 + 反饱和 PI)
        w_err = w_cmd - self.yaw_rate
        if (w_err * self.yaw_integral) < 0.0:
            self.yaw_integral *= 0.5
        self.yaw_integral += w_err * dt
        self.yaw_integral = max(min(self.yaw_integral, self.yaw_int_lim), -self.yaw_int_lim)
        ff_yaw = (388.0 * w_cmd + 388.0 * w_cmd * abs(w_cmd)) / self.thrust_scale
        turn_cmd = ff_yaw + self.kp_yaw_rate * w_err + self.ki_yaw_rate * self.yaw_integral

        # 3) 差速推力分配 + 推力变化率限幅 (平滑电机出力, 抑制船头抖动)
        raw_left = max(min(base_cmd - turn_cmd, 1.0), -1.0) * self.thrust_scale
        raw_right = max(min(base_cmd + turn_cmd, 1.0), -1.0) * self.thrust_scale
        max_delta = self.max_thrust_rate * dt
        left_thrust = self.last_left_thrust + max(
            min(raw_left - self.last_left_thrust, max_delta), -max_delta
        )
        right_thrust = self.last_right_thrust + max(
            min(raw_right - self.last_right_thrust, max_delta), -max_delta
        )
        self.last_left_thrust = left_thrust
        self.last_right_thrust = right_thrust
        return left_thrust, right_thrust

    # ==================== 主循环 (10 Hz) ====================
    def control_loop(self):
        now = self.get_clock().now()
        if self.last_time is None:
            dt = 1.0 / self.rate
        else:
            dt = (now - self.last_time).nanoseconds * 1e-9
            if dt <= 0.0 or dt > 1.0:
                dt = 1.0 / self.rate
        self.last_time = now

        if self.pos is None or self.yaw is None or self.finished or not self.has_path:
            self.stop_thrusters()
            return

        # 激光超时保护: 若超过 scan_timeout 未收到 /wamv/scan, 清空过期障碍点
        if self.last_scan_time is not None:
            if (now - self.last_scan_time).nanoseconds * 1e-9 > self.scan_timeout:
                self.obs_body = np.empty((0, 2), dtype=np.float64)

        # ---- 1. 航路点切换与终点到达判定 (自动适配稀疏航点与 A* 密集路径) ----
        final_goal = self.waypoints[-1]
        dist_to_final = math.hypot(final_goal[0] - self.pos[0], final_goal[1] - self.pos[1])
        dense_mode = self._is_dense_path()

        if dense_mode:
            rem_path_len = self._advance_dense_wp_index()
            target = final_goal
            is_last_seg = rem_path_len < 8.5
            dist_to_target = dist_to_final
            if dist_to_final <= self.goal_tol and rem_path_len <= self.goal_tol + 6.0:
                self.finished = True
                self.stop_thrusters()
                self.get_logger().info(
                    f'已沿全局路径安全避障到达终点 ({final_goal[0]:.1f}, {final_goal[1]:.1f}), '
                    f'当前位置 ({self.pos[0]:.2f}, {self.pos[1]:.2f}), 任务完成!'
                )
                return
        else:
            is_last_seg = (self.wp_index + 1) >= (len(self.waypoints) - 1)
            target = self.waypoints[self.wp_index + 1]
            dist_to_target = math.hypot(target[0] - self.pos[0], target[1] - self.pos[1])

            # 对于中间航路点: 进入 accept_r 圆, 或绕障后已越过该航段终点垂面即平滑切换至下一航段 (避免绕远后折返画圈)
            passed_mid_wp = False
            if not is_last_seg:
                p0 = self.waypoints[self.wp_index]
                sdx, sdy = target[0] - p0[0], target[1] - p0[1]
                slen = math.hypot(sdx, sdy)
                if slen > 1e-4:
                    along = ((self.pos[0] - p0[0]) * sdx + (self.pos[1] - p0[1]) * sdy) / slen
                    if along >= slen - 1.0:
                        passed_mid_wp = True

            switch_r = self.goal_tol if is_last_seg else self.accept_r
            if dist_to_target <= switch_r or passed_mid_wp:
                if not is_last_seg:
                    self.wp_index += 1
                    target = self.waypoints[self.wp_index + 1]
                    is_last_seg = (self.wp_index + 1) >= (len(self.waypoints) - 1)
                    dist_to_target = math.hypot(target[0] - self.pos[0], target[1] - self.pos[1])
                    self.get_logger().info(
                        f'切换至航段 {self.wp_index}/{len(self.waypoints) - 1}, '
                        f'下一目标点: ({target[0]:.1f}, {target[1]:.1f})'
                    )
                elif self.loop_waypoints:
                    self.wp_index = 0
                    target = self.waypoints[1]
                    self.get_logger().info('已到达终点, 循环模式: 重新开始')
                else:
                    self.finished = True
                    self.stop_thrusters()
                    self.get_logger().info(
                        f'已安全避障并到达终点 ({target[0]:.1f}, {target[1]:.1f}), '
                        f'当前位置 ({self.pos[0]:.2f}, {self.pos[1]:.2f}), 任务完成!'
                    )
                    return

        # ---- 2. 计算局部前瞻目标与参考航段 (转换至船体坐标系) ----
        goal_map, (seg_p0, seg_p1) = self.compute_local_goal()#compute_local_goal算出引导点
        goal_body = self.map_to_body(*goal_map)
        seg_body = (self.map_to_body(*seg_p0), self.map_to_body(*seg_p1))

        # 接近最终终点时线性降速, 避免冲过终点
        v_limit = self.v_max
        if is_last_seg and dist_to_target < 8.0:
            v_limit = max(0.35, self.v_max * (dist_to_target / 8.0))

        # ---- 3. 运行 DWA 选出最优安全速度 (v*, w*), 并做轻量平滑抑制推力抖动 ----
        raw_v_cmd, raw_w_cmd, best_traj, all_trajs, safe_mask, min_obs = self.plan_dwa(
            goal_body, seg_body, v_limit
        )#goal_body：视线点，即DWA的临时终点，seg_body：作为参考线段，v_limit：最多能跑多快，函数返回最优原始速度
        v_cmd = self.cmd_alpha * raw_v_cmd + (1.0 - self.cmd_alpha) * self.last_v_cmd#平滑处理
        w_cmd = self.cmd_alpha * raw_w_cmd + (1.0 - self.cmd_alpha) * self.last_w_cmd
        self.last_v_cmd = v_cmd
        self.last_w_cmd = w_cmd

        # ---- 4. 底层推力跟踪并发布 ----
        left_thrust, right_thrust = self.track_velocity_to_thrust(v_cmd, w_cmd, dt)
        self.publish_thrust(left_thrust, right_thrust)

        # ---- 5. RViz2 可视化 ----
        stamp_msg = now.to_msg()
        self.publish_actual_path(stamp_msg)
        self.publish_dwa_markers(stamp_msg, best_traj, all_trajs, safe_mask, goal_map, target)

        # ---- 6. 节流状态日志 (每 2 秒打印一次) ----
        if self.last_log_time is None or (now - self.last_log_time).nanoseconds * 1e-9 >= 2.0:
            self.last_log_time = now
            obs_str = f'{min_obs:.1f}m' if math.isfinite(min_obs) else 'inf'
            safe_cnt = int(np.sum(safe_mask))
            self.get_logger().info(
                f'pos=({self.pos[0]:.1f},{self.pos[1]:.1f}) yaw={math.degrees(self.yaw):.0f}deg '
                f'u={self.u:.2f} wz={self.yaw_rate:+.2f} | '
                f'DWA=(v:{v_cmd:.2f}, w:{w_cmd:+.2f}) safe={safe_cnt}/{safe_mask.size} '
                f'min_obs={obs_str} wp={self.wp_index + 1}/{len(self.waypoints) - 1} '
                f'thr=({left_thrust:.0f},{right_thrust:.0f})N'
            )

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

    def publish_dwa_markers(self, stamp_msg, best_traj, all_trajs, safe_mask, goal_map, target):
        arr = MarkerArray()

        # 1) 候选轨迹扇面 (LINE_LIST, 绿色=安全候选, 暗红色=碰撞淘汰候选; 抽稀显示防 RViz 卡顿)
        fan = Marker()
        fan.header.frame_id = self.map_frame
        fan.header.stamp = stamp_msg
        fan.ns = 'dwa_candidates'
        fan.id = 0
        fan.type = Marker.LINE_LIST
        fan.action = Marker.ADD
        fan.pose.orientation.w = 1.0
        fan.scale.x = 0.06

        c_safe = ColorRGBA(r=0.35, g=0.85, b=0.55, a=0.30)
        c_hit = ColorRGBA(r=0.90, g=0.25, b=0.25, a=0.22)

        stride = max(1, all_trajs.shape[0] // 35)
        for idx in range(0, all_trajs.shape[0], stride):
            mx, my = self.body_to_map_array(all_trajs[idx, :, 0], all_trajs[idx, :, 1])
            col = c_safe if safe_mask[idx] else c_hit
            for j in range(0, len(mx) - 1, 2):
                j_next = min(j + 2, len(mx) - 1)
                fan.points.append(Point(x=float(mx[j]), y=float(my[j]), z=0.15))
                fan.points.append(Point(x=float(mx[j_next]), y=float(my[j_next]), z=0.15))
                fan.colors.append(col)
                fan.colors.append(col)
        arr.markers.append(fan)

        # 2) 最优选中轨迹 (亮青色粗线)
        best_m = Marker()
        best_m.header = fan.header
        best_m.ns = 'dwa_best'
        best_m.id = 1
        best_m.type = Marker.LINE_STRIP
        best_m.action = Marker.ADD
        best_m.pose.orientation.w = 1.0
        best_m.scale.x = 0.22
        best_m.color = ColorRGBA(r=0.0, g=0.95, b=1.0, a=1.0)
        bmx, bmy = self.body_to_map_array(best_traj[:, 0], best_traj[:, 1])
        for j in range(len(bmx)):
            best_m.points.append(Point(x=float(bmx[j]), y=float(bmy[j]), z=0.25))
        arr.markers.append(best_m)

        # 3) DWA 局部前瞻目标点 (蓝球)
        gm = Marker()
        gm.header = fan.header
        gm.ns = 'dwa_goal'
        gm.id = 2
        gm.type = Marker.SPHERE
        gm.action = Marker.ADD
        gm.pose.position.x = float(goal_map[0])
        gm.pose.position.y = float(goal_map[1])
        gm.pose.position.z = 0.3
        gm.pose.orientation.w = 1.0
        gm.scale.x = gm.scale.y = gm.scale.z = 0.8
        gm.color = ColorRGBA(r=0.15, g=0.45, b=1.0, a=1.0)
        arr.markers.append(gm)

        # 4) 当前目标航路点 (红球)
        wp_m = Marker()
        wp_m.header = fan.header
        wp_m.ns = 'wp'
        wp_m.id = 3
        wp_m.type = Marker.SPHERE
        wp_m.action = Marker.ADD
        wp_m.pose.position.x = float(target[0])
        wp_m.pose.position.y = float(target[1])
        wp_m.pose.position.z = 0.3
        wp_m.pose.orientation.w = 1.0
        wp_m.scale.x = wp_m.scale.y = wp_m.scale.z = 1.1
        wp_m.color = ColorRGBA(r=1.0, g=0.2, b=0.2, a=1.0)
        arr.markers.append(wp_m)

        self.traj_marker_pub.publish(arr)


def main(args=None):
    rclpy.init(args=args)
    node = DWALocalPlanner()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node.stop_thrusters()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
