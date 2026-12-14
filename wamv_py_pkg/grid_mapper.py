#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
VRX (ROS 2 Jazzy + Gazebo Harmonic) WAM-V 无人艇
实时 2D 占据栅格建图 + Scipy 两层欧氏距离膨胀节点 (grid_mapper.py)
=================================================================
功能:
- 通过 tf2_ros 查询 map -> wamv/wamv/base_link 实时位姿 (与 map_tf_pub / RViz2 像素级对齐)
- 订阅官方 pointcloud_to_laserscan 输出的 2D 激光 /wamv/scan
- 采用 Log-Odds 概率栅格 + NumPy 向量化射线追踪更新占据概率:
    * 多次命中确认障碍, 抗单帧波浪噪点
    * 畅通射线自动擦除被移走的动态障碍物
- 采用 scipy.ndimage.distance_transform_edt 计算精确两层欧氏膨胀代价地图:
    * d <= hard_inflation_radius (2.3 m): cost = 100 (A* 硬禁行)
    * 2.3 m < d <= soft_inflation_radius (6.0 m): cost = 1 ~ 95 (二次方平滑软代价)
    * d > 6.0 m: cost = 0 (开阔/未知水域乐观假设)
- 以 publish_rate (2 Hz) 锁存发布 /map 与 /costmap (TRANSIENT_LOCAL)
"""

import math

import numpy as np
from scipy.ndimage import distance_transform_edt
import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
import tf2_ros
from nav_msgs.msg import OccupancyGrid
from sensor_msgs.msg import LaserScan


def quat_to_yaw(q) -> float:
    return math.atan2(
        2.0 * (q.w * q.z + q.x * q.y),
        1.0 - 2.0 * (q.y * q.y + q.z * q.z),
    )


class GridMapperNode(Node):
    def __init__(self):
        super().__init__('grid_mapper')

        # ---------------- 1. 栅格地图几何参数 ----------------
        self.declare_parameter('map_frame', 'map')
        self.declare_parameter('base_frame', 'wamv/wamv/base_link')
        self.declare_parameter('scan_topic', '/wamv/scan')
        self.declare_parameter('resolution', 0.5)            # 栅格分辨率 m/cell
        self.declare_parameter('origin_x', -30.0)            # 地图左下角 X (m)
        self.declare_parameter('origin_y', -60.0)            # 地图左下角 Y (m)
        self.declare_parameter('width', 320)                 # 宽 320 格 -> 160 m (x in [-30, 130])
        self.declare_parameter('height', 240)                # 高 240 格 -> 120 m (y in [-60, 60])

        # ---------------- 2. 激光滤波与 Log-Odds 更新参数 ----------------
        self.declare_parameter('self_box_x', 1.2)            # 过滤船体中心支架杂点 X 半宽 (m)
        self.declare_parameter('self_box_y', 0.8)            # 过滤船体中心支架杂点 Y 半宽 (m)
        self.declare_parameter('max_update_range', 26.0)     # 有限命中射线最大建图距离 (m)
        self.declare_parameter('free_inf_range', 18.0)       # +inf 畅通射线清空空闲水域距离 (m)
        self.declare_parameter('log_occ', 1.0)               # 单次命中累加的对数几率
        self.declare_parameter('log_free', 0.45)             # 单次穿透扣减的对数几率
        self.declare_parameter('l_min', -2.5)                # Log-Odds 下限 (低限保证新出现动态障碍 0.4s 内确认)
        self.declare_parameter('l_max', 3.5)                 # Log-Odds 上限 (上限适中保证被移走障碍 ~0.8s 擦除)
        self.declare_parameter('occ_thresh', 1.4)            # 确认障碍阈值 (未知格需 >=2 次命中防单帧噪点)
        self.declare_parameter('free_thresh', -0.3)          # 确认空闲阈值

        # ---------------- 3. 两层欧氏膨胀参数 ----------------
        self.declare_parameter('hard_inflation_radius', 2.3)  # 硬禁行膨胀半径 (m): 半宽 1.23m + 1.07m 裕度
        self.declare_parameter('soft_inflation_radius', 6.0)  # 软代价外边界 (m)
        self.declare_parameter('soft_cost_max', 95.0)         # 软代价最大值 (1..95, 100 保留给硬禁行)
        self.declare_parameter('publish_rate', 2.0)           # /map 与 /costmap 发布频率 (Hz)

        self.map_frame = str(self.get_parameter('map_frame').value)
        self.base_frame = str(self.get_parameter('base_frame').value)
        scan_topic = str(self.get_parameter('scan_topic').value)

        self.res = float(self.get_parameter('resolution').value)
        self.origin_x = float(self.get_parameter('origin_x').value)
        self.origin_y = float(self.get_parameter('origin_y').value)
        self.width = int(self.get_parameter('width').value)
        self.height = int(self.get_parameter('height').value)

        self.self_box_x = float(self.get_parameter('self_box_x').value)
        self.self_box_y = float(self.get_parameter('self_box_y').value)
        self.max_update_range = float(self.get_parameter('max_update_range').value)
        self.free_inf_range = float(self.get_parameter('free_inf_range').value)
        self.log_occ = float(self.get_parameter('log_occ').value)
        self.log_free = float(self.get_parameter('log_free').value)
        self.l_min = float(self.get_parameter('l_min').value)
        self.l_max = float(self.get_parameter('l_max').value)
        self.occ_thresh = float(self.get_parameter('occ_thresh').value)
        self.free_thresh = float(self.get_parameter('free_thresh').value)

        self.r_hard = float(self.get_parameter('hard_inflation_radius').value)
        self.r_soft = max(self.r_hard + 0.5, float(self.get_parameter('soft_inflation_radius').value))
        self.soft_cost_max = float(self.get_parameter('soft_cost_max').value)
        self.pub_rate = float(self.get_parameter('publish_rate').value)

        # 内部栅格状态: shape=(H, W), 行对应 Y、列对应 X (与 ROS OccupancyGrid 行优先一致)
        self.log_odds = np.zeros((self.height, self.width), dtype=np.float32)
        self.seen = np.zeros((self.height, self.width), dtype=bool)
        self.scan_count = 0

        # 预生成射线沿途采样距离序列 (每 0.35 m 采一点, 密集覆盖 0.5 m 网格无漏格)
        self.ray_sample_step = 0.35
        self.ray_steps = np.arange(
            1.5,
            max(self.max_update_range, self.free_inf_range) + self.ray_sample_step,
            self.ray_sample_step,
            dtype=np.float64,
        )

        # TF2 监听: 获取 map -> wamv/wamv/base_link 实时位姿
        self.tf_buffer = tf2_ros.Buffer(cache_time=Duration(seconds=10.0))#要获取坐标变换之前，先要创建缓存和后台监听器
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)#监听器会订阅/tf /tf_static，把收到的坐标存进缓存中

        # 锁存 QoS: 保证后启动的 global_planner 和 RViz2 立刻拿到最新地图与代价图
        latched_qos = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        self.map_pub = self.create_publisher(OccupancyGrid, '/map', latched_qos)
        self.costmap_pub = self.create_publisher(OccupancyGrid, '/costmap', latched_qos)

        self.create_subscription(LaserScan, scan_topic, self.scan_cb, qos_profile_sensor_data)
        self.create_timer(1.0 / max(self.pub_rate, 0.2), self.publish_grids)

        # 启动后立即发布一张初始空代价地图, 方便全局规划器在未知水域立刻起步
        self.publish_grids()

        self.get_logger().info(
            f'2D 实时建图节点启动: {self.width}x{self.height} @ {self.res:.2f}m '
            f'(x=[{self.origin_x:.0f},{self.origin_x + self.width * self.res:.0f}], '
            f'y=[{self.origin_y:.0f},{self.origin_y + self.height * self.res:.0f}]), '
            f'膨胀 R_hard={self.r_hard:.1f}m / R_soft={self.r_soft:.1f}m'
        )

    def _lookup_pose(self, scan_frame: str, stamp):#查找船相对map的坐标变换
        """优先按扫描时间戳查 TF, 若 TF 略有滞后则回退到最新可用变换。"""
        try:
            tf_msg = self.tf_buffer.lookup_transform(
                self.map_frame, scan_frame, stamp, timeout=Duration(seconds=0.0)
            )
        except tf2_ros.TransformException:
            try:
                tf_msg = self.tf_buffer.lookup_transform(
                    self.map_frame, scan_frame, Time(), timeout=Duration(seconds=0.0)
                )
            except tf2_ros.TransformException:
                return None
        tr = tf_msg.transform.translation
        yaw = quat_to_yaw(tf_msg.transform.rotation)
        return float(tr.x), float(tr.y), yaw

    def scan_cb(self, msg: LaserScan):
        scan_frame = msg.header.frame_id or self.base_frame
        pose = self._lookup_pose(scan_frame, msg.header.stamp)#返回激光收到时，船在map系的位置
        if pose is None:
            return
        rx, ry, ryaw = pose

        ranges = np.asarray(msg.ranges, dtype=np.float64)#转成NumPy数组，方便后续计算
        n = ranges.size
        if n == 0:
            return

        angles = msg.angle_min + np.arange(n, dtype=np.float64) * msg.angle_increment
        r_min = max(0.2, float(msg.range_min))
        r_max = min(float(msg.range_max), self.max_update_range)

        # 1) 提取有效障碍命中射线 (剔除船体中心支架区域)
        finite_mask = np.isfinite(ranges) & (ranges >= r_min) & (ranges <= r_max)#提取ranges中的有效的障碍物到船的距离，同时满足 3 个条件的位置才标 True，否则为 False
        hit_r = ranges[finite_mask]#把 finite_mask 放进中括号里，NumPy 会自动只留下 True 位置的元素
        hit_ang = angles[finite_mask]#这样筛完后，hit_r 和 hit_ang 里就全是干干净净的有效障碍命中点了，可以放心拿去做后面的三角函数坐标计算。
        if hit_r.size > 0:
            bx = hit_r * np.cos(hit_ang)#转成直角坐标系
            by = hit_r * np.sin(hit_ang)
            keep = ~((np.abs(bx) < self.self_box_x) & (np.abs(by) < self.self_box_y))#去掉落入船中心 1.2 m × 0.8 m 支架框内的点，防止把船自己的立柱建进地图里当成障碍。
            hit_r = hit_r[keep]
            hit_ang = hit_ang[keep]

        # 2) 提取 +inf 畅通射线 (清空沿途 free_inf_range 内的空闲水域, 擦除已移走的障碍)
        inf_mask = np.isinf(ranges) & (ranges > 0.0)
        inf_ang = angles[inf_mask]

        # 汇总所有需要沿射线清空空闲水域的 (角度, 清空终点距离)
        # 命中射线停在 hit_r - 0.45m 处, 避免把障碍物命中格自己误清空
        free_ang_parts = []
        free_end_parts = []
        if hit_r.size > 0:
            hit_free_end = hit_r - 0.45#得到需要清理的numpy数组
            valid_hf = hit_free_end > 1.5#判断比1.5大得到布尔掩码valid_hf
            if np.any(valid_hf):#如果有有效命中
                free_ang_parts.append(hit_ang[valid_hf])
                free_end_parts.append(hit_free_end[valid_hf])
        if inf_ang.size > 0:
            free_ang_parts.append(inf_ang)
            free_end_parts.append(np.full(inf_ang.size, self.free_inf_range, dtype=np.float64))

        W = self.width
        H = self.height
        inv_res = 1.0 / self.res
        ox0 = self.origin_x
        oy0 = self.origin_y

        # 3) 计算本帧全部命中障碍的唯一栅格索引
        occ_flat_unique = np.empty(0, dtype=np.int64)
        if hit_r.size > 0:
            world_hit_ang = ryaw + hit_ang#障碍物在map系的角度
            hx = rx + hit_r * np.cos(world_hit_ang)#障碍物在世界坐标系里的坐标
            hy = ry + hit_r * np.sin(world_hit_ang)
            gx = np.floor((hx - ox0) * inv_res).astype(np.int64)#减去地图左下角原点除以格子边长将连续米数坐标转化为栅格坐标
            gy = np.floor((hy - oy0) * inv_res).astype(np.int64)
            in_b = (gx >= 0) & (gx < W) & (gy >= 0) & (gy < H)#剔除超出地图边界的点得到
            if np.any(in_b):
                occ_flat_unique = np.unique(gy[in_b] * W + gx[in_b])#把二维坐标压缩成一维，去重并从小到大排序，得到障碍物编号

        # 4) 向量化射线采样计算本帧全部空闲水域的唯一栅格索引
        free_flat_unique = np.empty(0, dtype=np.int64)
        if free_ang_parts:
            all_ang = np.concatenate(free_ang_parts)
            all_end = np.concatenate(free_end_parts)
            # 构造 (M_rays, K_steps) 掩码, 仅保留小于该射线终点的采样点
            step_mask = self.ray_steps[None, :] <= all_end[:, None]
            ray_idx, step_idx = np.nonzero(step_mask)
            if ray_idx.size > 0:
                w_ang = ryaw + all_ang[ray_idx]
                dists = self.ray_steps[step_idx]
                fx = rx + dists * np.cos(w_ang)
                fy = ry + dists * np.sin(w_ang)
                fgx = np.floor((fx - ox0) * inv_res).astype(np.int64)
                fgy = np.floor((fy - oy0) * inv_res).astype(np.int64)
                in_b = (fgx >= 0) & (fgx < W) & (fgy >= 0) & (fgy < H)
                if np.any(in_b):
                    free_flat_unique = np.unique(fgy[in_b] * W + fgx[in_b])#空闲水域编号
                    if occ_flat_unique.size > 0:
                        # 同一帧内既被命中又被旁邻射线擦过的格子, 优先按命中处理
                        free_flat_unique = np.setdiff1d(
                            free_flat_unique, occ_flat_unique, assume_unique=True#将去掉纳入到障碍物的坐标
                        )

        # 5) 批量更新 Log-Odds 并限幅 (每格每帧最多更新一次, 距离远近权重均衡)
        log_flat = self.log_odds.ravel()#将二维数组转为一维
        seen_flat = self.seen.ravel()
        if free_flat_unique.size > 0:
            log_flat[free_flat_unique] = np.maximum(
                self.l_min, log_flat[free_flat_unique] - self.log_free#每个空闲格扣0.45分，最低不低于-2.5
            )#如果没有下限，一片空水被扫几分钟变成 -500，突然漂来一个新障碍时每帧只加 +1.0，要几百帧才能认出来，封底 -2.5 后，新障碍只需约 4 帧（0.4 秒）
            seen_flat[free_flat_unique] = True#雷达已经看过这些格子，标记为true
        if occ_flat_unique.size > 0:
            log_flat[occ_flat_unique] = np.minimum(
                self.l_max, log_flat[occ_flat_unique] + self.log_occ#每个障碍格加1.0 分，最高不超过3.5分
            )
            seen_flat[occ_flat_unique] = True

        self.scan_count += 1#记录已经成功处理了多少帧激光扫描数据

    def _build_grid_msg(self, stamp_msg, data_int8: np.ndarray) -> OccupancyGrid:#箭头后面是返回值类型提示，表示这个函数最后 return 出来的是一个 OccupancyGrid 地图消息。
        msg = OccupancyGrid()#将numpy数组打包成ROS2的标准消息格式OccupancyGrid
        msg.header.stamp = stamp_msg#生成时刻
        msg.header.frame_id = self.map_frame#参考的坐标系
        msg.info.map_load_time = stamp_msg
        msg.info.resolution = self.res
        msg.info.width = self.width
        msg.info.height = self.height
        msg.info.origin.position.x = self.origin_x
        msg.info.origin.position.y = self.origin_y
        msg.info.origin.position.z = 0.0
        msg.info.origin.orientation.w = 1.0
        msg.data = data_int8.ravel(order='C').tolist()
        return msg

    def publish_grids(self):#由定时器以 2 Hz 周期调用，负责把内部记分板 self.log_odds 翻译成两张不同用途的 ROS 地图并发布出去
        stamp_msg = self.get_clock().now().to_msg()

        # ---- 1. 原始占据栅格 /map (-1=未知, 0=空闲, 100=确认障碍) ----
        occ_bin = self.log_odds >= self.occ_thresh#确认为障碍物格子对应的二维布尔掩码
        raw_map = np.full((self.height, self.width), -1, dtype=np.int8)
        raw_map[self.seen & (self.log_odds <= self.free_thresh)] = 0#雷达看过且分数 <= -0.3 的格子，刷成 0（空闲水面）
        # 介于 free_thresh 与 occ_thresh 之间的不确定观测格, 按概率映射到 1..90
        mid_mask = self.seen & (self.log_odds > self.free_thresh) & (~occ_bin)#筛出“观测过、还没确认空、也没实锤成障碍”的格子
        if np.any(mid_mask):
            prob = 1.0 / (1.0 + np.exp(-self.log_odds[mid_mask]))#用 Sigmoid 公式把对数几率分数还原回占据概率prob
            raw_map[mid_mask] = np.clip(np.rint(prob * 100.0), 1, 90).astype(np.int8)#把概率P转换为对应的1-90的分数
        raw_map[occ_bin] = 100#把所有实锤障碍格统一刷成 100

        # ---- 2. 两层欧氏距离膨胀代价地图 /costmap (未知区域保持 0 = 乐观探索) ----
        costmap = np.zeros((self.height, self.width), dtype=np.int8)
        if np.any(occ_bin):
            dist_m = distance_transform_edt(~occ_bin) * self.res#算出每个空闲水面到最近障碍物的距离
            hard_mask = dist_m <= self.r_hard#空闲水面距离障碍物的距离如果小于r_hard则标记为禁行区
            soft_mask = (~hard_mask) & (dist_m <= self.r_soft)#不是禁行区但小于r_soft则为缓冲带，允许通过但尽量别走，走进缓冲带会耗费额外代价
            if np.any(soft_mask):
                ratio = (self.r_soft - dist_m[soft_mask]) / (self.r_soft - self.r_hard)
                soft_vals = np.rint(self.soft_cost_max * (ratio ** 2))#四舍五入后钳在 1 ~ 95：越靠近障碍代价
                costmap[soft_mask] = np.clip(soft_vals, 1, int(self.soft_cost_max)).astype(np.int8)
            costmap[hard_mask] = 100#障碍物栅格代价为100

        self.map_pub.publish(self._build_grid_msg(stamp_msg, raw_map))
        self.costmap_pub.publish(self._build_grid_msg(stamp_msg, costmap))


def main(args=None):
    rclpy.init(args=args)
    node = GridMapperNode()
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
