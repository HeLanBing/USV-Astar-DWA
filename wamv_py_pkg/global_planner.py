#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
VRX (ROS 2 Jazzy + Gazebo Harmonic) WAM-V 无人艇
代价感知 8 邻域 A* 全局规划与自动重规划节点 (global_planner.py)
=================================================================
功能:
- 通过 tf2_ros 查询 map -> wamv/wamv/base_link 实时船体位置
- 订阅 /costmap (OccupancyGrid, TRANSIENT_LOCAL) 获取两层膨胀代价地图
- 订阅 /goal_pose (PoseStamped, 匹配 RViz2 "2D Goal Pose" 工具), 同时支持
  default_goal_x / default_goal_y 启动参数以便一键测试
- 8 邻域代价感知 A* 搜索 (Octile 启发 + 禁止对角穿角 + 起点/终点 BFS 软脱离保护)
- 路径后处理: 代价保护视线抽稀 (Shortcut) + 1.0 m 等距重采样 + 安全拉普拉斯平滑
- 1 Hz 自动重规划巡检: 路径前方落入硬膨胀区或偏离全局路径 > 8 m 时自动重算
- 锁存发布 /global_path (nav_msgs/Path, TRANSIENT_LOCAL) 与 /global_planner/goal_marker
"""

from collections import deque
import heapq
import math
import time

import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
import tf2_ros
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid, Path
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker


SQRT2 = math.sqrt(2.0)


class GlobalPlannerNode(Node):
    def __init__(self):
        super().__init__('global_planner')

        # ---------------- 1. 坐标系与话题参数 ----------------
        self.declare_parameter('map_frame', 'map')
        self.declare_parameter('base_frame', 'wamv/wamv/base_link')
        self.declare_parameter('costmap_topic', '/costmap')
        self.declare_parameter('goal_topic', '/goal_pose')
        self.declare_parameter('path_topic', '/global_path')

        # 默认目标坐标 (NaN 表示等待用户在 RViz2 中用 2D Goal Pose 点击指定)
        self.declare_parameter('default_goal_x', float('nan'))
        self.declare_parameter('default_goal_y', float('nan'))

        # ---------------- 2. A* 代价搜索与后处理参数 ----------------
        self.declare_parameter('lethal_cost', 98)             # >= 该代价的栅格视为硬禁行
        self.declare_parameter('cost_weight', 4.0)            # 软代价惩罚系数 lambda
        self.declare_parameter('escape_radius', 4.5)          # 起点/终点陷入膨胀边缘时的 BFS 脱离半径 (m)
        self.declare_parameter('resample_spacing', 1.0)       # 输出全局路径重采样间距 (m)
        self.declare_parameter('smooth_iterations', 6)        # 安全拉普拉斯平滑迭代次数
        self.declare_parameter('max_expansions', 65000)       # A* 最大展开节点上限 (防止无解时阻塞)

        # ---------------- 3. 自动重规划触发参数 ----------------
        self.declare_parameter('replan_rate', 1.0)            # 路径受阻/偏离巡检频率 (Hz)
        self.declare_parameter('min_replan_interval', 0.8)    # 连续重规划最小冷却时间 (s)
        self.declare_parameter('replan_cost_thresh', 95)      # 剩余路径上任一点代价 >= 该值即触发重规划
        self.declare_parameter('deviation_threshold', 8.0)    # 船偏离全局路径超过该距离 (m) 触发重规划
        self.declare_parameter('goal_tolerance', 3.0)         # 到达终点判定半径 (m)

        self.map_frame = str(self.get_parameter('map_frame').value)
        self.base_frame = str(self.get_parameter('base_frame').value)
        costmap_topic = str(self.get_parameter('costmap_topic').value)
        goal_topic = str(self.get_parameter('goal_topic').value)
        path_topic = str(self.get_parameter('path_topic').value)

        gx = float(self.get_parameter('default_goal_x').value)
        gy = float(self.get_parameter('default_goal_y').value)
        self.goal = (gx, gy) if (math.isfinite(gx) and math.isfinite(gy)) else None

        self.lethal_cost = int(self.get_parameter('lethal_cost').value)
        self.cost_weight = float(self.get_parameter('cost_weight').value)
        self.escape_radius = float(self.get_parameter('escape_radius').value)
        self.resample_spacing = float(self.get_parameter('resample_spacing').value)
        self.smooth_iters = int(self.get_parameter('smooth_iterations').value)
        self.max_expansions = int(self.get_parameter('max_expansions').value)

        self.replan_rate = float(self.get_parameter('replan_rate').value)
        self.min_replan_interval = float(self.get_parameter('min_replan_interval').value)
        self.replan_cost_thresh = int(self.get_parameter('replan_cost_thresh').value)
        self.deviation_thresh = float(self.get_parameter('deviation_threshold').value)
        self.goal_tol = float(self.get_parameter('goal_tolerance').value)

        # 状态变量
        self.costmap = None          # np.ndarray shape=(H, W), dtype=np.int16
        self.cost_list = None        # 展平 Python list, 加速 A* 内循环索引
        self.width = 0
        self.height = 0
        self.res = 0.5
        self.origin_x = 0.0
        self.origin_y = 0.0

        self.current_path = None     # list[(x, y)] in map frame
        self.goal_reached = False
        self.last_plan_time = 0.0
        self.plan_count = 0

        # TF2 监听
        self.tf_buffer = tf2_ros.Buffer(cache_time=Duration(seconds=10.0))
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        latched_qos = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
        )

        # 订阅 & 发布
        self.create_subscription(OccupancyGrid, costmap_topic, self.costmap_cb, latched_qos)
        self.create_subscription(PoseStamped, goal_topic, self.goal_cb, 10)
        self.path_pub = self.create_publisher(Path, path_topic, latched_qos)
        self.goal_marker_pub = self.create_publisher(Marker, '/global_planner/goal_marker', latched_qos)

        self.create_timer(1.0 / max(self.replan_rate, 0.2), self.replan_timer_cb)

        goal_desc = f'默认目标 ({self.goal[0]:.1f}, {self.goal[1]:.1f})' if self.goal else '等待 RViz2 2D Goal Pose'
        self.get_logger().info(
            f'A* 全局规划器启动: {goal_desc}, lethal={self.lethal_cost}, '
            f'cost_weight={self.cost_weight:.1f}, 重规划巡检={self.replan_rate:.1f}Hz'
        )

    # ==================== 坐标转换与状态查询 ====================
    def _get_boat_xy(self):
        try:
            tf_msg = self.tf_buffer.lookup_transform(
                self.map_frame, self.base_frame, Time(), timeout=Duration(seconds=0.0)
            )
            tr = tf_msg.transform.translation
            return float(tr.x), float(tr.y)
        except tf2_ros.TransformException:
            return None

    def _world_to_grid(self, wx: float, wy: float):
        gx = int(math.floor((wx - self.origin_x) / self.res))
        gy = int(math.floor((wy - self.origin_y) / self.res))
        gx = max(0, min(self.width - 1, gx))
        gy = max(0, min(self.height - 1, gy))
        return gx, gy

    def _grid_to_world(self, gx: int, gy: int):
        return (
            self.origin_x + (gx + 0.5) * self.res,
            self.origin_y + (gy + 0.5) * self.res,
        )

    def _cost_at_world(self, wx: float, wy: float) -> int:
        gx = int(math.floor((wx - self.origin_x) / self.res))
        gy = int(math.floor((wy - self.origin_y) / self.res))
        if gx < 0 or gx >= self.width or gy < 0 or gy >= self.height:
            return 100
        return int(self.costmap[gy, gx])

    # ==================== 回调 ====================
    def costmap_cb(self, msg: OccupancyGrid):
        w = int(msg.info.width)
        h = int(msg.info.height)
        if w <= 0 or h <= 0 or len(msg.data) != w * h:
            return
        arr = np.asarray(msg.data, dtype=np.int16).reshape((h, w))
        # 未知格 (-1) 按乐观 0 处理
        arr = np.where(arr < 0, 0, arr)
        self.costmap = arr
        self.cost_list = arr.ravel().tolist()
        self.width = w
        self.height = h
        self.res = float(msg.info.resolution)
        self.origin_x = float(msg.info.origin.position.x)
        self.origin_y = float(msg.info.origin.position.y)

        # 若已设定目标但尚无全局路径, 收到首张代价图后立刻规划
        if self.goal is not None and self.current_path is None and not self.goal_reached:
            self._try_plan(reason='首次收到代价图', force=True)

    def goal_cb(self, msg: PoseStamped):
        gx = float(msg.pose.position.x)
        gy = float(msg.pose.position.y)
        if not (math.isfinite(gx) and math.isfinite(gy)):
            return
        self.goal = (gx, gy)
        self.goal_reached = False
        self.current_path = None
        self.get_logger().info(f'收到新全局目标点 /goal_pose: ({gx:.2f}, {gy:.2f})')
        self._publish_goal_marker(gx, gy)
        self._try_plan(reason='新目标点', force=True)

    # ==================== 1 Hz 自动重规划巡检 ====================
    def replan_timer_cb(self):
        if self.goal is None or self.costmap is None:
            return
        boat = self._get_boat_xy()
        if boat is None:
            return

        dist_goal = math.hypot(self.goal[0] - boat[0], self.goal[1] - boat[1])
        if dist_goal <= self.goal_tol:
            if not self.goal_reached:
                self.goal_reached = True
                self.get_logger().info(
                    f'船已到达全局目标 ({self.goal[0]:.1f}, {self.goal[1]:.1f}) 附近 (距离 {dist_goal:.2f}m), 停止巡检重规划'
                )
            return
        self.goal_reached = False

        if self.current_path is None:
            self._try_plan(reason='初始化规划', force=False)
            return

        # 找船当前在全局路径上最近的航点索引
        pts = self.current_path
        min_d2 = float('inf')
        near_i = 0
        bx, by = boat
        for i, (px, py) in enumerate(pts):
            d2 = (px - bx) ** 2 + (py - by) ** 2
            if d2 < min_d2:
                min_d2 = d2
                near_i = i
        min_dist = math.sqrt(min_d2)

        # 1) 偏离当前全局路径过远 -> 从当前位置重新规划
        if min_dist > self.deviation_thresh:
            self._try_plan(reason=f'偏离全局路径 {min_dist:.1f}m > {self.deviation_thresh:.1f}m', force=False)
            return

        # 2) 检查船前方剩余全局路径是否被新障碍封堵 (含线段中点采样防漏检薄墙)
        blocked_pt = None
        # 跳过船体当前贴身 1.5m 内的首点, 防止船刚擦过膨胀边缘时反复无意义重规划
        for i in range(near_i, len(pts)):
            px, py = pts[i]
            if math.hypot(px - bx, py - by) >= 1.5:
                if self._cost_at_world(px, py) >= self.replan_cost_thresh:
                    blocked_pt = (px, py)
                    break
            if i + 1 < len(pts):
                mx = 0.5 * (px + pts[i + 1][0])
                my = 0.5 * (py + pts[i + 1][1])
                if math.hypot(mx - bx, my - by) >= 1.5:
                    if self._cost_at_world(mx, my) >= self.replan_cost_thresh:
                        blocked_pt = (mx, my)
                        break

        if blocked_pt is not None:
            self._try_plan(
                reason=f'前方路径在 ({blocked_pt[0]:.1f}, {blocked_pt[1]:.1f}) 处受阻',
                force=False,
            )

    # ==================== 核心 A* 规划与路径平滑 ====================
    def _escape_lethal_cell(self, cx: int, cy: int):
        """若起点或终点恰好落入硬膨胀区, 用 BFS 向外寻找最近的可行低代价格。"""
        W, H = self.width, self.height
        lethal = self.lethal_cost
        costs = self.cost_list
        if costs[cy * W + cx] < lethal:
            return cx, cy

        max_cells = max(2, int(math.ceil(self.escape_radius / self.res)))
        visited = {cy * W + cx}
        q = deque([(cx, cy, 0)])
        best = None
        best_cost = 999
        best_dist = 999

        while q:
            x, y, d = q.popleft()
            if best is not None and d > best_dist:
                break
            if d >= max_cells:
                continue
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                nx, ny = x + dx, y + dy
                if nx < 0 or nx >= W or ny < 0 or ny >= H:
                    continue
                nidx = ny * W + nx
                if nidx in visited:
                    continue
                visited.add(nidx)
                c = costs[nidx]
                if c < lethal:
                    if best is None or c < best_cost:
                        best = (nx, ny)
                        best_cost = c
                        best_dist = d + 1
                else:
                    q.append((nx, ny, d + 1))

        return best

    def _run_astar(self, start_xy, goal_xy):
        """8 邻域代价感知 A* (一维平铺索引 + Octile 启发 + 禁止对角穿角)。"""
        W, H = self.width, self.height
        costs = self.cost_list
        lethal = self.lethal_cost
        lam = self.cost_weight / 100.0

        sx0, sy0 = self._world_to_grid(*start_xy)
        gx0, gy0 = self._world_to_grid(*goal_xy)

        s_cell = self._escape_lethal_cell(sx0, sy0)
        g_cell = self._escape_lethal_cell(gx0, gy0)
        if s_cell is None or g_cell is None:
            return None

        sx, sy = s_cell
        gx, gy = g_cell
        start_idx = sy * W + sx
        goal_idx = gy * W + gx
        if start_idx == goal_idx:
            return [start_xy, goal_xy]

        total_cells = W * H
        inf = float('inf')
        g_score = [inf] * total_cells
        parent = [-1] * total_cells
        closed = bytearray(total_cells)

        # Octile 启发 (略加 1.001 打破开阔水面等价平局, 展开节点减少近 10 倍)
        d2_minus_2 = SQRT2 - 2.0
        dx0 = abs(gx - sx)
        dy0 = abs(gy - sy)
        h0 = (dx0 + dy0 + d2_minus_2 * (dx0 if dx0 < dy0 else dy0)) * 1.001#计算估计代价h，h乘以1.001作用是当总代价f相同时，优先选g小的，避免过多搜索

        g_score[start_idx] = 0.0
        open_heap = [(h0, start_idx)]

        # 8 邻域: (dx, dy, idx_offset, step_dist, is_diag)
        neighbors = (
            (1, 0, 1, 1.0, False),
            (-1, 0, -1, 1.0, False),
            (0, 1, W, 1.0, False),
            (0, -1, -W, 1.0, False),
            (1, 1, W + 1, SQRT2, True),
            (1, -1, -W + 1, SQRT2, True),
            (-1, 1, W - 1, SQRT2, True),
            (-1, -1, -W - 1, SQRT2, True),
        )

        expansions = 0
        found = False
        while open_heap and expansions < self.max_expansions:
            _, cur = heapq.heappop(open_heap)
            if closed[cur]:
                continue
            closed[cur] = 1#取出后在closed中进行标记
            if cur == goal_idx:#如果cur是目标点则直接退出
                found = True
                break
            expansions += 1

            cx = cur % W#将一维坐标转换为二维坐标
            cy = cur // W
            cur_g = g_score[cur]

            for dx, dy, off, step_d, is_diag in neighbors:
                nx = cx + dx
                ny = cy + dy
                if nx < 0 or nx >= W or ny < 0 or ny >= H:
                    continue
                nidx = cur + off
                if closed[nidx]:
                    continue
                ncost = costs[nidx]
                if ncost >= lethal:
                    continue
                # 对角移动时要求两侧正交邻格也非硬禁行, 避免斜穿障碍尖角
                if is_diag:
                    if costs[cur + dx] >= lethal or costs[cur + dy * W] >= lethal:
                        continue

                new_g = cur_g + step_d * (1.0 + lam * ncost)#更新g值，costmap会增加步长的倍率
                if new_g < g_score[nidx]:
                    g_score[nidx] = new_g
                    parent[nidx] = cur
                    ddx = gx - nx#计算绝对值ddx ddy
                    if ddx < 0:
                        ddx = -ddx
                    ddy = gy - ny
                    if ddy < 0:
                        ddy = -ddy
                    h = (ddx + ddy + d2_minus_2 * (ddx if ddx < ddy else ddy)) * 1.001#计算估计值h
                    heapq.heappush(open_heap, (new_g + h, nidx))#将探索的点放入open_heap

        if not found:
            return None

        # 回溯栅格路径并转回 map 世界坐标
        rev_pts = []
        idx = goal_idx
        while idx != -1:
            rev_pts.append(self._grid_to_world(idx % W, idx // W))
            idx = parent[idx]
        rev_pts.reverse()

        # 起终点精准贴合实际船位与目标坐标 (若目标未落入硬障碍内)
        rev_pts[0] = start_xy
        if self._cost_at_world(*goal_xy) < lethal:
            rev_pts[-1] = goal_xy
        return rev_pts

    def _segment_safe_and_low_cost(self, p0, p1, max_allowed_cost: int) -> bool:
        """检查线段 p0->p1 上每 0.25m 采样点是否均不进入硬膨胀区且不超过允许软代价。"""
        dx = p1[0] - p0[0]
        dy = p1[1] - p0[1]
        dist = math.hypot(dx, dy)
        steps = max(2, int(math.ceil(dist / 0.25)))
        for k in range(1, steps):
            t = k / steps
            c = self._cost_at_world(p0[0] + dx * t, p0[1] + dy * t)
            if c >= self.lethal_cost or c > max_allowed_cost:
                return False
        return True

    def _shortcut_path(self, pts):
        """代价保护的贪心视线抽稀: 消除 45°/90° 锯齿同时保持对障碍的安全裕度。"""
        if len(pts) <= 2:
            return pts
        out = [pts[0]]
        i = 0
        n = len(pts)
        while i < n - 1:
            best_j = i + 1
            # 限制单段抽稀跨度 <= 40 格 (约 20 m), 兼顾速度与绕弯保真度
            j_max = min(n - 1, i + 40)
            for j in range(j_max, i + 1, -1):
                # 计算原折线 i..j 的最大软代价, 禁止拉直时把路径拉进更高危险区
                orig_max_c = 0
                for m in range(i + 1, j):
                    cm = self._cost_at_world(*pts[m])
                    if cm > orig_max_c:
                        orig_max_c = cm
                max_allow = min(self.lethal_cost - 5, max(orig_max_c + 8, 18))
                if self._segment_safe_and_low_cost(pts[i], pts[j], max_allow):
                    best_j = j
                    break
            out.append(pts[best_j])
            i = best_j
        return out

    def _resample_path(self, pts, spacing: float):
        """将折线按固定弧长 spacing (m) 均匀重采样。"""
        if len(pts) <= 1:
            return list(pts)
        out = [pts[0]]
        acc = 0.0
        for i in range(len(pts) - 1):
            p0 = pts[i]
            p1 = pts[i + 1]
            dx = p1[0] - p0[0]
            dy = p1[1] - p0[1]
            seg_len = math.hypot(dx, dy)
            if seg_len < 1e-6:
                continue
            ux, uy = dx / seg_len, dy / seg_len
            d = spacing - acc
            while d <= seg_len:
                out.append((p0[0] + ux * d, p0[1] + uy * d))
                d += spacing
            acc = seg_len - (d - spacing)
        if math.hypot(out[-1][0] - pts[-1][0], out[-1][1] - pts[-1][1]) > 0.25:
            out.append(pts[-1])
        else:
            out[-1] = pts[-1]
        return out

    def _smooth_path(self, pts):
        """安全拉普拉斯迭代平滑: 仅在不压入硬禁行且不抬高软代价时生效。"""
        n = len(pts)
        if n <= 2 or self.smooth_iters <= 0:
            return pts
        orig = [list(p) for p in pts]
        cur = [list(p) for p in pts]
        w_data = 0.35
        w_smooth = 0.25
        for _ in range(self.smooth_iters):
            nxt = [list(p) for p in cur]
            for i in range(1, n - 1):
                cx = cur[i][0] + w_data * (orig[i][0] - cur[i][0]) + w_smooth * (
                    cur[i - 1][0] + cur[i + 1][0] - 2.0 * cur[i][0]
                )
                cy = cur[i][1] + w_data * (orig[i][1] - cur[i][1]) + w_smooth * (
                    cur[i - 1][1] + cur[i + 1][1] - 2.0 * cur[i][1]
                )
                old_c = self._cost_at_world(cur[i][0], cur[i][1])
                new_c = self._cost_at_world(cx, cy)
                if new_c < self.lethal_cost and new_c <= max(old_c + 5, 15):
                    nxt[i][0] = cx
                    nxt[i][1] = cy
            cur = nxt
        return [(p[0], p[1]) for p in cur]

    def _try_plan(self, reason: str, force: bool = False):
        if self.goal is None or self.costmap is None:
            return
        now_wall = time.monotonic()
        if not force and (now_wall - self.last_plan_time) < self.min_replan_interval:
            return
        boat = self._get_boat_xy()#返回船在map的位姿
        if boat is None:
            return

        t0 = time.monotonic()
        raw_pts = self._run_astar(boat, self.goal)
        if raw_pts is None or len(raw_pts) < 2:
            self.last_plan_time = now_wall
            self.get_logger().warn(
                f'A* 全局规划失败 ({reason}): 起点 ({boat[0]:.1f},{boat[1]:.1f}) -> '
                f'终点 ({self.goal[0]:.1f},{self.goal[1]:.1f}) 暂无可行通路'
            )
            return

        short_pts = self._shortcut_path(raw_pts)#拉直路线，尽量避免锯齿
        dense_pts = self._resample_path(short_pts, self.resample_spacing)#拉直后一段长直线只剩首尾两点，这里沿着折线按固定弧长每 1.0 m 均匀打一个航点，为下一步平滑准备均匀控制点，也方便下游 dwa_planner 稳定做前瞻追踪
        smooth_pts = self._smooth_path(dense_pts)#安全拉普拉斯平滑，把折线拐角磨圆

        self.current_path = smooth_pts
        self.last_plan_time = now_wall
        self.plan_count += 1
        elapsed_ms = (time.monotonic() - t0) * 1000.0

        # 计算总路径长度
        path_len = sum(
            math.hypot(smooth_pts[i + 1][0] - smooth_pts[i][0], smooth_pts[i + 1][1] - smooth_pts[i][1])
            for i in range(len(smooth_pts) - 1)
        )
        self._publish_path(smooth_pts)
        self._publish_goal_marker(*self.goal)
        self.get_logger().info(
            f'A* 全局路径 #{self.plan_count} ({reason}): '
            f'({boat[0]:.1f},{boat[1]:.1f}) -> ({self.goal[0]:.1f},{self.goal[1]:.1f}), '
            f'长度 {path_len:.1f}m, 航点 {len(smooth_pts)} 个, 耗时 {elapsed_ms:.1f}ms'
        )

    def _publish_path(self, pts):#最后把平滑后的点列打包成 nav_msgs/Path，锁存发布到 /global_path，下游的 dwa_planner 收到后热更新路径，立即驱动 WAM-V 沿着新航线驶向目标
        path = Path()
        stamp_msg = self.get_clock().now().to_msg()
        path.header.stamp = stamp_msg
        path.header.frame_id = self.map_frame
        n = len(pts)
        for i, (px, py) in enumerate(pts):
            ps = PoseStamped()
            ps.header = path.header
            ps.pose.position.x = float(px)
            ps.pose.position.y = float(py)
            ps.pose.position.z = 0.0
            if i + 1 < n:
                yaw = math.atan2(pts[i + 1][1] - py, pts[i + 1][0] - px)
            elif i > 0:
                yaw = math.atan2(py - pts[i - 1][1], px - pts[i - 1][0])
            else:
                yaw = 0.0
            ps.pose.orientation.z = math.sin(0.5 * yaw)
            ps.pose.orientation.w = math.cos(0.5 * yaw)
            path.poses.append(ps)
        self.path_pub.publish(path)

    def _publish_goal_marker(self, gx: float, gy: float):
        m = Marker()
        m.header.frame_id = self.map_frame
        m.header.stamp = self.get_clock().now().to_msg()
        m.ns = 'global_goal'
        m.id = 0
        m.type = Marker.CYLINDER
        m.action = Marker.ADD
        m.pose.position.x = float(gx)
        m.pose.position.y = float(gy)
        m.pose.position.z = 1.0
        m.pose.orientation.w = 1.0
        m.scale.x = 1.4
        m.scale.y = 1.4
        m.scale.z = 2.0
        m.color = ColorRGBA(r=0.1, g=0.95, b=0.35, a=0.75)
        self.goal_marker_pub.publish(m)


def main(args=None):
    rclpy.init(args=args)
    node = GlobalPlannerNode()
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
