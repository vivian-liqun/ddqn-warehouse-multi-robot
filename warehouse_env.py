"""
========================================================
基于 DDQN 的智能仓储多机器人调度与路径规划
环境脚本（结构化地图版）
========================================================

地图布局规则（完全确定，无随机障碍物）：
  - 外围一圈全部为墙壁
  - 墙壁与第一排货架之间隔 2 格空地
  - 货架行/列之间互相隔 2 格空地
  - 货架只出现在"货架行"与"货架列"的交叉点
  - 其余全部为可通行空地

举例（30×30）：
  行：0=墙，1~2=空，3=货架行，4~5=空，6=货架行，...，29=墙
  列：0=墙，1~2=空，3=货架列，4~5=空，6=货架列，...，29=墙
  只有行列都是货架位置的格子才放货架

碰撞统计（新）：
  撞墙 + 撞货架 + 越界 + 撞其他机器人，全部计入总碰撞次数。
"""

import numpy as np
import random
from enum import IntEnum


# ============================================================
#  格子类型
# ============================================================
class Cell(IntEnum):
    EMPTY = 0
    WALL = 1
    SHELF = 2


# ============================================================
#  动作空间
# ============================================================
class Action(IntEnum):
    STAY = 0
    UP = 1
    DOWN = 2
    LEFT = 3
    RIGHT = 4

    @staticmethod
    def num_actions():
        return 5

    @staticmethod
    def to_delta(action):
        """动作 → (dr, dc) 位移"""
        return {
            Action.STAY: (0, 0),
            Action.UP: (-1, 0),
            Action.DOWN: (1, 0),
            Action.LEFT: (0, -1),
            Action.RIGHT: (0, 1),
        }[action]


# ============================================================
#  单个机器人状态
# ============================================================
class Robot:
    def __init__(self, robot_id, start_pos, goal_pos):
        self.robot_id = robot_id
        self.start_pos = start_pos
        self.goal_pos = goal_pos
        self.pos = start_pos
        self.reached_goal = False
        self.steps_taken = 0
        self.prev_distance = self.manhattan_distance_to_goal()

    def manhattan_distance_to_goal(self):
        return abs(self.pos[0] - self.goal_pos[0]) + abs(self.pos[1] - self.goal_pos[1])

    def reset(self):
        self.pos = self.start_pos
        self.reached_goal = False
        self.steps_taken = 0
        self.prev_distance = self.manhattan_distance_to_goal()


# ============================================================
#  地图生成器（结构化布局）
# ============================================================
def build_structured_grid(grid_height, grid_width):
    """
    生成结构化仓库地图：
      - 外围一圈为墙（Cell.WALL）
      - 从行 3 / 列 3 开始，每隔 2 行空地放一排货架（Cell.SHELF）
        货架行/列位于 3、6、9、12……（步长=3，即1格货架+2格空地）
      - 只有行列都是货架位置的交叉点才是货架，其余为通道（Cell.EMPTY）

    参数：
        grid_height: 地图行数（建议 30）
        grid_width:  地图列数（建议 30）

    返回：
        grid: (grid_height, grid_width) 的 numpy 数组
    """
    grid = np.zeros((grid_height, grid_width), dtype=np.int32)

    # 外围墙壁
    grid[0, :] = Cell.WALL
    grid[-1, :] = Cell.WALL
    grid[:, 0] = Cell.WALL
    grid[:, -1] = Cell.WALL

    # 确定货架行和货架列（从位置 3 开始，每 3 格一个）
    shelf_rows = set(range(3, grid_height - 1, 3))
    shelf_cols = set(range(3, grid_width - 1, 3))

    # 只有行列都是货架位置的交叉点才放货架
    for r in shelf_rows:
        for c in shelf_cols:
            if r < grid_height - 1 and c < grid_width - 1:
                grid[r, c] = Cell.SHELF

    return grid


def get_empty_cells(grid):
    """返回所有空地位置列表"""
    h, w = grid.shape
    return [(r, c) for r in range(h) for c in range(w) if grid[r, c] == Cell.EMPTY]


# ============================================================
#  主环境类
# ============================================================
class WarehouseEnv:
    """
    多机器人仓储调度强化学习环境

    观测空间：每台机器人以自身为中心的 obs_size × obs_size × 3 局部视野
      通道 0：障碍物层（墙/货架 = 1，空地 = 0）
      通道 1：其他机器人层（有机器人 = 1，否则 = 0）
      通道 2：目标热力图（距离目标越近值越大，使用 Manhattan 距离归一化）

    动作空间：5 个离散动作（STAY / UP / DOWN / LEFT / RIGHT）

    奖励设计：
      +100 : 到达目标
      +d   : 与上一步相比更靠近目标（d = 前一距离 - 当前距离）
      -1   : 每步固定惩罚（鼓励尽快到达）
      -20  : 非法移动（撞墙/撞货架/越界），同时计入总碰撞次数
      -20  : 与其他机器人碰撞（位置重叠），同时计入总碰撞次数

    碰撞统计：
      总碰撞次数 = 撞墙/撞货架/越界次数 + 机器人间碰撞次数
      两类都计入 info["collisions"]
    """

    def __init__(
        self,
        grid_height=30,
        grid_width=30,
        num_robots=3,
        obs_size=5,
        max_steps=200,
        random_obstacle_ratio=0.05,
    ):
        assert obs_size % 2 == 1, "obs_size 必须为奇数"

        self.grid_height = grid_height
        self.grid_width = grid_width
        self.num_robots = num_robots
        self.obs_size = obs_size
        self.max_steps = max_steps
        self.half = obs_size // 2
        self.random_obstacle_ratio = random_obstacle_ratio

        # 静态地图（墙壁 + 货架，整个训练过程不变）
        self.static_grid = build_structured_grid(grid_height, grid_width)
        self.empty_cells = get_empty_cells(self.static_grid)

        # 动态地图（每回合 reset 时在静态地图基础上叠加随机障碍物）
        self.current_grid = self.static_grid.copy()

        # 动态状态
        self.robots = []
        self.current_step = 0

        # 累计统计（跨回合）
        self._total_success = 0
        self._total_episodes = 0

    # ----------------------------------------------------------
    #  重置环境
    # ----------------------------------------------------------
    def reset(self, seed=None):
        """
        重置环境，随机分配起点和终点，返回初始观测。

        参数：
            seed: 随机种子（用于固定验证集场景）
        """
        if seed is not None:
            np.random.seed(seed)
            random.seed(seed)

        self.current_step = 0

        # 随机选取 num_robots × 2 个不重复的空地（起点 + 终点）
        selected = random.sample(self.empty_cells, self.num_robots * 2)
        starts = selected[:self.num_robots]
        goals = selected[self.num_robots:]

        self.robots = []
        for i in range(self.num_robots):
            robot = Robot(
                robot_id=i,
                start_pos=starts[i],
                goal_pos=goals[i],
            )
            self.robots.append(robot)

        # ---- 每回合重新生成随机障碍物 ----
        # 在静态地图基础上，从非起点/终点的空地中随机选一部分放障碍物
        self.current_grid = self.static_grid.copy()
        occupied = set(starts) | set(goals)
        candidate_cells = [pos for pos in self.empty_cells if pos not in occupied]
        num_obstacles = int(len(candidate_cells) * self.random_obstacle_ratio)
        obstacle_cells = random.sample(candidate_cells, num_obstacles)
        for r, c in obstacle_cells:
            self.current_grid[r, c] = Cell.WALL  # 随机障碍物统一视为墙

        return self._get_all_observations()

    # ----------------------------------------------------------
    #  单步执行
    # ----------------------------------------------------------
    def step(self, actions):
        """
        执行所有机器人的动作，返回 (observations, rewards, dones, info)

        参数：
            actions: 长度为 num_robots 的动作列表（int 或 Action）

        返回：
            observations: 每台机器人的新观测
            rewards:      每台机器人的奖励（float 列表）
            dones:        每台机器人是否完成（bool 列表）
            info:         字典，包含 collisions（总碰撞次数）等
        """
        self.current_step += 1
        rewards = [0.0] * self.num_robots
        total_collisions = 0  # 本步总碰撞次数（撞墙 + 撞机器人）

        # ---- 计算意图位置 ----
        intended_positions = []
        for i, robot in enumerate(self.robots):
            if robot.reached_goal:
                intended_positions.append(robot.pos)
                continue

            action = actions[i]
            dr, dc = Action.to_delta(action)
            nr, nc = robot.pos[0] + dr, robot.pos[1] + dc

            # 检查越界 / 撞墙 / 撞货架
            if (nr < 0 or nr >= self.grid_height or
                    nc < 0 or nc >= self.grid_width or
                    self.current_grid[nr, nc] != Cell.EMPTY):
                # 非法移动：停在原地，给惩罚，计入碰撞
                intended_positions.append(robot.pos)
                rewards[i] -= 20.0
                total_collisions += 1  # ← 撞墙/货架/越界也算碰撞
            else:
                intended_positions.append((nr, nc))

        # ---- 检测机器人间碰撞（位置重叠）----
        # 构建位置 → 机器人列表的映射
        pos_to_robots = {}
        for i, pos in enumerate(intended_positions):
            if not self.robots[i].reached_goal:
                pos_to_robots.setdefault(pos, []).append(i)

        # 发生重叠的机器人退回原位，给惩罚
        for pos, robot_ids in pos_to_robots.items():
            if len(robot_ids) > 1:
                for i in robot_ids:
                    intended_positions[i] = self.robots[i].pos
                    rewards[i] -= 20.0
                    total_collisions += 1  # ← 机器人间碰撞也算

        # ---- 更新位置 & 计算奖励 ----
        for i, robot in enumerate(self.robots):
            if robot.reached_goal:
                continue

            new_pos = intended_positions[i]
            robot.pos = new_pos
            robot.steps_taken += 1

            # 到达目标
            if robot.pos == robot.goal_pos:
                robot.reached_goal = True
                rewards[i] += 100.0
            else:
                # 接近目标奖励（势能差）
                new_dist = robot.manhattan_distance_to_goal()
                rewards[i] += (robot.prev_distance - new_dist)
                robot.prev_distance = new_dist

                # 每步固定惩罚（鼓励尽快到达）
                rewards[i] -= 1.0

        dones = [r.reached_goal for r in self.robots]
        observations = self._get_all_observations()
        info = {"collisions": total_collisions}

        return observations, rewards, dones, info

    # ----------------------------------------------------------
    #  观测生成
    # ----------------------------------------------------------
    def get_observation(self, robot_id):
        """
        生成第 robot_id 台机器人的局部观测（obs_size × obs_size × 3）

        通道 0：障碍物层
        通道 1：其他机器人层
        通道 2：目标热力图（Manhattan 距离归一化）
        """
        robot = self.robots[robot_id]
        r, c = robot.pos
        h = self.obs_size
        obs = np.zeros((3, h, h), dtype=np.float32)

        for dr in range(-self.half, self.half + 1):
            for dc in range(-self.half, self.half + 1):
                nr, nc = r + dr, c + dc
                row_idx = dr + self.half
                col_idx = dc + self.half

                # 通道 0：障碍物
                if (nr < 0 or nr >= self.grid_height or
                        nc < 0 or nc >= self.grid_width):
                    obs[0, row_idx, col_idx] = 1.0  # 越界当作墙
                elif self.current_grid[nr, nc] != Cell.EMPTY:
                    obs[0, row_idx, col_idx] = 1.0

                # 通道 1：其他机器人
                for j, other in enumerate(self.robots):
                    if j != robot_id and not other.reached_goal:
                        if other.pos == (nr, nc):
                            obs[1, row_idx, col_idx] = 1.0

        # 通道 2：目标热力图（以当前机器人为中心，计算局部格子到目标的 Manhattan 距离）
        goal_r, goal_c = robot.goal_pos
        max_dist = self.grid_height + self.grid_width  # 归一化分母
        for dr in range(-self.half, self.half + 1):
            for dc in range(-self.half, self.half + 1):
                nr, nc = r + dr, c + dc
                dist = abs(nr - goal_r) + abs(nc - goal_c)
                obs[2, dr + self.half, dc + self.half] = 1.0 - dist / max_dist

        return obs

    def _get_all_observations(self):
        return [self.get_observation(i) for i in range(self.num_robots)]

    # ----------------------------------------------------------
    #  回合终止判断
    # ----------------------------------------------------------
    def is_episode_done(self):
        """所有机器人都到达目标，或者达到最大步数"""
        if self.current_step >= self.max_steps:
            return True
        return all(r.reached_goal for r in self.robots)

    # ----------------------------------------------------------
    #  回合指标
    # ----------------------------------------------------------
    def get_metrics(self):
        """
        返回本回合结束后的指标字典：
          成功数:       到达目标的机器人数量
          成功率:       成功数 / 总机器人数 × 100（%）
          平均路径长度: 成功机器人的平均步数
        """
        success_robots = [r for r in self.robots if r.reached_goal]
        success_count = len(success_robots)
        success_rate = success_count / self.num_robots * 100
        avg_steps = (
            np.mean([r.steps_taken for r in success_robots])
            if success_robots else 0.0
        )
        return {
            "成功数": success_count,
            "成功率": success_rate,
            "平均路径长度": avg_steps,
        }

    # ----------------------------------------------------------
    #  工具方法：打印地图（调试用）
    # ----------------------------------------------------------
    def render(self):
        """在终端打印当前地图状态（调试用）"""
        display = []
        for r in range(self.grid_height):
            row = []
            for c in range(self.grid_width):
                cell = self.current_grid[r, c]
                if cell == Cell.WALL:
                    row.append("█")
                elif cell == Cell.SHELF:
                    row.append("▣")
                else:
                    row.append("·")
            display.append(row)

        # 画机器人和目标
        for i, robot in enumerate(self.robots):
            r, c = robot.pos
            gr, gc = robot.goal_pos
            display[gr][gc] = str(i).lower()     # 目标用小写
            if not robot.reached_goal:
                display[r][c] = str(i).upper()   # 机器人用大写

        print("\n" + "\n".join("".join(row) for row in display))
        print(f"  步数: {self.current_step}/{self.max_steps}")


# ============================================================
#  快速验证：直接运行此脚本可看到地图布局
# ============================================================
if __name__ == "__main__":
    env = WarehouseEnv(
        grid_height=30,
        grid_width=30,
        num_robots=5,
        obs_size=5,
        max_steps=200,
    )
    obs = env.reset(seed=42)

    print(f"地图大小: {env.grid_height} × {env.grid_width}")
    print(f"空地数量: {len(env.empty_cells)}")
    print(f"货架数量: {int(np.sum(env.static_grid == Cell.SHELF))}")
    print(f"机器人数: {env.num_robots}")
    print(f"观测形状: {obs[0].shape}")

    env.render()
