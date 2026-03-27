"""
========================================================
基于 DDQN 的智能仓储多机器人调度与路径规划
训练脚本（顶会终极版）：固定验证集 + 早停机制
========================================================

运行方式：python train.py
产出文件：
  - checkpoints/best_model.pth         （验证集上表现最佳的权重）
  - checkpoints/final_model.pth        （训练结束时的最终权重）
  - checkpoints/checkpoint_epXXX.pth   （每隔一段保存的中间检查点）
  - training_metrics.png               （训练曲线图）
  - validation_metrics.png             （验证集曲线图）

核心机制（ICRA/IROS 顶会标准做法）：
  1. 训练前用固定随机种子预生成 30 个验证场景
     （地图、起点、终点全部固定，不随机变化）
  2. 训练过程中，每 100 回合在验证集上跑一遍
  3. 只有验证集平均成功率超过历史最佳，才保存 best_model
  4. 完全隔离训练噪声，验证结果 = 模型真实泛化能力
  5. 无奖励裁剪，奖励信号完整传递，梯度裁剪保证训练稳定
"""

import os
import time
import numpy as np
import random as py_random
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from warehouse_env import WarehouseEnv, Action, Robot
from ddqn_agent import DDQNAgent


# ============================================================
#  固定验证场景生成器
# ============================================================
class ValidationScenario:
    """一个固定的验证场景：包含固定的地图、起点列表、终点列表"""

    def __init__(self, scenario_id, static_grid, current_grid, starts, goals):
        self.scenario_id = scenario_id
        self.static_grid = static_grid.copy()
        self.current_grid = current_grid.copy()
        self.starts = list(starts)
        self.goals = list(goals)


def generate_fixed_validation_set(
    num_scenarios=30,
    grid_height=30,
    grid_width=30,
    num_robots=3,
    random_obstacle_ratio=0.05,
    base_seed=42,
):
    """
    用固定随机种子预生成一组验证场景。

    每个场景的地图布局、随机障碍物、机器人起点、机器人终点完全确定，
    训练过程中反复使用同一组场景评估，排除所有随机性。

    参数：
        num_scenarios:  验证场景数量（建议 20~50）
        base_seed:      基础随机种子（确保可复现）

    返回：
        scenarios: ValidationScenario 列表
    """
    scenarios = []

    for i in range(num_scenarios):
        seed = base_seed + i

        np.random.seed(seed)
        py_random.seed(seed)

        env = WarehouseEnv(
            grid_height=grid_height,
            grid_width=grid_width,
            num_robots=num_robots,
            obs_size=5,
            max_steps=200,
            random_obstacle_ratio=random_obstacle_ratio,
        )
        env.reset(seed=seed)

        starts = [robot.start_pos for robot in env.robots]
        goals = [robot.goal_pos for robot in env.robots]

        scenario = ValidationScenario(
            scenario_id=i,
            static_grid=env.static_grid,
            current_grid=env.current_grid,
            starts=starts,
            goals=goals,
        )
        scenarios.append(scenario)

    print(f"  已生成 {num_scenarios} 个固定验证场景（种子 {base_seed} ~ {base_seed + num_scenarios - 1}）")
    return scenarios


# ============================================================
#  固定验证集评估
# ============================================================
def evaluate_on_validation_set(
    agent,
    scenarios,
    grid_height,
    grid_width,
    num_robots,
    obs_size,
    max_steps,
    random_obstacle_ratio,
):
    """
    在固定验证集上评估模型（纯贪心，ε=0）

    返回：
        results: 字典，包含平均成功率、碰撞率、路径长度等
    """
    all_success_rates = []
    all_collision_rates = []
    all_avg_steps = []

    for scenario in scenarios:
        env = WarehouseEnv(
            grid_height=grid_height,
            grid_width=grid_width,
            num_robots=num_robots,
            obs_size=obs_size,
            max_steps=max_steps,
            random_obstacle_ratio=random_obstacle_ratio,
        )

        # 手动加载固定场景（静态地图 + 随机障碍物 + 起终点全部固定）
        env.static_grid = scenario.static_grid.copy()
        env.current_grid = scenario.current_grid.copy()
        env.current_step = 0
        env.robots = []
        for i in range(num_robots):
            robot = Robot(
                robot_id=i,
                start_pos=scenario.starts[i],
                goal_pos=scenario.goals[i],
            )
            robot.prev_distance = robot.manhattan_distance_to_goal()
            env.robots.append(robot)

        observations = [env.get_observation(i) for i in range(num_robots)]

        episode_collisions = 0
        while not env.is_episode_done():
            actions = agent.select_actions(observations, deterministic=True)
            next_observations, rewards, dones, info = env.step(actions)
            observations = next_observations
            episode_collisions += info["collisions"]

        metrics = env.get_metrics()
        all_success_rates.append(metrics["成功率"])
        all_collision_rates.append(
            (episode_collisions / max(env.current_step, 1)) * 100
        )
        avg_steps = metrics["平均路径长度"] if metrics["成功数"] > 0 else max_steps
        all_avg_steps.append(avg_steps)

    return {
        "平均成功率": np.mean(all_success_rates),
        "成功率标准差": np.std(all_success_rates),
        "平均碰撞率": np.mean(all_collision_rates),
        "平均路径长度": np.mean(all_avg_steps),
    }


# ============================================================
#  训练指标记录器
# ============================================================
class MetricsLogger:
    """训练过程中的指标记录与可视化"""

    def __init__(self):
        # 训练指标
        self.episode_rewards = []
        self.episode_success_rates = []
        self.episode_collision_rates = []
        self.episode_avg_steps = []
        self.episode_losses = []
        self.episode_epsilons = []

        # 验证指标
        self.val_episodes = []
        self.val_success_rates = []
        self.val_collision_rates = []
        self.val_avg_steps = []

    def log_episode(self, avg_reward, success_rate, collision_rate,
                    avg_steps, avg_loss, epsilon):
        self.episode_rewards.append(avg_reward)
        self.episode_success_rates.append(success_rate)
        self.episode_collision_rates.append(collision_rate)
        self.episode_avg_steps.append(avg_steps)
        self.episode_losses.append(avg_loss)
        self.episode_epsilons.append(epsilon)

    def log_validation(self, episode, val_results):
        self.val_episodes.append(episode)
        self.val_success_rates.append(val_results["平均成功率"])
        self.val_collision_rates.append(val_results["平均碰撞率"])
        self.val_avg_steps.append(val_results["平均路径长度"])

    def get_moving_average(self, data, window=50):
        if len(data) < window:
            window = max(1, len(data))
        result = []
        for i in range(len(data)):
            start = max(0, i - window + 1)
            result.append(np.mean(data[start:i + 1]))
        return result

    def plot_metrics(self, save_path="training_metrics.png"):
        """绘制训练曲线"""
        fig, axes = plt.subplots(3, 2, figsize=(16, 18))
        fig.suptitle("DDQN Training Metrics (with Fixed Validation Set)",
                     fontsize=16, fontweight="bold", y=0.98)

        episodes = list(range(1, len(self.episode_rewards) + 1))

        # 1. 平均累积奖励
        ax = axes[0, 0]
        ax.plot(episodes, self.episode_rewards, alpha=0.3, color="blue", label="Raw")
        ax.plot(episodes, self.get_moving_average(self.episode_rewards),
                color="blue", linewidth=2, label="MA-50")
        ax.set_xlabel("Episode")
        ax.set_ylabel("Average Reward")
        ax.set_title("Episode Average Reward")
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 2. 成功率（训练 + 验证）
        ax = axes[0, 1]
        ax.plot(episodes, self.episode_success_rates, alpha=0.2, color="green", label="Train (raw)")
        ax.plot(episodes, self.get_moving_average(self.episode_success_rates),
                color="green", linewidth=1.5, label="Train (MA-50)")
        if self.val_episodes:
            ax.plot(self.val_episodes, self.val_success_rates,
                    "ro-", linewidth=2, markersize=4, label="Validation (fixed set)")
        ax.set_xlabel("Episode")
        ax.set_ylabel("Success Rate (%)")
        ax.set_title("Task Success Rate (Train vs Validation)")
        ax.set_ylim([-5, 105])
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 3. 碰撞率
        ax = axes[1, 0]
        ax.plot(episodes, self.episode_collision_rates, alpha=0.3, color="red", label="Train (raw)")
        ax.plot(episodes, self.get_moving_average(self.episode_collision_rates),
                color="red", linewidth=1.5, label="Train (MA-50)")
        if self.val_episodes:
            ax.plot(self.val_episodes, self.val_collision_rates,
                    "bs-", linewidth=2, markersize=4, label="Validation (fixed set)")
        ax.set_xlabel("Episode")
        ax.set_ylabel("Collision Rate (%)")
        ax.set_title("Collision Rate (Train vs Validation)")
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 4. 平均路径长度
        ax = axes[1, 1]
        ax.plot(episodes, self.episode_avg_steps, alpha=0.3, color="orange", label="Train (raw)")
        ax.plot(episodes, self.get_moving_average(self.episode_avg_steps),
                color="orange", linewidth=1.5, label="Train (MA-50)")
        if self.val_episodes:
            ax.plot(self.val_episodes, self.val_avg_steps,
                    "m^-", linewidth=2, markersize=4, label="Validation (fixed set)")
        ax.set_xlabel("Episode")
        ax.set_ylabel("Average Steps")
        ax.set_title("Average Path Length (Train vs Validation)")
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 5. 训练损失
        ax = axes[2, 0]
        valid_losses = [l for l in self.episode_losses if l > 0]
        valid_eps = [episodes[i] for i, l in enumerate(self.episode_losses) if l > 0]
        if valid_losses:
            ax.plot(valid_eps, valid_losses, alpha=0.3, color="purple", label="Raw")
            ax.plot(valid_eps, self.get_moving_average(valid_losses),
                    color="purple", linewidth=2, label="MA-50")
        ax.set_xlabel("Episode")
        ax.set_ylabel("Loss")
        ax.set_title("Training Loss (MSE)")
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 6. 探索率
        ax = axes[2, 1]
        ax.plot(episodes, self.episode_epsilons, color="brown", linewidth=2)
        ax.set_xlabel("Episode")
        ax.set_ylabel("Epsilon")
        ax.set_title("Exploration Rate (ε-greedy)")
        ax.grid(True, alpha=0.3)

        plt.tight_layout(rect=[0, 0, 1, 0.96])
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  训练曲线已保存至：{save_path}")

    def plot_validation(self, save_path="validation_metrics.png"):
        """单独绘制验证集曲线（论文用图）"""
        if not self.val_episodes:
            return

        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        fig.suptitle("Fixed Validation Set Performance",
                     fontsize=16, fontweight="bold")

        # 成功率
        ax = axes[0]
        ax.plot(self.val_episodes, self.val_success_rates,
                "go-", linewidth=2, markersize=5)
        ax.fill_between(self.val_episodes, 0, self.val_success_rates,
                        alpha=0.1, color="green")
        ax.set_xlabel("Training Episode")
        ax.set_ylabel("Success Rate (%)")
        ax.set_title("Validation Success Rate")
        ax.set_ylim([-5, 105])
        ax.grid(True, alpha=0.3)

        # 碰撞率
        ax = axes[1]
        ax.plot(self.val_episodes, self.val_collision_rates,
                "rs-", linewidth=2, markersize=5)
        ax.set_xlabel("Training Episode")
        ax.set_ylabel("Collision Rate (%)")
        ax.set_title("Validation Collision Rate")
        ax.grid(True, alpha=0.3)

        # 路径长度
        ax = axes[2]
        ax.plot(self.val_episodes, self.val_avg_steps,
                "b^-", linewidth=2, markersize=5)
        ax.set_xlabel("Training Episode")
        ax.set_ylabel("Average Steps")
        ax.set_title("Validation Path Length")
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  验证曲线已保存至：{save_path}")


# ============================================================
#  训练函数（顶会终极版）
# ============================================================
def train(
    # 环境参数
    grid_height=30,
    grid_width=30,
    num_robots=3,
    obs_size=5,
    max_steps=200,
    random_obstacle_ratio=0.05,
    # 训练参数
    num_episodes=3000,
    lr=5e-4,
    gamma=0.99,
    epsilon_start=1.0,
    epsilon_end=0.05,
    epsilon_decay=0.9995,
    buffer_capacity=100000,
    batch_size=64,
    target_update_freq=1000,
    learn_per_step=1,
    min_buffer_size=5000,
    loss_skip_threshold=500.0,  # 无奖励裁剪后损失值会更大，阈值相应调高
    # 验证（早停已关闭，强制跑满全部回合）
    num_val_scenarios=30,
    val_seed=42,
    val_every=100,              # 每 100 回合验证一次，减少波动
    # 日志与保存
    print_every=100,
    save_every=500,
    save_dir="checkpoints",
    metrics_save_path="training_metrics.png",
    val_metrics_save_path="validation_metrics.png",
):
    """
    核心训练循环（顶会终极版）

    特点：
      1. 训练前预生成固定验证集（含固定随机障碍物）
      2. best_model 仅由验证集表现决定
      3. 早停已关闭，强制跑满 num_episodes 回合
      4. 无奖励裁剪，奖励信号完整传递
      5. 梯度裁剪在 DDQNAgent 内部处理，保证训练稳定
    """

    os.makedirs(save_dir, exist_ok=True)

    # ---- 预生成固定验证集 ----
    print("\n" + "=" * 70)
    print("  第一步：生成固定验证集")
    print("=" * 70)
    val_scenarios = generate_fixed_validation_set(
        num_scenarios=num_val_scenarios,
        grid_height=grid_height,
        grid_width=grid_width,
        num_robots=num_robots,
        random_obstacle_ratio=random_obstacle_ratio,
        base_seed=val_seed,
    )

    # ---- 初始化训练环境 ----
    env = WarehouseEnv(
        grid_height=grid_height,
        grid_width=grid_width,
        num_robots=num_robots,
        obs_size=obs_size,
        max_steps=max_steps,
        random_obstacle_ratio=random_obstacle_ratio,
    )

    # ---- 初始化智能体 ----
    agent = DDQNAgent(
        obs_channels=3,
        obs_size=obs_size,
        num_actions=Action.num_actions(),
        lr=lr,
        gamma=gamma,
        epsilon_start=epsilon_start,
        epsilon_end=epsilon_end,
        epsilon_decay=epsilon_decay,
        buffer_capacity=buffer_capacity,
        batch_size=batch_size,
        target_update_freq=target_update_freq,
    )

    logger = MetricsLogger()

    # 打印训练配置
    print("\n" + "=" * 70)
    print("  第二步：开始训练")
    print("=" * 70)
    print(f"  地图大小:         {grid_height} × {grid_width}")
    print(f"  机器人数:         {num_robots}")
    print(f"  感知窗口:         {obs_size} × {obs_size} × 3")
    print(f"  最大步数:         {max_steps}")
    print(f"  随机障碍物比例:   {random_obstacle_ratio * 100:.0f}%（每回合重新随机）")
    print(f"  训练回合:         {num_episodes}（早停已关闭，强制跑满）")
    print(f"  设备:             {agent.device}")
    print(f"  学习率:           {lr}")
    print(f"  探索率 ε:         {epsilon_start} → {epsilon_end} (decay={epsilon_decay})")
    print(f"  目标网络更新:     每 {target_update_freq} 步")
    print(f"  延迟训练:         经验池 ≥ {min_buffer_size} 条后开始")
    print(f"  奖励裁剪:         已关闭（奖励信号完整传递）")
    print(f"  验证集大小:       {num_val_scenarios} 个固定场景")
    print(f"  验证频率:         每 {val_every} 回合")
    print("=" * 70)

    start_time = time.time()
    best_val_success_rate = -1.0
    best_val_episode = 0
    total_steps = 0

    for episode in range(1, num_episodes + 1):
        observations = env.reset()
        episode_reward_sum = 0.0
        episode_collisions = 0
        episode_losses = []

        # ---- 回合内循环 ----
        while not env.is_episode_done():
            actions = agent.select_actions(observations)
            next_observations, rewards, dones, info = env.step(actions)

            # 直接存入原始奖励，不做任何裁剪
            agent.store_transitions(observations, actions, rewards,
                                    next_observations, dones)

            # 延迟训练：经验池不够时只积累不学习
            if len(agent.replay_buffer) >= min_buffer_size:
                for _ in range(learn_per_step):
                    loss = agent.learn()
                    if loss is not None and loss < loss_skip_threshold:
                        episode_losses.append(loss)

            observations = next_observations
            episode_reward_sum += sum(rewards)
            episode_collisions += info["collisions"]
            total_steps += 1

        # 回合结束，衰减探索率
        agent.decay_epsilon()

        # 计算训练指标
        metrics = env.get_metrics()
        avg_reward = episode_reward_sum / num_robots
        success_rate = metrics["成功率"]
        collision_rate = (episode_collisions / max(env.current_step, 1)) * 100
        avg_steps = metrics["平均路径长度"] if metrics["成功数"] > 0 else max_steps
        avg_loss = np.mean(episode_losses) if episode_losses else 0

        logger.log_episode(avg_reward, success_rate, collision_rate,
                           avg_steps, avg_loss, agent.epsilon)

        # ---- 固定验证集评估 ----
        if episode % val_every == 0:
            val_results = evaluate_on_validation_set(
                agent=agent,
                scenarios=val_scenarios,
                grid_height=grid_height,
                grid_width=grid_width,
                num_robots=num_robots,
                obs_size=obs_size,
                max_steps=max_steps,
                random_obstacle_ratio=random_obstacle_ratio,
            )
            logger.log_validation(episode, val_results)

            val_sr = val_results["平均成功率"]
            val_cr = val_results["平均碰撞率"]
            val_steps = val_results["平均路径长度"]

            # 只有验证集表现超过历史最佳才保存
            if val_sr > best_val_success_rate:
                best_val_success_rate = val_sr
                best_val_episode = episode
                agent.save_model(os.path.join(save_dir, "best_model.pth"))
                improved = " ★ 新最佳！已保存"
            else:
                improved = ""

            print(f"\n  ┌── 验证集评估 [Episode {episode}/{num_episodes}] ──┐")
            print(f"  │ 验证成功率:   {val_sr:.1f}% ± {val_results['成功率标准差']:.1f}%{improved}")
            print(f"  │ 验证碰撞率:   {val_cr:.1f}%")
            print(f"  │ 验证路径长度: {val_steps:.1f} 步")
            print(f"  │ 历史最佳:     {best_val_success_rate:.1f}% (Episode {best_val_episode})")
            print(f"  │ 当前 ε:       {agent.epsilon:.4f}")
            print(f"  └{'─' * 44}┘")

        # 打印训练进度（不与验证输出重叠）
        elif episode % print_every == 0:
            elapsed = time.time() - start_time
            recent_rewards = logger.episode_rewards[-print_every:]
            recent_success = logger.episode_success_rates[-print_every:]
            recent_collision = logger.episode_collision_rates[-print_every:]

            print(f"\n[Episode {episode}/{num_episodes}] "
                  f"耗时: {elapsed:.0f}s | 总步数: {total_steps}")
            print(f"  近{print_every}回合平均奖励:   {np.mean(recent_rewards):.2f}")
            print(f"  近{print_every}回合成功率:     {np.mean(recent_success):.1f}%")
            print(f"  近{print_every}回合碰撞率:     {np.mean(recent_collision):.1f}%")
            print(f"  当前 ε:              {agent.epsilon:.4f}")
            print(f"  经验池大小:           {len(agent.replay_buffer)}")

        # 定期保存检查点
        if episode % save_every == 0:
            agent.save_model(os.path.join(save_dir, f"checkpoint_ep{episode}.pth"))
            logger.plot_metrics(metrics_save_path)
            logger.plot_validation(val_metrics_save_path)

    # ---- 训练结束 ----
    total_time = time.time() - start_time
    print("\n" + "=" * 70)
    print("  训练完成（已跑满全部回合）")
    print("=" * 70)
    print(f"  总耗时:             {total_time:.1f}s ({total_time / 60:.1f} 分钟)")
    print(f"  总训练步数:         {total_steps}")
    print(f"  最终 ε:             {agent.epsilon:.4f}")
    print(f"  验证集最佳成功率:   {best_val_success_rate:.1f}% (Episode {best_val_episode})")
    print(f"  最终经验池大小:     {len(agent.replay_buffer)}")

    agent.save_model(os.path.join(save_dir, "final_model.pth"))
    logger.plot_metrics(metrics_save_path)
    logger.plot_validation(val_metrics_save_path)

    return agent, logger


# ============================================================
#  主入口
# ============================================================
if __name__ == "__main__":
    train(
        # 环境参数
        grid_height=30,
        grid_width=30,
        num_robots=6,
        obs_size=5,
        max_steps=200,
        random_obstacle_ratio=0.05,
        # 训练参数
        num_episodes=3000,
        lr=5e-4,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay=0.9998,
        buffer_capacity=100000,
        batch_size=64,
        target_update_freq=400,
        learn_per_step=1,
        min_buffer_size=2000,
        # 验证参数（早停已关闭）
        num_val_scenarios=30,
        val_seed=42,
        val_every=100,
    )
