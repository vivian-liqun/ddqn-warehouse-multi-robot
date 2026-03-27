"""
========================================================
基于 DDQN 的智能仓储多机器人调度与路径规划
评估脚本（顶会版）：加载训练好的权重进行评估与规模泛化测试
========================================================

运行方式：
  python evaluate.py                  # 默认评估
  python evaluate.py --scalability    # 规模泛化测试

前提条件：先运行 train.py 生成 checkpoints/best_model.pth

修复项：
  1. 碰撞率计算修正（每步碰撞占比，不再爆表）
  2. 泛化测试地图随机器人数量等比扩大（保持密度稳定）
  3. 固定随机种子（结果完全可复现）
  4. 中文字体支持（绘图不乱码）
  5. 显式设为评估模式（agent.online_net.eval()）
  6. 默认评估回合数提升至 30（统计更稳定）
"""

import os
import random
import argparse
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---- 中文字体支持 ----
plt.rcParams["font.sans-serif"] = ["SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

from warehouse_env import WarehouseEnv, Action
from ddqn_agent import DDQNAgent


# ============================================================
#  固定随机种子（保证可复现）
# ============================================================
def set_seed(seed=42):
    """固定所有随机种子，保证评估结果完全可复现"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # 新增：强化确定性（科研必备）
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================
#  评估函数（纯贪心策略，不探索、不学习）
# ============================================================
def evaluate(
    model_path="checkpoints/best_model.pth",
    num_episodes=30,
    grid_height=30,  # 对齐训练：30
    grid_width=30,   # 对齐训练：30
    num_robots=6,
    obs_size=5,
    max_steps=200,   # 对齐训练：200
    random_obstacle_ratio=0.05,  # 修复：参数名100%匹配环境
    seed=42,
    verbose=True,
):
    """
    用训练好的模型进行纯贪心评估（ε=0）
    """

    set_seed(seed)

    # 初始化智能体并加载权重
    agent = DDQNAgent(
        obs_channels=3,
        obs_size=obs_size,
        num_actions=Action.num_actions(),
    )
    agent.load_model(model_path)
    agent.epsilon = 0.0
    agent.online_net.eval()

    # 初始化环境（参数名完全修复）
    env = WarehouseEnv(
        grid_height=grid_height,
        grid_width=grid_width,
        num_robots=num_robots,
        obs_size=obs_size,
        max_steps=max_steps,
        random_obstacle_ratio=random_obstacle_ratio,  # 修复核心错误
    )

    all_success_rates = []
    all_collision_rates = []
    all_avg_steps = []
    all_rewards = []

    if verbose:
        print("\n" + "=" * 60)
        print(f"  模型评估（纯贪心策略，ε=0）")
        print("=" * 60)
        print(f"  权重文件:   {model_path}")
        print(f"  地图大小:   {grid_height} × {grid_width}")
        print(f"  机器人数:   {num_robots}")
        print(f"  评估回合:   {num_episodes}")
        print(f"  最大步数:   {max_steps}")
        print(f"  随机种子:   {seed}")
        print("=" * 60)

    for ep in range(1, num_episodes + 1):
        observations = env.reset()
        episode_collisions = 0
        episode_reward = 0.0
        episode_steps = 0

        while not env.is_episode_done():
            actions = agent.select_actions(observations, deterministic=True)
            next_observations, rewards, dones, info = env.step(actions)
            observations = next_observations
            episode_collisions += info["collisions"]
            episode_reward += sum(rewards)
            episode_steps += 1

        metrics = env.get_metrics()
        success_rate = metrics["成功率"]

        collision_rate = (episode_collisions / max(episode_steps, 1)) * 100

        avg_steps = metrics["平均路径长度"] if metrics["成功数"] > 0 else max_steps

        all_success_rates.append(success_rate)
        all_collision_rates.append(collision_rate)
        all_avg_steps.append(avg_steps)
        all_rewards.append(episode_reward / num_robots)

        if verbose:
            print(f"  回合 {ep:3d}/{num_episodes} | "
                  f"成功率: {success_rate:5.1f}% | "
                  f"碰撞率: {collision_rate:5.1f}% | "
                  f"平均步数: {avg_steps:6.1f} | "
                  f"平均奖励: {episode_reward / num_robots:7.1f}")

    # 汇总结果
    results = {
        "平均成功率": np.mean(all_success_rates),
        "成功率标准差": np.std(all_success_rates),
        "平均碰撞率": np.mean(all_collision_rates),
        "碰撞率标准差": np.std(all_collision_rates),
        "平均路径长度": np.mean(all_avg_steps),
        "路径长度标准差": np.std(all_avg_steps),
        "平均奖励": np.mean(all_rewards),
    }

    if verbose:
        print("\n" + "-" * 60)
        print("  评估汇总")
        print("-" * 60)
        print(f"  平均成功率:   {results['平均成功率']:.1f}% ± {results['成功率标准差']:.1f}%")
        print(f"  平均碰撞率:   {results['平均碰撞率']:.1f}% ± {results['碰撞率标准差']:.1f}%")
        print(f"  平均路径长度: {results['平均路径长度']:.1f} ± {results['路径长度标准差']:.1f} 步")
        print(f"  平均奖励:     {results['平均奖励']:.1f}")
        print("-" * 60)

    return results


# ============================================================
#  泛化测试：根据机器人数量自适应地图大小
# ============================================================
def get_grid_size_for_robots(num_robots):
    size_map = {
        3: (30, 30),
        5: (35, 35),
        7: (40, 40),
        10: (45, 45),
        15: (50, 50),
        20: (55, 55),
    }
    return size_map.get(num_robots, (max(10, int(np.sqrt(num_robots * 33))),)*2)


# ============================================================
#  规模泛化测试（零样本扩展性）
# ============================================================
def scalability_test(
    model_path="checkpoints/best_model.pth",
    robot_counts=None,
    num_episodes=30,
    obs_size=5,
    max_steps=200,
    random_obstacle_ratio=0.05,  # 修复参数名
    seed=42,
    save_path="scalability_test.png",
):
    set_seed(seed)

    if robot_counts is None:
        robot_counts = [3, 5, 7, 10, 15, 20]

    print("\n" + "=" * 60)
    print("  零样本规模泛化测试")
    print("=" * 60)
    print(f"  权重文件:       {model_path}")
    print(f"  测试规模:       {robot_counts}")
    print(f"  每组评估回合:   {num_episodes}")
    print(f"  随机种子:       {seed}")
    print("=" * 60)

    avg_success_rates = []
    std_success_rates = []
    avg_collision_rates = []
    avg_steps_list = []
    grid_sizes = []

    for n_robots in robot_counts:
        gh, gw = get_grid_size_for_robots(n_robots)
        adjusted_max_steps = max(max_steps, (gh + gw) * 4)
        grid_sizes.append((gh, gw))

        print(f"\n--- 测试 {n_robots} 台机器人（地图 {gh}×{gw}，最大步数 {adjusted_max_steps}）---")

        results = evaluate(
            model_path=model_path,
            num_episodes=num_episodes,
            grid_height=gh,
            grid_width=gw,
            num_robots=n_robots,
            obs_size=obs_size,
            max_steps=adjusted_max_steps,
            random_obstacle_ratio=random_obstacle_ratio,  # 修复参数名
            seed=seed,
            verbose=False,
        )

        avg_success_rates.append(results["平均成功率"])
        std_success_rates.append(results["成功率标准差"])
        avg_collision_rates.append(results["平均碰撞率"])
        avg_steps_list.append(results["平均路径长度"])

        print(f"  成功率: {results['平均成功率']:.1f}% ± {results['成功率标准差']:.1f}%")
        print(f"  碰撞率: {results['平均碰撞率']:.1f}%")
        print(f"  平均步数: {results['平均路径长度']:.1f}")

    # ---- 绘制泛化曲线 ----
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle("Zero-Shot Scalability Test", fontsize=16, fontweight="bold")

    x = robot_counts

    # 成功率
    ax = axes[0]
    ax.errorbar(x, avg_success_rates, yerr=std_success_rates,
                marker="o", capsize=5, linewidth=2, color="green")
    ax.set_xlabel("Number of Robots", fontsize=12)
    ax.set_ylabel("Success Rate (%)", fontsize=12)
    ax.set_title("Task Success Rate vs Scale")
    ax.set_ylim([-5, 105])
    ax.grid(True, alpha=0.3)
    ax.set_xticks(x)

    # 碰撞率
    ax = axes[1]
    ax.plot(x, avg_collision_rates, marker="s", linewidth=2, color="red")
    ax.set_xlabel("Number of Robots", fontsize=12)
    ax.set_ylabel("Collision Rate (%)", fontsize=12)
    ax.set_title("Collision Rate vs Scale")
    ax.grid(True, alpha=0.3)
    ax.set_xticks(x)

    # 平均路径长度
    ax = axes[2]
    ax.plot(x, avg_steps_list, marker="^", linewidth=2, color="orange")
    ax.set_xlabel("Number of Robots", fontsize=12)
    ax.set_ylabel("Average Steps", fontsize=12)
    ax.set_title("Path Length vs Scale")
    ax.grid(True, alpha=0.3)
    ax.set_xticks(x)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"\n泛化测试曲线已保存至：{save_path}")

    # 打印汇总表格
    print("\n" + "=" * 70)
    print("  泛化测试汇总")
    print("=" * 70)
    print(f"  {'机器人数':>8} | {'地图大小':>10} | {'成功率':>12} | {'碰撞率':>8} | {'平均步数':>8}")
    print("-" * 70)
    for i, n in enumerate(robot_counts):
        gh, gw = grid_sizes[i]
        print(f"  {n:>8} | "
              f"{gh}×{gw:>7} | "
              f"{avg_success_rates[i]:>8.1f}%±{std_success_rates[i]:.1f}% | "
              f"{avg_collision_rates[i]:>6.1f}% | "
              f"{avg_steps_list[i]:>8.1f}")
    print("=" * 70)


# ============================================================
#  主入口
# ============================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DDQN 多机器人仓储调度 — 评估与泛化测试")
    parser.add_argument("--model", type=str, default="checkpoints/best_model.pth",
                        help="权重文件路径")
    parser.add_argument("--episodes", type=int, default=30,
                        help="评估回合数")
    parser.add_argument("--scalability", action="store_true",
                        help="是否运行规模泛化测试")
    parser.add_argument("--grid_height", type=int, default=30,
                        help="地图高度")
    parser.add_argument("--grid_width", type=int, default=30,
                        help="地图宽度")
    parser.add_argument("--num_robots", type=int, default=3,
                        help="评估时的机器人数量")
    parser.add_argument("--obs_size", type=int, default=5,
                        help="感知窗口大小")
    parser.add_argument("--max_steps", type=int, default=200,
                        help="单回合最大步数")
    # 修复：参数名匹配环境
    parser.add_argument("--random_obstacle_ratio", type=float, default=0.05,
                        help="随机障碍物比例")
    parser.add_argument("--seed", type=int, default=42,
                        help="随机种子（保证可复现）")

    args = parser.parse_args()

    if args.scalability:
        scalability_test(
            model_path=args.model,
            num_episodes=args.episodes,
            obs_size=args.obs_size,
            max_steps=args.max_steps,
            random_obstacle_ratio=args.random_obstacle_ratio,
            seed=args.seed,
        )
    else:
        evaluate(
            model_path=args.model,
            num_episodes=args.episodes,
            grid_height=args.grid_height,
            grid_width=args.grid_width,
            num_robots=args.num_robots,
            obs_size=args.obs_size,
            max_steps=args.max_steps,
            random_obstacle_ratio=args.random_obstacle_ratio,
            seed=args.seed,
        )