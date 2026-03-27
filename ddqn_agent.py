"""
========================================================
基于 DDQN 的智能仓储多机器人调度与路径规划
第二步 & 第三步：DDQN 智能体 (Agent)
========================================================

模块说明：
  1. DDQNNetwork   — CNN + MLP 神经网络（机器人的"大脑"）
  2. ReplayBuffer   — 经验回放池（机器人的"公共记忆库"）
  3. DDQNAgent      — 智能体封装（整合决策、存储、学习三大功能）

核心设计：
  - 所有机器人共享同一个 DDQNAgent（参数共享机制）
  - 输入：三通道局部感知矩阵 (3, obs_size, obs_size)
  - 输出：5 个动作的 Q 值
"""

import random
import numpy as np
from collections import deque
from typing import Tuple, List, Optional

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F


# ============================================================
#  1. CNN + MLP 神经网络（DDQN 的"大脑"）
# ============================================================
class DDQNNetwork(nn.Module):
    """
    双深度 Q 网络的神经网络结构

    架构：
        输入 (3, obs_size, obs_size)
          ↓
        Conv2d(3→16, 3×3, padding=1) + ReLU
          ↓
        Conv2d(16→32, 3×3, padding=1) + ReLU
          ↓
        Conv2d(32→64, 3×3, padding=1) + ReLU
          ↓
        Flatten
          ↓
        Linear(64*obs_size*obs_size → 256) + ReLU
          ↓
        Linear(256 → 128) + ReLU
          ↓
        Linear(128 → 5)   ← 输出 5 个动作的 Q 值
    """

    def __init__(self, obs_channels: int = 3, obs_size: int = 5, num_actions: int = 5):
        super(DDQNNetwork, self).__init__()

        self.obs_size = obs_size
        self.num_actions = num_actions

        # ---- 卷积层：提取局部空间特征 ----
        self.conv_layers = nn.Sequential(
            nn.Conv2d(obs_channels, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
        )

        # 卷积输出展平后的维度
        conv_output_size = 64 * obs_size * obs_size

        # ---- 全连接层：从特征到 Q 值 ----
        self.fc_layers = nn.Sequential(
            nn.Linear(conv_output_size, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, num_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        参数：
            x: shape=(batch_size, 3, obs_size, obs_size) 的输入张量

        返回：
            q_values: shape=(batch_size, 5) 的 Q 值张量
        """
        x = self.conv_layers(x)           # (B, 64, obs_size, obs_size)
        x = x.view(x.size(0), -1)         # (B, 64*obs_size*obs_size) 展平
        q_values = self.fc_layers(x)       # (B, 5)
        return q_values


# ============================================================
#  2. 经验回放池（公共记忆库）
# ============================================================
class ReplayBuffer:
    """
    经验回放池（Experience Replay Buffer）

    所有机器人的经验都存入同一个池中（参数共享的关键组件）。
    每条经验为一个元组：(state, action, reward, next_state, done)
    """

    def __init__(self, capacity: int = 100000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state: np.ndarray, action: int, reward: float,
             next_state: np.ndarray, done: bool):
        """存入一条经验"""
        self.buffer.append((state, action, reward, next_state, done))

    def push_batch(self, states: List[np.ndarray], actions: List[int],
                   rewards: List[float], next_states: List[np.ndarray],
                   dones: List[bool]):
        """批量存入多条经验（一次性存入所有机器人的经验）"""
        for s, a, r, ns, d in zip(states, actions, rewards, next_states, dones):
            self.push(s, a, r, ns, d)

    def sample(self, batch_size: int) -> Tuple[torch.Tensor, ...]:
        """
        随机抽取一批经验

        返回：
            states:      (batch_size, 3, obs_size, obs_size)
            actions:     (batch_size, 1)
            rewards:     (batch_size, 1)
            next_states: (batch_size, 3, obs_size, obs_size)
            dones:       (batch_size, 1)
        """
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        states = torch.FloatTensor(np.array(states))
        actions = torch.LongTensor(actions).unsqueeze(1)
        rewards = torch.FloatTensor(rewards).unsqueeze(1)
        next_states = torch.FloatTensor(np.array(next_states))
        dones = torch.FloatTensor(dones).unsqueeze(1)

        return states, actions, rewards, next_states, dones

    def __len__(self):
        return len(self.buffer)


# ============================================================
#  3. DDQN 智能体
# ============================================================
class DDQNAgent:
    """
    DDQN 智能体（整合决策、存储、学习）

    核心机制：
      - 双网络结构：online_net（选动作）+ target_net（评估价值）
      - ε-greedy 探索策略
      - 经验回放 + 小批量梯度下降
      - 目标网络定期硬更新

    关键公式（DDQN 核心）：
      a* = argmax_a' Q(S', a'; θ_online)          ← 在线网络选动作
      y  = R + γ · Q(S', a*; θ_target)             ← 目标网络评估价值
      Loss = MSE(Q(S, A; θ_online), y)              ← 均方误差损失
    """

    def __init__(self,
                 obs_channels: int = 3,
                 obs_size: int = 5,
                 num_actions: int = 5,
                 lr: float = 1e-3,
                 gamma: float = 0.99,
                 epsilon_start: float = 1.0,
                 epsilon_end: float = 0.05,
                 epsilon_decay: float = 0.995,
                 buffer_capacity: int = 100000,
                 batch_size: int = 64,
                 target_update_freq: int = 500,
                 device: Optional[str] = None):
        # ---- 设备选择 ----
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        # ---- 超参数 ----
        self.obs_size = obs_size
        self.num_actions = num_actions
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq

        # ---- 双网络 ----
        self.online_net = DDQNNetwork(obs_channels, obs_size, num_actions).to(self.device)
        self.target_net = DDQNNetwork(obs_channels, obs_size, num_actions).to(self.device)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()  # 目标网络不参与梯度计算

        # ---- 优化器 ----
        self.optimizer = optim.Adam(self.online_net.parameters(), lr=lr)

        # ---- 经验回放池（全员共享） ----
        self.replay_buffer = ReplayBuffer(capacity=buffer_capacity)

        # ---- 全局步数计数（用于控制目标网络更新） ----
        self.learn_step_counter = 0

        # ---- 训练统计 ----
        self.training_losses = []

    # ================================================================
    #  选择动作（ε-greedy 策略）
    # ================================================================
    def select_action(self, state: np.ndarray, deterministic: bool = False) -> int:
        """
        根据当前状态选择动作（单个机器人）

        参数：
            state:         单个机器人的观测 (3, obs_size, obs_size)
            deterministic: 是否使用贪心策略（评估时设为 True）

        返回：
            action: 0~4 的整数
        """
        if deterministic or random.random() > self.epsilon:
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
                q_values = self.online_net(state_tensor)
                action = q_values.argmax(dim=1).item()
        else:
            action = random.randint(0, self.num_actions - 1)

        return action

    def select_actions(self, states: List[np.ndarray], deterministic: bool = False) -> List[int]:
        """
        批量为所有机器人选择动作（一次前向传播，效率更高）

        参数：
            states: 所有机器人的观测列表
            deterministic: 是否使用贪心策略

        返回：
            actions: 动作列表
        """
        if deterministic:
            # 纯贪心：所有机器人一次性批量推理
            with torch.no_grad():
                batch = torch.FloatTensor(np.array(states)).to(self.device)
                q_values = self.online_net(batch)
                actions = q_values.argmax(dim=1).tolist()
        elif random.random() > self.epsilon:
            # ε-greedy 选择网络动作：批量推理
            with torch.no_grad():
                batch = torch.FloatTensor(np.array(states)).to(self.device)
                q_values = self.online_net(batch)
                actions = q_values.argmax(dim=1).tolist()
        else:
            # ε-greedy 选择随机探索：所有机器人都随机
            actions = [random.randint(0, self.num_actions - 1) for _ in states]

        return actions

    # ================================================================
    #  存储经验
    # ================================================================
    def store_transition(self, state: np.ndarray, action: int, reward: float,
                         next_state: np.ndarray, done: bool):
        """存入单条经验"""
        self.replay_buffer.push(state, action, reward, next_state, done)

    def store_transitions(self, states: List[np.ndarray], actions: List[int],
                          rewards: List[float], next_states: List[np.ndarray],
                          dones: List[bool]):
        """批量存入所有机器人的经验"""
        self.replay_buffer.push_batch(states, actions, rewards, next_states, dones)

    # ================================================================
    #  学习（DDQN 核心训练逻辑）
    # ================================================================
    def learn(self) -> Optional[float]:
        """
        从经验池中抽取批量数据进行一次参数更新

        返回：
            loss: 本次更新的损失值（池中数据不足时返回 None）
        """
        # 经验池数据不足，跳过学习
        if len(self.replay_buffer) < self.batch_size:
            return None

        # ---- 1. 抽取小批量 ----
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)
        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones = dones.to(self.device)

        # ---- 2. 计算当前 Q 值 ----
        # Q(S, A; θ_online)：在线网络对当前状态-动作对的评估
        current_q = self.online_net(states).gather(1, actions)

        # ---- 3. 计算 DDQN 目标 Q 值 ----
        with torch.no_grad():
            # 步骤 A：用在线网络选出下一状态的最优动作
            # a* = argmax_a' Q(S', a'; θ_online)
            next_q_online = self.online_net(next_states)
            best_actions = next_q_online.argmax(dim=1, keepdim=True)

            # 步骤 B：用目标网络评估该动作的价值
            # Q(S', a*; θ_target)
            next_q_target = self.target_net(next_states)
            next_q_value = next_q_target.gather(1, best_actions)

            # 步骤 C：计算目标值
            # y = R + γ · Q(S', a*; θ_target) · (1 - done)
            target_q = rewards + self.gamma * next_q_value * (1 - dones)

        # ---- 4. 计算损失 & 反向传播 ----
        loss = F.mse_loss(current_q, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        # 梯度裁剪，防止梯度爆炸（从 10.0 调低到 1.0，训练更稳定）
        torch.nn.utils.clip_grad_norm_(self.online_net.parameters(), max_norm=1.0)
        self.optimizer.step()

        # ---- 5. 定期同步目标网络 ----
        self.learn_step_counter += 1
        if self.learn_step_counter % self.target_update_freq == 0:
            self.sync_target_network()

        # 记录损失
        loss_value = loss.item()
        self.training_losses.append(loss_value)

        return loss_value

    # ================================================================
    #  目标网络同步（硬更新）
    # ================================================================
    def sync_target_network(self):
        """将在线网络的参数完整拷贝给目标网络"""
        self.target_net.load_state_dict(self.online_net.state_dict())

    # ================================================================
    #  探索率衰减
    # ================================================================
    def decay_epsilon(self):
        """每回合结束后衰减探索率 ε"""
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

    # ================================================================
    #  模型保存与加载
    # ================================================================
    def save_model(self, filepath: str):
        """保存模型参数"""
        checkpoint = {
            "online_net": self.online_net.state_dict(),
            "target_net": self.target_net.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "epsilon": self.epsilon,
            "learn_step_counter": self.learn_step_counter,
        }
        torch.save(checkpoint, filepath)
        print(f"模型已保存至：{filepath}")

    def load_model(self, filepath: str):
        """加载模型参数"""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.online_net.load_state_dict(checkpoint["online_net"])
        self.target_net.load_state_dict(checkpoint["target_net"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.epsilon = checkpoint["epsilon"]
        self.learn_step_counter = checkpoint["learn_step_counter"]
        print(f"模型已加载：{filepath}")

    # ================================================================
    #  辅助信息
    # ================================================================
    def get_info(self) -> dict:
        """获取智能体当前状态摘要"""
        return {
            "epsilon": self.epsilon,
            "buffer_size": len(self.replay_buffer),
            "learn_steps": self.learn_step_counter,
            "device": str(self.device),
            "avg_loss_last_100": np.mean(self.training_losses[-100:]) if self.training_losses else 0,
        }

