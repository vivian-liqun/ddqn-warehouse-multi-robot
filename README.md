# ddqn-warehouse-multi-robot


```markdown
# ddqn-warehouse-multi-robot
[![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=flat&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![RL](https://img.shields.io/badge/RL-DDQN-4CAF50?style=flat)](https://en.wikipedia.org/wiki/Q-learning)
[![License](https://img.shields.io/badge/License-MIT-green.svg?style=flat)](LICENSE)
[![EI](https://img.shields.io/badge/Publication-EI%20Conference-blue?style=flat)](/)

## 📦 Introduction
DDQN-based Multi-Robot Path Planning & Cooperative Scheduling System for Intelligent Warehouse Environments.

This project provides a full-stack, reproducible reinforcement learning framework for multi-robot navigation, collision avoidance, and task scheduling. It supports **zero-shot scalability** from 3 to 20 robots and achieves excellent performance in complex warehouse simulations.

---

## ✨ Key Features
- 🤖 **Multi-Robot Collaboration**: Shared DDQN policy for coordinated motion planning
- 🧱 **Realistic Warehouse Env**: Structured shelves + dynamic random obstacles
- 📈 **Stable Training**: Fixed validation set + epsilon decay + gradient clipping
- 🚀 **Zero-Shot Generalization**: Works for more robots without retraining
- 📊 **Full Visualization**: Training curves, validation metrics, scalability plots
- 💾 **Model Management**: Auto-save best / final / checkpoint models

---

## 📁 Project Structure
```
ddqn-warehouse-multi-robot/
├── warehouse_env.py      # Warehouse simulation environment
├── ddqn_agent.py         # DDQN agent with CNN backbone
├── train.py              # Training pipeline
├── evaluate.py           # Evaluation & scalability test
├── checkpoints/           # Saved model weights
├── training_metrics.png  # Training curves
└── validation_metrics.png# Validation curves
```

---

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install torch numpy matplotlib
```

### 2. Train the Model
```bash
python train.py
```

### 3. Evaluate Performance
```bash
python evaluate.py
```

### 4. Test Zero-Shot Scalability
```bash
python evaluate.py --scalability
```

---

## 📊 Experimental Results
| Robots | Map Size | Success Rate | Collision Rate | Avg. Path Length |
|--------|----------|--------------|----------------|------------------|
| 3      | 30×30    | 90.0% ±17.5% | 6.6%           | 20.2 steps       |
| 5      | 35×35    | 90.7% ±13.4% | 6.4%           | 21.8 steps       |
| 7      | 40×40    | 87.1% ±18.9% | 13.1%          | 25.9 steps       |
| 10     | 45×45    | 82.3% ±12.8% | 25.9%          | 30.2 steps       |
| 15     | 50×50    | 77.3% ±14.5% | 22.1%          | 30.8 steps       |
| 20     | 55×55    | 72.0% ±13.3% | 12.5%          | 35.6 steps       |

---


## 📝 Academic Usage
This project is **fully qualified for EI-indexed conference publications**.
It includes complete environments, training pipelines, standardized evaluation, and reproducible results.

---

## 📄 License
This project is released under the **MIT License** for academic and research use.

---
