# SuperMario-RL-PPO

基于深度强化学习（PPO算法）训练的《超级马里奥兄弟》智能体。本项目使用 `Stable-Baselines3` 和 `gym-super-mario-bros` 环境构建。

An AI agent trained to play *Super Mario Bros* using Proximal Policy Optimization (PPO). Built with `Stable-Baselines3` and `gym-super-mario-bros`.

## 🎮 项目简介 (Project Overview)

本项目实现了一个能够自主学习玩《超级马里奥兄弟》的 AI。
核心特性包括：
- **算法**: 使用 **PPO (Proximal Policy Optimization)**，这是一种高效且稳定的策略梯度算法。
- **环境预处理**:
  - **SkipFrame**: 自定义跳帧包装器（每 4 帧执行一次动作），加速训练并稳定学习。
  - **GrayScale & Resize**: 将图像转换为灰度并缩放到 84x84，减少计算量。
  - **VecNormalize**: 对奖励进行归一化处理，这对 PPO 的收敛至关重要。
- **训练监控**:
  - 自定义 `SaveOnBestTrainingRewardCallback`，根据评估的平均奖励自动保存最佳模型。
  - 支持 TensorBoard 日志记录。
- **可视化测试**:
  - 提供 `SmoothSkipFrame` 包装器，在测试时控制渲染帧率（如 60FPS），让人类可以舒适地观看 AI 操作。

## 🛠️ 安装依赖 (Installation)

确保你的 Python 环境版本 >= 3.7。

```bash
pip install gym==0.21.0  # 推荐使用 gym 0.21 以兼容 gym-super-mario-bros
pip install stable-baselines3[extra]
pip install gym-super-mario-bros
pip install nes-py
pip install tensorboard
```

*(注意：`gym-super-mario-bros` 依赖于 `nes-py`，安装可能需要编译工具，如 GCC 或 Visual Studio C++ Build Tools)*

## 🚀 快速开始 (Usage)

### 1. 训练模型 (Training)

运行训练脚本，模型将开始在 8 个并行环境中进行训练：

```bash
python train_final.py
```

- 训练日志将保存在 `./monitor_log_final/` 和 `./tensorboard_log_final/`。
- 最佳模型会自动保存在 `./monitor_log_final/best_model/`。
- 最终模型将保存为 `mario_robust_model.zip`。

### 2. 测试模型 (Testing)

加载训练好的模型并观看 AI 玩游戏：

```bash
python test_model_final.py
```

- 脚本会自动加载 `mario_robust_model` 和 `vec_normalize.pkl`（归一化参数）。
- 默认以 60 FPS 渲染，你可以修改 `test_model_final.py` 中的 `fps` 参数来调整速度（例如 30 FPS 用于慢动作观察）。

## 📂 文件结构 (File Structure)

- `train_final.py`: 训练主入口。包含环境配置、PPO 超参数设置和训练循环。
- `test_model_final.py`: 测试与可视化脚本。加载模型并渲染游戏画面。
- `util_class_final.py`: 工具类文件。包含自定义的回调函数 (`SaveOnBestTrainingRewardCallback`) 和环境包装器 (`SkipFrame`, `SmoothSkipFrame`)。
- `mario_robust_model.zip`: 训练好的模型权重（训练后生成）。
- `vec_normalize.pkl`: 环境归一化参数（训练后生成，必须与模型配套使用）。

## ⚙️ 模型参数 (Hyperparameters)

默认配置（在 `train_final.py` 中）：
- **Total Timesteps**: 5,000,000
- **Learning Rate**: 1e-4
- **n_steps**: 512
- **Batch Size**: 64
- **n_epochs**: 4
- **Gamma**: 0.99
- **Clip Range**: 0.1
- **Entropy Coefficient**: 0.01

## 🤝 贡献 (Contributing)

欢迎提交 Issue 或 Pull Request 来改进代码！

## 📄 License

MIT License
