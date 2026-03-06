import os
import gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecFrameStack, VecMonitor, VecNormalize
from stable_baselines3.common.atari_wrappers import MaxAndSkipEnv

import gym_super_mario_bros
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
from nes_py.wrappers import JoypadSpace
from gym.wrappers import GrayScaleObservation, ResizeObservation

# 引入工具类
from util_class_final import SaveOnBestTrainingRewardCallback, SkipFrame


def make_env(rank, seed=0):
    """
    环境工厂函数
    """

    def _init():
        # 使用标准 v0 环境
        env = gym_super_mario_bros.make('SuperMarioBros-v0')
        env = JoypadSpace(env, SIMPLE_MOVEMENT)

        # 自定义 SkipFrame (4帧)
        env = SkipFrame(env, skip=4)

        # 图像处理
        env = GrayScaleObservation(env, keep_dim=True)
        env = ResizeObservation(env, shape=(84, 84))

        env.seed(seed + rank)
        return env

    return _init


def train_fn():
    # --- 路径设置 ---
    log_dir = "./monitor_log_final/"
    tensorboard_log = "./tensorboard_log_final/"
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(tensorboard_log, exist_ok=True)

    # 参数设置
    total_timesteps = 5000000
    n_envs = 8  # 设为 CPU 核心数

    # 1. 初始化环境
    env = SubprocVecEnv([make_env(i) for i in range(n_envs)])
    env = VecFrameStack(env, n_stack=4, channels_order='last')

    # 保持奖励归一化，对于收敛很重要
    env = VecNormalize(env, norm_obs=False, norm_reward=True, clip_reward=10.0)

    env = VecMonitor(env, log_dir)

    # 2. 回调函数
    callback = SaveOnBestTrainingRewardCallback(check_freq=20000, log_dir=log_dir)

    # 3. 模型参数
    model_params = {
        'learning_rate': 1e-4,  # 固定小学习率
        'n_steps': 512,  # 缩短采样步数，加快反馈循环
        'batch_size': 64,
        'n_epochs': 4,  # 减少更新次数，防止过拟合坏数据
        'gamma': 0.99,
        'gae_lambda': 0.95,
        'clip_range': 0.1,  # 缩小裁剪范围，强制更新幅度变小
        'ent_coef': 0.01,  # 保持探索
        'vf_coef': 0.5,
        'max_grad_norm': 0.5,
        'target_kl': 0.03,  # KL散度刹车机制，防止模型跑偏
        'verbose': 1,
        'tensorboard_log': tensorboard_log,
        'device': 'cuda'
    }

    print(f"开始训练... 设备: {model_params['device']}")

    # 初始化模型
    model = PPO("CnnPolicy", env, **model_params)

    try:
        model.learn(total_timesteps=total_timesteps, callback=callback)
    except KeyboardInterrupt:
        print("训练被手动打断")
    finally:
        # 保存模型和归一化参数
        model.save("mario_robust_model")
        env.save("vec_normalize.pkl")
        print("模型与环境参数已保存")


if __name__ == '__main__':
    train_fn()