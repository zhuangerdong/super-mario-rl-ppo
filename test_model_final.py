import os
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack, VecNormalize
import gym_super_mario_bros

from util_class_final import SmoothSkipFrame

from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
from nes_py.wrappers import JoypadSpace
from gym.wrappers import GrayScaleObservation, ResizeObservation

def make_test_env():
    env = gym_super_mario_bros.make('SuperMarioBros-v0')
    env = JoypadSpace(env, SIMPLE_MOVEMENT)

    # fps=60 是原版速度
    # fps=30 是慢动作
    env = SmoothSkipFrame(env, skip=4, render_mode=True, fps=60)

    env = GrayScaleObservation(env, keep_dim=True)
    env = ResizeObservation(env, shape=(84, 84))
    return env

def main():
    # 路径
    model_path = "mario_robust_model"  # 最优模型文件
    stats_path = "vec_normalize.pkl"  # 归一化参数文件

    # 1. 重建环境
    env = DummyVecEnv([make_test_env])
    env = VecFrameStack(env, n_stack=4, channels_order='last')

    # 2. 加载归一化参数
    # training=False 表示测试时不更新均值和方差
    if os.path.exists(stats_path):
        env = VecNormalize.load(stats_path, env)
        env.training = False
        env.norm_reward = False  # 测试时不需要归一化奖励显示
    else:
        print("警告: 未找到 vec_normalize.pkl，模型表现可能不正常")

    # 3. 加载模型
    model = PPO.load(model_path, env=env)

    obs = env.reset()
    try:
        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, info = env.step(action)
            env.render()
            if done:
                obs = env.reset()
    except KeyboardInterrupt:
        pass
    finally:
        env.close()


if __name__ == '__main__':
    main()