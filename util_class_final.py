import gym
import numpy as np
import os
import time
from stable_baselines3.common.results_plotter import load_results, ts2xy
from stable_baselines3.common.callbacks import BaseCallback

class SaveOnBestTrainingRewardCallback(BaseCallback):
    """
    每隔 check_freq 步，检查平均奖励并保存最佳模型
    """
    def __init__(self, check_freq, log_dir, verbose=1):
        super(SaveOnBestTrainingRewardCallback, self).__init__(verbose)
        self.check_freq = check_freq
        self.log_dir = log_dir
        self.save_path = os.path.join(log_dir, 'best_model')
        self.best_mean_reward = -np.inf

    def _init_callback(self):
        if self.save_path is not None:
            os.makedirs(self.save_path, exist_ok=True)

    def _on_step(self):
        if self.n_calls % self.check_freq == 0:
            # 读取日志
            try:
                x, y = ts2xy(load_results(self.log_dir), 'timesteps')
                if len(x) > 0:
                    # 计算最近 100 个回合的平均奖励
                    mean_reward = np.mean(y[-100:])
                    if self.verbose > 0:
                        print(f"Num timesteps: {self.num_timesteps}")
                        print(f"Best mean reward: {self.best_mean_reward:.2f} - Last mean reward per episode: {mean_reward:.2f}")

                    # 如果当前平均奖励超过历史最佳，保存模型
                    if mean_reward > self.best_mean_reward:
                        self.best_mean_reward = mean_reward
                        if self.verbose > 0:
                            print(f"Saving new best model to {self.save_path}")
                        self.model.save(os.path.join(self.save_path, 'best_model'))
            except Exception as e:
                print(f"Error loading results: {e}")
        return True

class SkipFrame(gym.Wrapper):
    """
    标准的跳帧操作：
    1. 跳过 N 帧
    2. 累加这 N 帧的奖励
    """
    def __init__(self, env, skip):
        super().__init__(env)
        self._skip = skip

    def step(self, action):
        total_reward = 0.0
        done = False
        for i in range(self._skip):
            obs, reward, done, info = self.env.step(action)
            total_reward += reward
            if done:
                break
        return obs, total_reward, done, info


class SmoothSkipFrame(gym.Wrapper):
    """
    带速度控制的测试用 Wrapper
    """

    def __init__(self, env, skip, render_mode=True, fps=60):
        super().__init__(env)
        self._skip = skip
        self.render_mode = render_mode
        # 计算每一帧应该停留多少秒
        # fps=60 -> 0.016秒
        # fps=30 -> 0.033秒
        self.delay = 1.0 / fps if fps > 0 else 0

    def step(self, action):
        total_reward = 0.0
        done = False

        # 在跳帧的循环内部进行渲染和暂停
        for i in range(self._skip):
            obs, reward, done, info = self.env.step(action)

            if self.render_mode:
                self.env.render()
                # 强制暂停，让程序停一会
                time.sleep(self.delay)

            total_reward += reward
            if done:
                break
        return obs, total_reward, done, info