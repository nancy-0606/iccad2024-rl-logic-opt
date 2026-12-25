"""Method B：在單一 case 上線上 fine-tune 預訓練的 MaskablePPO（phase 2）。

- 比賽的 3 小時只處理一個 case，所以這裡刻意讓 policy overfit 到這個 case。
- 用 SB3 的 learn()：包一層 gym env，reset 時由 runner 決定起點（精英池或探測起點），
  每一步把結果記到精英池；callback 裡做定期驗證，時間到就停止 learn。
- 單一環境（DummyVecEnv，同一個 process），符合「不可平行」的規則。
- reward：env 的 v2 reward，但把「每次呼叫的成本」換成「每秒的成本」：
  c_time = c_call / (探測時量到的平均每次呼叫秒數)，讓大電路上貴的動作被罰得比較重。
  快取命中不花時間也不花呼叫，所以不被罰。
- 超參數（線上，覆寫存檔裡的設定）：learning rate 1e-4、n_steps 32、batch 32、target_kl 0.02。
"""
import time

import gymnasium as gym

from .runner import OnlineRunner

FT_DEFAULTS = {"ft_lr": 1e-4, "ft_n_steps": 32, "ft_batch": 32, "ft_target_kl": 0.02,
               "ft_c_call_equiv": 1e-3}


class _CaseEnv(gym.Env):
    """把 LogicOptEnv 包成「起點由 runner 決定」的環境，給 SB3 learn() 用。"""

    def __init__(self, runner):
        super().__init__()
        self.r = runner
        self.observation_space = runner.env.observation_space
        self.action_space = runner.env.action_space

    def reset(self, seed=None, options=None):
        return self.r.start_episode(from_elite=True), {}

    def step(self, action):
        s = time.monotonic()
        obs, rew, done, trunc, info = self.r.env.step(int(action))
        rew -= self.r.c_time * (time.monotonic() - s)
        if info["action"] != "stop":
            self.r.record()
        self.r.ft_steps += 1
        return obs, float(rew), done, trunc, info

    def action_masks(self):
        return self.r.env.action_masks()


class FineTuneRunner(OnlineRunner):
    def __init__(self, env, model, out_path, log_path=None, cfg=None, seed=0, model_path=None):
        super().__init__(env, model, out_path, log_path, dict(FT_DEFAULTS, **(cfg or {})), seed)
        self.model_path = model_path
        self.ft_steps = 0

    def setup(self):
        from sb3_contrib import MaskablePPO
        from stable_baselines3.common.vec_env import DummyVecEnv
        env = self.env
        # 每次呼叫的成本改成按秒計：用探測階段的平均呼叫時間換算
        t_call = max(self.t_probe / max(1, env.probe_calls), 1e-3)
        self.c_time = self.cfg["ft_c_call_equiv"] / t_call
        env.cfg = dict(env.cfg, c_call=0.0)
        self.venv = DummyVecEnv([lambda: _CaseEnv(self)])
        c = self.cfg
        self.model = MaskablePPO.load(
            self.model_path, env=self.venv, device="cpu",
            custom_objects={"learning_rate": c["ft_lr"], "n_steps": c["ft_n_steps"],
                            "batch_size": c["ft_batch"], "target_kl": c["ft_target_kl"],
                            "tensorboard_log": None, "verbose": 0})
        self.model.set_random_seed(int(self.rng.integers(2**31)))
        self.log("finetune_setup", c_time=self.c_time, t_call=round(t_call, 4))

    def phase2(self, deadline):
        from stable_baselines3.common.callbacks import BaseCallback
        runner = self

        class _Stop(BaseCallback):
            def _on_step(self):
                runner.maintenance()
                return runner.now() < deadline

        self.model._last_obs = None  # 環境狀態可能被其他階段改過，強制 learn() 先 reset
        self.model.learn(total_timesteps=10**9, callback=_Stop(), reset_num_timesteps=False)
        self.log("finetune_chunk", ft_steps=self.ft_steps, updates=self.model._n_updates)
