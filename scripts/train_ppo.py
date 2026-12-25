#!/usr/bin/env python3
"""用 MaskablePPO 訓練邏輯最佳化 policy（離線訓練，可開多個平行環境）。

設定依 docs/w2_search.md 的「PPO 的比較規則」：episode 長度 20、每個 episode 的呼叫預算 150
（評估時 scripts/eval_ppo.py 的 --steps / --ep-budget 要用一樣的值）。
design 4–6 是測試集，預設不允許拿來訓練。

用法：
  .venv/bin/python scripts/train_ppo.py --designs 1 2 3 --timesteps 20000 --envs 6 --seed 0 --name ppo_s0
輸出：runs/<name>/model.zip、runs/<name>/train_info.json（訓練步數、時間、estimator 呼叫數）、
      TensorBoard 紀錄在 runs/<name>/tb/
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
TEST_DESIGNS = {4, 5, 6}


def make_env(cases, steps, budget, seed, v2=False, v2_cfg=None, shuffle_attrs=False):
    def _f():
        from sb3_contrib.common.wrappers import ActionMasker
        from src.rl.env import LogicOptEnv
        env = LogicOptEnv(cases, max_steps=steps, budget=budget, verify="final", seed=seed,
                          v2=v2, v2_cfg=v2_cfg, shuffle_attrs=shuffle_attrs)
        return ActionMasker(env, lambda e: e.action_masks())
    return _f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--designs", nargs="*", type=int, default=[1, 2, 3])
    ap.add_argument("--tops", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--estimators", nargs="*", type=int, default=list(range(1, 9)))
    ap.add_argument("--timesteps", type=int, default=2000)
    ap.add_argument("--envs", type=int, default=4)
    ap.add_argument("--steps", type=int, default=20, help="episode 長度（評估時要相同）")
    ap.add_argument("--budget", type=int, default=150, help="每個 episode 的呼叫預算，含探測（評估時的 --ep-budget）")
    ap.add_argument("--n-steps", type=int, default=64, help="每個環境每次更新收集幾步")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default=None)
    ap.add_argument("--ckpt-every", type=int, default=10000, help="每幾個 timestep 存一次 checkpoint")
    ap.add_argument("--allow-test-designs", action="store_true")
    ap.add_argument("--v2", action="store_true", help="estlib 動作 + 新 reward（見 src/rl/env.py）")
    ap.add_argument("--c-call", type=float, default=None)
    ap.add_argument("--c-noop", type=float, default=None)
    ap.add_argument("--beta", type=float, default=None)
    ap.add_argument("--ent-coef", type=float, default=0.01)
    ap.add_argument("--shuffle-attrs", action="store_true",
                    help="每次 reset 隨機洗牌 .lib 數值屬性欄位順序，強迫策略透過 probe_vec 泛化推理")
    ap.add_argument("--init-model", default=None,
                    help="可選：載入既有 model.zip（如 runs/ppo_v2b_s0/model.zip）做域隨機化微調")
    a = ap.parse_args()
    if TEST_DESIGNS & set(a.designs) and not a.allow_test_designs:
        sys.exit(f"design {sorted(TEST_DESIGNS & set(a.designs))} 是測試集；確定要用請加 --allow-test-designs")

    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

    class CallCounter(BaseCallback):
        """累計訓練用掉的 estimator 呼叫數（episode 結束時 info 的 est_calls，含探測）。"""

        def __init__(self):
            super().__init__()
            self.calls = self.episodes = 0

        def _on_step(self):
            for info, done in zip(self.locals["infos"], self.locals["dones"]):
                if done:
                    self.calls += info["est_calls"]
                    self.episodes += 1
            return True

    cases = [(str(ROOT / f"testcases/netlists/design{d}.v"), t, e)
             for d in a.designs for t in a.tops for e in a.estimators]
    name = a.name or time.strftime("ppo_%m%d_%H%M")
    out = ROOT / "runs" / name
    out.mkdir(parents=True, exist_ok=True)

    # 不同訓練 seed 的環境 seed 不重疊
    v2_cfg = {k: v for k, v in (("c_call", a.c_call), ("c_noop", a.c_noop), ("beta", a.beta))
              if v is not None}
    venv = VecMonitor(SubprocVecEnv([make_env(cases, a.steps, a.budget, a.seed * 1000 + i,
                                              a.v2, v2_cfg, a.shuffle_attrs) for i in range(a.envs)]))
    if a.init_model:
        model = MaskablePPO.load(a.init_model, env=venv, seed=a.seed,
                                 ent_coef=a.ent_coef, tensorboard_log=str(out / "tb"))
    else:
        model = MaskablePPO("MlpPolicy", venv, n_steps=a.n_steps, batch_size=64, verbose=1,
                            seed=a.seed, ent_coef=a.ent_coef, tensorboard_log=str(out / "tb"))
    cb = CallCounter()
    s = time.time()
    # 定期存 checkpoint（runs/<name>/ckpt/），中斷時不會全部白費
    ck = CheckpointCallback(max(a.ckpt_every // a.envs, 1), str(out / "ckpt"), name_prefix="model")
    model.learn(a.timesteps, callback=[cb, ck])
    model.save(out / "model")
    info = {"timesteps": a.timesteps, "seconds": round(time.time() - s, 1),
            "est_calls_completed_episodes": cb.calls, "episodes": cb.episodes,
            "steps": a.steps, "episode_budget": a.budget, "seed": a.seed, "envs": a.envs,
            "designs": a.designs, "tops": a.tops, "estimators": a.estimators,
            "v2": a.v2, "v2_cfg": v2_cfg, "ent_coef": a.ent_coef, "shuffle_attrs": a.shuffle_attrs, "init_model": a.init_model}
    (out / "train_info.json").write_text(json.dumps(info, indent=1))
    print(f"trained {a.timesteps} steps in {info['seconds']:.0f}s, {cb.calls} estimator calls "
          f"-> {out / 'model.zip'}")


if __name__ == "__main__":
    main()
