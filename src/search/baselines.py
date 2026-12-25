"""非 RL 的搜尋對照組：隨機搜尋、Greedy、模擬退火（SA）。

為了和 PPO 公平比較，全部使用同一個 LogicOptEnv 的 action、mask、起點（含探測）與
estimator 呼叫預算 B。每次評估後記錄 (已用呼叫數, 目前最好的 cost)，可畫 anytime 曲線。
"""
import math
import time

import numpy as np

from src.eda import features as F
from src.rl.env import ACTION_NAMES


class Searcher:
    """包住 env，讓搜尋法可以從任意狀態出發套用 action（不受 episode 步數限制）。"""

    def __init__(self, env, case, budget, seed=0):
        self.env = env
        env.budget = budget
        env.max_steps = 10 ** 9
        env.reset(options={"case": case})          # 起點：探測後最好的那個
        self.rng = np.random.default_rng(seed)
        # 狀態 = (gates, assign, cost, path)；path 是從起點走到這裡的 ((action, cost), ...)，
        # 用來事後檢查最好的解是怎麼走到的（例如 est7 是否經過高懲罰的中間狀態）
        self.start = (env.gates, env.assign, env.cost, ())
        self.best = self.start
        self.curve = [(env.calls, env.cost)]
        self.t0 = time.time()

    def _load(self, state):
        env = self.env
        env.gates, env.assign, env.cost = state[:3]
        env.feat = F.extract(env._cur_nl())
        env.t = 1  # 讓 stop 以外的 mask 正常

    def masked_actions(self, state):
        self._load(state)
        m = self.env.action_masks()
        m[ACTION_NAMES.index("stop")] = False
        return np.flatnonzero(m)

    def apply(self, state, a):
        """從 state 套用 action a，回傳新狀態；預算用完回傳 None。"""
        self._load(state)
        g, asg, c = self.env._do(ACTION_NAMES[a], state[0], state[1])
        if c is None:
            c = self.env._cost(g)
        if c is None:
            return None
        new = (g, asg, c, state[3] + ((ACTION_NAMES[a], c),))
        if c < self.best[2]:
            self.best = new
        self.curve.append((self.env.calls, self.best[2]))
        return new

    def out_of_budget(self):
        return self.env.calls >= self.env.budget

    def result(self):
        env = self.env
        env.best_gates, env.best_cost = self.best[0], self.best[2]
        return {"best_cost": self.best[2], "init_cost": env.init_cost, "calls": env.calls,
                "probe_calls": env.probe_calls, "probe_best": self.start[2],
                "seconds": time.time() - self.t0, "curve": self.curve,
                "start_probe": env.start_probe, "best_path": self.best[3]}


def random_search(s, episode_len=20):
    """均勻抽 masked action；每 episode_len 步從起點重來，直到預算用完。"""
    while not s.out_of_budget():
        state = s.start
        for _ in range(episode_len):
            acts = s.masked_actions(state)
            nxt = s.apply(state, int(s.rng.choice(acts)))
            if nxt is None:
                return s.result()
            state = nxt
    return s.result()


def greedy(s):
    """每步先試遍「只呼叫一次 estimator」的 action，走到最好的；都沒有改善才試 celldesc
    （一次會呼叫多次）。仍然沒有改善就從 best 隨機踢一步，並無條件移到踢後的狀態
    （即使很差），所以不是確定性的，也能走過「先變差再變好」的兩步組合。"""
    state = s.start
    while not s.out_of_budget():
        acts = [int(a) for a in s.masked_actions(state)]
        cheap = [a for a in acts if not ACTION_NAMES[a].startswith("celldesc_")]
        multi = [a for a in acts if ACTION_NAMES[a].startswith("celldesc_")]
        moved = False
        for group in (cheap, multi):
            best_next = None
            for a in group:
                nxt = s.apply(state, a)
                if nxt is None:
                    return s.result()
                if best_next is None or nxt[2] < best_next[2]:
                    best_next = nxt
            if best_next is not None and best_next[2] < state[2]:
                state, moved = best_next, True
                break
        if not moved:  # 局部最佳：從 best 隨機踢一步
            nxt = s.apply(s.best, int(s.rng.choice(s.masked_actions(s.best))))
            if nxt is None:
                break
            state = nxt
    return s.result()


def simulated_annealing(s, t0=None, t_end_ratio=0.02, restart_after=30):
    """移動 = 隨機 action；以 Δlog cost 做 Metropolis 接受；溫度隨已用預算指數下降。

    t0 預設由探測結果估計：各探測 action 的 cost 相對於「起點」（探測中最好的那個）的 |Δlog|，
    只取 0 < |Δlog| ≤ 1 的中位數（> 1 的大跳躍是懲罰項造成的，Metropolis 本來就不會接受，
    不該拿來定溫度）；都沒有就用 0.1。
    注意不能相對於 init cost 算：init 若帶懲罰（例如 est7 的 2e7），所有差距都一樣大，
    中位數會接近 0，SA 退化成爬山法（第一版就是這樣）。
    連續 restart_after 次沒有刷新 best，就回到 best 重新出發。
    """
    if t0 is None:
        # 用 env.probe_costs（float64、只含實際跑過的探測）；不能用 float32 的 probe_vec，
        # 否則起點那個探測自己的 |Δlog| 會是 ~1e-7 而不是 0，被誤當成有效樣本（第二輪的 bug）。
        ls = math.log(s.start[2])
        p = np.array([abs(math.log(c) - ls) for c in s.env.probe_costs.values()])
        p = p[(p > 1e-6) & (p <= 1.0)]
        t0 = float(np.median(p)) if len(p) else 0.1
        t0 = min(max(t0, 1e-3), 1.0)
    t_end = t0 * t_end_ratio
    state, stale = s.start, 0
    budget = s.env.budget
    while not s.out_of_budget():
        frac = s.env.calls / budget
        temp = t0 * (t_end / t0) ** frac
        best_before = s.best[2]
        nxt = s.apply(state, int(s.rng.choice(s.masked_actions(state))))
        if nxt is None:
            break
        delta = math.log(nxt[2]) - math.log(state[2])
        if delta <= 0 or s.rng.random() < math.exp(-delta / temp):
            state = nxt
        stale = 0 if s.best[2] < best_before else stale + 1
        if stale >= restart_after:
            state, stale = s.best, 0
    return s.result()


METHODS = {"random": random_search, "greedy": greedy, "sa": simulated_annealing}
