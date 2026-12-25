"""Method C：用預訓練 policy 當先驗的 beam search（phase 2）。

env 是確定性的（ABC、estimator 都是），所以可以直接展開搜尋樹，不必靠隨機 rollout：
  - 每個節點用 policy 算動作機率（套用 mask、排除 stop），只展開機率最高的 m 個動作
  - 每層保留 W 個節點：一半依 cost 挑（利用），一半依「路徑的累積 log 機率」挑（相信 policy，
    保留像 est7 那種「先變差再修回來」的繞路）
  - 每個展開的子節點都放進精英池；cost 快取讓重複的 netlist 不必再呼叫 estimator
  - 走完 D 層或 beam 空了，就從精英池（或探測起點）重新開始一棵樹
"""
import math
from dataclasses import dataclass, field

import numpy as np

from .runner import OnlineRunner

BEAM_DEFAULTS = {"beam_width": 6, "beam_expand": 4, "beam_depth": 12}


@dataclass
class Node:
    cost: float
    gates: list
    assign: dict
    key: int
    t: int = 0
    logp: float = 0.0
    counts: np.ndarray = field(default=None)


class BeamRunner(OnlineRunner):
    def __init__(self, env, model, out_path, log_path=None, cfg=None, seed=0):
        super().__init__(env, model, out_path, log_path, dict(BEAM_DEFAULTS, **(cfg or {})), seed)
        self.expansions = 0
        # 展開過的 (節點 key, 動作)：env 是確定性的，同一組展開必定得到同一個子節點，
        # 重新展開只會打到快取、浪費時間，所以整個 run 只展開一次（子節點好的話已在精英池裡）
        self.expanded = set()

    def _priors(self, node):
        """回傳 [(action, prob)]：node 上 policy 機率最高的 m 個合法動作（不含 stop）。"""
        import torch
        env = self.env
        env.restart_from(node.gates, node.assign, node.cost)
        env.t = min(node.t, env.max_steps - 1)
        env.action_count = node.counts.copy()
        obs = env._obs()
        mask = env.action_masks()
        mask[env.action_names.index("stop")] = False
        if not mask.any():
            return []
        pol = self.model.policy
        with torch.no_grad():
            dist = pol.get_distribution(pol.obs_to_tensor(obs)[0], action_masks=mask[None])
            probs = dist.distribution.probs[0].cpu().numpy()
        order = [a for a in np.argsort(-probs) if mask[a] and (node.key, int(a)) not in self.expanded]
        return [(int(a), float(probs[a])) for a in order[: self.cfg["beam_expand"]]]

    def _expand(self, node, a, p):
        env = self.env
        self.expanded.add((node.key, a))
        name = env.action_names[a]
        g, asg, c = env._do(name, node.gates, node.assign)
        if c is None:
            c = env._cost(g)
        if c is None:
            return None
        counts = node.counts.copy()
        counts[a] += 1
        child = Node(c, g, asg, env._gkey(g), node.t + 1, node.logp + math.log(max(p, 1e-12)), counts)
        self.elite.add(child.key, c, g, asg)
        self.expansions += 1
        return child

    def _root(self):
        env = self.env
        if self.elite.items and self.rng.random() >= self.cfg["p_restart_start"]:
            key, (cost, gates, assign) = self.elite.sample(self.rng)
        else:
            gates, assign, cost, _, key = env._start_state
        return Node(cost, gates, dict(assign), key, 0, 0.0,
                    np.zeros(len(env.action_names), np.float32))

    def phase2(self, deadline):
        W, D = self.cfg["beam_width"], self.cfg["beam_depth"]
        while self.now() < deadline:
            self.episodes += 1
            beam, seen = [self._root()], set()
            seen.add(beam[0].key)
            for _ in range(D):
                children = []
                for node in beam:
                    for a, p in self._priors(node):
                        if self.now() >= deadline:
                            return
                        ch = self._expand(node, a, p)
                        if ch is not None and ch.key not in seen:
                            seen.add(ch.key)
                            children.append(ch)
                    self.maintenance()
                if not children:
                    break
                by_cost = sorted(children, key=lambda n: n.cost)[: (W + 1) // 2]
                chosen = {id(n) for n in by_cost}
                by_prior = [n for n in sorted(children, key=lambda n: -n.logp) if id(n) not in chosen]
                beam = by_cost + by_prior[: W - len(by_cost)]
        self.log("beam_chunk", expansions=self.expansions)
