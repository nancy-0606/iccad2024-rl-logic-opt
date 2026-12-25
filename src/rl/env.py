"""邏輯最佳化的 Gym 環境。

一個 episode 對應一個 case：(design, top 名稱, estimator)。目標是在有限的 estimator 呼叫預算內
找到 cost 最低的 netlist（評測時輸出的就是它）。
"""
import os as _os
for _tk in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    _os.environ.setdefault(_tk, "1")
from collections import Counter, deque
import math
import tempfile
from collections import Counter
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from src.eda import characterize as C
from src.eda import features as F
from src.eda import flow
from src.eda import genlib as G
from src.eda import netlist as N
from src.eda import transforms as T

GATE_TYPES = ("and", "or", "nand", "nor", "xor", "xnor", "not", "buf")
MAX_ATTRS = 8          # 預留的屬性槽數；library 屬性較少時，多的 preset 會被 mask
CELLDESC_MAX = 8       # 逐閘種座標下降最多試幾顆 cell
REWARD_CLIP = 20.0

ABC_ACTIONS = [
    ("abc_strash_map", "strash", "map", "unit"),
    ("abc_resyn2", "strash; resyn2", "map", "unit"),
    ("abc_resyn2_mapa", "strash; resyn2", "map -a", "unit"),
    ("abc_compress2rs", "strash; compress2rs", "map", "unit"),
    ("abc_dch", "strash; dch", "map", "unit"),
    ("abc_strash_map_nn", "strash", "map", "nn"),
    ("abc_resyn2_nn", "strash; resyn2", "map", "nn"),
    ("abc_strash_map_tc", "strash", "map", "tc"),
]
NN_TYPES = {"nand", "nor", "not", "xnor", "buf"}
TCOUNT = {"not": 2, "buf": 4, "nand": 4, "nor": 4, "and": 6, "or": 6, "xor": 8, "xnor": 8}

ACTION_NAMES = (
    [a[0] for a in ABC_ACTIONS]
    + [f"preset_min_attr{k}" for k in range(MAX_ATTRS)]
    + [f"preset_max_attr{k}" for k in range(MAX_ATTRS)]
    + [f"celldesc_{t}" for t in GATE_TYPES]
    + ["inv_to_nand", "inv_to_nor", "buffer_fo2", "buffer_fo4", "buffer_fo8", "buffer_hot16",
       "stop"]
)
HOT_NETS = 16

# ---------- v2（2026/12/06）：依 estimator 量身產生 genlib 的動作 + 新 reward ----------
ESTLIB_ACTIONS = [
    ("abc_estlib_resyn2", "strash; resyn2", "map -a"),
    ("abc_estlib_dch", "strash; dch", "map -a"),
]
ACTION_NAMES_V2 = ACTION_NAMES[:-1] + [a[0] for a in ESTLIB_ACTIONS] + ["stop"]
V2_DEFAULTS = {"c_call": 1e-3, "c_noop": 5e-3, "beta": 0.5, "gamma": 0.99}
PROBE_ACTIONS = ([f"preset_min_attr{k}" for k in range(MAX_ATTRS)]
                 + [f"preset_max_attr{k}" for k in range(MAX_ATTRS)]
                 + ["inv_to_nand", "buffer_fo2", "abc_strash_map", "abc_resyn2", "abc_strash_map_nn"])


class LogicOptEnv(gym.Env):
    """cases：[(design_path, top_index, estimator_id), ...]，reset 時隨機挑一個（或用 options 指定）。"""

    metadata = {"render_modes": []}

    def __init__(self, cases, library=flow.LIB, max_steps=20, budget=150, probe=True,
                 verify="final", seed=None, workdir=None, ep_budget=None, v2=False, v2_cfg=None,
                 cost_cache=False, shuffle_attrs=False):
        super().__init__()
        self.cost_cache = cost_cache
        self.shuffle_attrs = bool(shuffle_attrs)
        self._cache, self.cache_hits = {}, 0
        self.surrogate_samples = deque(maxlen=1600)
        self.v2 = v2
        self.cfg = dict(V2_DEFAULTS, **(v2_cfg or {}))
        self.action_names = ACTION_NAMES_V2 if v2 else ACTION_NAMES
        self._estlib_cache = {}
        self.ep_budget = ep_budget or budget
        self.cases = list(cases)
        self.library = Path(library)
        self.cells = N.load_library(self.library)
        self._base_attrs = N.numeric_attrs(self.cells)
        self.attrs = list(self._base_attrs)
        self.by_type = {t: sorted((n for n, c in self.cells.items() if c["cell_type"] == t),
                                  key=lambda n: N.cell_order_key(self.cells, n))
                        for t in GATE_TYPES}
        self._rebuild_rank()
        self.max_steps, self.budget, self.probe = max_steps, budget, probe
        self.verify, self.workdir = verify, workdir
        self.rng = np.random.default_rng(seed)

        self.action_space = spaces.Discrete(len(self.action_names))
        self.n_obs = 10 + len(GATE_TYPES) + MAX_ATTRS + len(self.action_names) + len(PROBE_ACTIONS)
        self.observation_space = spaces.Box(-REWARD_CLIP, REWARD_CLIP, (self.n_obs,), np.float32)

    def _rebuild_rank(self):
        self.rank = {}
        for k, a in enumerate(self.attrs[:MAX_ATTRS]):
            for t, ns in self.by_type.items():
                order = sorted(ns, key=lambda n: (self.cells[n][a], n))
                for i, n in enumerate(order):
                    self.rank[(k, n)] = i / max(1, len(order) - 1)

    # ---------- netlist 與 cost ----------
    def _apply_assign(self, gates, assign):
        return [g if g.cell == assign[g.typ] else N.Gate(g.typ, assign[g.typ], g.inst, g.ins, g.out)
                for g in gates]

    def _genlib(self, target="unit"):
        """只放目前指派的那顆 cell、延遲設 1：ABC 只決定閘種，cell 由 assign 決定。"""
        g = {}
        for name in self.assign.values():
            t = self.cells[name]["cell_type"]
            if target == "nn" and t not in NN_TYPES:
                continue
            area = float(TCOUNT[t]) if target == "tc" else 1.0
            g[name] = {**self.cells[name], "_one": 1.0, "_area": area}
        return G.make_genlib(g, {"area": "_area", "load": "_one", "delay": "_one",
                                 "fanout": "_zero"})

    def _cost(self, gates):
        if self.cost_cache:
            k = self._gkey(gates)
            if k in self._cache:
                self.cache_hits += 1
                return self._cache[k]
            c = self._cost_uncached(gates)
            if c is not None:
                self._cache[k] = c
            return c
        return self._cost_uncached(gates)

    def _cost_uncached(self, gates):
        if self.calls >= self.budget:
            return None
        with tempfile.NamedTemporaryFile("w", suffix=".v", delete=False, dir=self.workdir) as f:
            path = f.name
        try:
            Path(path).write_text(N.write_cell_verilog(self.nl, gates, {}, self.top, self.assign["buf"]))
            self.calls += 1
            c = flow.estimate(path, self.est, self.library)
        finally:
            Path(path).unlink(missing_ok=True)
        if c is None or not c > 0:
            raise RuntimeError(f"estimator returned non-positive cost {c}")
        self.surrogate_samples.append((Counter(g.cell for g in gates if g.cell), float(c)))
        return c

    # ---------- action ----------
    def _do(self, name, gates, assign):
        """執行一個 action，回傳 (new_gates, new_assign, cost 或 None)。"""
        assign = dict(assign)
        if name.startswith("abc_estlib_"):
            _, opt, mp = next(a for a in ESTLIB_ACTIONS if a[0] == name)
            gl = self._estlib_genlib(gates, assign)
            if gl is None:
                return gates, assign, None
            g = flow.abc_optimize(self.nl, gates, opt, mp, self.cells, gl, self.workdir)
            return self._apply_assign(g, assign), assign, None
        if name.startswith("abc_"):
            _, opt, mp, target = next(a for a in ABC_ACTIONS if a[0] == name)
            g = flow.abc_optimize(self.nl, gates, opt, mp, self.cells, self._genlib(target),
                                  self.workdir)
            return self._apply_assign(g, assign), assign, None
        if name.startswith("preset_"):
            a = self.attrs[int(name.split("attr")[1])]
            pick = max if name.startswith("preset_max") else min
            for t, ns in self.by_type.items():
                assign[t] = pick(ns, key=lambda n: (self.cells[n][a], n))
            return self._apply_assign(gates, assign), assign, None
        if name.startswith("celldesc_"):
            return self._cell_descent(gates, assign, name.split("_")[1])
        if name.startswith("inv_to_"):
            typ = name[7:]
            return T.not_to_self_gate(gates, assign[typ]), assign, None
        if name.startswith("buffer_fo"):
            return T.buffer_fanout(self.nl, gates, int(name[9:]), assign["buf"]), assign, None
        if name == "buffer_hot16":
            fo = F.fanout_map(self._cur_nl(gates))
            driven = {g.out for g in gates}
            hot = sorted((n for n in driven if fo[n] > 2), key=lambda n: (-fo[n], n))[:HOT_NETS]
            return T.buffer_fanout(self.nl, gates, 2, assign["buf"], nets=set(hot)), assign, None
        raise ValueError(name)

    def clean_gate_weights(self, assign=None):
        """回傳去極端懲罰並正規化至 ~[10, 500] 尺度的各閘種邊際成本 (weights_dict, penalized_types_set)。

        修正舊版兩大盲點：
          1. 小電路上用 m=1～2（避免 1_1 插 16 顆閘踩到 est1 +4468 或 est7 >5% not 階梯懲罰）
          2. 若某閘種（如 est7 的 not）仍觸發 >20× 中位數的階梯暴增，將其隔離為 penalized 閘種，
             不讓它把 scale 撐到 1e6 而把其餘 7 種閘全部壓平為相同常數；並將乾淨邊際成本放大至 ≥10.0，
             消除 ABC map/&nf 對極小浮點數（1e-4～1e-2）的精度截斷失準問題。
        """
        assign = dict(assign or self.assign)
        key = (str(self.design), self.top, self.est, tuple(sorted(assign.items())))
        if key not in self._estlib_cache:
            ref_gates = self._start_state[0]
            base_gates = self._apply_assign(ref_gates, assign)
            base = self._cost(base_gates)
            if base is None:
                return None, set()
            # 若套用 assign 後踩到巨額懲罰（例如含 not 時換某些 cell），自動嘗試在去 not 基底上量測
            if base > 10.0 * self._start_state[2] and any(x.typ == "not" for x in base_gates):
                alt_g = T.not_to_self_gate(base_gates, assign["nand"])
                alt_c = self._cost(alt_g)
                if alt_c is not None and alt_c < base:
                    base_gates, base = alt_g, alt_c
            nl = self._cur_nl(base_gates)
            m_use = 1 if len(base_gates) < 150 else (3 if len(base_gates) < 600 else 8)
            marg, _ = C.marginal_costs(nl, base_gates, {t: [assign[t]] for t in GATE_TYPES},
                                       self._cost, base, m=m_use)
            if len(marg) < len(GATE_TYPES):
                return None, set()
            self._estlib_cache[key] = {self.cells[n]["cell_type"]: v for n, v in marg.items()}

        raw = self._estlib_cache[key]
        pos_vals = sorted(v for v in raw.values() if v > 1e-12)
        if not pos_vals:
            return {t: 10.0 for t in GATE_TYPES}, set()
        med = pos_vals[len(pos_vals) // 2]
        clean_pos = [v for v in pos_vals if v <= 25.0 * med]
        if not clean_pos:
            clean_pos = pos_vals
        min_clean = max(min(clean_pos), 1e-9)
        max_clean = max(clean_pos)
        penalized = {t for t, v in raw.items() if v > max(25.0 * med, 5.0 * max_clean)}

        scaled = {}
        for t in GATE_TYPES:
            v = raw[t]
            if t in penalized:
                scaled[t] = None
            elif v <= 1e-12:
                scaled[t] = 5.0
            else:
                scaled[t] = 10.0 * (v / min_clean)
        # 若 not 被硬性計罰（如 est7），後續會轉成自接 nand/nor，其真實有效邊際成本約為 1.08 × min(nand, nor)
        # 設定適當微幅溢價可鼓勵免費相位吸收，同時避免 mapper 為省 1 顆反相器而複製多顆邏輯閘
        fallback_pen = 12.0 * (max_clean / min_clean)
        for t in penalized:
            if t == "not" and scaled.get("nand") and scaled.get("nor"):
                scaled[t] = 1.08 * min(scaled["nand"], scaled["nor"])
            else:
                scaled[t] = fallback_pen
        return scaled, penalized

    def _estlib_genlib(self, gates, assign, mode="est"):
        """產生依實測邊際成本加權的 ABC genlib。

        mode:
          - 'est'      : 全 8 種閘，乾淨正規化面積（~10..250），被重罰閘種賦予 20× 高成本抑制產生
          - 'est_cheap': 自動剔除邊際成本顯著過高的非必要複合閘（如過貴的 xnor 或 and），逼 ABC 合成純低成本閘覆蓋
          - 'delay_est': 面積採用實測邊際成本，同時保留 library 真實延遲／負載屬性供 ABC map / &nf 做時序面積聯合最佳化
        """
        area, penalized = self.clean_gate_weights(assign)
        if area is None:
            return None
        allow = set(GATE_TYPES)
        if mode == "est_cheap":
            base_nn = min(area["nand"], area["nor"])
            if area["and"] > 1.32 * base_nn:
                allow.discard("and")
            if area["xnor"] > 1.18 * area["xor"] or area["xnor"] > 2.1 * base_nn:
                allow.discard("xnor")
            if "not" in penalized:
                # 保留 not 並賦高權重讓 ABC 能完成技術映射，隨後由 absorb_inverters + inv_to_nand/nor 消除
                area = dict(area, **{"not": max(area["not"], 1.65 * base_nn)})

        g = {}
        for t in GATE_TYPES:
            if t not in allow:
                continue
            cname = assign[t]
            g[cname] = {**self.cells[cname], "_one": 1.0, "_zero": 0.0, "_area": float(area[t])}
        if mode == "delay_est":
            # 若原 library 有 data_2_f / data_5_f / data_1_f 則自動沿用，否則退回預設 1.0/0.0（G.make_genlib 內建 fallback）
            return G.make_genlib(g, {"area": "_area"})
        return G.make_genlib(g, {"area": "_area", "load": "_one", "delay": "_one", "fanout": "_zero"})

    def _cell_descent(self, gates, assign, typ):
        a0 = self.attrs[0] if self.attrs else None
        ns = sorted(self.by_type[typ], key=lambda n: N.cell_order_key(self.cells, n, a0))
        if len(ns) > CELLDESC_MAX:
            idx = np.linspace(0, len(ns) - 1, CELLDESC_MAX).round().astype(int)
            ns = [ns[i] for i in sorted(set(idx))]
        best = (gates, assign, self.cost)
        for cell in ns:
            if cell == assign[typ]:
                continue
            a2 = {**assign, typ: cell}
            g2 = self._apply_assign(gates, a2)
            c = self._cost(g2)
            if c is None:
                break
            if c < best[2]:
                best = (g2, a2, c)
        return best

    # ---------- 觀測 ----------
    def _obs(self):
        f = self.feat
        n = max(1, f["gates"])
        o = [
            math.log10(n) / 5,
            math.log10(1 + f["depth"]) / 3,
            math.log10(1 + f["max_fanout"]) / 2,
            f["fo_gt4"] / n, f["fo_gt8"] / n, f["notnot"] / n,
            math.log(self.cost / self.init_cost),
            math.log(self.best_cost / self.init_cost),
            self.t / self.max_steps,
            self._ep_calls() / self.ep_budget,
        ]
        o += [f[f"n_{t}"] / n for t in GATE_TYPES]
        cnt = Counter(g.typ for g in self.gates)
        for k in range(MAX_ATTRS):
            if k < len(self.attrs):
                o.append(sum(cnt[t] * self.rank[(k, self.assign[t])] for t in cnt) / n)
            else:
                o.append(0.0)
        o += list(self.action_count / self.max_steps)
        o += list(self.probe_vec)
        return np.clip(np.array(o, np.float32), -REWARD_CLIP, REWARD_CLIP)

    def action_masks(self):
        m = np.ones(len(self.action_names), bool)
        types = Counter(g.typ for g in self.gates)
        for i, name in enumerate(self.action_names):
            if name.startswith("preset_"):
                m[i] = int(name.split("attr")[1]) < len(self.attrs)
            elif name.startswith("celldesc_"):
                t = name.split("_")[1]
                m[i] = types.get(t, 0) > 0 and len(self.by_type[t]) > 1
            elif name.startswith("inv_to_"):
                m[i] = types.get("not", 0) > 0
            elif name in ("buffer_fo2", "buffer_hot16"):
                m[i] = self.feat["max_fanout"] > 2
            elif name == "buffer_fo4":
                m[i] = self.feat["max_fanout"] > 4
            elif name == "buffer_fo8":
                m[i] = self.feat["max_fanout"] > 8
        if self.t == 0:
            m[self.action_names.index("stop")] = False
        if self.v2:
            for i in self._tried.get(self._key, ()):
                m[i] = False
            if not m.any():
                m[self.action_names.index("stop")] = True
        return m

    @staticmethod
    def _gkey(gates):
        return hash(tuple((g.cell, tuple(g.ins), g.out) for g in gates))

    # ---------- Gym API ----------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        case = (options or {}).get("case") or self.cases[int(self.rng.integers(len(self.cases)))]
        est_raw = case[2]
        est_val = int(est_raw) if (isinstance(est_raw, int) or (isinstance(est_raw, str) and est_raw.strip().isdigit())) else str(Path(est_raw).resolve())
        new_case = (Path(case[0]), int(case[1]), est_val)
        if new_case != (getattr(self, "design", None), getattr(self, "top", None), getattr(self, "est", None)):
            self._cache = {}
            self.surrogate_samples.clear()
        if self.shuffle_attrs and len(self._base_attrs) > 1:
            perm = self.rng.permutation(len(self._base_attrs))
            self.attrs = [self._base_attrs[int(i)] for i in perm]
            self._rebuild_rank()
        self.design, self.top, self.est = new_case
        self.nl = N.parse_verilog(self.design.read_text(), self.cells)
        self.assign = {t: ns[0] for t, ns in self.by_type.items()}
        self.gates = self._apply_assign(self.nl.gates, self.assign)
        self.t, self.calls = 0, 0
        self.action_count = np.zeros(len(self.action_names), np.float32)
        self.cost = self.init_cost = self._cost(self.gates)
        self.best_cost, self.best_gates = self.cost, self.gates
        self._tried, self._key = {}, self._gkey(self.gates)
        preset_seen = {tuple(sorted(self.assign.items())): self.cost}

        self.probe_vec = np.zeros(len(PROBE_ACTIONS), np.float32)
        self.probe_costs = {}
        self.start_probe = "init"
        if self.probe:
            self.feat = F.extract(self._cur_nl())
            mask = self.action_masks()
            best = (self.gates, self.assign, self.cost)
            for j, name in enumerate(PROBE_ACTIONS):
                if not mask[self.action_names.index(name)]:
                    continue
                g, a, c = self._do(name, self.gates, self.assign)
                akey = tuple(sorted(a.items()))
                if self.v2 and name.startswith("preset_") and akey in preset_seen:
                    c = preset_seen[akey]
                c = c if c is not None else self._cost(g)
                if c is None:
                    break
                if name.startswith("preset_"):
                    preset_seen[akey] = c
                self.probe_costs[name] = c
                self.probe_vec[j] = np.clip(math.log(self.init_cost) - math.log(c),
                                            -REWARD_CLIP, REWARD_CLIP)
                if c < best[2]:
                    best, self.start_probe = (g, a, c), name
            self.gates, self.assign, self.cost = best
            self.best_cost, self.best_gates = self.cost, self.gates
        self.probe_calls = self.calls
        self.feat = F.extract(self._cur_nl())
        self.ep_calls0 = 0
        self._tried, self._key = {}, self._gkey(self.gates)
        self._start_state = (self.gates, self.assign, self.cost, self.feat, self._key)
        self._ep_ref = self.cost
        return self._obs(), self._info()

    def restart_episode(self):
        self.gates, self.assign, self.cost, self.feat, self._key = self._start_state
        self._tried = {}
        self.best_cost, self.best_gates = self.cost, self.gates
        self.t = 0
        self.action_count = np.zeros(len(self.action_names), np.float32)
        self.ep_calls0 = self.calls - self.probe_calls
        self._ep_ref = self.cost
        return self._obs(), self._info()

    def restart_from(self, gates, assign, cost):
        self.gates, self.assign, self.cost = gates, dict(assign), cost
        self.feat = F.extract(self._cur_nl())
        self._key, self._tried = self._gkey(gates), {}
        self.best_cost, self.best_gates = cost, gates
        self.t = 0
        self.action_count = np.zeros(len(self.action_names), np.float32)
        self.ep_calls0 = self.calls - self.probe_calls
        self._ep_ref = cost
        return self._obs(), self._info()

    def _ep_calls(self):
        return self.calls - self.ep_calls0

    def step(self, action):
        name = self.action_names[int(action)]
        self.action_count[int(action)] += 1
        self.t += 1
        if name == "stop":
            r = -self.cfg["beta"] * self._phi(self.cost) if self.v2 else 0.0
            return self._obs(), float(r), True, False, self._info(name)

        calls0 = self.calls
        if self.v2:
            self._tried.setdefault(self._key, set()).add(int(action))
        gates, assign, new_cost = self._do(name, self.gates, self.assign)
        if self.verify == "every" and not self._equivalent(gates):
            raise RuntimeError(f"action {name} broke equivalence")
        if new_cost is None:
            new_cost = self._cost(gates)
        if new_cost is None:
            r = -self.cfg["beta"] * self._phi(self.cost) if self.v2 else 0.0
            return self._obs(), float(r), True, False, self._info(name)

        reward = max(0.0, math.log(self.best_cost) - math.log(new_cost))
        done = (self.t >= self.max_steps or self.calls >= self.budget
                or self._ep_calls() >= self.ep_budget)
        if self.v2:
            cf = self.cfg
            phi_new = 0.0 if done else cf["gamma"] * self._phi(new_cost)
            reward += cf["beta"] * (phi_new - self._phi(self.cost))
            reward -= cf["c_call"] * (self.calls - calls0)
            if abs(new_cost - self.cost) <= 1e-12 * self.cost:
                reward -= cf["c_noop"]
        self.gates, self.assign, self.cost = gates, assign, new_cost
        if self.v2:
            self._key = self._gkey(gates)
        if new_cost < self.best_cost:
            self.best_cost, self.best_gates = new_cost, gates
        self.feat = F.extract(self._cur_nl())
        return self._obs(), float(np.clip(reward, -REWARD_CLIP, REWARD_CLIP)), done, False, self._info(name)

    def _phi(self, cost):
        return -math.log(cost / self._ep_ref)

    def _cur_nl(self, gates=None):
        return N.Netlist(self.nl.tops, self.nl.header, self.nl.inputs, self.nl.outputs,
                         self.gates if gates is None else gates)

    def _info(self, action_name=None):
        return {"cost": self.cost, "best_cost": self.best_cost, "init_cost": self.init_cost,
                "action": action_name, "est_calls": self.calls,
                "case": (self.design.name, self.top, self.est)}

    def _equivalent(self, gates):
        with tempfile.TemporaryDirectory(dir=self.workdir) as wd:
            return flow.write_checked(self.design, self.nl, gates, Path(wd) / "x.v",
                                      self.cells, self.top, self.workdir)

    def write_best(self, path):
        if not flow.write_checked(self.design, self.nl, self.best_gates, path,
                                  self.cells, self.top, self.workdir):
            raise RuntimeError("best netlist is not equivalent to the original")
        return self.best_cost
