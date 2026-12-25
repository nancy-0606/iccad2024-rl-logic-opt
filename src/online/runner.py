"""比賽規則下的線上流程：一個 case、單一 process、牆鐘時間上限（預設 3 小時）。

強化版四段式流程：
  phase 1       預訓練 policy 從探測與乾淨 preset 修復後的起點 rollout
  phase 2       精英池重啟 rollout + 懲罰區自動救援（如 est7 中途 ABC 動作產生 >5% not 時自動投影入池）
                + 零浪費停滯破冰（當快取重複命中率過高時，對精英池執行隨機局部結構擾動與多元重映射，消除 40 萬次空轉）
  phase 3 (80%) 五階段無損相位吸收 + 成本驅動極性最佳化 + 三階段 Coarse→Fine 4D→逐閘熱點 Sizing
  final (94%)   若 80% 後精英第 1 名有更新則執行二次 Sizing；中小電路並用剩餘尾段補做更深一輪逐閘精確微調
"""
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from src.eda import flow
from src.eda import netlist as N
from src.eda import sizing as Z
from src.eda import transforms as TR

from .structs import STRUCT_DEFAULTS
from .wrap import WRAP_DEFAULTS, Wrapper, selective_tree_pi_gating

DEFAULTS = {
    "time_limit": 10800.0,    # 秒
    "phase1": 0.10,           # phase 1 結束的時間比例
    "phase2": 0.78,           # 第一次 sizing 開始的時間比例
    "sizing1_max_frac": 0.13, # 第一次 sizing 最多佔搜尋時間的比例
    "final_sizing_at": 0.93,  # 收尾二次 sizing 觸發的時間比例
    "absorb": True,           # 是否啟用無損相位吸收、成本極性轉移與智慧反相器壓制
    "stagnation_eps": 4,      # 連續幾個 episode 高快取命中且無進展時觸發結構重映射破冰
    "elite_k": 12,
    "ucb_weight": 0.45,
    "ucb_c": 0.65,
    "p_restart_start": 0.15,
    "verify_every": 0.10,
    "reserve_min": 30.0,
    "cec_cap": 300.0,
    "log_every": 30.0,
    **dict(STRUCT_DEFAULTS, struct=False),
    **dict(WRAP_DEFAULTS, wrap=False),
}

KICK_SCRIPTS = (
    "strash; dc2; dch",
    "strash; compress2rs; dch",
    "strash; if -K 6 -a; mfs2 -e -a; strash; dch",
    "strash; &get -n; &resub -K 12 -N 3; &put; dch",
    "strash; &get -n; &deepsyn -t -T {T} -S {S}; &put",
    "strash; &get -n; &rrr -X 2 -Y 2 -R {S} -T {T}; &put",
)


def _quick_depth(gates):
    """O(|G|) 估算組合邏輯深度，供帕累托精英池保護淺層異構家族。"""
    if not gates:
        return 0
    drv = {g.out: g for g in gates}
    sinks = defaultdict(list)
    indeg = {}
    for g in gates:
        cnt = 0
        for x in g.ins:
            if x in drv:
                sinks[x].append(g)
                cnt += 1
        indeg[g.out] = cnt
    q = [g for g in gates if indeg[g.out] == 0]
    lvl = {}
    best = 1
    while q:
        g = q.pop()
        d = max((lvl.get(x, 0) for x in g.ins), default=0) + 1
        lvl[g.out] = d
        if d > best:
            best = d
        for s in sinks[g.out]:
            indeg[s.out] -= 1
            if indeg[s.out] == 0:
                q.append(s)
    return best


class Elite:
    """帕累托多樣性精英池：同時保護前 K/2 名純最低 Cost 與不同（深度分槽, 規模分槽）家族代表。"""

    def __init__(self, k):
        self.k, self.items, self.meta = k, {}, {}

    def add(self, key, cost, gates, assign):
        if key in self.items:
            if cost < self.items[key][0]:
                self.items[key] = (cost, gates, dict(assign))
            return
        depth = _quick_depth(gates)
        n_g = max(1, len(gates))
        # 以對數尺度切分深度與規模槽位，使淺層黑馬拓撲不會在未 Sizing 前被單一近親家族洗出池外
        d_bin = int(round(math.log2(max(1, depth)) * 2.0))
        s_bin = int(round(math.log2(n_g) * 2.0))
        self.items[key] = (cost, gates, dict(assign))
        self.meta[key] = (depth, n_g, (d_bin, s_bin))
        if len(self.items) > self.k:
            ranked = self.sorted()
            keep_top = max(4, self.k // 2)
            protected = {kv[0] for kv in ranked[:keep_top]}
            seen_slots = set()
            for kv in ranked:
                slot = self.meta.get(kv[0], (0, 0, None))[2]
                if slot not in seen_slots and len(protected) < self.k - 1:
                    seen_slots.add(slot)
                    protected.add(kv[0])
            evict_pool = [kv[0] for kv in ranked if kv[0] not in protected]
            worst = max(evict_pool or [kv[0] for kv in ranked], key=lambda x: self.items[x][0])
            del self.items[worst]
            self.meta.pop(worst, None)

    def sorted(self):
        return sorted(self.items.items(), key=lambda kv: kv[1][0])

    def sample(self, rng, exhausted_keys=()):
        items = self.sorted()
        w = np.array([
            (0.20 if items[i][0] in exhausted_keys else 1.0) / (i + 1)
            for i in range(len(items))
        ], dtype=np.float64)
        return items[int(rng.choice(len(items), p=w / w.sum()))]



def classify_probe_landscape(init_cost, probe_costs):
    """探測指紋情境元控制器（Probe-Fingerprint Contextual Meta-Controller，零檔名/題號讀取）。

    僅從開局黑盒實測的 probe_costs 與 init_cost 推斷未知 cost function 的幾何地形：
      1. non_monotonic_cliff：最大與最小探測值跨越 > 25x（如 est7 的 2e7 反相器上限、est1 的 +4400 階梯懲罰、
         或隱藏題的 ECO spare-cell 硬門檻）→ 強化 RL 多步跨越懸崖與 UCB 探索權重。
      2. timing_load_pareto：結構/緩衝動作（buffer_fo2, abc_resyn2, abc_strash_map）顯著優於純單一屬性換 cell，
         代表含關鍵路徑延遲、扇出電容或線負載（如 est2/3/4/6/8、隱藏 NLDM STA 202 / ADP 203）
         → 啟用雙鬆弛點 EstDelayCutMapper 並提前啟動含分流與批次微調的 Sizing。
      3. smooth_additive：地形平滑單調無劇烈懸崖 → 提高局部布林重代換與信賴域批次座標下降比例。
    """
    vals = [float(v) for v in (probe_costs or {}).values() if v is not None and math.isfinite(v) and v > 0]
    if init_cost is not None and math.isfinite(init_cost) and init_cost > 0:
        vals.append(float(init_cost))
    if len(vals) < 2:
        return "general", {}

    c_min, c_max = min(vals), max(vals)
    cliff_ratio = c_max / max(c_min, 1e-9)

    preset_vals = [float(v) for k, v in (probe_costs or {}).items()
                   if k.startswith("preset_") and v is not None and v > 0]
    struct_vals = [float(v) for k, v in (probe_costs or {}).items()
                   if (k.startswith("abc_") or k.startswith("buffer_")) and v is not None and v > 0]
    best_preset = min(preset_vals) if preset_vals else c_max
    best_struct = min(struct_vals) if struct_vals else c_max
    buf_c = (probe_costs or {}).get("buffer_fo2")

    # 若跨越 > 25 倍懸崖（或 inv_to_nand 單步救回 > 10 倍），判定為非單調硬約束地形
    inv_c = (probe_costs or {}).get("inv_to_nand")
    if cliff_ratio >= 25.0 or (inv_c and init_cost and init_cost / max(inv_c, 1e-9) >= 10.0):
        regime = "non_monotonic_cliff"
    elif (best_struct < 0.88 * best_preset) or (buf_c and init_cost and buf_c < 0.92 * min(init_cost, best_preset)):
        regime = "timing_load_pareto"
    else:
        regime = "smooth_additive"

    stats = {
        "regime": regime,
        "cliff_ratio": round(min(cliff_ratio, 1e8), 3),
        "best_preset": round(best_preset, 4),
        "best_struct": round(best_struct, 4),
    }
    return regime, stats


def _dominant_assign(gates, fallback_assign):
    """從已分桶 sizing 的 netlist 統計各閘種最常使用的真實 cell，供後續局部改寫與重映射沿用。"""
    out = dict(fallback_assign)
    by_t = {}
    for g in gates:
        if g.cell and not TR._is_protected(g):
            by_t.setdefault(g.typ, []).append(g.cell)
    for t, lst in by_t.items():
        out[t] = Counter(lst).most_common(1)[0][0]
    return out


class OnlineRunner:
    def __init__(self, env, model, out_path, log_path=None, cfg=None, seed=0):
        self.env, self.model = env, model
        self.out = Path(out_path)
        self.log_fh = open(log_path, "w") if log_path else None
        self.cfg = dict(DEFAULTS, **(cfg or {}))
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.elite = Elite(self.cfg["elite_k"])
        self.verified = None
        self.failed = set()
        self.cec_times = []
        self.slow = set()
        self.sized_keys = set()
        self.pergate_swept_keys = set()
        self.polished_keys = set()
        self.global_tried = defaultdict(set)
        self.exhausted_states = set()
        self.exhausted_gkeys = set()
        self.act_counts = None
        self.act_rate_sum = None
        self.total_real_steps = 0
        self.stagnant_streak = 0
        self.kicks = 0
        self.episodes = 0
        self.phase = "init"
        self.landscape_regime = "general"
        self.curve = []
        self.bg = None
        self.wrapper = None

    # ---------- 時間 ----------
    def now(self):
        return time.monotonic() - self.t0

    def reserve(self):
        longest = max(self.cec_times, default=0.0)
        pad = min(10.0, 0.05 * self.cfg["time_limit"])
        base_res = self.cfg["reserve_min"]
        if (getattr(self.env, "nl", None) is not None
                and len(self.env.nl.gates) > 5000
                and self.cfg["time_limit"] >= 600.0):
            target_r = 150.0 if (len(self.env.nl.gates) > 15000 and self.cfg["time_limit"] >= 1800.0) else 90.0
            base_res = max(base_res, min(target_r, 0.10 * self.cfg["time_limit"]))
        return max(base_res, 2.0 * longest + pad)

    def search_deadline(self):
        return self.cfg["time_limit"] - self.reserve()

    # ---------- 輸出 ----------
    def log(self, event, **kw):
        best = self.best_cost()
        ver = self.verified[0] if self.verified and math.isfinite(self.verified[0]) else None
        self.curve.append((round(self.now(), 1), best, ver))
        if self.log_fh:
            rec = {"t": round(self.now(), 1), "event": event, "phase": self.phase,
                   "calls": getattr(self.env, "calls", 0), "cache_hits": self.env.cache_hits,
                   "episodes": self.episodes, "best": best, "verified": ver, **kw}
            self.log_fh.write(json.dumps(rec) + "\n")
            self.log_fh.flush()

    def best_cost(self):
        s = self.elite.sorted()
        return s[0][1][0] if s else None

    def write_fallback(self, case):
        env = self.env
        nl = N.parse_verilog(Path(case[0]).read_text(), env.cells)
        assign0 = {t: ns[0] for t, ns in env.by_type.items()}
        gates = env._apply_assign(nl.gates, assign0)
        buf = flow.default_buf_cell(env.cells, gates)
        text = N.write_cell_verilog(nl, gates, {}, int(case[1]), buf)
        self.out.parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(str(self.out) + ".tmp")
        tmp.write_text(text)
        tmp.replace(self.out)
        self.verified = (math.inf, None)
        self.log("fallback_written")

    def try_verify(self, deadline, final=False):
        self._verify_pass(deadline, cap=self.cfg["cec_cap"], retry_slow=False)
        if final:
            self._verify_pass(deadline, cap=None, retry_slow=True)

    def _verify_pass(self, deadline, cap, retry_slow):
        min_t = min(5.0, 0.05 * self.cfg["time_limit"])
        for key, (cost, gates, _) in self.elite.sorted():
            if self.verified and cost >= self.verified[0]:
                return
            if key in self.failed or ((key in self.slow) != retry_slow):
                continue
            timeout = deadline - self.now()
            if cap is not None:
                timeout = min(timeout, cap)
            if timeout < min_t:
                return
            s = time.monotonic()
            ok = flow.write_checked(self.env.design, self.env.nl, gates, self.out, self.env.cells,
                                    self.env.top, self.env.workdir, timeout=max(1, int(timeout)))
            dt = time.monotonic() - s
            self.cec_times.append(dt)
            self.log("cec", cost=cost, ok=ok, seconds=round(dt, 1), retry=retry_slow)
            if ok:
                self.verified = (cost, key)
                self.slow.discard(key)
                return
            if ok is None:
                self.slow.add(key)
                continue
            self.failed.add(key)

    # ---------- 搜尋 ----------
    def record(self):
        env = self.env
        self.elite.add(env._key, env.cost, env.gates, env.assign)
        # 懲罰區自動投影救援：若某步 ABC 動作在 est7 類估計器踩到 >50× 懲罰（因含 >5% not），立即投影無 not 版本入精英池
        best_c = self.best_cost()
        if (self.cfg.get("absorb", True) and best_c is not None and env.cost > 50.0 * best_c
                and "nand" in env.assign and any(g.typ == "not" and not TR._is_protected(g) for g in env.gates)):
            g_proj = TR.not_to_self_gate(TR.absorb_inverters(env.nl, env.gates, env.assign), env.assign["nand"])
            kp = env._gkey(g_proj)
            if kp not in self.elite.items:
                cp = env._cost(g_proj)
                if cp is not None:
                    self.elite.add(kp, cp, g_proj, env.assign)

    def _state_key(self):
        env = self.env
        return (env._key, tuple(sorted(env.assign.items())))

    def _tabu_action_masks(self):
        """跨 episode 記憶每個 (netlist, assign) 已嘗試過的確定性動作，徹底消滅重複撞快取空轉。"""
        env = self.env
        mask = np.array(env.action_masks(), dtype=bool).copy()
        stop_idx = len(mask) - 1
        skey = self._state_key()
        tried = self.global_tried.get(skey)
        if tried:
            for a in tried:
                if 0 <= a < stop_idx:
                    mask[a] = False
        non_stop_any = bool(mask[:stop_idx].any()) if stop_idx > 0 else bool(mask.any())
        if not non_stop_any:
            self.exhausted_states.add(skey)
            self.exhausted_gkeys.add(env._key)
            mask[:] = False
            mask[stop_idx] = True
        return mask, skey

    def _select_action(self, obs, mask):
        """預訓練 MaskablePPO 分佈 + 線上實測 UCB 每秒降幅殘差修正（無梯度崩潰、自適應未知隱藏函數）。"""
        n_act = len(mask)
        if self.act_counts is None:
            self.act_counts = np.zeros(n_act, dtype=np.float64)
            self.act_rate_sum = np.zeros(n_act, dtype=np.float64)
        valid_idx = np.flatnonzero(mask)
        if len(valid_idx) == 1:
            return int(valid_idx[0])

        ucb_w = float(self.cfg.get("ucb_weight", 0.45))
        if ucb_w > 0.0 and self.total_real_steps >= 12 and hasattr(self.model, "policy"):
            try:
                import torch
                with torch.no_grad():
                    obs_t, _ = self.model.policy.obs_to_tensor(obs)
                    dist = self.model.policy.get_distribution(obs_t, action_masks=mask)
                    probs = dist.distribution.probs.detach().cpu().numpy().reshape(-1)
                log_p = np.log(np.maximum(probs[valid_idx], 1e-8))
                cnt = self.act_counts[valid_idx]
                mean_rate = self.act_rate_sum[valid_idx] / np.maximum(cnt, 1.0)
                bonus = float(self.cfg.get("ucb_c", 0.65)) * np.sqrt(
                    math.log(self.total_real_steps + 2.0) / (cnt + 1.0)
                )
                u = mean_rate + bonus
                u_std = float(np.std(u))
                u_norm = (u - float(np.mean(u))) / (u_std + 1e-6) if u_std > 1e-8 else np.zeros_like(u)
                logits = log_p + ucb_w * np.clip(u_norm, -2.0, 2.0)
                logits -= float(np.max(logits))
                w = np.exp(logits)
                w_sum = float(w.sum())
                if w_sum > 0 and math.isfinite(w_sum):
                    return int(self.rng.choice(valid_idx, p=w / w_sum))
            except Exception:  # noqa: BLE001
                pass

        action, _ = self.model.predict(obs, action_masks=mask, deterministic=False)
        a_int = int(action)
        if not mask[a_int]:
            a_int = int(self.rng.choice(valid_idx))
        return a_int

    def start_episode(self, from_elite):
        env = self.env
        if from_elite and self.elite.items and self.rng.random() >= self.cfg["p_restart_start"]:
            _, (cost, gates, assign) = self.elite.sample(self.rng, exhausted_keys=self.exhausted_gkeys)
            asg = _dominant_assign(gates, assign)
            obs, _ = env.restart_from(gates, asg, cost)
        else:
            obs, _ = env.restart_episode()
        self.episodes += 1
        return obs

    def rollout(self, deadline, from_elite):
        env = self.env
        calls0, hits0, best0 = env.calls, env.cache_hits, self.best_cost()
        obs = self.start_episode(from_elite)
        done = False
        steps_ep = 0
        while not done and self.now() < deadline:
            mask, skey = self._tabu_action_masks()
            act = self._select_action(obs, mask)
            stop_idx = len(mask) - 1
            if act != stop_idx:
                self.global_tried[skey].add(act)
            c_before = env.cost
            calls_b = env.calls
            t_b = time.monotonic()
            obs, r, done, _, info = env.step(act)
            dt = max(0.015, time.monotonic() - t_b)
            steps_ep += 1
            if info["action"] != "stop":
                self.record()
                # 僅以真實新呼叫（非快取）更新線上 UCB 每秒對數降幅統計
                if env.calls > calls_b and self.act_counts is not None:
                    self.total_real_steps += 1
                    self.act_counts[act] += 1.0
                    if c_before and env.cost and env.cost < c_before and c_before < 50.0 * (best0 or c_before):
                        rate = min(5.0, (math.log(c_before) - math.log(env.cost)) / dt)
                        self.act_rate_sum[act] += rate
        dc, dh = env.calls - calls0, env.cache_hits - hits0
        best1 = self.best_cost()
        if best0 is not None and (best1 is None or best1 >= best0 - 1e-12) and (dh > 2 * max(1, dc) or steps_ep <= 2):
            self.stagnant_streak += 1
        else:
            self.stagnant_streak = 0

    def elite_kick(self, deadline):
        """當 PPO rollout 陷入高快取命中空轉時，從精英池抽樣做一次輕量隨機結構擾動與多元重映射破冰。"""
        if not self.elite.items or self.now() >= deadline - 8.0:
            return
        from . import structs as S
        env = self.env
        _, (_, gates, assign) = self.elite.sample(self.rng)
        if TR.is_wrapped(gates) if hasattr(TR, "is_wrapped") else any(TR._is_protected(g) for g in gates):
            return
        asg = _dominant_assign(gates, assign)
        self.kicks += 1
        n_g = len(gates)
        # 大電路只用快速確定性重組，中小電路可用短秒數隨機 &deepsyn -t / &rrr 跳出盆地
        pool = KICK_SCRIPTS if n_g <= 3200 else KICK_SCRIPTS[:4]
        sc_tpl = pool[self.kicks % len(pool)]
        rem = max(4, int(min(12 if n_g <= 400 else 20, deadline - self.now() - 4)))
        s_seed = (19 * self.kicks + 31 * self.seed) % 127 + 1
        opt = sc_tpl.format(T=rem, S=s_seed)
        blif0 = N.to_blif(N.Netlist(env.nl.tops, env.nl.header, env.nl.inputs, env.nl.outputs, gates))
        r = S._aig(env, blif0, opt, timeout=rem + 25)
        if r is None:
            return
        seen = getattr(self, "struct_seen", set())
        self.struct_seen = seen
        allow_cm = (r[1] <= 2200) and (deadline - self.now() > 15.0)
        S.add_structure(self, r[0], asg, f"kick{self.kicks}", seen, event="elite_kick",
                        timeout=max(5, int(deadline - self.now())), allow_cutmap=allow_cm)

    def phase2(self, deadline):
        self.rollout(deadline, from_elite=True)
        if self.stagnant_streak >= self.cfg.get("stagnation_eps", 4) and self.now() < deadline - 10.0:
            self.stagnant_streak = 0
            self.elite_kick(deadline)

    def polish_top(self, deadline, top_n=2):
        """對精英池前 top_n 名做五階段相位吸收、成本極性轉移與 nand/nor 自接變體測試。"""
        if not self.cfg.get("absorb", True) or not self.elite.items:
            return
        from . import structs as S
        env = self.env
        for key, (cost, gates, assign) in self.elite.sorted()[:top_n]:
            if self.now() >= deadline:
                return
            if key in self.polished_keys:
                continue
            self.polished_keys.add(key)
            asg = _dominant_assign(gates, assign)
            weights, penalized = env.clean_gate_weights(asg) if hasattr(env, 'clean_gate_weights') else (None, set())
            cands = S.polish_variants(env, gates, asg, "polish", use_absorb=True,
                                      weights=weights, penalized=penalized)[1:]
            for tag, gg in cands:
                if self.now() >= deadline:
                    return
                k2 = env._gkey(gg)
                self.polished_keys.add(k2)
                if k2 == key or k2 in self.elite.items:
                    continue
                c2 = env._cost(gg)
                if c2 is None:
                    return
                self.elite.add(k2, c2, gg, asg)
                if c2 < cost:
                    self.log("polish_improved", kind=tag, before=cost, after=c2,
                             gates_before=len(gates), gates_after=len(gg))

    def maintenance(self):
        if self.bg is not None:
            self.bg.poll()
        if self.now() >= self.next_verify:
            if self.cfg.get("absorb", True):
                self.polish_top(self.search_deadline(), top_n=1)
            if self.wrapper is not None:
                self.wrapper.step(1)
            self.try_verify(self.search_deadline())
            self.next_verify = self.now() + self.cfg["verify_every"] * self.cfg["time_limit"]
        if self.now() >= self.next_log:
            self.log("tick")
            self.next_log = self.now() + self.cfg["log_every"]

    def sizing(self, deadline, event="sizing_done", deep_pergate=False):
        """帕累托淺層黑馬預篩 + 線上 Ridge 代理引導 + 時間校準預算之三階段 Sizing。"""
        if not self.elite.items or self.now() >= deadline:
            return
        self.polish_top(deadline, top_n=2)
        if self.now() >= deadline:
            return
        env = self.env
        attr0 = env.attrs[0] if env.attrs else None
        surrogate_w = Z.fit_ridge_surrogate(getattr(env, "surrogate_samples", ()), env.cells)

        def cost_fn(g):
            if self.now() >= deadline:
                return None
            return env._cost(g)

        def rem_call_budget():
            rem_t = max(0.5, deadline - self.now())
            avg_sec = max(0.002, self.now() / max(1, env.calls))
            return max(60, int(0.94 * rem_t / avg_sec))

        # 帕累托淺層黑馬預篩：若有未 Sizing 且邏輯深度明顯較淺（< 0.90x）的異構家族，先花少量呼叫做 Stage-1 粗掃比武
        ranked = self.elite.sorted()
        top_key, (top_cost, top_gates, _) = ranked[0]
        top_depth = self.elite.meta.get(top_key, (_quick_depth(top_gates), 0, None))[0]
        if len(ranked) >= 2 and rem_call_budget() >= 260:
            for a_key, (a_cost, a_gates, a_asg) in ranked[1:5]:
                if a_key in self.sized_keys or a_cost > 1.25 * top_cost:
                    continue
                a_depth = self.elite.meta.get(a_key, (_quick_depth(a_gates), 0, None))[0]
                if a_depth < 0.90 * top_depth:
                    ga, ca, ka = Z.bucket_sizing(
                        env.nl, a_gates, env.cells, env.by_type, attr0, cost_fn, a_cost,
                        max_calls=55, cands=8, rounds=1, allow_per_gate=False,
                        surrogate_weights=surrogate_w, allow_clone=True,
                    )
                    if ca < a_cost:
                        self.elite.add(env._gkey(ga), ca, ga, _dominant_assign(ga, a_asg))
                    self.log("pareto_shallow_precheck", depth_top=top_depth, depth_alt=a_depth,
                             before=a_cost, after=ca, calls=ka)
                    break

        key, (cost, gates, assign) = self.elite.sorted()[0]
        asg = _dominant_assign(gates, assign)
        budget_calls = rem_call_budget()

        if key in self.sized_keys:
            if deep_pergate and key not in self.pergate_swept_keys and len(gates) <= 2200:
                self.pergate_swept_keys.add(key)
                g2, c2, k = Z.per_gate_sizing(
                    env.nl, gates, env.cells, env.by_type, attr0,
                    cost_fn, cost, max_calls=min(2500, budget_calls),
                    max_gates=min(len(gates), 1500), surrogate_weights=surrogate_w,
                )
                if c2 < cost:
                    k2 = env._gkey(g2)
                    self.sized_keys.add(k2)
                    self.pergate_swept_keys.add(k2)
                    self.elite.add(k2, c2, g2, _dominant_assign(g2, asg))
                self.log(f"{event}_deep_pergate", before=cost, after=c2, calls=k)
                return
            self.log(f"{event}_skip", cost=cost)
            return

        g2, c2, k = Z.bucket_sizing(
            env.nl, gates, env.cells, env.by_type, attr0, cost_fn, cost,
            max_calls=budget_calls, allow_per_gate=True, surrogate_weights=surrogate_w,
            allow_clone=True,
        )
        self.sized_keys.add(key)
        if len(gates) <= 220:
            self.pergate_swept_keys.add(key)
        if c2 < cost:
            k2 = env._gkey(g2)
            self.sized_keys.add(k2)
            if len(g2) <= 220:
                self.pergate_swept_keys.add(k2)
            self.elite.add(k2, c2, g2, _dominant_assign(g2, asg))
        self.log(event, before=cost, after=c2, calls=k, surrogate=bool(surrogate_w), budget_calls=budget_calls)

    # ---------- 主流程 ----------
    def setup(self):
        """探測完、開始搜尋前呼叫一次（子類別用來初始化）。"""

    def run(self, case):
        try:
            return self._run_body(case)
        finally:
            if self.bg is not None:
                self.bg.stop()
            if self.log_fh:
                self.log_fh.close()
                self.log_fh = None

    def _run_body(self, case):
        self.t0 = time.monotonic()
        T = self.cfg["time_limit"]
        env = self.env
        self.write_fallback(case)
        self.phase = "probe"
        env.reset(options={"case": case})
        self.verified = (env.init_cost, None)
        self.t_probe = self.now()
        self.record()
        self.landscape_regime, meta_stats = classify_probe_landscape(
            env.init_cost, getattr(env, "probe_costs", None)
        )
        if self.landscape_regime == "non_monotonic_cliff":
            self.cfg["ucb_weight"] = max(float(self.cfg.get("ucb_weight", 0.45)), 0.60)
            self.cfg["stagnation_eps"] = 3
        elif self.landscape_regime == "timing_load_pareto":
            self.cfg["phase2"] = min(float(self.cfg.get("phase2", 0.78)), 0.74)
            self.cfg["sizing1_max_frac"] = max(float(self.cfg.get("sizing1_max_frac", 0.13)), 0.16)
        elif self.landscape_regime == "smooth_additive":
            self.cfg["phase2"] = min(float(self.cfg.get("phase2", 0.78)), 0.75)
            self.cfg["sizing1_max_frac"] = max(float(self.cfg.get("sizing1_max_frac", 0.13)), 0.16)
        self.log("probe_done", start_probe=env.start_probe, **meta_stats)
        if self.cfg["wrap"]:
            self.wrapper = Wrapper(self)
            self.wrapper.probe()
        if self.cfg["struct"]:
            from .structs import explore
            self.phase = "struct"
            n = explore(self)
            self.log("struct_done", candidates=n, start_probe=env.start_probe)
            # 若 explore 升級了起點 assign（例如 est7 換上低漏電 cell），且先前包裝探測曾因舊 cell 失準，補測最佳包裝一次
            if self.wrapper is not None and not self.wrapper.on:
                self.wrapper.probe()
            if self.cfg["bg_workers"] > 0:
                from .structs import BgStruct
                self.bg = BgStruct(self)
        self.next_verify = min(60.0, self.cfg["verify_every"] * T)
        self.next_log = self.cfg["log_every"]
        self.setup()
        sized1 = False
        sized2 = False
        p1 = self.cfg["phase1"]
        p2 = self.cfg["phase2"]
        pf = max(p2 + 0.02, self.cfg.get("final_sizing_at", 0.93))
        while self.now() < self.search_deadline():
            t, S = self.now(), self.search_deadline()
            if t < p1 * S:
                self.phase = "rollout_start"
                self.rollout(min(S, p1 * S), from_elite=False)
            elif t < p2 * S:
                self.phase = "phase2"
                self.phase2(min(S, p2 * S))
            elif not sized1:
                self.phase = "sizing"
                cap1 = min(S, t + self.cfg.get("sizing1_max_frac", 0.13) * S)
                self.sizing(cap1, event="sizing_done", deep_pergate=False)
                self.try_verify(self.search_deadline())
                sized1 = True
            elif t < pf * S:
                self.phase = "phase2"
                self.phase2(min(S, pf * S))
            elif not sized2:
                if self.bg is not None:
                    self.bg.poll()
                self.phase = "final_sizing"
                self.sizing(S, event="final_sizing_done", deep_pergate=True)
                sized2 = True
            else:
                self.phase = "phase2"
                self.phase2(S)
            self.maintenance()
        try:
            if self.bg is not None:
                self.bg.stop()
            final_buf = min(5.0, 0.05 * T)
            self.phase = "final"
            self.polish_top(T - final_buf, top_n=2)
            if self.wrapper is not None:
                self.wrapper.step(self.cfg["wrap_final"])
                if self.wrapper.on and (T - 2.0 * final_buf) - self.now() > max(3.0, 0.02 * T):
                    self.sizing(min(self.search_deadline(), T - 2.0 * final_buf), event="wrapped_sizing_done")
                elif (not self.wrapper.on and self.elite.items
                      and (T - 2.0 * final_buf) - self.now() > max(6.0, 0.015 * T)):
                    # 對未啟用全 PI 包裝的複合目標（如 est1/4/8），以黑盒探測低扇出平衡樹選擇性非關鍵 PI 機率閘控
                    _, (c_top, g_top, asg_top) = self.elite.sorted()[0]
                    asg_dom = _dominant_assign(g_top, asg_top)
                    gate_deadline = T - max(final_buf, self.reserve() * 0.75)

                    def gate_cost_fn(gs):
                        if self.now() >= gate_deadline:
                            return None
                        return env._cost(gs)

                    g_sel, c_sel, k_sel = selective_tree_pi_gating(
                        env.nl, g_top, asg_dom, gate_cost_fn, c_top, max_calls=18,
                    )
                    if c_sel < c_top:
                        self.elite.add(env._gkey(g_sel), c_sel, g_sel, asg_dom)
                    self.log("selective_tree_pi_gating", before=c_top, after=c_sel,
                             improved=(c_sel < c_top), calls=k_sel)
            self.try_verify(T - min(2.0, 0.02 * T), final=True)
            self.log("end")
        finally:
            if self.bg is not None:
                self.bg.stop()
            if self.log_fh:
                self.log_fh.close()
                self.log_fh = None
        return {"best": self.best_cost(), "verified": self.verified[0] if self.verified else None,
                "calls": env.calls, "cache_hits": env.cache_hits, "episodes": self.episodes,
                "seconds": round(self.now(), 1), "init_cost": env.init_cost,
                "probe_best": env._start_state[2], "start_probe": env.start_probe,
                "curve": self.curve}
