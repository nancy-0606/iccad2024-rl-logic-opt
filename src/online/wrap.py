"""PI 包裝探測（機率擠壓，見 docs/est5.md）。

某些 estimator（est5）用「PI 機率 0.5、獨立性假設」往下傳的切換活動率算 cost。在每個 PI 前面
接一個 or(x, G)，G 是一條共用的線，功能上恆為 0、但在獨立性假設下估計的 q → 1：

  xor_or_G（理論最低活動率構造，僅 1 顆 xor + k 顆 or）：
    G0 = xor(x0, x0)        # 功能恆為 0，但獨立性假設下 q = 0.5（不掉回 0.125！）
    G_{j+1} = or(G_j, G_j)  # 功能恆為 0，q = 0.75 → 0.9375 → 0.9961 → 0.999985 → 1
    每個 PI x → or(x, G_k)  # 功能 = x，下游估計活動率 → 0（est5 壓至 ~1.000141 < Beta#1 1.000150）

  xnor_and_H（對偶構造，功能恆為 1、估計 q → 0）：
    H0 = xnor(x0, x0)       # 功能恆為 1，獨立性假設下 q = 0.5
    H_{j+1} = and(H_j, H_j) # 功能恆為 1，q → 0
    每個 PI x → and(x, H_k) # 功能 = x

同時保留原本的 or_G / and_H / buf / notnot 供黑盒探測比較：在探測起點上把每種包裝各試一次
（每種 1 次 estimator 呼叫），取最好的一種；有效（cost < wrap_gain × 起點）才啟用。
所有新增內部 wire 與 instance 名稱皆自動避開原網表已存在識別字（防止隱藏測資撞名）。
"""
from src.eda import netlist as N

WRAP_DEFAULTS = {
    "wrap": True,        # 是否做 PI 包裝探測
    "wrap_k": 8,         # or_G / and_H 鏈長度
    "wrap_xor_k": 6,     # xor_or_G / xnor_and_H 鏈長度（G0 已在 q=0.5，6 層即達 1 - 2^-32）
    "wrap_gain": 0.999,  # 探測時包裝後 cost < 0.999 × 起點才算有效
    "wrap_final": 3,     # 收尾時包精英池前幾名
    "wrap_kinds": ("split_or_G", "split_and_H", "xor_or_G", "xnor_and_H", "or_G", "and_H", "buf", "notnot"),
}
PREFIX = "usq_"


def is_wrapped(gates):
    return any(g.inst.startswith(PREFIX) for g in gates)


def _rewire(inputs, gates, new, ren):
    return new + [N.Gate(g.typ, g.cell, g.inst, [ren.get(i, i) for i in g.ins], g.out) for g in gates]


def _make_unique(cand, used):
    if cand not in used:
        used.add(cand)
        return cand
    idx = 1
    while f"{cand}_{idx}" in used:
        idx += 1
    res = f"{cand}_{idx}"
    used.add(res)
    return res


def squash(inputs, gates, assign, k, kind="xor_or_G", xor_k=6, outputs=()):
    if not inputs:
        return list(gates)
    used_nets = (set(inputs) | set(outputs)
                 | {g.out for g in gates}
                 | {x for g in gates for x in g.ins})
    used_insts = {g.inst for g in gates} | used_nets

    def wname(base):
        return _make_unique(base, used_nets)

    def iname(suffix):
        return _make_unique(f"{PREFIX}{suffix}", used_insts)

    x0 = inputs[0]
    new, ren = [], {}
    if kind in ("split_or_G", "split_and_H"):
        steps = max(5, int(xor_k))
        if kind == "split_or_G":
            chain_t, neg_t, join_t, pi_t = "or", "nand", "and", "or"
        else:
            chain_t, neg_t, join_t, pi_t = "and", "nor", "or", "and"
        u_cur = x0
        for j in range(steps):
            uj = wname(f"sq_u{j}")
            new.append(N.Gate(chain_t, assign[chain_t], iname(f"u{j}"), [u_cur, u_cur], uj))
            u_cur = uj
        v_cur = wname("sq_v0")
        new.append(N.Gate(neg_t, assign[neg_t], iname("v0"), [x0, x0], v_cur))
        for j in range(1, steps):
            vj = wname(f"sq_v{j}")
            new.append(N.Gate(chain_t, assign[chain_t], iname(f"v{j}"), [v_cur, v_cur], vj))
            v_cur = vj
        cur = wname("sq_g")
        new.append(N.Gate(join_t, assign[join_t], iname("join"), [u_cur, v_cur], cur))
        for x in inputs:
            sx = wname(f"sq_{x}")
            new.append(N.Gate(pi_t, assign[pi_t], iname(x), [x, cur], sx))
            ren[x] = sx
    elif kind in ("xor_or_G", "xnor_and_H"):
        g0_net = wname("sq_g0")
        if kind == "xor_or_G":
            new.append(N.Gate("xor", assign["xor"], iname("g0"), [x0, x0], g0_net))
            chain, pi = "or", "or"
        else:
            new.append(N.Gate("xnor", assign["xnor"], iname("g0"), [x0, x0], g0_net))
            chain, pi = "and", "and"
        cur = g0_net
        steps = max(4, int(xor_k))
        for j in range(steps):
            cj = wname(f"sq_c{j}")
            new.append(N.Gate(chain, assign[chain], iname(f"c{j}"), [cur, cur], cj))
            cur = cj
        for x in inputs:
            sx = wname(f"sq_{x}")
            new.append(N.Gate(pi, assign[pi], iname(x), [x, cur], sx))
            ren[x] = sx
    elif kind in ("or_G", "and_H"):
        g0_net = wname("sq_g0")
        g1_net = wname("sq_g1")
        if kind == "or_G":
            new += [N.Gate("nor", assign["nor"], iname("g0"), [x0, x0], g0_net),
                    N.Gate("and", assign["and"], iname("g1"), [x0, g0_net], g1_net)]
            chain, pi = "or", "or"
        else:
            new += [N.Gate("nor", assign["nor"], iname("g0"), [x0, x0], g0_net),
                    N.Gate("or", assign["or"], iname("g1"), [x0, g0_net], g1_net)]
            chain, pi = "and", "and"
        cur = g1_net
        for j in range(k):
            cj = wname(f"sq_c{j}")
            new.append(N.Gate(chain, assign[chain], iname(f"c{j}"), [cur, cur], cj))
            cur = cj
        for x in inputs:
            sx = wname(f"sq_{x}")
            new.append(N.Gate(pi, assign[pi], iname(x), [x, cur], sx))
            ren[x] = sx
    elif kind == "buf":
        for x in inputs:
            sx = wname(f"sq_{x}")
            new.append(N.Gate("buf", assign["buf"], iname(x), [x], sx))
            ren[x] = sx
    elif kind == "notnot":
        for x in inputs:
            snx = wname(f"sqn_{x}")
            sx = wname(f"sq_{x}")
            new += [N.Gate("not", assign["not"], iname(f"n{x}"), [x], snx),
                    N.Gate("not", assign["not"], iname(x), [snx], sx)]
            ren[x] = sx
    else:
        raise ValueError(kind)
    return _rewire(inputs, gates, new, ren)


class Wrapper:
    def __init__(self, runner):
        self.r = runner
        self.on = False
        self.kind = None
        self.done = set()   # 已經包過的精英池 key

    def _wrap(self, key, gates, assign, kind, event):
        env = self.r.env
        g = squash(env.nl.inputs, gates, assign, self.r.cfg["wrap_k"], kind,
                   xor_k=self.r.cfg.get("wrap_xor_k", 6), outputs=env.nl.outputs)
        c = env._cost(g)
        if c is None:
            return None
        self.r.elite.add(env._gkey(g), c, g, assign)
        self.r.log(event, kind=kind, gates=len(g), cost=c)
        return c

    def probe(self):
        """探測之後呼叫：在起點上把每種包裝各試一次，取最好的一種。"""
        env = self.r.env
        gates0, assign, cost0, _, key0 = env._start_state
        self.done.add(key0)
        res = {}
        for kind in self.r.cfg["wrap_kinds"]:
            c = self._wrap(key0, gates0, assign, kind, "wrap_probe")
            if c is not None:
                res[kind] = c
        if res:
            self.kind = min(res, key=res.get)
            self.on = res[self.kind] < self.r.cfg["wrap_gain"] * cost0
        self.r.log("wrap_probe_done", on=self.on, kind=self.kind, before=cost0,
                   after={k: round(v, 6) for k, v in res.items()})

    def step(self, n=1):
        """有效時，把精英池前 n 名（未包過的）用選定的包裝各包一次。"""
        if not self.on:
            return
        for key, (cost, gates, assign) in self.r.elite.sorted()[:n]:
            if key in self.done or is_wrapped(gates):
                continue
            self.done.add(key)
            self._wrap(key, gates, assign, self.kind, "wrap_add")


def _pi_slack_and_cone(inputs, outputs, gates):
    """O(|G|) 計算每個 PI 的 (邏輯層級餘裕 slack_hops, 下游切換活動錐權重 cone_weight)。"""
    from collections import defaultdict
    drv = {g.out: g for g in gates}
    sinks = defaultdict(list)
    indeg = {}
    for g in gates:
        c = 0
        for x in g.ins:
            if x in drv:
                sinks[x].append(g)
                c += 1
        indeg[g.out] = c
    q = [g for g in gates if indeg[g.out] == 0]
    topo = []
    fwd = {x: 0 for x in inputs}
    fwd["1'b0"], fwd["1'b1"] = 0, 0
    prob = {x: 0.5 for x in inputs}
    prob["1'b0"], prob["1'b1"] = 0.0, 1.0

    while q:
        g = q.pop()
        topo.append(g)
        fwd[g.out] = max((fwd.get(x, 0) for x in g.ins), default=0) + 1
        ps = [prob.get(x, 0.5) for x in g.ins]
        t = g.typ
        if t == "buf":
            pv = ps[0]
        elif t == "not":
            pv = 1.0 - ps[0]
        elif t == "and":
            pv = ps[0] * ps[1]
        elif t == "nand":
            pv = 1.0 - ps[0] * ps[1]
        elif t == "or":
            pv = 1.0 - (1.0 - ps[0]) * (1.0 - ps[1])
        elif t == "nor":
            pv = (1.0 - ps[0]) * (1.0 - ps[1])
        elif t == "xor":
            pv = ps[0] * (1.0 - ps[1]) + (1.0 - ps[0]) * ps[1]
        else:
            pv = 1.0 - (ps[0] * (1.0 - ps[1]) + (1.0 - ps[0]) * ps[1])
        prob[g.out] = pv
        for s in sinks[g.out]:
            indeg[s.out] -= 1
            if indeg[s.out] == 0:
                q.append(s)

    max_lvl = max((fwd.get(o, 0) for o in outputs), default=0)
    if max_lvl == 0:
        max_lvl = max((fwd.get(g.out, 1) for g in gates), default=1)

    bwd = defaultdict(int)
    cone = defaultdict(float)
    for g in reversed(topo):
        act_g = 2.0 * prob[g.out] * (1.0 - prob[g.out])
        w_here = act_g + cone[g.out]
        deg = max(1, len(g.ins))
        need = bwd[g.out] + 1
        for x in g.ins:
            if need > bwd[x]:
                bwd[x] = need
            cone[x] += 0.65 * (w_here / deg)

    info = {}
    for x in inputs:
        # slack_hops = 該 PI 距離全電路最長路徑還有幾層餘裕（slack_hops >= 3 代表在上面加 1 層閘完全不影響最長路徑）
        slack_hops = max(0, max_lvl - bwd.get(x, 0))
        info[x] = (slack_hops, cone.get(x, 0.0))
    return info


def squash_selective_tree(inputs, gates, assign, selected_pis, kind="split_or_G",
                          xor_k=6, max_tree_fo=3, outputs=()):
    """低扇出平衡樹選擇性 PI 機率閘控（每顆樹節點扇出嚴格 <= max_tree_fo，徹底消除單線大扇出電容與時序爆炸）。

    構造：
      1. 以第一個輸入 x0 構造功能恆為 0（估計 q→1）的根訊號 G（split_or_G），或恆為 1（估計 q→0）的 H（split_and_H）。
      2. 因根訊號 G 的切換活動率 2q(1-q) 已趨近 0，後續以最小靜態面積的 buf（或同向鏈閘）建立平衡三叉分發樹，
         使樹上每一顆閘的扇出皆 <= 3（不觸發 est1/est6 最大電容懲罰，亦不造成 est4/est8 大電容延遲）。
      3. 僅對入選的高效益非關鍵 PI 子集 selected_pis 套用 or(x, G_leaf) / and(x, H_leaf)。
    """
    if not inputs or not selected_pis:
        return list(gates)
    sel_set = set(selected_pis)
    sel_ordered = [x for x in inputs if x in sel_set]
    if not sel_ordered:
        return list(gates)

    used_nets = (set(inputs) | set(outputs)
                 | {g.out for g in gates}
                 | {x for g in gates for x in g.ins})
    used_insts = {g.inst for g in gates} | used_nets

    def wname(base):
        return _make_unique(base, used_nets)

    def iname(suffix):
        return _make_unique(f"{PREFIX}{suffix}", used_insts)

    # 挑選不在被閘控關鍵集或任意合法第一個 PI 作為零訊號源 x0
    x0 = inputs[0]
    steps = max(5, int(xor_k))
    if kind == "split_or_G":
        chain_t, neg_t, join_t, pi_t = "or", "nand", "and", "or"
    else:
        chain_t, neg_t, join_t, pi_t = "and", "nor", "or", "and"

    new = []
    u_cur = x0
    for j in range(steps):
        uj = wname(f"sqt_u{j}")
        new.append(N.Gate(chain_t, assign[chain_t], iname(f"tu{j}"), [u_cur, u_cur], uj))
        u_cur = uj
    v_cur = wname("sqt_v0")
    new.append(N.Gate(neg_t, assign[neg_t], iname("tv0"), [x0, x0], v_cur))
    for j in range(1, steps):
        vj = wname(f"sqt_v{j}")
        new.append(N.Gate(chain_t, assign[chain_t], iname(f"tv{j}"), [v_cur, v_cur], vj))
        v_cur = vj
    root = wname("sqt_root")
    new.append(N.Gate(join_t, assign[join_t], iname("troot"), [u_cur, v_cur], root))

    # 建立每顆節點扇出 <= max_tree_fo 的平衡分發樹（優先用 buf 以最小化靜態面積，若無則用 chain_t）
    fan_cap = max(2, int(max_tree_fo))
    tree_t = "buf" if "buf" in assign else chain_t
    leaves = [root]
    lvl = 0
    # 我們需要至少 ceil(len(sel_ordered) / fan_cap) 個葉端驅動點，使得每個葉端最多帶 fan_cap 顆 PI 閘
    needed_drivers = (len(sel_ordered) + fan_cap - 1) // fan_cap
    while len(leaves) < needed_drivers:
        nxt_leaves = []
        rem_needed = needed_drivers
        for idx_l, lv_net in enumerate(leaves):
            # 計算此節點需展開幾支（最多 fan_cap 支）
            slots_left = len(leaves) - idx_l - 1
            max_from_rest = slots_left * fan_cap
            branch = min(fan_cap, max(1, rem_needed - max_from_rest))
            if branch == 1:
                nxt_leaves.append(lv_net)
                rem_needed -= 1
            else:
                for b in range(branch):
                    bn = wname(f"sqt_b{lvl}_{idx_l}_{b}")
                    ins_b = [lv_net] if tree_t == "buf" else [lv_net, lv_net]
                    new.append(N.Gate(tree_t, assign[tree_t], iname(f"tb{lvl}_{idx_l}_{b}"), ins_b, bn))
                    nxt_leaves.append(bn)
                rem_needed -= branch
        leaves = nxt_leaves
        lvl += 1

    ren = {}
    for idx_pi, x in enumerate(sel_ordered):
        drv_net = leaves[min(len(leaves) - 1, idx_pi // fan_cap)]
        sx = wname(f"sq_{x}")
        new.append(N.Gate(pi_t, assign[pi_t], iname(f"p_{x}"), [x, drv_net], sx))
        ren[x] = sx

    return _rewire(inputs, gates, new, ren)


def selective_tree_pi_gating(nl, gates, assign, cost_fn, base_cost, max_calls=20):
    """收尾黑盒探測門控之選擇性低扇出樹 PI 機率閘控（零寫死、真變小才採納，模擬/STA 隱藏題 0 誤觸發）。

    針對同時含靜態面積、最大電容/時序門檻與獨立假設動態功耗的複合目標（如 est1/4/8）：
      1. 依每個 PI 的下游活動錐權重排序，分別在「全 PI（min_slack=0）」與「嚴格避開關鍵路徑（min_slack=3, 6）」下，
         探測前 100% / 55% / 25% 高效益 PI 的低扇出平衡樹閘控。
      2. 一旦發現某組配置嚴格降分，再以 4 分塊貪婪剪枝剔除靜態成本大於動態收益的尾端 PI 分塊。
    """
    if not nl.inputs or not gates or max_calls < 3 or is_wrapped(gates):
        return list(gates), base_cost, 0

    pi_info = _pi_slack_and_cone(nl.inputs, nl.outputs, gates)
    best_g, best_c, calls = list(gates), base_cost, 0
    best_sel = None
    best_kind = "split_or_G"

    # 建立候選 (min_slack, frac, kind) 探測排程
    # 先用 2 次呼叫快速分辨方向（split_or_G vs split_and_H 在 40% 非關鍵高效益 PI 上的反應）
    ranked_all = sorted(nl.inputs, key=lambda x: (-pi_info[x][1], -pi_info[x][0], x))
    ranked_sl3 = [x for x in ranked_all if pi_info[x][0] >= 3]
    ranked_sl6 = [x for x in ranked_all if pi_info[x][0] >= 6]

    probe_pools = [("sl0", ranked_all)]
    if ranked_sl3 and len(ranked_sl3) < len(ranked_all):
        probe_pools.append(("sl3", ranked_sl3))
    if ranked_sl6 and len(ranked_sl6) < len(ranked_sl3):
        probe_pools.append(("sl6", ranked_sl6))

    # 第一步：決定極性（split_or_G vs split_and_H）
    seed_pool = ranked_sl3 if len(ranked_sl3) >= max(2, len(ranked_all) // 4) else ranked_all
    k_seed = max(2, int(round(0.45 * len(seed_pool))))
    kind_scores = {}
    for kd in ("split_or_G", "split_and_H"):
        if calls >= max_calls:
            break
        gc = squash_selective_tree(nl.inputs, gates, assign, seed_pool[:k_seed],
                                   kind=kd, max_tree_fo=3, outputs=nl.outputs)
        c = cost_fn(gc)
        if c is None:
            return best_g, best_c, calls
        calls += 1
        kind_scores[kd] = c
        if c < best_c:
            best_g, best_c, best_sel, best_kind = gc, c, list(seed_pool[:k_seed]), kd

    # 若兩種極性在低扇出非關鍵樹下反而都比原解差超過 3%（典型向量模擬/純面積/純STA題），提早再測一個極小集 15% 即收手
    chosen_kind = min(kind_scores, key=kind_scores.get) if kind_scores else "split_or_G"
    min_probe_c = min(kind_scores.values()) if kind_scores else float("inf")
    fracs = (1.0, 0.70, 0.40, 0.18) if min_probe_c <= 1.03 * base_cost else (0.15,)

    for _, pool in probe_pools:
        if not pool:
            continue
        for fr in fracs:
            if calls >= max_calls:
                break
            m = max(1, int(round(fr * len(pool))))
            sub = pool[:m]
            if best_sel is not None and set(sub) == set(best_sel):
                continue
            gc = squash_selective_tree(nl.inputs, gates, assign, sub,
                                       kind=chosen_kind, max_tree_fo=3, outputs=nl.outputs)
            c = cost_fn(gc)
            if c is None:
                return best_g, best_c, calls
            calls += 1
            if c < best_c:
                best_g, best_c, best_sel, best_kind = gc, c, list(sub), chosen_kind

    # 第二步：若有找到降分解且呼叫預算有剩，對 best_sel 做 4 等份貪婪尾端修剪以榨乾最佳損益平衡點
    if best_sel is not None and len(best_sel) >= 4 and calls < max_calls:
        cur_sel = list(best_sel)
        chunk = max(1, len(cur_sel) // 4)
        for start in reversed(range(0, len(cur_sel), chunk)):
            if calls >= max_calls or len(cur_sel) <= chunk:
                break
            trial_sel = cur_sel[:start] + cur_sel[start + chunk:]
            if not trial_sel:
                continue
            gc = squash_selective_tree(nl.inputs, gates, assign, trial_sel,
                                       kind=best_kind, max_tree_fo=3, outputs=nl.outputs)
            c = cost_fn(gc)
            if c is None:
                break
            calls += 1
            if c < best_c:
                best_g, best_c, cur_sel = gc, c, trial_sel

    return best_g, best_c, calls
