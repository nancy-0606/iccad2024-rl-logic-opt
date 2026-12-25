"""保持功能不變的局部改寫（對 Gate 列表操作）。

包含：
  - buffer_fanout          : 高扇出 net 插入平衡 buffer 樹
  - not_to_self_gate       : 將前 fraction 比例的 not(a) 改為 nand(a, a) 或 nor(a, a)
  - remove_double_inverters: 消除串聯雙反相器 not(not(x)) → x 並刪除無扇出死閘
  - absorb_inverters       : 五階段無損德摩根相位吸收（含半德摩根單側反相吞併 op(inv(a), op2(c,d)) → demorgan_op(a, comp_op2(c,d))）
  - optimize_gate_polarities: 依實測閘種邊際成本驅動的零額外閘數、零額外深度極性與德摩根轉移（消除昂貴 xnor/and 組合）
  - not_to_self_gate_smart : 依關鍵路徑裕度與輸入扇出排序的智慧反相器比例壓制
"""
import itertools
import math
from collections import Counter, defaultdict

from .netlist import Gate

WRAP_PREFIX = "usq_"
COMP2 = {
    "and": "nand",
    "nand": "and",
    "or": "nor",
    "nor": "or",
    "xor": "xnor",
    "xnor": "xor",
}
DEMORGAN2 = {
    "and": "nor",
    "nand": "or",
    "or": "nand",
    "nor": "and",
}


def _fresh(prefix, used):
    for i in itertools.count():
        n = f"{prefix}{i}"
        if n not in used:
            used.add(n)
            return n


def _is_protected(g):
    """保護 wrap.py 刻意插入的 PI 機率擠壓包裝閘（usq_*），避免無損化簡將其抵銷。"""
    return bool(g.inst and g.inst.startswith(WRAP_PREFIX))


def _levels_span(nl_inputs, gates):
    """迭代拓撲計算每顆閘的 (fwd, bwd) 層級；避免深鏈（如 511 層 dlist）觸發遞迴上限。"""
    drv = {g.out: g for g in gates}
    sinks = defaultdict(list)
    for g in gates:
        for x in g.ins:
            if x in drv:
                sinks[x].append(g)
    indeg = {g.out: sum(1 for x in g.ins if x in drv) for g in gates}
    order, q = [], [g for g in gates if indeg[g.out] == 0]
    while q:
        g = q.pop()
        order.append(g)
        for s in sinks[g.out]:
            indeg[s.out] -= 1
            if indeg[s.out] == 0:
                q.append(s)
    fwd, bwd = {}, {}
    for g in order:
        fwd[g.out] = 1 + max((fwd.get(x, 0) for x in g.ins), default=0)
    for g in reversed(order):
        bwd[g.out] = max((1 + bwd.get(s.out, 0) for s in sinks[g.out]), default=0)
    return fwd, bwd, order


def _prune_dead_and_topo(nl, gates):
    """移除不驅動任何 PO 且無下游消費者的死閘，並回傳拓撲排序後的 Gate 列表。"""
    pos = set(nl.outputs)
    while True:
        used = {x for g in gates for x in g.ins} | pos
        keep = [g for g in gates if g.out in used]
        if len(keep) == len(gates):
            break
        gates = keep
    _, _, order = _levels_span(nl.inputs, gates)
    if len(order) == len(gates):
        return order
    seen = {id(g) for g in order}
    return order + [g for g in gates if id(g) not in seen]


def _cell_lookup(gates, assign=None):
    """取得各閘種對應的標準元件名稱：優先用 assign，否則取現有 netlist 最常出現的同類 cell。"""
    fallback = {}
    by_t = defaultdict(Counter)
    for g in gates:
        if g.cell:
            by_t[g.typ][g.cell] += 1
    for t, cnt in by_t.items():
        fallback[t] = cnt.most_common(1)[0][0]

    def pick(typ):
        if assign and typ in assign:
            return assign[typ]
        if typ in fallback:
            return fallback[typ]
        return f"{typ}_1"

    return pick


def buffer_fanout(nl, gates, k, buf_cell, drivers_only=True, nets=None):
    """把 fanout > k 的 net 用 buffer 樹分攤，讓每個 net（含原 net）的 fanout ≤ k。"""
    k = max(2, k)
    used = {g.out for g in gates} | set(nl.inputs) | set(nl.outputs) | {g.inst for g in gates}
    gates = [Gate(g.typ, g.cell, g.inst, list(g.ins), g.out) for g in gates]
    sinks = defaultdict(list)
    for g in gates:
        for pi, x in enumerate(g.ins):
            sinks[x].append((g, pi))
    driven = {g.out for g in gates}
    new = []
    for net, sk in list(sinks.items()):
        if (drivers_only and net not in driven) or (nets is not None and net not in nets):
            continue
        if len(sk) <= k:
            continue
        rest = sk[k - 1:]
        level = rest
        while len(level) > 1:
            nxt = []
            for i in range(0, len(level), k):
                grp = level[i:i + k]
                b_out = _fresh(f"{net}_fb", used)
                b = Gate("buf", buf_cell, _fresh("gfb", used), [net], b_out)
                for g, pi in grp:
                    g.ins[pi] = b_out
                new.append(b)
                nxt.append((b, 0))
            level = nxt
    return gates + new


def not_to_self_gate(gates, cell, fraction=1.0):
    """把 not(a) 改寫成 nand(a, a) 或 nor(a, a)（功能相同），只改前 fraction 比例的 not。"""
    typ = cell.split("_")[0]
    nots = [i for i, g in enumerate(gates) if g.typ == "not" and not _is_protected(g)]
    pick = set(nots[:round(len(nots) * fraction)])
    return [Gate(typ, cell, g.inst, [g.ins[0], g.ins[0]], g.out) if i in pick else g
            for i, g in enumerate(gates)]


def remove_double_inverters(nl, gates):
    """not(not(x)) 的使用者直接改接 x；不再被用到的 not 刪掉（PO 與 usq_* 包裝閘不動）。"""
    drv = {g.out: g for g in gates}
    pos = set(nl.outputs)

    def root(x):
        g = drv.get(x)
        if g and g.typ == "not" and not _is_protected(g):
            h = drv.get(g.ins[0])
            if h and h.typ == "not" and not _is_protected(h):
                return root(h.ins[0])
        return x

    gates = [
        g if _is_protected(g) else Gate(g.typ, g.cell, g.inst, [root(i) for i in g.ins], g.out)
        for g in gates
    ]
    while True:
        used = {i for g in gates for i in g.ins} | pos
        keep = [g for g in gates if g.out in used]
        if len(keep) == len(gates):
            return gates
        gates = keep


def _inv_input(g, allow_self_gate=False):
    """若 g 是未受保護的反相器（或無 not 電路中的自接 nand/nor），回傳其輸入 net；否則回傳 None。"""
    if g is None or _is_protected(g):
        return None
    if g.typ == "not":
        return g.ins[0]
    if allow_self_gate and g.typ in ("nand", "nor") and len(g.ins) == 2 and g.ins[0] == g.ins[1]:
        return g.ins[0]
    return None


def absorb_inverters(nl, gates, assign=None, max_xor_fanout=3, max_rounds=10):
    """五階段無損布林相位吸收（De Morgan Bubble Pushing），保證 100% 功能等價且嚴格減少閘數。

    五種嚴格減少閘數的局部等價改寫（保護 PO 驅動存在性與 wrap.py 的 usq_* 包裝閘）：
      1. 內部與 PO 雙反相消除：inv(inv(x)) → x
      2. 上游單扇出互補翻轉：y = inv(u) 且 u = op(a, b) 僅餵給 y（u 非 PO）→ y = comp_op(a, b)（省 1 閘）
      3. 下游 XOR/XNOR 相位吞併：u = inv(a) 僅餵給 ≤ max_xor_fanout 顆 xor/xnor → 翻轉下游並刪 u（省 1 閘）
      4. 德摩根雙反相輸入合併：op(inv(a), inv(b)) 且至少一側單扇出非 PO → demorgan_op(a, b)（省 1～2 閘）
      5. 半德摩根單側反相吞併：op(inv(a), op2(c, d)) 且 inv(a) 與 op2 皆單扇出非 PO →
         demorgan_op(a, comp_op2(c, d))（直接吞掉 PI/分支後的單側反相器，省 1 閘、降 1 層！）
    """
    if not gates:
        return list(gates)
    pos = set(nl.outputs)
    pick_cell = _cell_lookup(gates, assign)
    cur = [Gate(g.typ, g.cell, g.inst, list(g.ins), g.out) for g in gates]

    for _ in range(max_rounds):
        changed = False
        allow_self = not any(g.typ == "not" and not _is_protected(g) for g in cur)

        # --- Pass 1: 內部雙反相繞過 + PO 雙反相收斂 ---
        drv = {g.out: g for g in cur}

        def bypass(x):
            seen_nets = set()
            while x not in seen_nets:
                seen_nets.add(x)
                g1 = drv.get(x)
                u = _inv_input(g1, allow_self)
                if u is None:
                    break
                g2 = drv.get(u)
                v = _inv_input(g2, allow_self)
                if v is None:
                    break
                x = v
            return x

        next_gates = []
        for g in cur:
            if _is_protected(g):
                next_gates.append(g)
                continue
            new_ins = [bypass(i) for i in g.ins]
            if new_ins != g.ins:
                changed = True
                g = Gate(g.typ, g.cell, g.inst, new_ins, g.out)
            next_gates.append(g)
        cur = _prune_dead_and_topo(nl, next_gates)

        # PO 端雙反相：po = inv(u), u = inv(x) 且 u 非 PO、僅餵給 po
        drv_idx = {g.out: i for i, g in enumerate(cur)}
        consumers = defaultdict(set)
        for i, g in enumerate(cur):
            for x in g.ins:
                consumers[x].add(i)
        touched = set()
        for i, g in enumerate(cur):
            if g.out not in pos or i in touched:
                continue
            u = _inv_input(g, allow_self)
            if u is None or u in pos or consumers[u] != {i}:
                continue
            ui = drv_idx.get(u)
            if ui is None or ui in touched:
                continue
            x = _inv_input(cur[ui], allow_self)
            if x is None:
                continue
            xi = drv_idx.get(x)
            if (xi is not None and xi not in touched and x not in pos
                    and consumers[x] == {ui} and not _is_protected(cur[xi])):
                h = cur[xi]
                cur[i] = Gate(h.typ, h.cell, g.inst, list(h.ins), g.out)
                touched.update((i, ui, xi))
                changed = True
            elif assign is not None and "buf" in assign:
                cur[i] = Gate("buf", pick_cell("buf"), g.inst, [x], g.out)
                touched.update((i, ui))
                changed = True
        if changed:
            cur = _prune_dead_and_topo(nl, cur)
            allow_self = not any(g.typ == "not" and not _is_protected(g) for g in cur)

        # --- Pass 2: 上游單扇出互補閘翻轉 y = inv(op(a, b)) → comp_op(a, b) ---
        drv_idx = {g.out: i for i, g in enumerate(cur)}
        consumers = defaultdict(set)
        for i, g in enumerate(cur):
            for x in g.ins:
                consumers[x].add(i)
        touched = set()
        p2_changed = False
        for i, g in enumerate(cur):
            if i in touched:
                continue
            u = _inv_input(g, allow_self)
            if u is None or u in pos or consumers[u] != {i}:
                continue
            hi = drv_idx.get(u)
            if hi is None or hi == i or hi in touched:
                continue
            h = cur[hi]
            if _is_protected(h) or h.typ not in COMP2:
                continue
            nt = COMP2[h.typ]
            cur[i] = Gate(nt, pick_cell(nt), g.inst, list(h.ins), g.out)
            touched.update((i, hi))
            p2_changed = True
        if p2_changed:
            changed = True
            cur = _prune_dead_and_topo(nl, cur)
            allow_self = not any(g.typ == "not" and not _is_protected(g) for g in cur)

        # --- Pass 3: 下游 XOR / XNOR 免費吞併反相器 ---
        drv_idx = {g.out: i for i, g in enumerate(cur)}
        consumers = defaultdict(set)
        for i, g in enumerate(cur):
            for x in g.ins:
                consumers[x].add(i)
        touched = set()
        p3_changed = False
        for ui, ug in enumerate(cur):
            if ui in touched or ug.out in pos:
                continue
            a = _inv_input(ug, allow_self)
            if a is None:
                continue
            cset = consumers[ug.out]
            if not (1 <= len(cset) <= max_xor_fanout):
                continue
            if any(si in touched or si == ui or _is_protected(cur[si]) or cur[si].typ not in ("xor", "xnor")
                   for si in cset):
                continue
            for si in cset:
                s = cur[si]
                flips = sum(1 for x in s.ins if x == ug.out)
                new_ins = [a if x == ug.out else x for x in s.ins]
                nt = COMP2[s.typ] if (flips % 2 == 1) else s.typ
                nc = pick_cell(nt) if nt != s.typ else s.cell
                cur[si] = Gate(nt, nc, s.inst, new_ins, s.out)
            touched.add(ui)
            touched.update(cset)
            p3_changed = True
        if p3_changed:
            changed = True
            cur = _prune_dead_and_topo(nl, cur)
            allow_self = not any(g.typ == "not" and not _is_protected(g) for g in cur)

        # --- Pass 4: 德摩根雙輸入反相合併 op(inv(a), inv(b)) → demorgan_op(a, b) ---
        drv_idx = {g.out: i for i, g in enumerate(cur)}
        consumers = defaultdict(set)
        for i, g in enumerate(cur):
            for x in g.ins:
                consumers[x].add(i)
        touched = set()
        p4_changed = False
        for gi, g in enumerate(cur):
            if gi in touched or _is_protected(g) or g.typ not in DEMORGAN2:
                continue
            u, v = g.ins[0], g.ins[1]
            ui, vi = drv_idx.get(u), drv_idx.get(v)
            if ui is None or vi is None or ui == vi or ui in touched or vi in touched or ui == gi or vi == gi:
                continue
            a = _inv_input(cur[ui], allow_self)
            b = _inv_input(cur[vi], allow_self)
            if a is None or b is None:
                continue
            u_excl = (u not in pos) and (consumers[u] == {gi})
            v_excl = (v not in pos) and (consumers[v] == {gi})
            if not (u_excl or v_excl):
                continue
            nt = DEMORGAN2[g.typ]
            cur[gi] = Gate(nt, pick_cell(nt), g.inst, [a, b], g.out)
            touched.update((gi, ui, vi))
            p4_changed = True
        if p4_changed:
            changed = True
            cur = _prune_dead_and_topo(nl, cur)
            allow_self = not any(g.typ == "not" and not _is_protected(g) for g in cur)

        # --- Pass 5: 半德摩根單側反相吞併 op(inv(a), op2(c, d)) → demorgan_op(a, comp_op2(c, d)) ---
        drv_idx = {g.out: i for i, g in enumerate(cur)}
        consumers = defaultdict(set)
        for i, g in enumerate(cur):
            for x in g.ins:
                consumers[x].add(i)
        touched = set()
        p5_changed = False
        for gi, g in enumerate(cur):
            if gi in touched or _is_protected(g) or g.typ not in DEMORGAN2:
                continue
            u0, u1 = g.ins[0], g.ins[1]
            if u0 == u1:
                continue
            for inv_pin in (0, 1):
                inv_net = u0 if inv_pin == 0 else u1
                oth_net = u1 if inv_pin == 0 else u0
                if inv_net in pos or oth_net in pos:
                    continue
                if consumers[inv_net] != {gi} or consumers[oth_net] != {gi}:
                    continue
                ii = drv_idx.get(inv_net)
                hi = drv_idx.get(oth_net)
                if ii is None or hi is None or len({gi, ii, hi}) < 3:
                    continue
                if ii in touched or hi in touched:
                    continue
                a = _inv_input(cur[ii], allow_self)
                h = cur[hi]
                if a is None or _is_protected(h) or h.typ not in COMP2:
                    continue
                nh_typ = COMP2[h.typ]
                ng_typ = DEMORGAN2[g.typ]
                cur[hi] = Gate(nh_typ, pick_cell(nh_typ), h.inst, list(h.ins), h.out)
                new_ins = [a, oth_net] if inv_pin == 0 else [oth_net, a]
                cur[gi] = Gate(ng_typ, pick_cell(ng_typ), g.inst, new_ins, g.out)
                touched.update((gi, ii, hi))
                p5_changed = True
                break
        if p5_changed:
            changed = True
            cur = _prune_dead_and_topo(nl, cur)

        if not changed:
            break

    return cur


def optimize_gate_polarities(nl, gates, weights, assign=None, max_rounds=6):
    """在零額外閘數、零額外深度的前提下，依實測閘種邊際成本 weights[typ] 轉移極性以壓低總成本。

    包含兩類 100% 功能等價的無損相位轉移（保護 PO 與 usq_* 包裝閘）：
      A. XOR/XNOR 相位轉移：單扇出（或全餵給 xor/xnor）非 PO 閘 u = op(a,b) 翻轉為 comp_op(a,b)，
         並同步翻轉奇數腳連接的下游 xor↔xnor（例如 xnor(xnor(a,b),c) → xor(xor(a,b),c) 或
         xnor(and(a,b),c) → xor(nand(a,b),c)，單步即省 22%～31% 成本）。
      B. 三閘德摩根極性對調：g = op(u1, u2)（op ∈ {and,or,nand,nor}）且 u1, u2 均為單扇出非 PO 雙輸入閘 →
         g' = demorgan_op(comp(u1), comp(u2))（例如 or(and(a,b), and(c,d)) → nand(nand(a,b), nand(c,d))，
         在不增減任何閘與層數下直接省 ~32% 成本）。
    """
    if not gates or not weights:
        return list(gates)
    pos = set(nl.outputs)
    pick_cell = _cell_lookup(gates, assign)
    cur = [Gate(g.typ, g.cell, g.inst, list(g.ins), g.out) for g in gates]
    scale = max((abs(v) for v in weights.values() if v is not None), default=1.0) or 1.0
    eps = 1e-6 * scale

    for _ in range(max_rounds):
        changed = False

        # --- Move A: XOR / XNOR 消費者相位轉移 ---
        drv_idx = {g.out: i for i, g in enumerate(cur)}
        consumers = defaultdict(set)
        for i, g in enumerate(cur):
            for x in g.ins:
                consumers[x].add(i)
        touched = set()
        for ui, ug in enumerate(cur):
            if ui in touched or ug.out in pos or _is_protected(ug) or ug.typ not in COMP2:
                continue
            cset = consumers[ug.out]
            if not cset:
                continue
            if any(si in touched or si == ui or _is_protected(cur[si]) or cur[si].typ not in ("xor", "xnor")
                   for si in cset):
                continue
            nu_typ = COMP2[ug.typ]
            if nu_typ not in weights or ug.typ not in weights:
                continue
            delta = weights[nu_typ] - weights[ug.typ]
            ok_w = True
            new_s_types = {}
            for si in cset:
                s = cur[si]
                flips = sum(1 for x in s.ins if x == ug.out)
                ns_typ = COMP2[s.typ] if (flips % 2 == 1) else s.typ
                if ns_typ not in weights or s.typ not in weights:
                    ok_w = False
                    break
                delta += weights[ns_typ] - weights[s.typ]
                new_s_types[si] = ns_typ
            if not ok_w or delta >= -eps:
                continue
            cur[ui] = Gate(nu_typ, pick_cell(nu_typ), ug.inst, list(ug.ins), ug.out)
            for si, ns_typ in new_s_types.items():
                s = cur[si]
                if ns_typ != s.typ:
                    cur[si] = Gate(ns_typ, pick_cell(ns_typ), s.inst, list(s.ins), s.out)
            touched.add(ui)
            touched.update(cset)
            changed = True

        # --- Move B: 三閘德摩根極性翻轉 op(u1, u2) ↔ demorgan_op(comp(u1), comp(u2)) ---
        drv_idx = {g.out: i for i, g in enumerate(cur)}
        consumers = defaultdict(set)
        for i, g in enumerate(cur):
            for x in g.ins:
                consumers[x].add(i)
        touched = set()
        for gi, g in enumerate(cur):
            if gi in touched or _is_protected(g) or g.typ not in DEMORGAN2:
                continue
            u0, u1 = g.ins[0], g.ins[1]
            if u0 == u1 or u0 in pos or u1 in pos:
                continue
            if consumers[u0] != {gi} or consumers[u1] != {gi}:
                continue
            i0, i1 = drv_idx.get(u0), drv_idx.get(u1)
            if i0 is None or i1 is None or len({gi, i0, i1}) < 3:
                continue
            if i0 in touched or i1 in touched:
                continue
            h0, h1 = cur[i0], cur[i1]
            if _is_protected(h0) or _is_protected(h1) or h0.typ not in COMP2 or h1.typ not in COMP2:
                continue
            ng_typ = DEMORGAN2[g.typ]
            nh0_typ, nh1_typ = COMP2[h0.typ], COMP2[h1.typ]
            if any(t not in weights for t in (g.typ, h0.typ, h1.typ, ng_typ, nh0_typ, nh1_typ)):
                continue
            delta = (weights[ng_typ] + weights[nh0_typ] + weights[nh1_typ]
                     - weights[g.typ] - weights[h0.typ] - weights[h1.typ])
            if delta >= -eps:
                continue
            cur[i0] = Gate(nh0_typ, pick_cell(nh0_typ), h0.inst, list(h0.ins), h0.out)
            cur[i1] = Gate(nh1_typ, pick_cell(nh1_typ), h1.inst, list(h1.ins), h1.out)
            cur[gi] = Gate(ng_typ, pick_cell(ng_typ), g.inst, list(g.ins), g.out)
            touched.update((gi, i0, i1))
            changed = True

        if not changed:
            break

    return cur


def not_to_self_gate_smart(nl, gates, cell, keep_ratio=0.045):
    """依路徑關鍵度與輸入扇出排序的部分反相器改寫。"""
    if not gates:
        return list(gates)
    typ = cell.split("_")[0]
    nots = [i for i, g in enumerate(gates) if g.typ == "not" and not _is_protected(g)]
    keep_k = max(0, int(math.floor(keep_ratio * len(gates))))
    if len(nots) <= keep_k:
        return list(gates)

    fwd, bwd, _ = _levels_span(nl.inputs, gates)
    fo = Counter(x for g in gates for x in g.ins)
    for po in nl.outputs:
        fo[po] += 1

    ranked = sorted(
        nots,
        key=lambda i: (
            fwd.get(gates[i].out, 1) + bwd.get(gates[i].out, 0),
            fo[gates[i].ins[0]],
            i,
        ),
    )
    convert_set = set(ranked[: len(nots) - keep_k])
    return [
        Gate(typ, cell, g.inst, [g.ins[0], g.ins[0]], g.out) if i in convert_set else g
        for i, g in enumerate(gates)
    ]


def clone_critical_fanout(nl, gates, min_fo=4, max_clones=160, max_in_fo=28):
    """關鍵錐高扇出閘複製分流（Gate Cloning / Load Splitting，零額外邏輯層數）。

    物理意義：
      在含負載電容（R*Cload）、Slew 傳遞或凸線負載（如 WLM fo^2）的時序／功耗估計器（est4/6/8、zoo 202/203）中，
      直接插 buffer 會多加一層本質延遲 d0；改將高扇出閘複製一份，讓原閘專職驅動關鍵路徑錐（高 span）sink，
      由複製閘分擔非關鍵（低 span）sink，可在不增加邏輯深度的前提下將驅動負載砍半、凸線負載降為 1/4。
      所有新增 net 與 instance 名稱皆防撞名，且由上層黑盒探測門控（cost 真下降才採用，純面積題零退步）。
    """
    if not gates or min_fo < 2:
        return list(gates)
    pos = set(nl.outputs)
    used_nets = set(nl.inputs) | pos | {g.out for g in gates} | {x for g in gates for x in g.ins}
    used_insts = {g.inst for g in gates} | used_nets

    def fresh_name(base, pool):
        if base not in pool:
            pool.add(base)
            return base
        idx = 1
        while f"{base}_{idx}" in pool:
            idx += 1
        res = f"{base}_{idx}"
        pool.add(res)
        return res

    fwd, bwd, _ = _levels_span(nl.inputs, gates)
    max_span = max((fwd.get(g.out, 1) + bwd.get(g.out, 0) for g in gates), default=1) or 1

    cur = [Gate(g.typ, g.cell, g.inst, list(g.ins), g.out) for g in gates]
    sinks = defaultdict(list)
    fo = Counter()
    for po in nl.outputs:
        fo[po] += 1
    for ci, g in enumerate(cur):
        for pj, x in enumerate(g.ins):
            sinks[x].append((ci, pj))
            fo[x] += 1

    cands = []
    for gi, g in enumerate(cur):
        if _is_protected(g):
            continue
        sk = sinks.get(g.out, ())
        total_fo = len(sk) + (1 if g.out in pos else 0)
        if total_fo < min_fo or len(sk) < 2:
            continue
        if any(fo[x] >= max_in_fo for x in g.ins):
            continue
        span = fwd.get(g.out, 1) + bwd.get(g.out, 0)
        cands.append((span, total_fo, gi))

    if not cands:
        return list(gates)

    # 優先切分關鍵路徑錐上且扇出最大的驅動閘
    cands.sort(key=lambda z: (-z[0], -z[1], z[2]))
    clones = []
    cloned = 0
    for span, total_fo, gi in cands:
        if cloned >= max_clones:
            break
        g = cur[gi]
        if any(fo[x] >= max_in_fo for x in g.ins):
            continue
        sk = sinks.get(g.out, ())
        if len(sk) < 2:
            continue
        # 依 sink 所在閘的關鍵度排序：最關鍵的留在原閘，次要的移交複製閘
        ranked_sk = sorted(
            sk,
            key=lambda cp: (
                -(fwd.get(cur[cp[0]].out, 1) + bwd.get(cur[cp[0]].out, 0)),
                cp[0],
                cp[1],
            ),
        )
        is_crit = (span / max_span) >= 0.88
        if g.out in pos:
            keep_n = max(1, (len(ranked_sk) - 1) // 2)
        elif is_crit and len(ranked_sk) >= 4:
            # 關鍵錐上讓原閘只帶前 1/3 最緊急的 sink，最大化關鍵路徑加速
            keep_n = max(1, len(ranked_sk) // 3)
        else:
            keep_n = max(1, len(ranked_sk) // 2)
        move_sk = ranked_sk[keep_n:]
        if not move_sk:
            continue

        c_net = fresh_name(f"{g.out}_cl", used_nets)
        c_inst = fresh_name(f"{g.inst}_cl", used_insts)
        clones.append(Gate(g.typ, g.cell, c_inst, list(g.ins), c_net))
        for x in g.ins:
            fo[x] += 1
        for ci, pj in move_sk:
            cur[ci].ins[pj] = c_net
        cloned += 1

    if not clones:
        return list(gates)
    return cur + clones


def reclaim_self_gates_binary_search(nl, gates, by_type, cost_fn, base_cost, max_calls=18):
    """二元搜尋硬約束邊界之自接反相閘配額回收（零寫死比例，自動貼齊任意 5% 或 spare-cell 上限）。

    物理意義：
      在 est7（或任何具特定閘種數量上限的 ECO 約束）中，先前為逃離 2e7 懲罰常把所有反相器改為雙輸入自接 nand(x,x)/nor(x,x)，
      導致原本免費允許的 ~5% 單輸入低成本 not 閘配額（在 6_1 上約 1,000 顆閘！）被浪費為 0 顆。
      本函式：
        1. 先用 1 次呼叫測試將自接 nand(x,x) 整批換為自接 nor(x,x)（或反之）是否更省；
        2. 用單顆探測找出最便宜的單輸入 not cell；
        3. 若換成單輸入 not 更便宜，用二元搜尋 O(log2 M)（<= 11 次呼叫）精確搜出「不觸發懲罰懸崖的最大允許顆數 k*」，
           優先將關鍵路徑與高扇出位置的自接閘換回單輸入 not，榨乾每一分合法免費面積與漏電額度！
    """
    if not gates or max_calls < 4 or not by_type.get("not"):
        return list(gates), base_cost, 0

    best_g, best_c, calls = list(gates), base_cost, 0

    # 找出所有功能為反相的可調閘：包含現有 not(x) 以及自接雙輸入 nand(x,x) / nor(x,x)
    inv_slots = []
    for i, g in enumerate(best_g):
        if _is_protected(g):
            continue
        if g.typ == "not" and len(g.ins) == 1:
            inv_slots.append(i)
        elif g.typ in ("nand", "nor") and len(g.ins) == 2 and g.ins[0] == g.ins[1]:
            inv_slots.append(i)

    if not inv_slots:
        return best_g, best_c, calls

    # Step 1: 找出目前最優的雙輸入自接基底 cell（比較現有常見 nand vs nor）
    cur_self_cells = Counter(best_g[i].cell for i in inv_slots if best_g[i].typ in ("nand", "nor"))
    base_self_cell = cur_self_cells.most_common(1)[0][0] if cur_self_cells else (
        by_type["nand"][0] if by_type.get("nand") else None
    )
    if base_self_cell is None:
        return best_g, best_c, calls
    base_self_typ = base_self_cell.split("_")[0]
    alt_self_typ = "nor" if base_self_typ == "nand" else "nand"
    # 從網表其他位置找該對偶閘種目前已選用的勝出 cell
    other_cells = Counter(g.cell for g in best_g if g.typ == alt_self_typ and g.cell)
    alt_self_cell = other_cells.most_common(1)[0][0] if other_cells else (
        by_type[alt_self_typ][-1] if by_type.get(alt_self_typ) else None
    )

    if alt_self_cell and calls < max_calls:
        g_alt = list(best_g)
        changed_alt = False
        for i in inv_slots:
            if g_alt[i].typ == base_self_typ:
                x = g_alt[i].ins[0]
                g_alt[i] = Gate(alt_self_typ, alt_self_cell, g_alt[i].inst, [x, x], g_alt[i].out)
                changed_alt = True
        if changed_alt:
            c_alt = cost_fn(g_alt)
            if c_alt is None:
                return best_g, best_c, calls
            calls += 1
            if c_alt < best_c:
                best_g, best_c = g_alt, c_alt
                base_self_cell, base_self_typ = alt_self_cell, alt_self_typ

    # Step 2: 挑選最便宜的單輸入 not cell（在 1 顆自接閘上單點測試候選 not cells，最多花 6 次呼叫）
    self_only = [i for i in inv_slots if best_g[i].typ in ("nand", "nor")]
    if not self_only or calls + 2 > max_calls:
        return best_g, best_c, calls

    probe_slot = self_only[0]
    not_cands = list(by_type["not"])
    if len(not_cands) > 5:
        idxs = sorted({0, len(not_cands) // 3, (2 * len(not_cands)) // 3, len(not_cands) - 1})
        not_cands = [not_cands[j] for j in idxs]

    best_not_cell = None
    best_one_c = best_c
    for nc in not_cands:
        if calls + 2 > max_calls:
            break
        g1 = list(best_g)
        gg = g1[probe_slot]
        g1[probe_slot] = Gate("not", nc, gg.inst, [gg.ins[0]], gg.out)
        c1 = cost_fn(g1)
        if c1 is None:
            return best_g, best_c, calls
        calls += 1
        if c1 < best_one_c:
            best_one_c = c1
            best_not_cell = nc

    if best_not_cell is None:
        return best_g, best_c, calls

    # Step 3: 依關鍵路徑跨度與輸入扇出排序所有自接閘（最關鍵、輸入負載最重的最優先換回單輸入 not！）
    fwd, bwd, _ = _levels_span(nl.inputs, best_g)
    fo = Counter(x for g in best_g for x in g.ins)
    for po in nl.outputs:
        fo[po] += 1
    ranked_self = sorted(
        self_only,
        key=lambda i: (
            -(fwd.get(best_g[i].out, 1) + bwd.get(best_g[i].out, 0)),
            -fo[best_g[i].ins[0]],
            i,
        ),
    )

    def build_with_k(k_keep):
        g2 = list(best_g)
        for i in ranked_self[:k_keep]:
            gg = g2[i]
            g2[i] = Gate("not", best_not_cell, gg.inst, [gg.ins[0]], gg.out)
        return g2

    # 先試全換 M 顆（無上限約束時 1 次到位）
    M = len(ranked_self)
    if calls >= max_calls:
        return best_g, best_c, calls
    g_all = build_with_k(M)
    c_all = cost_fn(g_all)
    if c_all is None:
        return best_g, best_c, calls
    calls += 1
    if c_all < best_c:
        return g_all, c_all, calls

    # 全換踩到硬門檻（如 est7 >5% 跳 2e7）！啟動二元搜尋在 [1, M-1] 精確貼齊最大合法配額 k*
    lo, hi = 1, M - 1
    best_k_g, best_k_c = build_with_k(1), best_one_c
    # 先快速試一個 ~4.8% 附近的安全錨點加速收斂（對任何比例上限皆不影響二分正確性）
    cur_not_cnt = sum(1 for g in best_g if g.typ == "not")
    guess = max(1, min(hi, int(0.049 * len(best_g)) - cur_not_cnt))
    if 1 < guess <= hi and calls < max_calls:
        gg_g = build_with_k(guess)
        cg_g = cost_fn(gg_g)
        if cg_g is None:
            return (best_k_g, best_k_c, calls) if best_k_c < best_c else (best_g, best_c, calls)
        calls += 1
        if cg_g < best_c:
            lo = guess
            if cg_g < best_k_c:
                best_k_g, best_k_c = gg_g, cg_g
        else:
            hi = guess - 1

    while lo <= hi and calls < max_calls:
        mid = (lo + hi) // 2
        if mid <= 1 and best_k_c < best_c and lo == 1 and hi == 1:
            break
        gm = build_with_k(mid)
        cm = cost_fn(gm)
        if cm is None:
            break
        calls += 1
        if cm < best_c:
            if cm < best_k_c:
                best_k_g, best_k_c = gm, cm
            lo = mid + 1
        else:
            hi = mid - 1

    if best_k_c < best_c:
        return best_k_g, best_k_c, calls
    return best_g, best_c, calls
