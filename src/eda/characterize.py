"""把 estimator 當黑盒子做「cell 特性量測」：在電路裡插入功能等價的小電路（identity gadget），
從 cost 的變化推出每顆 cell 的邊際 cost。

做法（和 library characterization 的概念相同，只是量的對象是黑盒子 cost）：
  - 在「最不關鍵」的邊（net → 某個 sink pin）上插入 gadget，讓 sink 改接 gadget 的輸出。
    原 net 的 fanout 不變（gadget 取代了原本的 sink），只多了 gadget 本身的閘和一級深度。
  - gadget 依閘種：
      buf  : buf(a)
      and  : and(a, a)          or   : or(a, a)
      xor  : xor(a, 1'b0)       xnor : xnor(a, 1'b1)
      not  : not(not(a))        nand : nand(nand(a,a), nand(a,a))   nor : 同 nand
    後三種一個 gadget 含 2 顆同種閘。
  - 一次插 m 個 gadget（不同 net），Δcost / (m × 每個 gadget 的閘數) 就是「每顆 cell 的邊際 cost」。
  - 只用閘種和 cell 名稱，不依賴屬性意義，所以換 library、換 estimator 都能用。

另外提供兩個診斷（給分析用，不在 env 裡跑）：
  - additivity：插 1 個和插 m 個的單位 Δ 是否一致
  - 時序敏感度：同樣插 L 顆 buffer，放在最長路徑上和放在最短路徑上的 Δ 差多少
"""
from collections import defaultdict

from .netlist import Gate

GADGET_GATES = {"buf": 1, "and": 1, "or": 1, "xor": 1, "xnor": 1, "not": 2, "nand": 2, "nor": 2}


def _levels(nl_inputs, gates):
    """正向層級（PI = 0）與反向層級（到 PO 或無 sink 的最長距離）。"""
    drv = {g.out: g for g in gates}
    sinks = defaultdict(list)
    for g in gates:
        for x in g.ins:
            sinks[x].append(g)
    fwd, bwd = {}, {}
    # 拓撲順序（Kahn）
    indeg = {g.out: sum(1 for x in g.ins if x in drv) for g in gates}
    order, q = [], [g for g in gates if indeg[g.out] == 0]
    while q:
        g = q.pop()
        order.append(g)
        for s in sinks[g.out]:
            indeg[s.out] -= 1
            if indeg[s.out] == 0:
                q.append(s)
    for g in order:
        fwd[g.out] = 1 + max((fwd.get(x, 0) for x in g.ins), default=0)
    for g in reversed(order):
        bwd[g.out] = max((1 + bwd[s.out] for s in sinks[g.out]), default=0)
    return fwd, bwd


def edges_by_slack(nl, gates):
    """回傳 [(path_len, gate_index, pin)]，path_len = 經過這條邊的最長路徑長度（越小越不關鍵）。
    只取「net 由閘驅動、sink 是閘」的邊，每條 net 只取一條邊（避免同一 net 被插很多次）。"""
    fwd, bwd = _levels(nl.inputs, gates)
    drv = {g.out for g in gates}
    best = {}
    for gi, g in enumerate(gates):
        for pi, x in enumerate(g.ins):
            if x not in drv:
                continue
            L = fwd[x] + 1 + bwd[g.out]
            if x not in best or L < best[x][0]:
                best[x] = (L, gi, pi)
    if not best:
        for gi, g in enumerate(gates):
            for pi, x in enumerate(g.ins):
                if x in ("1'b0", "1'b1"):
                    continue
                best[(x, gi, pi)] = (1 + bwd.get(g.out, 0), gi, pi)
    return sorted(best.values())


def _fresh_names(gates, nl):
    used = {g.out for g in gates} | {g.inst for g in gates} | set(nl.inputs) | set(nl.outputs)
    cnt = [0]

    def fresh(prefix):
        while True:
            cnt[0] += 1
            n = f"{prefix}{cnt[0]}"
            if n not in used:
                used.add(n)
                return n
    return fresh


def insert_gadgets(nl, gates, edges, typ, cell):
    """在 edges（edges_by_slack 的子集）上各插一個 typ 的 gadget，cell 為使用的 cell 名稱。"""
    gates = [Gate(g.typ, g.cell, g.inst, list(g.ins), g.out) for g in gates]
    fresh = _fresh_names(gates, nl)
    new = []
    for _, gi, pi in edges:
        a = gates[gi].ins[pi]
        if typ in ("buf",):
            o = fresh("chz_n")
            new.append(Gate(typ, cell, fresh("chz_g"), [a], o))
        elif typ in ("and", "or"):
            o = fresh("chz_n")
            new.append(Gate(typ, cell, fresh("chz_g"), [a, a], o))
        elif typ == "xor":
            o = fresh("chz_n")
            new.append(Gate(typ, cell, fresh("chz_g"), [a, "1'b0"], o))
        elif typ == "xnor":
            o = fresh("chz_n")
            new.append(Gate(typ, cell, fresh("chz_g"), [a, "1'b1"], o))
        elif typ == "not":
            m, o = fresh("chz_n"), fresh("chz_n")
            new.append(Gate(typ, cell, fresh("chz_g"), [a], m))
            new.append(Gate(typ, cell, fresh("chz_g"), [m], o))
        elif typ in ("nand", "nor"):
            m, o = fresh("chz_n"), fresh("chz_n")
            new.append(Gate(typ, cell, fresh("chz_g"), [a, a], m))
            new.append(Gate(typ, cell, fresh("chz_g"), [m, m], o))
        else:
            raise ValueError(typ)
        gates[gi].ins[pi] = o
    return gates + new


def buffer_chain(nl, gates, edge, length, cell):
    """在一條邊上串 length 顆 buffer（時序敏感度診斷用）。"""
    gates = [Gate(g.typ, g.cell, g.inst, list(g.ins), g.out) for g in gates]
    fresh = _fresh_names(gates, nl)
    _, gi, pi = edge
    a = gates[gi].ins[pi]
    new = []
    for _ in range(length):
        o = fresh("chz_n")
        new.append(Gate("buf", cell, fresh("chz_g"), [a], o))
        a = o
    gates[gi].ins[pi] = a
    return gates + new


def marginal_costs(nl, gates, cells_by_type, cost_fn, base_cost, m=8):
    """每顆 cell 的邊際 cost（每多一顆的 Δcost）。cost_fn(gates) 回傳 cost 或 None（預算用完）。
    回傳 (dict cell → Δ, 用掉的呼叫數)；預算用完時回傳已量到的部分。"""
    edges = edges_by_slack(nl, gates)[:m]
    if not edges:
        return {}, 0
    out, calls = {}, 0
    for typ, names in cells_by_type.items():
        for cell in names:
            c = cost_fn(insert_gadgets(nl, gates, edges, typ, cell))
            if c is None:
                return out, calls
            calls += 1
            out[cell] = (c - base_cost) / (len(edges) * GADGET_GATES[typ])
    return out, calls
