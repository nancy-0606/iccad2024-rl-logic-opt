"""從 cell netlist 擷取結構特徵（給 estimator 分析和 RL state 用）。"""
from collections import Counter, defaultdict


def fanout_map(nl):
    """net → 被幾個閘輸入使用（PO 另計 1）。"""
    fo = Counter()
    for g in nl.gates:
        for x in g.ins:
            fo[x] += 1
    for po in nl.outputs:
        fo[po] += 1
    return fo


def levels(nl):
    drv = {g.out: g for g in nl.gates}
    memo = {}

    def lv(x):
        if x in memo:
            return memo[x]
        g = drv.get(x)
        memo[x] = 0 if g is None else 1 + max(lv(i) for i in g.ins)
        return memo[x]

    import sys
    sys.setrecursionlimit(max(10000, 4 * len(nl.gates)))
    return {g.out: lv(g.out) for g in nl.gates}


def extract(nl):
    drv = {g.out: g for g in nl.gates}
    types = Counter(g.typ for g in nl.gates)
    fo = fanout_map(nl)
    gate_fo = [fo[g.out] for g in nl.gates]
    notnot = sum(1 for g in nl.gates if g.typ == "not" and g.ins[0] in drv and drv[g.ins[0]].typ == "not")
    lv = levels(nl)
    f = {
        "gates": len(nl.gates),
        "depth": max(lv.values(), default=0),
        "notnot": notnot,
        "max_fanout": max(gate_fo, default=0),
        "pi_max_fanout": max((fo[p] for p in nl.inputs), default=0),
        "po_driven_by_pi": sum(1 for p in nl.outputs if p in nl.inputs),
    }
    for t in ("and", "or", "nand", "nor", "xor", "xnor", "not", "buf"):
        f[f"n_{t}"] = types.get(t, 0)
    for k in (4, 8, 16, 32):
        f[f"fo_gt{k}"] = sum(1 for v in gate_fo if v > k)
        f[f"fo_gt{k}_all"] = sum(1 for x, v in fo.items() if v > k)
    return f
