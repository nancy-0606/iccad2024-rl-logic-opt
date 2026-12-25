"""已映射網表精確局部布林重代換與冗餘消除（Mapped-Netlist Exact Window Boolean Resubstitution）。

物理動機：
  退回 2 輸入 AIG 再重映射會把已配好的 XOR / XNOR / NAND / NOR 跨扇出結構拆散（如 design1 的 AIG 極限卡在 68 AND）。
  本模組直接在已映射的標準元件網表上運作，不退回 AIG：
    1. 以 256 位元（4 × uint64）隨機向量平行模擬建立每條 net 的快速雜湊簽章，O(1) 濾除 99.9999% 不等價候選。
    2. 對通過簽章過濾的候選（0 閘現成導線直連、1 閘反相、或以 1 顆便宜雙輸入閘取代 ≥2 顆閘的 MFFC 扇出錐／高價閘），
       向後展開共同局部切割基底 B（|B| <= 8），直接計算 2^|B| <= 256 位元完整真值表。
    3. 依據 Cut Domination 定理：只要在共同切割基底 B 的所有 2^|B| 種布林賦值下 y 與新閘完全相等，
       則在全電路所有 2^|PI| 種全域輸入下 100% 數學精確等價（零誤判、免呼叫外部 SAT、單執行緒毫秒級完成）。
"""
from collections import defaultdict

import numpy as np

from . import netlist as N
from . import transforms as TR
from .netlist import Gate

BIN_TYPES = ("nand", "nor", "xor", "xnor", "and", "or")

# 預建 8 變數（256-bit Python int）基底真值表
_FULL8 = (1 << 256) - 1
_VAR8 = [
    sum(1 << m for m in range(256) if (m >> i) & 1)
    for i in range(8)
]


def _eval_tt_op(typ, ins_tt, full):
    a = ins_tt[0]
    if typ == "buf":
        return a & full
    if typ == "not":
        return (~a) & full
    b = ins_tt[1]
    if typ == "and":
        return (a & b) & full
    if typ == "or":
        return (a | b) & full
    if typ == "nand":
        return (~(a & b)) & full
    if typ == "nor":
        return (~(a | b)) & full
    if typ == "xor":
        return (a ^ b) & full
    if typ == "xnor":
        return (~(a ^ b)) & full
    return a & full


def _topo_sort(nl_inputs, gates):
    drv = {g.out: i for i, g in enumerate(gates)}
    sinks = defaultdict(list)
    indeg = [0] * len(gates)
    for i, g in enumerate(gates):
        c = 0
        for x in g.ins:
            if x in drv:
                sinks[x].append(i)
                c += 1
        indeg[i] = c
    q = [i for i in range(len(gates)) if indeg[i] == 0]
    order = []
    while q:
        u = q.pop()
        order.append(u)
        for v in sinks[gates[u].out]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    if len(order) != len(gates):
        return None
    return [gates[i] for i in order]


def _sim_256(nl_inputs, topo_gates):
    """4 × uint64 = 256-bit 平行隨機模擬，回傳 dict[net, tuple_4_int]。"""
    rng = np.random.default_rng(20261211)
    ones = np.full(4, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
    zeros = np.zeros(4, dtype=np.uint64)
    val = {"1'b0": zeros, "1'b1": ones}
    for x in nl_inputs:
        val[x] = rng.integers(0, 1 << 64, size=4, dtype=np.uint64)
    for g in topo_gates:
        a = val.get(g.ins[0], zeros)
        t = g.typ
        if t == "buf":
            y = a
        elif t == "not":
            y = ~a
        else:
            b = val.get(g.ins[1], zeros)
            if t == "and":
                y = a & b
            elif t == "or":
                y = a | b
            elif t == "nand":
                y = ~(a & b)
            elif t == "nor":
                y = ~(a | b)
            elif t == "xor":
                y = a ^ b
            elif t == "xnor":
                y = ~(a ^ b)
            else:
                y = a
        val[g.out] = y
    return {k: tuple(int(w) for w in v) for k, v in val.items()}, val


def _mffc_indices(target_idx, gates, drv, consumers, pos):
    """計算 target_idx 的 Maximum Fanout-Free Cone (MFFC) 閘索引集合。"""
    mffc = {target_idx}
    stack = [target_idx]
    while stack:
        gi = stack.pop()
        for x in gates[gi].ins:
            ui = drv.get(x)
            if ui is None or ui in mffc or x in pos or TR._is_protected(gates[ui]):
                continue
            if consumers[x] <= mffc:
                mffc.add(ui)
                stack.append(ui)
    return mffc


def _exact_cut_verify(target_net, cand_op, cand_ins, gates, drv, topo_pos, max_leaves=8):
    """共同 K-Cut（K <= 8）256-bit 精確真值表驗證：證明 cand_op(cand_ins) === target_net。"""
    consts = ("1'b0", "1'b1")
    frontier = {w for w in (target_net, *cand_ins) if w not in consts}
    expanded = []
    # 每次嚴格展開目前 frontier 中拓撲序號最大的內部節點，確保 expanded 反向即為嚴格拓撲序
    while True:
        internal = [w for w in frontier if w in drv]
        if not internal:
            break
        w = max(internal, key=lambda net: topo_pos[net])
        g = gates[drv[w]]
        new_f = (frontier - {w}) | {x for x in g.ins if x not in consts}
        if len(new_f) > max_leaves:
            # target_net 本身必須至少被展開一層，否則無法證明與其他訊號等價
            if w == target_net:
                return False
            break
        frontier = new_f
        expanded.append(g)

    if not expanded or all(g.out != target_net for g in expanded):
        return False

    leaves = sorted(frontier)
    k = len(leaves)
    if k > max_leaves:
        return False
    full = (1 << (1 << k)) - 1 if k < 8 else _FULL8
    tt = {"1'b0": 0, "1'b1": full}
    for idx, lf in enumerate(leaves):
        tt[lf] = _VAR8[idx] & full

    for g in reversed(expanded):
        if any(x not in tt for x in g.ins):
            return False
        tt[g.out] = _eval_tt_op(g.typ, [tt[x] for x in g.ins], full)

    if target_net not in tt or any(x not in tt for x in cand_ins):
        return False
    cand_tt = _eval_tt_op(cand_op, [tt[x] for x in cand_ins], full)
    return tt[target_net] == cand_tt




def _exact_cut_verify_pair(target_net, op_top, op_sub, u, v, w, gates, drv, topo_pos, max_leaves=8):
    """共同 K-Cut（K <= 8）256-bit 精確真值表驗證：證明 op_top(op_sub(u, v), w) === target_net。"""
    consts = ("1'b0", "1'b1")
    frontier = {net for net in (target_net, u, v, w) if net not in consts}
    expanded = []
    while True:
        internal = [net for net in frontier if net in drv]
        if not internal:
            break
        top_w = max(internal, key=lambda net: topo_pos[net])
        g = gates[drv[top_w]]
        new_f = (frontier - {top_w}) | {x for x in g.ins if x not in consts}
        if len(new_f) > max_leaves:
            if top_w == target_net:
                return False
            break
        frontier = new_f
        expanded.append(g)

    if not expanded or all(g.out != target_net for g in expanded):
        return False
    leaves = sorted(frontier)
    k = len(leaves)
    if k > max_leaves:
        return False
    full = (1 << (1 << k)) - 1 if k < 8 else _FULL8
    tt = {"1'b0": 0, "1'b1": full}
    for idx, lf in enumerate(leaves):
        tt[lf] = _VAR8[idx] & full
    for g in reversed(expanded):
        if any(x not in tt for x in g.ins):
            return False
        tt[g.out] = _eval_tt_op(g.typ, [tt[x] for x in g.ins], full)
    if target_net not in tt or any(x not in tt for x in (u, v, w)):
        return False
    sub_tt = _eval_tt_op(op_sub, [tt[u], tt[v]], full)
    cand_tt = _eval_tt_op(op_top, [sub_tt, tt[w]], full)
    return tt[target_net] == cand_tt


def _sweep_dead_gates(nl, gates):
    """清除所有不驅動任何 PO 或其他存活閘的非保護死閘。"""
    pos = set(nl.outputs)
    alive = list(gates)
    while True:
        used = set(pos)
        for g in alive:
            used.update(g.ins)
        nxt = [g for g in alive if g.out in used or TR._is_protected(g)]
        if len(nxt) == len(alive):
            break
        alive = nxt
    return alive


def gate_level_resub(nl, gates, assign, weights=None, penalized=(), max_gates=3600,
                     window_size=36, max_rounds=2):
    """在已映射網表上執行無損導線合併與 2→1 局部布林重代換。"""
    if not gates or len(gates) > max_gates:
        return list(gates)
    w_map = dict(weights) if weights else {t: 1.0 for t in BIN_TYPES + ("not", "buf")}
    pen_set = set(penalized or ())
    allow_ops = [t for t in BIN_TYPES if t in assign and t not in pen_set]
    pos = set(nl.outputs)
    cur = _topo_sort(nl.inputs, gates)
    if cur is None:
        return list(gates)

    MASK64 = 0xFFFFFFFFFFFFFFFF

    for _ in range(max_rounds):
        cur = _topo_sort(nl.inputs, _sweep_dead_gates(nl, cur))
        if cur is None or not cur:
            return list(gates)
        drv = {g.out: i for i, g in enumerate(cur)}
        topo_pos = {x: -1 for x in nl.inputs}
        topo_pos["1'b0"], topo_pos["1'b1"] = -2, -2
        for i, g in enumerate(cur):
            topo_pos[g.out] = i

        consumers = defaultdict(set)
        for i, g in enumerate(cur):
            for x in g.ins:
                consumers[x].add(i)

        sigs, raw_v = _sim_256(nl.inputs, cur)
        # 建立 sig -> 最早出現的 net 索引（供 0 閘等價導線合併與 1 閘反相合併）
        sig_first = {}
        for x in nl.inputs:
            if x in sigs and sigs[x] not in sig_first:
                sig_first[sigs[x]] = x
        for g in cur:
            s = sigs.get(g.out)
            if s is not None and s not in sig_first:
                sig_first[s] = g.out

        changed = False
        rewire_map = {}

        for gi, g in enumerate(cur):
            if TR._is_protected(g):
                continue
            y = g.out
            sy = sigs.get(y)
            if sy is None:
                continue

            # (A) 0 閘等價導線合併：若較早拓撲位置已有完全等價的訊號 u，直接合併省掉整個 MFFC！
            u_eq = sig_first.get(sy)
            if u_eq is not None and u_eq != y and topo_pos.get(u_eq, gi) < gi and y not in pos:
                if u_eq not in rewire_map and _exact_cut_verify(y, "buf", [u_eq], cur, drv, topo_pos):
                    for ci in list(consumers[y]):
                        cur[ci] = Gate(cur[ci].typ, cur[ci].cell, cur[ci].inst,
                                       [u_eq if x == y else x for x in cur[ci].ins], cur[ci].out)
                    rewire_map[y] = u_eq
                    changed = True
                    break

            mffc = _mffc_indices(gi, cur, drv, consumers, pos)
            mffc_cost = sum(float(w_map.get(cur[m].typ, 1.0)) for m in mffc)
            mffc_nets = {cur[m].out for m in mffc}

            # (B) 1 閘反相重代換：若 ~sy 已存在且 mffc >= 2 閘，用 1 顆 not 或 nand(u,u) 取代多顆閘
            if len(mffc) >= 2:
                inv_sy = tuple((~w) & MASK64 for w in sy)
                u_inv = sig_first.get(inv_sy)
                if (u_inv is not None and u_inv not in mffc_nets and topo_pos.get(u_inv, gi) < gi):
                    rep_t = "not" if ("not" in assign and "not" not in pen_set) else ("nand" if "nand" in assign else None)
                    if rep_t and float(w_map.get(rep_t, 1.0)) < mffc_cost - 1e-6:
                        rep_ins = [u_inv] if rep_t == "not" else [u_inv, u_inv]
                        if _exact_cut_verify(y, rep_t, rep_ins, cur, drv, topo_pos):
                            cur[gi] = Gate(rep_t, assign[rep_t], g.inst, rep_ins, y)
                            changed = True
                            break

            # (C) 局部視窗 2 輸入 1 閘重代換：將 >=2 閘 MFFC（或單顆高價閘如 xnor）換成 1 顆便宜複合閘 OP(u, v)
            cheapest_op_w = min((float(w_map.get(t, 1.0)) for t in allow_ops), default=1e9)
            if mffc_cost <= cheapest_op_w + 1e-6:
                continue

            # 收集局部視窗候選訊號（MFFC 的外部葉節點及其近鄰祖先與兄弟訊號，皆滿足 topo_pos < gi 且不在 mffc 內）
            cand_set = []
            seen_c = set()

            def add_cand(w):
                if (w not in ("1'b0", "1'b1") and w not in mffc_nets
                        and w not in seen_c and topo_pos.get(w, gi) < gi):
                    seen_c.add(w)
                    cand_set.append(w)

            for mi in mffc:
                for x in cur[mi].ins:
                    add_cand(x)
            # 往回擴充 2 層祖先與同驅動兄弟節點以涵蓋跨扇出共用子式
            base_cands = list(cand_set)
            for w in base_cands:
                wi = drv.get(w)
                if wi is not None:
                    for p in cur[wi].ins:
                        add_cand(p)
                        pi = drv.get(p)
                        if pi is not None:
                            for gp in cur[pi].ins:
                                add_cand(gp)
                        for sib_i in list(consumers.get(p, ()))[:6]:
                            if sib_i < gi:
                                add_cand(cur[sib_i].out)
                if len(cand_set) >= window_size:
                    break
            cand_set = cand_set[:window_size]
            if len(cand_set) < 2:
                continue

            # 按目標成本由便宜到貴測試可能匹配的 (op, u, v)
            sorted_ops = sorted(
                (t for t in allow_ops if float(w_map.get(t, 1.0)) < mffc_cost - 1e-6),
                key=lambda t: float(w_map.get(t, 1.0)),
            )
            if not sorted_ops:
                continue

            vy0, vy1, vy2, vy3 = (int(x) for x in raw_v[y])
            ny0 = (~vy0) & MASK64
            found_rep = None
            c_vecs = [(w, int(raw_v[w][0])) for w in cand_set]

            # 先用第 0 個 64-bit word 快速篩選對偶，通過才比對完整 256-bit 與精確 K-Cut 真值表
            n_c = len(c_vecs)
            for op in sorted_ops:
                for i1 in range(n_c):
                    u, vu0 = c_vecs[i1]
                    for i2 in range(i1 + 1, n_c):
                        v, vv0 = c_vecs[i2]
                        if op == "nand":
                            ok0 = ((~(vu0 & vv0)) & MASK64) == vy0
                        elif op == "nor":
                            ok0 = ((~(vu0 | vv0)) & MASK64) == vy0
                        elif op == "xor":
                            ok0 = (vu0 ^ vv0) == vy0
                        elif op == "xnor":
                            ok0 = ((~(vu0 ^ vv0)) & MASK64) == vy0
                        elif op == "and":
                            ok0 = (vu0 & vv0) == vy0
                        else:  # or
                            ok0 = (vu0 | vv0) == vy0
                        if not ok0:
                            continue
                        # Check full 256-bit signature
                        au, av = raw_v[u], raw_v[v]
                        if op == "nand":
                            s_cand = tuple(int(~(au[k] & av[k])) for k in range(4))
                        elif op == "nor":
                            s_cand = tuple(int(~(au[k] | av[k])) for k in range(4))
                        elif op == "xor":
                            s_cand = tuple(int(au[k] ^ av[k]) for k in range(4))
                        elif op == "xnor":
                            s_cand = tuple(int(~(au[k] ^ av[k])) for k in range(4))
                        elif op == "and":
                            s_cand = tuple(int(au[k] & av[k]) for k in range(4))
                        else:
                            s_cand = tuple(int(au[k] | av[k]) for k in range(4))
                        if s_cand != sy:
                            continue
                        if _exact_cut_verify(y, op, [u, v], cur, drv, topo_pos):
                            found_rep = (op, u, v)
                            break
                    if found_rep is not None:
                        break
                if found_rep is not None:
                    break

            if found_rep is not None:
                op, u, v = found_rep
                cur[gi] = Gate(op, assign[op], g.inst, [u, v], y)
                changed = True
                break

            # (D) 小電路（<= 450 閘，如 1_1）深度 2 雙閘重代換：將 >=3 閘的 MFFC 壓縮成 2 顆便宜閘 op1(op2(u, v), w)
            if len(cur) <= 450 and len(mffc) >= 3 and len(cand_set) >= 3:
                top_ops2 = sorted(allow_ops, key=lambda t: float(w_map.get(t, 1.0)))[:4]
                if top_ops2 and 2.0 * float(w_map.get(top_ops2[0], 1.0)) < mffc_cost - 1e-6:
                    c_short = c_vecs[:min(12, len(c_vecs))]
                    ns = len(c_short)
                    found_pair = None
                    for op2 in top_ops2:
                        w2_cost = float(w_map.get(op2, 1.0))
                        for i1 in range(ns):
                            u, vu0 = c_short[i1]
                            for i2 in range(i1 + 1, ns):
                                v, vv0 = c_short[i2]
                                if op2 == "nand":
                                    sub0 = (~(vu0 & vv0)) & MASK64
                                elif op2 == "nor":
                                    sub0 = (~(vu0 | vv0)) & MASK64
                                elif op2 == "xor":
                                    sub0 = vu0 ^ vv0
                                elif op2 == "xnor":
                                    sub0 = (~(vu0 ^ vv0)) & MASK64
                                elif op2 == "and":
                                    sub0 = vu0 & vv0
                                else:
                                    sub0 = vu0 | vv0
                                for op1 in top_ops2:
                                    if w2_cost + float(w_map.get(op1, 1.0)) >= mffc_cost - 1e-6:
                                        continue
                                    for i3 in range(ns):
                                        if i3 == i1 or i3 == i2:
                                            continue
                                        w_net, vw0 = c_short[i3]
                                        if op1 == "nand":
                                            okp = ((~(sub0 & vw0)) & MASK64) == vy0
                                        elif op1 == "nor":
                                            okp = ((~(sub0 | vw0)) & MASK64) == vy0
                                        elif op1 == "xor":
                                            okp = (sub0 ^ vw0) == vy0
                                        elif op1 == "xnor":
                                            okp = ((~(sub0 ^ vw0)) & MASK64) == vy0
                                        elif op1 == "and":
                                            okp = (sub0 & vw0) == vy0
                                        else:
                                            okp = (sub0 | vw0) == vy0
                                        if not okp:
                                            continue
                                        if _exact_cut_verify_pair(y, op1, op2, u, v, w_net, cur, drv, topo_pos):
                                            found_pair = (op1, op2, u, v, w_net)
                                            break
                                    if found_pair is not None:
                                        break
                                if found_pair is not None:
                                    break
                            if found_pair is not None:
                                break
                        if found_pair is not None:
                            break
                    if found_pair is not None:
                        op1, op2, u, v, w_net = found_pair
                        used_all = set(nl.inputs) | pos | {gg.out for gg in cur} | {gg.inst for gg in cur}
                        idx_new = 1
                        while f"ursb_n{idx_new}" in used_all or f"ursb_g{idx_new}" in used_all:
                            idx_new += 1
                        mid_net = f"ursb_n{idx_new}"
                        mid_inst = f"ursb_g{idx_new}"
                        g_sub = Gate(op2, assign[op2], mid_inst, [u, v], mid_net)
                        cur[gi] = Gate(op1, assign[op1], g.inst, [mid_net, w_net], y)
                        cur.insert(gi, g_sub)
                        changed = True
                        break

        if not changed:
            break

    cur = _sweep_dead_gates(nl, cur)
    return cur
