"""Decision list / 環狀 priority chain 自動偵測與重建（線性鏈 + 對數深度 Parallel-Prefix 樹）。

動機：design 4 其實是 128 路 round-robin arbiter，但原始 netlist 寫得很繞，`&deepsyn` 3 小時只縮到
約 1600 AND；直接用共用鏈重建只要 765 AND。然而線性鏈深度高達 511 層，在具有路徑延遲成分的
est4 / est8 上會造成嚴重退化（#24）。

這裡同時提供兩種 100% 功能等價的無寫死自動重建結構，一併送經 dcec/cec 驗證後放入精英池：
  1. to_blif        : 繞兩圈共用線性鏈 C_j = (x_j == c_j) ? val_j : C_{j+1}（面積最小 ~765 AND，深 511 層）
  2. to_blif_prefix : 基於布林仿射結合律 (G_L, P_L) o (G_R, P_R) = (G_L | (P_L & G_R), P_L & P_R)
                      的 Segment-Tree / Brent-Kung 對數深度樹（深度從 511 層壓至 ~31 層，2 輸入閘仍僅 ~765 顆）
哪一種結構對當前黑盒 estimator 更有利，完全交由 estimator 實測決定。
"""
import os as _os
for _tk in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    _os.environ.setdefault(_tk, "1")
import itertools
import re
import tempfile
import time
from pathlib import Path

import numpy as np

from src.eda import flow
from src.eda import netlist as N

DLIST_DEFAULTS = {
    "dlist": True,         # 是否做 DL / 環狀鏈偵測
    "dlist_prefix": True,  # 是否同時產生對數深度 Parallel-Prefix 樹候選（解 est4/est8 深鏈退化）
    "dlist_frac": 0.05,    # 最多用掉總時間的多少比例
    "dlist_min": 240,      # 但至少給這麼多秒（design 4 的 14k 閘原電路約 95 秒；上限仍是總時間 20%）
    "dlist_K": 128,        # 敏感度估計每個 PI 用幾組向量（64 的倍數）
    "dlist_tries": 4,      # 最多拿幾個輸出當「主鏈」候選
}

ONES = np.uint64(0xFFFFFFFFFFFFFFFF)
AND_RE = re.compile(r"and\s*=\s*(\d+)")


class Sim:
    """cell netlist 的 bit-parallel 模擬（每個 uint64 = 64 組向量）。"""

    def __init__(self, inputs, outputs, gates):
        n = len(inputs)
        slot = {x: i for i, x in enumerate(inputs)}
        slot["1'b0"], slot["1'b1"] = n, n + 1
        drv = {g.out: g for g in gates}
        order, state = [], {}
        for o in outputs:                       # 迭代 DFS，避免深鏈遞迴爆掉
            stack = [(o, False)]
            while stack:
                net, done = stack.pop()
                if net in slot and not done:
                    continue
                g = drv.get(net)
                if g is None:
                    continue
                if done:
                    if state.get(net) != 2:
                        state[net] = 2
                        slot[net] = n + 2 + len(order)
                        order.append(g)
                    continue
                if state.get(net):
                    continue
                state[net] = 1
                stack.append((net, True))
                for i in g.ins:
                    if i not in slot and i in drv:
                        stack.append((i, False))
        self.n, self.order = n, order
        self.ops = [(g.typ, slot[g.out], [slot[i] for i in g.ins]) for g in order]
        self.outs = [slot.get(o) for o in outputs]
        self.nslots = n + 2 + len(order)

    def run(self, X):
        W = X.shape[1]
        V = np.empty((self.nslots, W), np.uint64)
        V[: self.n] = X
        V[self.n] = 0
        V[self.n + 1] = ONES
        for typ, o, ins in self.ops:
            a = V[ins[0]]
            if typ == "not":
                V[o] = ~a
            elif typ == "buf":
                V[o] = a
            else:
                b = V[ins[1]]
                if typ == "and":
                    V[o] = a & b
                elif typ == "or":
                    V[o] = a | b
                elif typ == "nand":
                    V[o] = ~(a & b)
                elif typ == "nor":
                    V[o] = ~(a | b)
                elif typ == "xor":
                    V[o] = a ^ b
                elif typ == "xnor":
                    V[o] = ~(a ^ b)
                else:
                    raise ValueError(typ)
        return np.stack([V[s] if s is not None else np.zeros(W, np.uint64) for s in self.outs])


def _rand(rng, n, words, p=0.5):
    if p == 0.5:
        return rng.integers(0, 1 << 63, (n, words), dtype=np.uint64) ^ (
            rng.integers(0, 2, (n, words), dtype=np.uint64) << np.uint64(63))
    bits = rng.random((n, words * 64)) < p
    return np.packbits(bits, axis=1, bitorder="little").view(np.uint64)


def _apply(X, fixed):
    for v, val in fixed.items():
        X[v] = ONES if val else 0
    return X


def _const(a):
    if not a.any():
        return 0
    if (a == ONES).all():
        return 1
    return None


def _pop(a):
    return int(np.unpackbits(a.view(np.uint8)).sum())


class DL:
    """用模擬把單一輸出拆成 decision list。"""

    def __init__(self, sim, rng, K=128, chunk=64):
        self.sim, self.rng, self.kw, self.chunk = sim, rng, max(1, K // 64), chunk

    def top_var(self, k, fixed):
        n, kw = self.sim.n, self.kw
        base = _apply(_rand(self.rng, n, kw), fixed)
        f = self.sim.run(base)[k]
        rem = [v for v in range(n) if v not in fixed]
        best, bv = -1, None
        for s in range(0, len(rem), self.chunk):
            vs = rem[s:s + self.chunk]
            X = np.tile(base, (1, len(vs)))
            for b, v in enumerate(vs):
                X[v, b * kw:(b + 1) * kw] = ~X[v, b * kw:(b + 1) * kw]
            y = self.sim.run(X)[k] ^ np.tile(f, len(vs))
            for b, v in enumerate(vs):
                c = _pop(y[b * kw:(b + 1) * kw])
                if c > best:
                    best, bv = c, v
        return bv, best

    def step(self, k, fixed, words=16):
        """回傳 ('end', 值) / (v, c, val) / None（不是 DL）。"""
        n = self.sim.n
        X = _apply(_rand(self.rng, n, words), fixed)
        e = _const(self.sim.run(X)[k])
        if e is not None:
            return ("end", e)
        v, s = self.top_var(k, fixed)
        if v is None or s <= 0:
            return None
        for c in (0, 1):
            Xc = _apply(_rand(self.rng, n, words), {**fixed, v: c})
            val = _const(self.sim.run(Xc)[k])
            if val is not None:
                return (v, c, val)
        return None

    def decompose(self, k, deadline, max_len=None):
        fixed, rules = {}, []
        max_len = max_len or self.sim.n + 1
        while time.monotonic() < deadline and len(rules) <= max_len:
            r = self.step(k, fixed)
            if r is None:
                return None
            if r[0] == "end":
                return rules, r[1]
            v, c, val = r
            rules.append((v, c, val))
            fixed[v] = 1 - c
        return None


def _walk(rng, n, M, words):
    """「walk」向量：環上 literal 全設成繼續往下的值，只隨機設相鄰 3 個 → 每一對相鄰順序都會被測到。"""
    cols = words * 64
    bits = rng.random((n, cols)) < 0.5
    m = len(M)
    for v, c, _ in M:
        bits[v, :] = bool(1 - c)
    js = rng.integers(0, m, cols)
    for d in range(3):
        vs = np.array([M[(j + d) % m][0] for j in js])
        bits[vs, np.arange(cols)] = rng.random(cols) < 0.5
    return np.packbits(bits, axis=1, bitorder="little").view(np.uint64)


def _check(sim, outs_new, rng, k_list, M=None):
    """新電路（Sim）和原電路在 k_list 輸出上逐一比對；回傳通過的輸出索引。"""
    ok = set(k_list)
    tests = [_rand(rng, sim.n, 64, p) for p in (0.5, 0.02, 0.005, 0.98)]
    if M is not None:
        tests += [_walk(rng, sim.n, M, 64) for _ in range(2)]
    for X in tests:
        y0 = sim.run(X)
        y1 = outs_new(X)
        ok = {k for k in ok if (y0[k] == y1[k]).all()}
    return ok


def _ring_eval(X, M, default, gate_rules, outs):
    """直接在 numpy 上算環狀鏈（給模擬驗證用）。M = [(v, c, val)]，gate_rules[k] = (v, cg, kg, p)。"""
    m, W = len(M), X.shape[1]
    C = [None] * (2 * m + 1)
    C[2 * m] = np.full(W, ONES if default else 0, np.uint64)
    for j in range(2 * m - 1, 0, -1):
        v, c, val = M[j % m]
        hit = X[v] if c else ~X[v]
        C[j] = (hit & (ONES if val else np.uint64(0))) | (~hit & C[j + 1])
    Y = {}
    for k in outs:
        v, cg, kg, p = gate_rules[k]
        hit = X[v] if cg else ~X[v]
        Y[k] = (hit & (ONES if kg else np.uint64(0))) | (~hit & C[p + 1])
    return Y


def detect(inputs, outputs, gates, deadline, K=128, tries=4, seed=0, log=print):
    """回傳 (M, default, gate_rules, ok_outputs) 或 None。"""
    rng = np.random.default_rng(seed)
    sim = Sim(inputs, outputs, gates)
    dl = DL(sim, rng, K)
    n = sim.n
    # 1. 每個輸出的第一條規則（閘門）
    gate = {}
    for k in range(len(outputs)):
        if time.monotonic() > deadline:
            return None
        r = dl.step(k, {})
        if r is not None and r[0] != "end":
            gate[k] = r
        if k == min(len(outputs), 8) - 1 and not gate:
            log("dlist: no DL-like output in the first 8, give up")
            return None
    if len(gate) < 4:
        log(f"dlist: only {len(gate)} outputs start like a DL")
        return None
    # 2. 拆幾個輸出當主鏈候選（要夠長，涵蓋大部分 PI）
    full = {}
    for k in list(gate)[: tries]:
        r = dl.decompose(k, deadline)
        if r is None or len(r[0]) < n // 2:
            log(f"dlist: output {k} is not a long DL")
            continue
        full[k] = r
        break
    if not full:
        return None
    # 第二條：閘門 var 落在第一條中間附近的輸出，讓第一條的頭尾在它裡面都是「鏈中」位置
    k0 = next(iter(full))
    p0 = {r[0]: i for i, r in enumerate(full[k0][0])}
    mid = len(p0) / 2
    for k in sorted((k for k in gate if k != k0 and gate[k][0] in p0),
                    key=lambda k: abs(p0[gate[k][0]] - mid))[: tries]:
        r = dl.decompose(k, deadline)
        if r is not None and len(r[0]) >= n // 2:
            full[k] = r
            break
    k0 = next(iter(full))
    rules0, default = full[k0]
    order = [r[0] for r in rules0]
    pos0 = {v: i for i, v in enumerate(order)}
    # 每個 var 的「鏈中」形式：優先取它在某條 DL 中不在最後兩條、也不是第一條的位置
    form = {}
    for k, (rules, _) in full.items():
        for i, (v, c, val) in enumerate(rules):
            if 0 < i < len(rules) - 2 and v not in form:
                form[v] = (v, c, val)
    missing = [v for v in order if v not in form]
    if len(missing) > 6:
        log(f"dlist: {len(missing)} vars without a mid-chain form")
        return None
    # 3. 缺的（主鏈的閘門、尾巴）列舉幾種形式，用模擬挑能讓最多輸出通過的
    cand_k = [k for k in gate if gate[k][0] in pos0]
    best = None
    opts = list(itertools.product(*[[(v, c, val) for c in (0, 1) for val in (0, 1)] for v in missing]))
    orders = [order, order[:-2] + [order[-1], order[-2]]]
    for od in orders:
        pos = {v: i for i, v in enumerate(od)}
        for combo in opts[:256]:
            if time.monotonic() > deadline:
                break
            f2 = dict(form)
            for x in combo:
                f2[x[0]] = x
            M = [f2[v] for v in od]
            gr = {k: (*gate[k], pos[gate[k][0]]) for k in cand_k}
            ok = _check(sim, lambda X: _ring_eval(X, M, default, gr, cand_k), rng, cand_k, M)
            if best is None or len(ok) > len(best[3]):
                best = (M, default, gr, ok)
            if len(ok) == len(cand_k):
                break
        if best is not None and len(best[3]) == len(cand_k):
            break
    if best is None or len(best[3]) < 4:
        log("dlist: ring model does not match")
        return None
    log(f"dlist: ring of {len(best[0])} literals, {len(best[3])}/{len(outputs)} outputs rebuilt")
    return best


def _blif_header_without_rebuilt(inputs, outputs, gates, ok):
    """保留未被重建的輸出原邏輯，並將已重建輸出的舊 driver 改名以供 strash 自動清除。"""
    ok = set(ok)
    rename = {outputs[k]: f"{outputs[k]}__dl_old" for k in ok}
    old = N.to_blif(N.Netlist(["top"], "", inputs, outputs, gates))
    lines = []
    for ln in old.splitlines():
        if ln.startswith(".end"):
            continue
        if ln.startswith(".names"):
            ln = " ".join(rename.get(t, t) for t in ln.split())
        lines.append(ln)
    return lines


def to_blif(inputs, outputs, gates, M, default, gate_rules, ok):
    """原電路 + 繞兩圈線性共用鏈（面積最小，適合純面積／功耗型 estimator）。"""
    ok = set(ok)
    lines = _blif_header_without_rebuilt(inputs, outputs, gates, ok)
    m = len(M)
    lines.append(".names dl_C%d" % (2 * m) + ("\n1" if default else ""))
    for j in range(2 * m - 1, 0, -1):
        v, c, val = M[j % m]
        x = inputs[v]
        rows = [f"{c}- {1}"] if val else []
        rows.append(f"{1 - c}1 1")
        lines.append(f".names {x} dl_C{j + 1} dl_C{j}\n" + "\n".join(rows))
    for k in sorted(ok):
        v, cg, kg, p = gate_rules[k]
        x = inputs[v]
        rows = [f"{cg}- 1"] if kg else []
        rows.append(f"{1 - cg}1 1")
        lines.append(f".names {x} dl_C{p + 1} {outputs[k]}\n" + "\n".join(rows))
    lines.append(".end")
    return "\n".join(lines) + "\n"


def to_blif_prefix(inputs, outputs, gates, M, default, gate_rules, ok):
    """原電路 + 對數深度 Segment-Tree / Brent-Kung Parallel-Prefix 樹（深度 O(log m)，解 est4/est8 深鏈退化）。

    每級規則 T_j(z) = g_j | (p_j & z)：
      - val == 1: g_j = hit_j, p_j = 1
      - val == 0: g_j = 0,     p_j = ~hit_j
    利用常數傳播（0/1 編譯期化簡）與區間樹右摺疊共用，256 輸入仲裁器深度由 511 層壓至 31 層且不增加雙輸入閘數。
    """
    ok = set(ok)
    lines = _blif_header_without_rebuilt(inputs, outputs, gates, ok)
    used = set(inputs) | set(outputs) | {g.out for g in gates} | {f"{outputs[k]}__dl_old" for k in ok}
    cnt = [0]

    def fresh(prefix="dlp_"):
        while True:
            cnt[0] += 1
            w = f"{prefix}{cnt[0]}"
            if w not in used:
                used.add(w)
                return w

    inv_cache = {}
    op_cache = {}

    def b_not(a):
        if a == "0":
            return "1"
        if a == "1":
            return "0"
        if a not in inv_cache:
            w = fresh("dlpi_")
            lines.append(f".names {a} {w}\n0 1")
            inv_cache[a] = w
        return inv_cache[a]

    def b_and(a, b):
        if a == "0" or b == "0":
            return "0"
        if a == "1":
            return b
        if b == "1":
            return a
        if a == b:
            return a
        key = ("and", min(a, b), max(a, b))
        if key not in op_cache:
            w = fresh("dlpa_")
            lines.append(f".names {a} {b} {w}\n11 1")
            op_cache[key] = w
        return op_cache[key]

    def b_or(a, b):
        if a == "1" or b == "1":
            return "1"
        if a == "0":
            return b
        if b == "0":
            return a
        if a == b:
            return a
        key = ("or", min(a, b), max(a, b))
        if key not in op_cache:
            w = fresh("dlpo_")
            lines.append(f".names {a} {b} {w}\n1- 1\n-1 1")
            op_cache[key] = w
        return op_cache[key]

    def compose(gp_l, gp_r):
        g_l, p_l = gp_l
        g_r, p_r = gp_r
        return (b_or(g_l, b_and(p_l, g_r)), b_and(p_l, p_r))

    m = len(M)
    n_leaf = 2 * m - 1

    def leaf(j):
        v, c, val = M[j % m]
        x = inputs[v]
        hit = x if c == 1 else b_not(x)
        return (hit, "1") if val == 1 else ("0", b_not(hit))

    seg = {}

    def build_seg(lo, hi):
        if (lo, hi) in seg:
            return seg[(lo, hi)]
        if lo == hi:
            res = leaf(lo)
        else:
            mid = (lo + hi) >> 1
            res = compose(build_seg(lo, mid), build_seg(mid + 1, hi))
        seg[(lo, hi)] = res
        return res

    if n_leaf >= 1:
        build_seg(1, n_leaf)

    def get_segs(lo, hi, qlo):
        if qlo <= lo:
            return [(lo, hi)]
        mid = (lo + hi) >> 1
        if qlo <= mid:
            return get_segs(lo, mid, qlo) + [(mid + 1, hi)]
        return get_segs(mid + 1, hi, qlo)

    d_const = "1" if default else "0"
    suf_cache = {}

    def eval_suffix(segs):
        key = tuple(segs)
        if key in suf_cache:
            return suf_cache[key]
        right_c = d_const if len(segs) == 1 else eval_suffix(segs[1:])
        g_s, p_s = seg[segs[0]]
        c_net = b_or(g_s, b_and(p_s, right_c))
        suf_cache[key] = c_net
        return c_net

    for k in sorted(ok):
        v, cg, kg, p = gate_rules[k]
        p1 = p + 1
        c_next = d_const if (n_leaf < 1 or p1 > n_leaf) else eval_suffix(get_segs(1, n_leaf, p1))
        x = inputs[v]
        hit = x if cg == 1 else b_not(x)
        out_net = b_or(hit, c_next) if kg == 1 else b_and(b_not(hit), c_next)
        if out_net == "1":
            lines.append(f".names {outputs[k]}\n1")
        elif out_net == "0":
            lines.append(f".names {outputs[k]}")
        else:
            lines.append(f".names {out_net} {outputs[k]}\n1 1")

    lines.append(".end")
    return "\n".join(lines) + "\n"


def _verify_and_strash(orig_blif, new_blif, workdir, timeout, tag, log):
    """對重建後的 BLIF 與原電路跑 dcec/cec，通過才回傳 (AIG BLIF, AND 數)。"""
    with tempfile.TemporaryDirectory(dir=workdir) as wd:
        wd = Path(wd)
        (wd / "new.blif").write_text(new_blif)
        (wd / "orig.blif").write_text(orig_blif)
        if not flow.cec(wd / "new.blif", wd / "orig.blif", wd, timeout=timeout):
            log(f"dlist ({tag}): rebuilt circuit failed cec, dropped")
            return None
        out = flow.run_abc("read_blif new.blif; strash; write_blif aig.blif; print_stats", wd, timeout=timeout)
        ands = int(AND_RE.findall(out)[-1])
        return (wd / "aig.blif").read_text(), ands


def rebuild_all(env, gates, deadline, cfg, log=print):
    """同時回傳通過 cec 的候選列表 [(name, aig_blif, ands, n_outputs), ...]（含線性版與對數深度版）。"""
    t0 = time.monotonic()
    nl = env.nl
    try:
        r = detect(nl.inputs, nl.outputs, gates, deadline, K=cfg.get("dlist_K", 128),
                   tries=cfg.get("dlist_tries", 4), log=log)
    except (ValueError, MemoryError) as e:
        log(f"dlist: error {e}")
        return []
    if r is None:
        return []
    M, default, gr, ok = r
    orig = N.to_blif(N.Netlist(nl.tops, nl.header, nl.inputs, nl.outputs, gates))
    variants = [("dlist", to_blif(nl.inputs, nl.outputs, gates, M, default, gr, ok))]
    if cfg.get("dlist_prefix", True):
        variants.append(("dlist_prefix", to_blif_prefix(nl.inputs, nl.outputs, gates, M, default, gr, ok)))

    out = []
    for tag, blif in variants:
        left = max(10, int(deadline - time.monotonic()) + 60)
        v = _verify_and_strash(orig, blif, env.workdir, left, tag, log)
        if v is not None:
            log(f"{tag}: rebuilt {len(ok)} outputs, {v[1]} AND, {time.monotonic() - t0:.1f} s")
            out.append((tag, v[0], v[1], len(ok)))
    return out


def rebuild(env, gates, deadline, cfg, log=print):
    """相容舊介面：回傳 (AIG BLIF, AND 數, 重建的輸出數) 或 None。"""
    res = rebuild_all(env, gates, deadline, cfg, log=log)
    if not res:
        return None
    _, aig, ands, n_ok = res[0]
    return aig, ands, n_ok
