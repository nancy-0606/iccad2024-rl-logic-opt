"""黑盒估計器校準的相位感知 Priority-Cut Supergate Mapper（零寫死屬性名）。

改編並泛化自 sandbox/cutmap_1208/cutmap.py，移除對固定欄位名稱（如 data_4_f / data_6_f）的依賴，
完全由線上實測的各閘種邊際成本 gate_weights[typ]、獨立假設切換活動率權重 kappa 與反相器懲罰倍率 inv_w 驅動：
  1. 透過 ABC 將候選 BLIF 正規化並輸出二進位 AIGER（I/O 順序與原電路嚴格一致）
  2. K=3, C=8 優先切割（Priority Cuts）列舉與 2 輸入樹狀 Supergate 真值表匹配
  3. 相位感知（雙極性 best[n][0/1]）Area-Flow 配對（3 輪，扇出由 AIG 與實際覆蓋參考數混合估計）
  4. 2 輪 Exact-Area 精確參考計數回收（deref/ref），當 inv_w > 1 時自動將反相極性吸收進 nand/nor/xnor 樹內
"""
import itertools
import tempfile
from collections import defaultdict
from pathlib import Path

from . import flow
from . import genlib as G
from . import netlist as N

TYPES = ("and", "or", "nand", "nor", "xor", "xnor")
F2 = {
    "and": lambda a, b: a & b,
    "or": lambda a, b: a | b,
    "nand": lambda a, b: ~(a & b),
    "nor": lambda a, b: ~(a | b),
    "xor": lambda a, b: a ^ b,
    "xnor": lambda a, b: ~(a ^ b),
}
P2 = {
    "and": lambda a, b: a * b,
    "or": lambda a, b: 1.0 - (1.0 - a) * (1.0 - b),
    "nand": lambda a, b: 1.0 - a * b,
    "nor": lambda a, b: (1.0 - a) * (1.0 - b),
    "xor": lambda a, b: a + b - 2.0 * a * b,
    "xnor": lambda a, b: 1.0 - (a + b - 2.0 * a * b),
}


def read_aiger(path):
    data = Path(path).read_bytes()
    nl_pos = data.index(b"\n")
    hdr = data[:nl_pos].split()
    if not hdr or hdr[0] != b"aig":
        raise ValueError("invalid binary AIGER header")
    _, n_in, n_lat, n_out, n_and = map(int, hdr[1:6])
    if n_lat != 0:
        raise ValueError("latches not supported")
    pos = nl_pos + 1
    outs = []
    for _ in range(n_out):
        e = data.index(b"\n", pos)
        outs.append(int(data[pos:e]))
        pos = e + 1
    ands = []
    for k in range(n_and):
        lhs = 2 * (n_in + 1 + k)

        def dec():
            nonlocal pos
            x, s = 0, 0
            while True:
                b = data[pos]
                pos += 1
                x |= (b & 0x7F) << s
                if not (b & 0x80):
                    return x
                s += 7

        d0 = dec()
        d1 = dec()
        r0 = lhs - d0
        r1 = r0 - d1
        ands.append((r0, r1))
    return n_in, ands, outs


def _var_tt(i, k):
    n = 1 << k
    return sum(1 << m for m in range(n) if (m >> i) & 1)


class _TT:
    def __init__(self, k):
        self.K = k
        self.n = 1 << k
        self.full = (1 << self.n) - 1
        self.V = [_var_tt(i, k) for i in range(k)]
        self._exp = {}

    def expand(self, tt, pos):
        key = (tt, pos)
        r = self._exp.get(key)
        if r is None:
            r = 0
            for m in range(self.n):
                mm = 0
                for j, p in enumerate(pos):
                    if (m >> p) & 1:
                        mm |= 1 << j
                if (tt >> mm) & 1:
                    r |= 1 << m
            self._exp[key] = r
        return r

    def depends(self, tt, i):
        v = self.V[i]
        sh = 1 << i
        return ((tt & v) >> sh) != (tt & ~v & self.full)

    def shrink(self, tt, keep):
        k = len(keep)
        r = 0
        for m in range(1 << k):
            mm = 0
            for j, p in enumerate(keep):
                if (m >> j) & 1:
                    mm |= 1 << p
            if (tt >> mm) & 1:
                r |= 1 << m
        return r


def _tt_eval(expr, leaves_tt, full):
    if expr[0] == "x":
        return leaves_tt[expr[1]]
    _, t, a, b = expr
    return F2[t](_tt_eval(a, leaves_tt, full), _tt_eval(b, leaves_tt, full)) & full


def _gates_of(expr):
    if expr[0] == "x":
        return []
    return _gates_of(expr[2]) + _gates_of(expr[3]) + [expr[1]]


_TABLE_CACHE = {}


def _structures(k, maxk):
    xs = [("x", i) for i in range(k)]
    out = []
    if k == 2:
        out += [("g", t, xs[0], xs[1]) for t in TYPES]
    elif k == 3:
        for a, b, c in ((0, 1, 2), (0, 2, 1), (1, 2, 0)):
            for t1 in TYPES:
                for t2 in TYPES:
                    out.append(("g", t1, ("g", t2, xs[a], xs[b]), xs[c]))
        # 3 閘共享變數結構 (a op2 b) op1 (a op3 c)：涵蓋 Majority 與分配律複合閘
        for a, b, c in ((0, 1, 2), (1, 0, 2), (2, 0, 1)):
            for t1, t2, t3 in itertools.product(TYPES, TYPES, TYPES):
                out.append(("g", t1, ("g", t2, xs[a], xs[b]), ("g", t3, xs[a], xs[c])))
    elif k == 4 and maxk >= 4:
        # 平衡樹 (a op2 b) op1 (c op3 d)
        for (a, b), (c, d) in (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2))):
            for t1, t2, t3 in itertools.product(TYPES, TYPES, TYPES):
                out.append(("g", t1, ("g", t2, xs[a], xs[b]), ("g", t3, xs[c], xs[d])))
        # 非對稱鏈 ((a op3 b) op2 c) op1 d
        for a, b in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)):
            rem = [x for x in range(4) if x not in (a, b)]
            for c, d in ((rem[0], rem[1]), (rem[1], rem[0])):
                for t1, t2, t3 in itertools.product(TYPES, TYPES, TYPES):
                    out.append(("g", t1, ("g", t2, ("g", t3, xs[a], xs[b]), xs[c]), xs[d]))
    return out


def _build_table(maxk, static_cost):
    w_sum = sum(static_cost[t] for t in TYPES) or 1.0
    ckey = (maxk, tuple(round(static_cost[t] / w_sum, 4) for t in TYPES))
    cached = _TABLE_CACHE.get(ckey)
    if cached is not None:
        # 依當前尺度縮放儲存的靜態成本
        return {
            k: {tt: [(c_norm * w_sum, e, ph) for c_norm, e, ph in lst] for tt, lst in tab.items()}
            for k, tab in cached.items()
        }
    table = {}
    for k in range(2, maxk + 1):
        tt_h = _TT(k)
        vk = [_var_tt(i, k) for i in range(k)]
        best = defaultdict(list)
        for expr in _structures(k, maxk):
            c = sum(static_cost[t] for t in _gates_of(expr))
            for ph in range(1 << k):
                lt = [(vk[i] ^ tt_h.full) if (ph >> i) & 1 else vk[i] for i in range(k)]
                tt = _tt_eval(expr, lt, tt_h.full)
                if not all(tt_h.depends(tt, i) for i in range(k)):
                    continue
                best[(tt, ph)].append((c, expr))
        tab = defaultdict(list)
        for (tt, ph), lst in best.items():
            lst.sort(key=lambda z: z[0])
            for c, e in lst[:3]:
                tab[tt].append((c, e, ph))
        table[k] = dict(tab)
    if len(_TABLE_CACHE) < 24:
        _TABLE_CACHE[ckey] = {
            k: {tt: [(c / w_sum, e, ph) for c, e, ph in lst] for tt, lst in tab.items()}
            for k, tab in table.items()
        }
    return table


class EstCutMapper:
    """使用實測邊際成本 weights[typ] 的相位感知 Priority-Cut + Exact-Area Mapper。"""

    def __init__(self, n_in, ands, outs, assign, weights, K=3, C=8, kappa=0.0, inv_w=1.0, af_rounds=3):
        self.I, self.ands, self.outs = n_in, ands, outs
        self.K, self.C = K, C
        self.kappa, self.inv_w, self.af_rounds = kappa, inv_w, af_rounds
        self.nnode = n_in + 1 + len(ands)
        self.T = _TT(K)
        self.cell = {t: assign[t] for t in TYPES + ("not", "buf")}
        self.w = {t: max(1e-6, float(weights.get(t, 1.0))) for t in TYPES + ("not", "buf")}
        self.table = _build_table(K, self.w)
        self.pi_p = 0.5
        self.fo = [0] * self.nnode
        for a, b in ands:
            self.fo[a >> 1] += 1
            self.fo[b >> 1] += 1
        for o in outs:
            self.fo[o >> 1] += 1

    def gate_cost(self, t, p):
        a = 2.0 * p * (1.0 - p)
        base = self.w[t] * (1.0 + self.kappa * a) if self.kappa > 0.0 else self.w[t]
        return self.inv_w * base if (t == "not" and self.inv_w != 1.0) else base

    def expr_cost(self, expr, leaf_p):
        if expr[0] == "x":
            return 0.0, leaf_p[expr[1]]
        _, t, a, b = expr
        ca, pa = self.expr_cost(a, leaf_p)
        cb, pb = self.expr_cost(b, leaf_p)
        p = P2[t](pa, pb)
        return ca + cb + self.gate_cost(t, p), p

    def inv_cost(self, p):
        return self.gate_cost("not", p)

    def enum_cuts(self, af_est):
        K, C, T = self.K, self.C, self.T
        cuts = [None] * self.nnode
        cuts[0] = [((), 0)]
        for i in range(1, self.I + 1):
            cuts[i] = [((i,), T.V[0])]
        for k, (l0, l1) in enumerate(self.ands):
            n = self.I + 1 + k
            v0, c0, v1, c1 = l0 >> 1, l0 & 1, l1 >> 1, l1 & 1
            cand = {}
            fan = None
            for L0, t0 in cuts[v0]:
                for L1, t1 in cuts[v1]:
                    L = tuple(sorted(set(L0) | set(L1)))
                    if len(L) > K:
                        continue
                    idx = {x: j for j, x in enumerate(L)}
                    e0 = T.expand(t0, tuple(idx[x] for x in L0))
                    e1 = T.expand(t1, tuple(idx[x] for x in L1))
                    if c0:
                        e0 ^= T.full
                    if c1:
                        e1 ^= T.full
                    tt = e0 & e1
                    keep = tuple(j for j in range(len(L)) if T.depends(tt, j))
                    if len(keep) < len(L):
                        tt = T.expand(T.shrink(tt, keep), tuple(range(len(keep))))
                        L = tuple(L[j] for j in keep)
                    if L not in cand:
                        cand[L] = tt
                    if L0 == (v0,) and L1 == (v1,):
                        fan = L
            lst = sorted(cand.items(), key=lambda z: (sum(af_est[x] for x in z[0]), len(z[0])))
            keep = lst[:C]
            if fan in cand and all(L != fan for L, _ in keep):
                keep.append((fan, cand[fan]))
            cuts[n] = keep + [((n,), T.V[0])]
        self.cuts = cuts

    def matches(self, n, ph, leafinfo):
        T = self.T
        for L, tt in self.cuts[n]:
            if L == (n,):
                continue
            k = len(L)
            t = (tt ^ T.full) if ph else tt
            if k == 0:
                yield 0.0, 0.0, float(t & 1), ("const", t & 1)
                continue
            tk = T.shrink(t, tuple(range(k)))
            if k == 1:
                lph = 0 if tk == 0b10 else 1
                f, p = leafinfo(L[0], lph)
                yield 0.0, f, p, ("wire", L[0], lph)
                continue
            for _, expr, pmask in self.table[k].get(tk, ()):
                lp, fl = [], 0.0
                for i, x in enumerate(L):
                    f, p = leafinfo(x, (pmask >> i) & 1)
                    lp.append(p)
                    fl += f
                c, pout = self.expr_cost(expr, lp)
                yield c, fl, pout, ("sg", L, expr, pmask)

    def map_af(self):
        nn = self.nnode
        af = [[0.0, 0.0] for _ in range(nn)]
        pr = [[0.0, 1.0] for _ in range(nn)]
        best = [[None, None] for _ in range(nn)]
        for i in range(1, self.I + 1):
            pr[i] = [self.pi_p, 1.0 - self.pi_p]
            fo = max(self.fo[i], 1)
            af[i] = [0.0, self.inv_cost(1.0 - self.pi_p) / fo]
            best[i] = [("pi",), ("inv",)]
        best[0] = [("const", 0), ("const", 1)]
        pr[0] = [0.0, 1.0]
        af_est = [0.0] * nn
        self.enum_cuts(af_est)
        fo_aig = list(self.fo)
        for it in range(self.af_rounds):
            if it >= 1:
                self.best, self.pr = best, pr
                self.cover()
                self.fo = [max(1.0, (fo_aig[n] + self.refs[n][0] + self.refs[n][1]) / 2.0) for n in range(nn)]
            for k in range(len(self.ands)):
                n = self.I + 1 + k
                fo = max(self.fo[n], 1)
                res = []
                for ph in (0, 1):
                    bc = None
                    for c, f, p, m in self.matches(n, ph, lambda x, q: (af[x][q], pr[x][q])):
                        v = (c + f) / fo
                        if bc is None or v < bc[0] - 1e-12:
                            bc = (v, p, m)
                    res.append(bc)
                for ph in (0, 1):
                    o = 1 - ph
                    if res[ph] is None or (
                        res[o] is not None and res[o][0] + self.inv_cost(res[o][1]) / fo < res[ph][0] - 1e-12
                    ):
                        af[n][ph] = res[o][0] + self.inv_cost(res[o][1]) / fo
                        pr[n][ph] = 1.0 - res[o][1]
                        best[n][ph] = ("inv",)
                    else:
                        af[n][ph], pr[n][ph], best[n][ph] = res[ph]
                af_est[n] = min(af[n])
            if it == 0:
                self.enum_cuts(af_est)
        self.af, self.pr, self.best = af, pr, best
        self.fo = fo_aig

    def leaves_of(self, n, ph):
        m = self.best[n][ph]
        if m[0] == "inv":
            return [(n, 1 - ph)]
        if m[0] == "sg":
            _, L, _, pm = m
            return [(x, (pm >> i) & 1) for i, x in enumerate(L)]
        if m[0] == "wire":
            return [(m[1], m[2])]
        return []

    def node_cost(self, n, ph):
        m = self.best[n][ph]
        if m[0] == "inv":
            return self.inv_cost(self.pr[n][1 - ph])
        if m[0] == "sg":
            lp = [self.pr[x][(m[3] >> i) & 1] for i, x in enumerate(m[1])]
            return self.expr_cost(m[2], lp)[0]
        return 0.0

    def ref(self, n, ph):
        """迭代式 reference 計數累加（避免深鏈遞迴爆 stack）。"""
        total = 0.0
        stack = [(n, ph, True)]
        while stack:
            u, uph, first = stack.pop()
            if first:
                total += self.node_cost(u, uph)
                for x, q in self.leaves_of(u, uph):
                    self.refs[x][q] += 1
                    if self.refs[x][q] == 1 and self.best[x][q][0] not in ("pi", "const"):
                        stack.append((x, q, True))
        return total

    def deref(self, n, ph):
        """迭代式 dereference 計數扣減。"""
        total = 0.0
        stack = [(n, ph)]
        while stack:
            u, uph = stack.pop()
            total += self.node_cost(u, uph)
            for x, q in self.leaves_of(u, uph):
                self.refs[x][q] -= 1
                if self.refs[x][q] == 0 and self.best[x][q][0] not in ("pi", "const"):
                    stack.append((x, q))
        return total

    def cover(self):
        self.refs = [[0, 0] for _ in range(self.nnode)]
        total = 0.0
        for o in self.outs:
            n, ph = o >> 1, o & 1
            self.refs[n][ph] += 1
            if self.refs[n][ph] == 1 and self.best[n][ph][0] not in ("pi", "const"):
                total += self.ref(n, ph)
        return total

    def exact_area(self, rounds=2):
        self.cover()
        for _ in range(rounds):
            for k in range(len(self.ands)):
                n = self.I + 1 + k
                for ph in (0, 1):
                    if self.refs[n][ph] == 0:
                        continue
                    old, oldp = self.best[n][ph], self.pr[n][ph]
                    a0 = self.deref(n, ph)
                    cands = [(a0, old, oldp)]
                    for _, _, p, m in self.matches(n, ph, lambda x, q: (0.0, self.pr[x][q])):
                        self.best[n][ph], self.pr[n][ph] = m, p
                        a = self.ref(n, ph)
                        self.deref(n, ph)
                        cands.append((a, m, p))
                    if self.best[n][1 - ph][0] != "inv":
                        self.best[n][ph], self.pr[n][ph] = ("inv",), 1.0 - self.pr[n][1 - ph]
                        a = self.ref(n, ph)
                        self.deref(n, ph)
                        cands.append((a, ("inv",), 1.0 - self.pr[n][1 - ph]))
                    _, m, p = min(cands, key=lambda z: z[0])
                    self.best[n][ph], self.pr[n][ph] = m, p
                    self.ref(n, ph)
        return self.cover()

    def to_gates(self, nl, cells):
        """迭代展開最佳覆蓋並輸出比賽格式 Gate 列表。"""
        pin = {i + 1: x for i, x in enumerate(nl.inputs)}
        used_nets = set(nl.inputs) | set(nl.outputs)
        gates, made = [], {}
        cnt = [0]

        def newname(base):
            while True:
                cnt[0] += 1
                cand = f"cm_{base}_{cnt[0]}"
                if cand not in used_nets:
                    used_nets.add(cand)
                    return cand

        def emit(expr, leaves, outname):
            if expr[0] == "x":
                return leaves[expr[1]]
            _, t, a, b = expr
            na = emit(a, leaves, None)
            nb = emit(b, leaves, None)
            y = outname or newname("i")
            gates.append(N.Gate(t, self.cell[t], f"ucm{len(gates)}", [na, nb], y))
            return y

        # 以迭代後序建立每個 (node, ph) 的輸出 net，避免 511 層深鏈觸發 Python recursion limit
        stack = [(o >> 1, o & 1, False) for o in reversed(self.outs)]
        visiting = set()
        while stack:
            n, ph, ready = stack.pop()
            key = (n, ph)
            if key in made:
                continue
            m = self.best[n][ph]
            if m[0] == "pi":
                made[key] = pin[n]
                continue
            if m[0] == "const":
                made[key] = "1'b1" if m[1] else "1'b0"
                continue
            if not ready:
                if key in visiting:
                    continue
                visiting.add(key)
                stack.append((n, ph, True))
                for ch_n, ch_ph in self.leaves_of(n, ph):
                    if (ch_n, ch_ph) not in made:
                        stack.append((ch_n, ch_ph, False))
                continue
            if m[0] == "inv":
                src = made[(n, 1 - ph)]
                r = newname(f"n{n}p{ph}")
                gates.append(N.Gate("not", self.cell["not"], f"ucm{len(gates)}", [src], r))
                made[key] = r
            elif m[0] == "wire":
                made[key] = made[(m[1], m[2])]
            else:
                _, L, expr, pm = m
                leaves = [made[(x, (pm >> i) & 1)] for i, x in enumerate(L)]
                made[key] = emit(expr, leaves, newname(f"n{n}p{ph}"))

        consts = {}
        buf = self.cell["buf"]
        po_src = [made[(o >> 1, o & 1)] for o in self.outs]
        drv = {g.out: g for g in gates}
        rename, used, extra = {}, set(), []
        for po, s in zip(nl.outputs, po_src):
            if s in ("1'b0", "1'b1"):
                consts[po] = s
            elif s in drv and s not in used and s not in rename:
                rename[s] = po
                used.add(s)
            else:
                extra.append(N.Gate("buf", buf, f"ucmb{len(extra)}", [rename.get(s, s)], po))
        for g in gates:
            g.ins = [rename.get(x, x) for x in g.ins]
            g.out = rename.get(g.out, g.out)
        for g in extra:
            g.ins = [rename.get(x, x) for x in g.ins]
        text = N.write_cell_verilog(nl, gates + extra, consts, 0, buf)
        return N.parse_verilog(text, cells).gates


def map_blif_cutmap(nl, cells, blif_text, assign, weights, workdir=None, pre="strash; dch",
                    K=3, C=8, kappa=0.0, inv_w=1.0, max_ands=3800, timeout=180):
    """將 BLIF 經 ABC strash/dch 轉為 binary AIGER 後，以 EstCutMapper 映射為標準元件 Gate 列表。"""
    try:
        with tempfile.TemporaryDirectory(dir=workdir) as wd:
            wd = Path(wd)
            (wd / "cur.blif").write_text(blif_text)
            flow.run_abc(f"read_blif cur.blif; {pre}; strash; write_aiger cur.aig", wd, timeout=timeout)
            n_in, ands, outs = read_aiger(wd / "cur.aig")
    except Exception:  # noqa: BLE001
        return None
    if n_in != len(nl.inputs) or len(outs) != len(nl.outputs) or len(ands) > max_ands:
        return None
    try:
        mp = EstCutMapper(n_in, ands, outs, assign, weights, K=K, C=C, kappa=kappa, inv_w=inv_w)
        mp.map_af()
        mp.exact_area(rounds=2)
        return mp.to_gates(nl, cells)
    except Exception:  # noqa: BLE001
        return None


class EstDelayCutMapper(EstCutMapper):
    """零寫死屬性名之 ε-鬆弛時序預算面積恢復映射器（Required-Time Constrained Area Recovery）。

    動態由 genlib.infer_attr_map(cells) 推導相對本質延遲、驅動與輸入電容（若隱藏庫無對應欄位則自動退回
    單位本質延遲 + 凸扇出線負載模型 WLM），先做最短延遲配對求 D_opt，再在 D = (1 + relax) * D_opt 約束下
    執行受限 Area-Flow 與 2 輪 Exact-Area 回收，精準描繪 Area-Delay 帕累托前緣。
    """

    def __init__(self, n_in, ands, outs, assign, weights, cells, relax=0.15, **kw):
        super().__init__(n_in, ands, outs, assign, weights, **kw)
        self.relax = max(0.0, float(relax))
        amap = G.infer_attr_map(cells) if cells else {}
        d_key = amap.get("delay")
        r_key = amap.get("fanout")
        c_key = amap.get("load")

        self.d0 = {}
        self.rd = {}
        cins = []
        for t, cname in self.cell.items():
            c_obj = cells.get(cname, {}) if cells else {}
            self.d0[t] = max(1e-3, float(c_obj.get(d_key, 1.0))) if d_key and d_key in c_obj else 1.0
            self.rd[t] = max(1e-4, float(c_obj.get(r_key, 0.25))) if r_key and r_key in c_obj else 0.25
            if c_key and c_key in c_obj:
                cins.append(max(1e-4, float(c_obj[c_key])))
        avg_cin = (sum(cins) / len(cins)) if cins else 0.02
        self.L = lambda fo: fo * avg_cin + 0.004 * fo + 0.001 * fo * fo
        self.d = {t: self.d0[t] + self.rd[t] * self.L(1.0) for t in self.cell}

    def droot(self, t, n):
        return self.d0[t] + self.rd[t] * self.L(max(1.0, float(self.fo[n])))

    def expr_arr(self, expr, la, n=None):
        if expr[0] == "x":
            return la[expr[1]]
        _, t, a, b = expr
        dt = self.droot(t, n) if n is not None else self.d[t]
        return max(self.expr_arr(a, la), self.expr_arr(b, la)) + dt

    def expr_req(self, expr, r, out, n=None):
        if expr[0] == "x":
            i = expr[1]
            out[i] = min(out.get(i, float("inf")), r)
            return
        _, t, a, b = expr
        dt = self.droot(t, n) if n is not None else self.d[t]
        self.expr_req(a, r - dt, out)
        self.expr_req(b, r - dt, out)

    def m_arr(self, n, ph, m):
        if m[0] in ("pi", "const"):
            return 0.0
        if m[0] == "inv":
            return self.arr[n][1 - ph] + self.d["not"]
        if m[0] == "wire":
            return self.arr[m[1]][m[2]]
        _, L, expr, pm = m
        return self.expr_arr(expr, [self.arr[x][(pm >> i) & 1] for i, x in enumerate(L)], n)

    def map_delay(self):
        nn = self.nnode
        self.arr = [[0.0, 0.0] for _ in range(nn)]
        self.pr = [[0.0, 1.0] for _ in range(nn)]
        self.best = [[None, None] for _ in range(nn)]
        self.best[0] = [("const", 0), ("const", 1)]
        for i in range(1, self.I + 1):
            self.best[i] = [("pi",), ("inv",)]
            self.pr[i] = [self.pi_p, 1.0 - self.pi_p]
            self.arr[i] = [0.0, self.d["not"]]
        self.enum_cuts([0.0] * nn)
        for k in range(len(self.ands)):
            n = self.I + 1 + k
            res = []
            for ph in (0, 1):
                bc = None
                for c, f, p, m in self.matches(n, ph, lambda x, q: (0.0, self.pr[x][q])):
                    a = self.m_arr(n, ph, m)
                    if bc is None or (a, c) < (bc[0], bc[1]):
                        bc = (a, c, p, m)
                res.append(bc)
            for ph in (0, 1):
                o = 1 - ph
                if res[o][0] + self.d["not"] < res[ph][0] - 1e-12:
                    self.best[n][ph] = ("inv",)
                    self.pr[n][ph] = 1.0 - res[o][2]
                    self.arr[n][ph] = res[o][0] + self.d["not"]
                else:
                    self.arr[n][ph], _, self.pr[n][ph], self.best[n][ph] = res[ph]
        self.dopt = max((self.arr[o >> 1][o & 1] for o in self.outs), default=1.0)
        self.D = self.dopt * (1.0 + self.relax)
        self.arr_opt = [list(a) for a in self.arr]

    def R(self, n, ph):
        return min(self.req[n][ph], self.arr_opt[n][ph] + (self.D - self.dopt)) + 1e-9

    def required(self):
        self.cover()
        INF = float("inf")
        req = [[INF, INF] for _ in range(self.nnode)]
        for o in self.outs:
            n, ph = o >> 1, o & 1
            req[n][ph] = min(req[n][ph], self.D)
        for n in range(self.nnode - 1, 0, -1):
            for ph in sorted((0, 1), key=lambda q: 0 if self.best[n][q] and self.best[n][q][0] == "inv" else 1):
                if self.refs[n][ph] == 0 or req[n][ph] == INF:
                    continue
                m = self.best[n][ph]
                r = req[n][ph]
                if m[0] == "inv":
                    req[n][1 - ph] = min(req[n][1 - ph], r - self.d["not"])
                elif m[0] == "wire":
                    req[m[1]][m[2]] = min(req[m[1]][m[2]], r)
                elif m[0] == "sg":
                    _, L, expr, pm = m
                    out = {}
                    self.expr_req(expr, r, out, n)
                    for i, x in enumerate(L):
                        q = (pm >> i) & 1
                        req[x][q] = min(req[x][q], out[i])
        self.req = req

    def recompute_arr(self):
        for k in range(len(self.ands)):
            n = self.I + 1 + k
            order = (0, 1) if self.best[n][0][0] != "inv" else (1, 0)
            for ph in order:
                self.arr[n][ph] = self.m_arr(n, ph, self.best[n][ph])

    def af_constrained(self):
        self.required()
        nn = self.nnode
        fo = [max(1.0, (self.fo[n] + self.refs[n][0] + self.refs[n][1]) / 2.0) for n in range(nn)]
        af = [[0.0, 0.0] for _ in range(nn)]
        for i in range(1, self.I + 1):
            af[i] = [0.0, self.inv_cost(1.0 - self.pi_p) / fo[i]]
        for k in range(len(self.ands)):
            n = self.I + 1 + k
            res = []
            for ph in (0, 1):
                R_lim = self.R(n, ph)
                bc, fb = None, None
                for c, f, p, m in self.matches(n, ph, lambda x, q: (af[x][q], self.pr[x][q])):
                    a = self.m_arr(n, ph, m)
                    v = (c + f) / fo[n]
                    if fb is None or a < fb[0]:
                        fb = (a, v, p, m)
                    if a <= R_lim and (bc is None or v < bc[1] - 1e-12):
                        bc = (a, v, p, m)
                res.append(bc or fb)
            for ph in (0, 1):
                o = 1 - ph
                R_lim = self.R(n, ph)
                vi = res[o][1] + self.inv_cost(res[o][2]) / fo[n]
                ai = res[o][0] + self.d["not"]
                if ai <= R_lim and vi < res[ph][1] - 1e-12:
                    self.best[n][ph], self.pr[n][ph], self.arr[n][ph], af[n][ph] = ("inv",), 1.0 - res[o][2], ai, vi
                else:
                    self.arr[n][ph], af[n][ph], self.pr[n][ph], self.best[n][ph] = res[ph]

    def recover(self, rounds=2, af_rounds=1):
        for _ in range(af_rounds):
            self.af_constrained()
        for _ in range(rounds):
            self.required()
            self.cover()
            for k in range(len(self.ands)):
                n = self.I + 1 + k
                for ph in (0, 1):
                    if self.refs[n][ph] == 0:
                        continue
                    R_lim = self.R(n, ph)
                    old, oldp = self.best[n][ph], self.pr[n][ph]
                    a0 = self.deref(n, ph)
                    cands = [(a0, old, oldp)]
                    for c, f, p, m in self.matches(n, ph, lambda x, q: (0.0, self.pr[x][q])):
                        if self.m_arr(n, ph, m) > R_lim:
                            continue
                        self.best[n][ph], self.pr[n][ph] = m, p
                        a = self.ref(n, ph)
                        self.deref(n, ph)
                        cands.append((a, m, p))
                    if self.best[n][1 - ph][0] != "inv" and self.arr[n][1 - ph] + self.d["not"] <= R_lim:
                        self.best[n][ph] = ("inv",)
                        self.pr[n][ph] = 1.0 - self.pr[n][1 - ph]
                        a = self.ref(n, ph)
                        self.deref(n, ph)
                        cands.append((a, ("inv",), 1.0 - self.pr[n][1 - ph]))
                    _, m, p = min(cands, key=lambda z: z[0])
                    self.best[n][ph], self.pr[n][ph] = m, p
                    self.arr[n][ph] = self.m_arr(n, ph, m)
                    if self.best[n][1 - ph][0] == "inv":
                        self.arr[n][1 - ph] = self.arr[n][ph] + self.d["not"]
                    self.ref(n, ph)
            self.recompute_arr()
        self.cover()


def map_blif_cutmap_delay(nl, cells, blif_text, assign, weights, relax=0.15, workdir=None,
                          pre="strash; dch", K=3, C=8, kappa=0.3, inv_w=1.0, max_ands=3800, timeout=180):
    """以 ε-鬆弛時序預算面積恢復（EstDelayCutMapper）將 BLIF 映射為標準元件 Gate 列表。"""
    try:
        with tempfile.TemporaryDirectory(dir=workdir) as wd:
            wd = Path(wd)
            (wd / "cur.blif").write_text(blif_text)
            flow.run_abc(f"read_blif cur.blif; {pre}; strash; write_aiger cur.aig", wd, timeout=timeout)
            n_in, ands, outs = read_aiger(wd / "cur.aig")
    except Exception:  # noqa: BLE001
        return None
    if n_in != len(nl.inputs) or len(outs) != len(nl.outputs) or len(ands) > max_ands:
        return None
    try:
        mp = EstDelayCutMapper(n_in, ands, outs, assign, weights, cells=cells, relax=relax,
                               K=K, C=C, kappa=kappa, inv_w=inv_w)
        mp.map_delay()
        mp.recover(rounds=2, af_rounds=1)
        return mp.to_gates(nl, cells)
    except Exception:  # noqa: BLE001
        return None
