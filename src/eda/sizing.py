"""四維物理感知 + 位元平行蒙地卡羅活動率 + 線上 Ridge 代理預篩 + 關鍵錐分流之三階段 Gate Sizing。

核心泛化設計（零寫死屬性名、零綁定特定 estimator）：
1. Bit-Parallel 1,024-Vector Monte-Carlo Activity & Skew-Glitch Hazard：
   以 16 組 uint64（共 1,024 對隨機輸入向量轉換 V0→V1）在毫秒內完成全電路位元平行布林模擬，
   精確捕捉重匯聚扇出（Reconvergent Fanout）的訊號相關性與不同到達層級造成的毛刺風險（Glitch Hazard），
   克服獨立機率假設對 XOR/加法器/MUX 切換率的系統性誤差。
2. Online Ridge Surrogate Pre-Screening（線上輕量代理模型預篩）：
   直接利用當前題目線上已累積的真實 (netlist, cost) 評估紀錄，即時擬合帶 L2 正則化的 Ridge 線性代理模型
   （驗證 R^2 >= 0.25 才啟用），為每個閘種的候選 cell 進行預期邊際成本排序，讓大電路（5_1 / 6_1）在有限呼叫預算內
   第一優先測試最可能降分的 cell。
3. Three-Stage Coarse → Fine 4D → Per-Gate Hotspot + Probe-Gated Gate Cloning：
   在 Stage 1 大桶優先掃描與 Stage 3 逐閘精修前後，自動以真黑盒探測「關鍵錐高扇出閘複製分流」（cost 真下降才收），
   在不增加邏輯層數下解決高扇出負載與凸線負載瓶頸。
"""
from collections import Counter, defaultdict

import numpy as np

from . import characterize as C
from . import features as F
from . import netlist as N
from . import transforms as TR
from .netlist import Gate, Netlist

PROB_FN = {
    "and": lambda a, b: a * b,
    "or": lambda a, b: 1.0 - (1.0 - a) * (1.0 - b),
    "nand": lambda a, b: 1.0 - a * b,
    "nor": lambda a, b: (1.0 - a) * (1.0 - b),
    "xor": lambda a, b: a * (1.0 - b) + b * (1.0 - a),
    "xnor": lambda a, b: 1.0 - (a * (1.0 - b) + b * (1.0 - a)),
    "not": lambda a: 1.0 - a,
    "buf": lambda a: a,
}

_POP8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint16)
_ALL_ONES = np.full(16, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
_ALL_ZEROS = np.zeros(16, dtype=np.uint64)


def _popcount_u64(arr):
    return int(_POP8[arr.view(np.uint8)].sum())


def _indep_activities(nl_inputs, gates):
    """以獨立性假設（PI p=0.5）在 O(|G|) 拓撲序計算每顆閘輸出的切換活動率 2p(1-p)。"""
    drv = {g.out: g for g in gates}
    sinks = defaultdict(list)
    for g in gates:
        for x in g.ins:
            if x in drv:
                sinks[x].append(g)
    indeg = {g.out: sum(1 for x in g.ins if x in drv) for g in gates}
    q = [g for g in gates if indeg[g.out] == 0]
    p = {x: 0.5 for x in nl_inputs}
    p["1'b0"], p["1'b1"] = 0.0, 1.0
    act = {}
    while q:
        g = q.pop()
        fn = PROB_FN.get(g.typ)
        if fn is None:
            pv = 0.5
        elif len(g.ins) == 1:
            pv = fn(p.get(g.ins[0], 0.5))
        else:
            pv = fn(p.get(g.ins[0], 0.5), p.get(g.ins[1], 0.5))
        p[g.out] = pv
        act[g.out] = 2.0 * pv * (1.0 - pv)
        for s in sinks[g.out]:
            indeg[s.out] -= 1
            if indeg[s.out] == 0:
                q.append(s)
    return act


def _bitparallel_activities(nl_inputs, gates, fwd=None, n_words=16):
    """1,024 對隨機向量（16 × uint64）位元平行模擬：同時捕捉重匯聚相關切換率與層級差毛刺風險。"""
    n_vecs = float(64 * n_words)
    rng = np.random.default_rng(20241211)
    ones = np.full(n_words, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
    zeros = np.zeros(n_words, dtype=np.uint64)

    v0 = {"1'b0": zeros, "1'b1": ones}
    v1 = {"1'b0": zeros, "1'b1": ones}
    for x in nl_inputs:
        v0[x] = rng.integers(0, 1 << 64, size=n_words, dtype=np.uint64)
        v1[x] = rng.integers(0, 1 << 64, size=n_words, dtype=np.uint64)

    drv = {g.out: g for g in gates}
    sinks = defaultdict(list)
    for g in gates:
        for x in g.ins:
            if x in drv:
                sinks[x].append(g)
    indeg = {g.out: sum(1 for x in g.ins if x in drv) for g in gates}
    q = [g for g in gates if indeg[g.out] == 0]

    def eval_vec(typ, ins, store):
        a = store.get(ins[0], zeros)
        if typ == "buf":
            return a
        if typ == "not":
            return ~a
        b = store.get(ins[1], zeros)
        if typ == "and":
            return a & b
        if typ == "or":
            return a | b
        if typ == "nand":
            return ~(a & b)
        if typ == "nor":
            return ~(a | b)
        if typ == "xor":
            return a ^ b
        if typ == "xnor":
            return ~(a ^ b)
        return a

    act = {}
    while q:
        g = q.pop()
        y0 = eval_vec(g.typ, g.ins, v0)
        y1 = eval_vec(g.typ, g.ins, v1)
        v0[g.out] = y0
        v1[g.out] = y1
        tog = _popcount_u64(y0 ^ y1) / n_vecs
        # 若雙輸入到達層級相差 >= 2 且雙輸入同時翻轉，計入 unit-delay 毛刺轉態密度補償
        glitch = 0.0
        if fwd is not None and len(g.ins) == 2:
            l0 = fwd.get(g.ins[0], 0)
            l1 = fwd.get(g.ins[1], 0)
            if abs(l0 - l1) >= 2:
                da = v0.get(g.ins[0], zeros) ^ v1.get(g.ins[0], zeros)
                db = v0.get(g.ins[1], zeros) ^ v1.get(g.ins[1], zeros)
                glitch = 0.30 * (_popcount_u64(da & db) / n_vecs)
        act[g.out] = min(1.5, tog + glitch)
        for s in sinks[g.out]:
            indeg[s.out] -= 1
            if indeg[s.out] == 0:
                q.append(s)
    return act


def fit_ridge_surrogate(samples, cells, ridge_lambda=1.5, min_samples=24, min_r2=0.25):
    """從當前題目線上累積的 (cell_counts, cost) 樣本即時擬合 L2 正則化線性代理模型。

    回傳 dict[cell_name, predicted_marginal_weight]；若樣本數不足或非線性太強（R^2 < min_r2）則回傳 None，
    確保代理排序只在統計顯著時輔助加速，絕不誤導搜尋。
    """
    if not samples or len(samples) < min_samples:
        return None
    min_c = min(c for _, c in samples if c is not None and c > 0)
    # 濾除踩到硬性階梯懲罰（如 +4400 或 +2e7）的離群點，只擬合乾淨平滑盆地
    clean = [(cnt, float(c)) for cnt, c in samples if c is not None and 0 < c <= 8.0 * min_c]
    if len(clean) < min_samples:
        return None

    cell_names = sorted(cells.keys())
    c_idx = {name: j for j, name in enumerate(cell_names)}
    n, m = len(clean), len(cell_names)
    X = np.zeros((n, m + 1), dtype=np.float64)
    y = np.zeros(n, dtype=np.float64)
    for row_i, (cnt, cost) in enumerate(clean):
        y[row_i] = cost
        X[row_i, m] = 1.0  # intercept
        for cname, num in cnt.items():
            j = c_idx.get(cname)
            if j is not None:
                X[row_i, j] = float(num)

    y_var = float(np.var(y))
    if y_var < 1e-12:
        return None

    # 僅對有出現過的 cell 欄位求解，未出現欄位不給虛假權重
    seen_mask = X[:, :m].sum(axis=0) > 0
    active_cols = np.where(seen_mask)[0]
    if len(active_cols) < 2:
        return None

    cols = np.append(active_cols, m)
    Xa = X[:, cols]
    reg = np.eye(len(cols), dtype=np.float64) * ridge_lambda
    reg[-1, -1] = 1e-6  # 不懲罰常數截距項
    try:
        w = np.linalg.solve(Xa.T @ Xa + reg, Xa.T @ y)
    except np.linalg.LinAlgError:
        return None

    pred = Xa @ w
    r2 = 1.0 - float(np.mean((y - pred) ** 2)) / y_var
    if r2 < min_r2:
        return None
    return {cell_names[col_j]: float(w[k]) for k, col_j in enumerate(active_cols)}


def _weighted_levels(nl_inputs, gates, fo, cell_delay=None):
    """以學習到的或負載感知的相對延遲計算前向到達時間 fwd 與後向需求時間 bwd。"""
    drv = {g.out: g for g in gates}
    sinks = defaultdict(list)
    for g in gates:
        for x in g.ins:
            if x in drv:
                sinks[x].append(g)
    indeg = {g.out: sum(1 for x in g.ins if x in drv) for g in gates}
    q = [g for g in gates if indeg[g.out] == 0]
    topo = []
    fwd = {x: 0.0 for x in nl_inputs}
    fwd["1'b0"], fwd["1'b1"] = 0.0, 0.0
    while q:
        g = q.pop()
        topo.append(g)
        base_d = float(cell_delay.get(g.cell, 1.0)) if cell_delay else 1.0
        # 納入扇出負載對閘延遲的凸放大效應（對 STA 與 WLM 皆具物理單調性）
        f_out = max(1, fo[g.out])
        d_eff = base_d * (1.0 + 0.08 * (f_out - 1) + 0.004 * (f_out - 1) ** 2)
        fwd[g.out] = max((fwd.get(x, 0.0) for x in g.ins), default=0.0) + d_eff
        for s in sinks[g.out]:
            indeg[s.out] -= 1
            if indeg[s.out] == 0:
                q.append(s)

    max_arr = max((fwd.get(g.out, 1.0) for g in gates), default=1.0) or 1.0
    bwd = {}
    for g in reversed(topo):
        if not sinks[g.out]:
            bwd[g.out] = 0.0
        else:
            best_need = 0.0
            for s in sinks[g.out]:
                base_sd = float(cell_delay.get(s.cell, 1.0)) if cell_delay else 1.0
                fs = max(1, fo[s.out])
                sd_eff = base_sd * (1.0 + 0.08 * (fs - 1) + 0.004 * (fs - 1) ** 2)
                best_need = max(best_need, bwd.get(s.out, 0.0) + sd_eff)
            bwd[g.out] = best_need
    return fwd, bwd, max_arr


def _gate_metrics(nl, gates, cell_delay=None):
    """一次算齊每顆閘的 (span_ratio, fanout, correlated_activity, upstream_max_fanout)。"""
    cur = Netlist(nl.tops, nl.header, nl.inputs, nl.outputs, gates)
    fo = F.fanout_map(cur)
    hop_fwd, _ = C._levels(nl.inputs, gates)
    fwd, bwd, _ = _weighted_levels(nl.inputs, gates, fo, cell_delay=cell_delay)
    indep_act = _indep_activities(nl.inputs, gates)
    bp_act = _bitparallel_activities(nl.inputs, gates, fwd=hop_fwd)
    max_span = max((fwd.get(g.out, 1.0) + bwd.get(g.out, 0.0) for g in gates), default=1.0) or 1.0
    metrics = []
    for g in gates:
        span = fwd.get(g.out, 1.0) + bwd.get(g.out, 0.0)
        ratio = span / max_span
        f = fo[g.out]
        # 融合 80% 位元平行真實相關＋毛刺活動率 與 20% 解析獨立活動率，兼顧真實向量模擬與機率型估計器
        a = 0.80 * bp_act.get(g.out, 0.5) + 0.20 * indep_act.get(g.out, 0.5)
        up_fo = max((fo[x] for x in g.ins), default=1)
        metrics.append((ratio, f, a, up_fo))
    return metrics


def buckets(nl, gates, fine=False, cell_delay=None):
    """回傳 dict[bucket_key, list[gate_idx]]。fine=False 為 4×4 標準桶，fine=True 為 4D 物理細分桶。"""
    if not gates:
        return {}
    metrics = _gate_metrics(nl, gates, cell_delay=cell_delay)
    out = defaultdict(list)
    for i, (g, (ratio, f, a, up_fo)) in enumerate(zip(gates, metrics)):
        sb = 3 if ratio >= 0.92 else (2 if ratio >= 0.78 else (1 if ratio >= 0.55 else 0))
        fb = 0 if f <= 1 else (1 if f == 2 else (2 if f <= 4 else 3))
        if not fine:
            out[(g.typ, sb, fb)].append(i)
        else:
            ab = 2 if a >= 0.44 else (1 if a >= 0.22 else 0)
            ub = 1 if up_fo >= 6 else 0
            out[(g.typ, sb, fb, ab, ub)].append(i)
    return out


def _coarse_buckets(nl, gates, cell_delay=None):
    """粗分桶：(typ, crit_2, fo_2)，嚴格按桶內閘數由大到小排序，確保小呼叫預算優先覆蓋主體。"""
    if not gates:
        return []
    metrics = _gate_metrics(nl, gates, cell_delay=cell_delay)
    out = defaultdict(list)
    for i, (g, (ratio, f, _, _)) in enumerate(zip(gates, metrics)):
        cb = 1 if ratio >= 0.88 else 0
        fb = 1 if f >= 3 else 0
        out[(g.typ, cb, fb)].append(i)
    return sorted(out.items(), key=lambda kv: (-len(kv[1]), -kv[0][1], -kv[0][2], kv[0][0]))


def _fine_bucket_order(bk_items):
    """細分桶排序：兼顧關鍵路徑錐與大桶覆蓋率。"""
    return sorted(
        bk_items,
        key=lambda kv: (
            0 if kv[0][1] == 3 else (1 if len(kv[1]) >= 25 else 2),
            -len(kv[1]),
            -kv[0][1],
            -kv[0][2],
            kv[0][0],
        ),
    )


def _cand_list(by_type, cells, attr0, typ, cands, toxic_set, extra_keep=(), surrogate_weights=None):
    ns = sorted(by_type[typ], key=lambda n: N.cell_order_key(cells, n, attr0))
    if len(ns) > cands + 1:
        pick = np.linspace(0, len(ns) - 1, cands + 1).round().astype(int)
        chosen = {ns[i] for i in pick} | set(extra_keep)
        if surrogate_weights:
            # 確保代理模型預測該閘種最便宜的前 4 顆 cell 一定保留在候選清單內
            top_sur = sorted(ns, key=lambda n: surrogate_weights.get(n, float("inf")))[:4]
            chosen |= set(top_sur)
        ns = [c for c in ns if c in chosen]
    filtered = [c for c in ns if c not in toxic_set]
    if surrogate_weights:
        keep_set = set(extra_keep)
        filtered.sort(key=lambda c: (0 if c in keep_set else 1, surrogate_weights.get(c, float("inf"))))
    return filtered


def per_gate_sizing(nl, gates, cells, by_type, attr0, cost_fn, base_cost, max_calls,
                    shortlist=None, toxic=None, max_gates=450, toxic_ratio=2.0,
                    surrogate_weights=None):
    """對關鍵路徑、高扇出與高活動率熱點閘（小電路為全電路所有閘）做逐閘精確座標下降。"""
    if not gates or max_calls <= 0:
        return list(gates), base_cost, 0
    metrics = _gate_metrics(nl, gates)
    order = sorted(
        range(len(gates)),
        key=lambda i: (
            0 if metrics[i][0] >= 0.90 else (1 if (metrics[i][1] >= 4 or metrics[i][3] >= 8) else 2),
            -metrics[i][0],
            -metrics[i][1],
            -metrics[i][2],
            i,
        ),
    )
    if len(order) > max_gates:
        order = order[:max_gates]

    best_g, best_c, calls = list(gates), base_cost, 0
    toxic = toxic if toxic is not None else defaultdict(set)
    full_scan = len(gates) <= 220
    rounds = 2 if len(gates) <= 120 else 1

    for _ in range(rounds):
        improved = False
        for i in order:
            g = best_g[i]
            typ = g.typ
            if full_scan or not shortlist or not shortlist.get(typ):
                cands = _cand_list(by_type, cells, attr0, typ, 50, toxic[typ],
                                   surrogate_weights=surrogate_weights)
            else:
                cands = [c for c in shortlist[typ] if c not in toxic[typ]]
                if surrogate_weights:
                    cands.sort(key=lambda c: surrogate_weights.get(c, float("inf")))
            cur = g.cell
            for cell in cands:
                if cell == cur or cell in toxic[typ]:
                    continue
                if calls >= max_calls:
                    return best_g, best_c, calls
                g2 = list(best_g)
                g2[i] = Gate(typ, cell, g.inst, g.ins, g.out)
                c = cost_fn(g2)
                if c is None:
                    return best_g, best_c, calls
                calls += 1
                if c > max(best_c * toxic_ratio, best_c + 100.0):
                    toxic[typ].add(cell)
                    continue
                if c < best_c:
                    best_g, best_c, cur, improved = g2, c, cell, True
        if not improved:
            break
    return best_g, best_c, calls




def batch_binary_sizing(nl, gates, cells, by_type, attr0, cost_fn, base_cost, max_calls,
                        shortlist=None, toxic=None, surrogate_weights=None, toxic_ratio=2.0):
    """信賴域二分回退批次座標下降（Trust-Region Binary-Splitting Batch Coordinate Descent）。

    物理意義：
      在 5_1（1.2 萬閘）與 6_1（2.6 萬閘）等大電路上，每次只改 1 顆閘呼叫 1 次真 estimator 無法覆蓋全網表。
      本函式每次挑選 B 顆「不在同一直接驅動邊上、彼此獨立」的閘同時換上候選最優 cell（1 次呼叫抵 B 次）：
        - 若整批下降（c < best_c）：直接收下全部 B 顆升級，並擴大信賴域批次至 min(64, 1.25*B)！
        - 若整批變差（例如其中 1 顆閘剛好看觸發 +4400 階梯懲罰或 WNS/MaxCap 門檻，其餘 B-1 顆其實降分）：
          以二分法（Binary Splitting，最多遞迴 2 層拆為左半／右半）定位並隔離違規閘，救回乾淨半邊的降分成果！
    """
    if not gates or max_calls < 4 or len(gates) <= 180:
        return list(gates), base_cost, 0

    best_g, best_c, calls = list(gates), base_cost, 0
    toxic = toxic if toxic is not None else defaultdict(set)
    metrics = _gate_metrics(nl, best_g)

    # 為每顆閘挑選 1 顆最具潛力的目標升級 cell
    proposals = []
    for i, g in enumerate(best_g):
        if TR._is_protected(g):
            continue
        typ = g.typ
        cands = (
            [c for c in shortlist[typ] if c not in toxic[typ] and c != g.cell]
            if (shortlist and shortlist.get(typ))
            else [c for c in _cand_list(by_type, cells, attr0, typ, 12, toxic[typ],
                                        surrogate_weights=surrogate_weights) if c != g.cell]
        )
        if not cands:
            continue
        if surrogate_weights:
            cur_w = surrogate_weights.get(g.cell, 0.0)
            best_cand = min(cands, key=lambda c: surrogate_weights.get(c, float("inf")))
            est_gain = cur_w - surrogate_weights.get(best_cand, cur_w)
            # 若代理模型明確預測所有其他 cell 都更貴且該閘不在關鍵錐上，跳過不浪費批次額度
            if est_gain < -1e-6 and metrics[i][0] < 0.85:
                continue
        else:
            best_cand = cands[0]
            est_gain = 0.0
        # 優先順序：代理預測收益 > 關鍵路徑錐 / 高活動率
        prio = (
            -est_gain if surrogate_weights else 0.0,
            -metrics[i][2],
            -metrics[i][0],
            i,
        )
        proposals.append((prio, i, best_cand))

    if len(proposals) < 8:
        return best_g, best_c, calls
    proposals.sort(key=lambda z: z[0])

    def apply_patch(base_gates, patch_items):
        g2 = list(base_gates)
        for idx_g, new_cell in patch_items:
            gg = g2[idx_g]
            g2[idx_g] = Gate(gg.typ, new_cell, gg.inst, gg.ins, gg.out)
        return g2

    def binary_salvage(patch_items, depth=0):
        """當整批踩到某顆毒藥閘時，二分拆解救回乾淨降分的另一半（最多拆 2 層 = 4 等份以嚴控呼叫數）。"""
        nonlocal best_g, best_c, calls
        if len(patch_items) < 4 or depth >= 2 or calls >= max_calls:
            return False
        mid = len(patch_items) // 2
        halves = (patch_items[:mid], patch_items[mid:])
        any_ok = False
        for half in halves:
            if not half or calls >= max_calls:
                continue
            gh = apply_patch(best_g, half)
            ch = cost_fn(gh)
            if ch is None:
                return None
            calls += 1
            if ch < best_c:
                best_g, best_c = gh, ch
                any_ok = True
            elif depth + 1 < 2 and len(half) >= 8 and calls + 2 <= max_calls:
                # 只在明顯踩到硬懲罰（> 1.5x）時往下再二分一層揪出單一毒藥閘
                if ch > 1.5 * best_c:
                    st_sub = binary_salvage(half, depth + 1)
                    if st_sub is None:
                        return None
                    any_ok = any_ok or bool(st_sub)
        return any_ok

    batch_sz = 32 if len(best_g) > 4000 else 16
    pending = [(gi, c_target) for _, gi, c_target in proposals]
    while pending and calls < max_calls:
        # 抽取最多 batch_sz 顆彼此無直接父子驅動邊（driver-sink 獨立）的閘組成信賴域批次；被跳過的相鄰閘留待下一批
        batch = []
        next_pending = []
        batch_outs = set()
        batch_ins = set()
        for gi, c_target in pending:
            if len(batch) < batch_sz:
                gg = best_g[gi]
                if gg.out not in batch_ins and not any(x in batch_outs for x in gg.ins):
                    batch.append((gi, c_target))
                    batch_outs.add(gg.out)
                    batch_ins.update(gg.ins)
                    continue
            next_pending.append((gi, c_target))
        pending = next_pending
        if not batch:
            break

        g_try = apply_patch(best_g, batch)
        c_try = cost_fn(g_try)
        if c_try is None:
            return best_g, best_c, calls
        calls += 1
        if c_try < best_c:
            best_g, best_c = g_try, c_try
            batch_sz = min(64, max(8, int(batch_sz * 1.25)))
        else:
            st_sal = binary_salvage(batch, depth=0)
            if st_sal is None:
                return best_g, best_c, calls
            if not st_sal:
                batch_sz = max(6, batch_sz // 2)

    return best_g, best_c, calls


def bucket_sizing(nl, gates, cells, by_type, attr0, cost_fn, base_cost, max_calls, cands=14,
                  rounds=2, toxic_ratio=2.0, allow_per_gate=True, surrogate_weights=None,
                  allow_clone=True):
    """三階段 Coarse → Fine 4D（含線上代理排序與關鍵錐分流探測）→ Per-Gate Hotspot Sizing。"""
    if not gates or max_calls <= 0:
        return list(gates), base_cost, 0
    best_g, best_c, calls = list(gates), base_cost, 0
    toxic = defaultdict(set)
    winners = defaultdict(set)
    for g in best_g:
        if g.cell:
            winners[g.typ].add(g.cell)

    def sweep_buckets(bk_list, n_rounds, call_limit, cand_cap=cands):
        nonlocal best_g, best_c, calls
        for _ in range(n_rounds):
            improved = False
            for bk_key, idx in bk_list:
                if not idx:
                    continue
                typ = bk_key[0]
                ns = _cand_list(by_type, cells, attr0, typ, cand_cap, toxic[typ],
                                extra_keep=winners[typ], surrogate_weights=surrogate_weights)
                cur = Counter(best_g[i].cell for i in idx).most_common(1)[0][0]
                winners[typ].add(cur)
                for cell in ns:
                    if cell == cur or cell in toxic[typ]:
                        continue
                    if calls >= call_limit:
                        return False
                    g2 = list(best_g)
                    for i in idx:
                        gg = g2[i]
                        g2[i] = Gate(gg.typ, cell, gg.inst, gg.ins, gg.out)
                    c = cost_fn(g2)
                    if c is None:
                        return None
                    calls += 1
                    if c > max(best_c * toxic_ratio, best_c + 100.0):
                        toxic[typ].add(cell)
                        continue
                    if c < best_c:
                        best_g, best_c, cur, improved = g2, c, cell, True
                        winners[typ].add(cell)
            if not improved:
                break
        return True

    def probe_cloning(call_limit):
        """黑盒探測門控之關鍵錐高扇出閘複製分流（僅消耗 1～3 次呼叫，真變小才採納）。"""
        nonlocal best_g, best_c, calls
        if not allow_clone or calls + 2 > call_limit:
            return
        for min_fo in (6, 4):
            if calls >= call_limit:
                break
            g_cl = TR.clone_critical_fanout(nl, best_g, min_fo=min_fo)
            if len(g_cl) == len(best_g):
                continue
            c_cl = cost_fn(g_cl)
            if c_cl is None:
                return
            calls += 1
            if c_cl < best_c:
                gain = (best_c - c_cl) / max(best_c, 1e-12)
                best_g, best_c = g_cl, c_cl
                # 若高扇出切分帶來顯著降幅（>1%，如重度匯流排/WLM 題），再追切一輪深扇出樹
                if gain > 0.01 and calls < call_limit:
                    g_cl2 = TR.clone_critical_fanout(nl, best_g, min_fo=min_fo)
                    if len(g_cl2) != len(best_g):
                        c_cl2 = cost_fn(g_cl2)
                        if c_cl2 is None:
                            return
                        calls += 1
                        if c_cl2 < best_c:
                            best_g, best_c = g_cl2, c_cl2

    # Stage 1: Bulk-first 粗分桶（大電路預算緊時保留至少 45% 預算給 Stage 2/3）
    coarse_bk = _coarse_buckets(nl, best_g)
    coarse_cap = max(cands, 50) if max_calls >= 1200 else (8 if max_calls < 360 else cands)
    stage1_limit = max_calls if max_calls >= 900 else max(40, int(max_calls * 0.55))
    st = sweep_buckets(coarse_bk, 1, stage1_limit, cand_cap=coarse_cap)
    if st is None or calls >= max_calls:
        return best_g, best_c, calls

    # Stage 1.5: 換好乾淨 cell 後先探測一次高扇出複製分流，讓後續細分桶針對分流後的真實負載選 cell
    probe_cloning(max_calls)
    if calls >= max_calls:
        return best_g, best_c, calls

    # Stage 2: Fine 4D 物理細分桶（位元平行相關活動率 × 負載加權 Slack × Fanout × 上游負載）
    fine_bk = _fine_bucket_order(buckets(nl, best_g, fine=True).items())
    stage2_cap = max_calls
    if allow_per_gate and max_calls >= 180:
        stage2_cap = max(calls + 50, int(max_calls * (0.72 if len(best_g) <= 2500 else 0.80)))
    fine_cands = 6 if (surrogate_weights and max_calls < 500) else cands
    st = sweep_buckets(fine_bk, max(1, rounds), min(max_calls, stage2_cap), cand_cap=fine_cands)
    if st is None or calls >= max_calls:
        return best_g, best_c, calls

    # Stage 2.5: 信賴域二分回退批次座標下降（在中大電路上以 1 次呼叫推進 16~64 顆獨立閘，並自動二分隔離懲罰閘）
    rem_mid = max_calls - calls
    if allow_per_gate and len(best_g) > 220 and rem_mid >= 30:
        shortlist_b = {}
        for typ, ns_all in by_type.items():
            ordered = [c for c in sorted(ns_all, key=lambda n: N.cell_order_key(cells, n, attr0))
                       if c not in toxic[typ]]
            picks = list(winners[typ] - toxic[typ])
            if surrogate_weights and ordered:
                for cs in sorted(ordered, key=lambda n: surrogate_weights.get(n, float("inf")))[:4]:
                    if cs not in picks:
                        picks.append(cs)
            if ordered:
                for idx_p in (0, len(ordered) // 2, len(ordered) - 1):
                    if ordered[idx_p] not in picks:
                        picks.append(ordered[idx_p])
            shortlist_b[typ] = picks[:5]
        batch_cap = max(12, int(rem_mid * 0.45))
        best_g, best_c, kb = batch_binary_sizing(
            nl, best_g, cells, by_type, attr0, cost_fn, best_c, batch_cap,
            shortlist=shortlist_b, toxic=toxic, surrogate_weights=surrogate_weights,
            toxic_ratio=toxic_ratio,
        )
        calls += kb

    # Stage 3: 逐閘熱點精修（有了時間校準預算與線上代理排序，大電路 5_1/6_1 也能精準微調最關鍵的熱點閘！）
    rem = max_calls - calls
    if allow_per_gate and rem >= 25:
        shortlist = {}
        for typ, ns_all in by_type.items():
            ordered = [c for c in sorted(ns_all, key=lambda n: N.cell_order_key(cells, n, attr0))
                       if c not in toxic[typ]]
            picks = list(winners[typ] - toxic[typ])
            if surrogate_weights and ordered:
                for cs in sorted(ordered, key=lambda n: surrogate_weights.get(n, float("inf")))[:3]:
                    if cs not in picks:
                        picks.append(cs)
            if ordered:
                for idx_p in (0, len(ordered) // 2, len(ordered) - 1):
                    if ordered[idx_p] not in picks:
                        picks.append(ordered[idx_p])
            shortlist[typ] = picks[: (4 if max_calls < 500 else 6)]
        max_g = len(best_g) if len(best_g) <= 220 else min(450, max(12, rem // 2))
        if max_g >= 8:
            best_g, best_c, k3 = per_gate_sizing(
                nl, best_g, cells, by_type, attr0, cost_fn, best_c, max(1, rem - 2),
                shortlist=shortlist, toxic=toxic, max_gates=max_g, toxic_ratio=toxic_ratio,
                surrogate_weights=surrogate_weights,
            )
            calls += k3

    # 收尾確認分流與二元搜尋自接反相閘配額回收（把 est7 / spare-cell 免費允許的 ~5% 單輸入 not 額度全數榨乾）
    probe_cloning(max_calls)
    rem_end = max_calls - calls
    if rem_end >= 5:
        best_g, best_c, kr = TR.reclaim_self_gates_binary_search(
            nl, best_g, by_type, cost_fn, best_c, max_calls=min(18, rem_end),
        )
        calls += kr
    return best_g, best_c, calls
