"""結構探索多起點與自適應背景結構演化（零寫死、單一 process 同步合規）。

強化重點：
  1. 乾淨起點 Preset 修復：在去懲罰後的起點（如 est7 的 inv_to_nand 起點）上補測全域屬性 preset，
     立刻將預設 _1 cell 升級為最佳低成本 cell，避免後續結構映射與邊際量測建立在劣質 cell 上。
  2. 多目標技術映射（9 種 ABC 面積／邊際加權／剔除高價閘／時序感知映射 + EstCutMapper 相位感知優先切割映射），
     每個映射結果再串接五階段無損反相吸收（含半德摩根吞併）、成本驅動極性轉移（消除昂貴 xnor/and）與 nand/nor 自接變體。
  3. 豐富結構配方：除了 dlist（線性鏈 + 對數深度 Parallel-Prefix 樹）、&deepsyn、&mfs 外，
     加入保留 XOR 樹的 compress2rs / resub_deep，並在中小型電路上啟用 &rrr 與 &transduction。
  4. 自適應回合秒數與同 AND 數異構拓撲探索：小電路（如 1_1 的 68 AND）自動縮短單輪秒數以探索 9 倍以上種子，
     並對同最小 AND 數但不同拓撲的 AIG 進行映射比較。
"""
import atexit
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from src.eda import cutmap_est as CM
from src.eda import resub_exact as RE
from src.eda import flow
from src.eda import netlist as N
from src.eda import transforms as TR
from src.online import dlist as DLIST

STRUCT_DEFAULTS = {
    "struct": True,          # 是否做結構探索
    "struct_frac": 0.14,     # explore() 最多用掉總時間的多少比例
    "deep_T": 60,            # explore() 每次 &deepsyn 的秒數
    "struct_chain": True,    # explore() 在目前最小的候選上再做一輪
    "struct_switch": 0.85,   # 候選 cost < 0.85 × 探測起點才換起點；否則只放進精英池
    "use_cutmap": True,      # 對 <= 3500 AND 的 AIG 額外執行相位感知 Priority-Cut + Exact-Area 映射
    "cutmap_max_ands": 3500,
    "bg_workers": 2,         # 背景演化的獨立家族鏈數（bg_sync=True 下輪流單一 process 執行，嚴格 CPU <= 100%）
    "bg_T": 180,             # 大電路每輪 &deepsyn 秒數（中小電路自動按 AND 數縮放以增加種子多樣性）
    "bg_patience": 4,        # 連續幾輪沒進展後換種子重開
    "bg_sync": True,
    "bg_frac": 0.32,
    "bg_frac_max": 0.80,
    "bg_frac_step": 0.15,
    "bg_deep_flags": ["-t"],
    "bg_restarts": 5,
    **DLIST.DLIST_DEFAULTS,
}

DEEP = "strash; &get -n; &deepsyn -T {T} -S {S} {F}; &put"
MFS = "strash; &get -n; &dch; &if -K 6; &mfs; &st; &dch; &if -K 6; &mfs; &st; &put"
COMP_DCH = "strash; compress2rs; dch"
RESUB_DEEP = "strash; &get -n; &resub -K 12 -N 3; &resub -K 16 -N 2; &put"
RRR = "strash; &get -n; &rrr -X 2 -Y 2 -R {S} -T {T}; &put"
TRANSD = "strash; &get -n; &transduction -T 8 -R {S} -V 0; &put"
FX_SYNCH = "strash; fx; strash; &get -n; &synch2 -K 6; &put"
SYN_HEAVY = "strash; &get -n; &syn3; &syn4; &synch2 -K 6; &put"

MAPPINGS = [
    ("map", "unit", "strash", "map -a"),
    ("amap", "unit", "strash; dch", "amap"),
    ("nn_amap", "nn", "strash; dch", "amap"),
    ("nf", "unit", "strash", "&get -n; &nf; &put"),
    ("nf_est", "est", "strash", "&get -n; &dch; &nf -R 1000; &put"),
    ("nf_cheap", "est_cheap", "strash", "&get -n; &dch; &nf -R 1000; &put"),
    ("map_est", "est", "strash; dch", "map -a"),
    ("map_delay", "delay_est", "strash; dch", "map"),
    ("nf_delay", "delay_est", "strash", "&get -n; &dch; &nf; &put"),
    ("nf_choice", "est", "strash", "&get -n; &synch2 -K 6; &dch -f; &nf -R 1000; &put"),
    ("map_choice", "est", "strash; dch -f", "map -a"),
    ("map_delay_relax", "delay_est", "strash; dch", "map -F 1.15"),
]
AND_RE = re.compile(r"and\s*=\s*(\d+)")


def _aig(env, blif_text, opt, timeout):
    """ABC 化簡；回傳 (AIG 的 BLIF, AND 數) 或 None。"""
    try:
        with tempfile.TemporaryDirectory(dir=env.workdir) as wd:
            wd = Path(wd)
            (wd / "cur.blif").write_text(blif_text)
            out = flow.run_abc(f"read_blif cur.blif; {opt}; strash; write_blif aig.blif; print_stats", wd,
                               timeout=timeout)
            return (wd / "aig.blif").read_text(), int(AND_RE.findall(out)[-1])
    except (subprocess.TimeoutExpired, RuntimeError, FileNotFoundError, IndexError):
        return None


def _map(env, blif_text, assign, target, pre, mp, timeout):
    """把 AIG mapping 成 cell；回傳套好 assign 的 gates 或 None。"""
    if target in ("est", "est_cheap", "delay_est"):
        gl = env._estlib_genlib(None, assign, mode=target)
        if gl is None:
            return None
    else:
        saved = env.assign
        env.assign = dict(assign)
        gl = env._genlib(target)
        env.assign = saved
    try:
        with tempfile.TemporaryDirectory(dir=env.workdir) as wd:
            wd = Path(wd)
            (wd / "cur.blif").write_text(blif_text)
            (wd / "lib.genlib").write_text(gl)
            flow.run_abc(f"read_blif cur.blif; {pre}; read_library lib.genlib; {mp}; write_blif mapped.blif",
                         wd, timeout=timeout)
            new, consts = N.parse_mapped_blif((wd / "mapped.blif").read_text(), env.cells)
    except (subprocess.TimeoutExpired, RuntimeError, FileNotFoundError):
        return None
    text = N.write_cell_verilog(env.nl, new, consts, env.top, assign["buf"])
    return env._apply_assign(N.parse_verilog(text, env.cells).gates, assign)


def _upgrade_clean_start(runner):
    """補掃唯一屬性 preset 放進精英池並回傳最佳乾淨 assign；若起點為 abc_* 則保留原起點不強行覆蓋。"""
    env = runner.env
    gates0, assign0, cost0, _, _ = env._start_state
    orig_probe = str(env.start_probe or "")
    base_clean = TR.absorb_inverters(env.nl, gates0, assign0)
    seen_asg = {tuple(sorted(assign0.items()))}
    best = (cost0, gates0, dict(assign0), orig_probe)

    # 先檢查無損相位吸收本身在起點是否已改善
    c_abs = env._cost(base_clean)
    if c_abs is not None:
        runner.elite.add(env._gkey(base_clean), c_abs, base_clean, assign0)
        if c_abs < best[0]:
            best = (c_abs, base_clean, dict(assign0), f"{orig_probe}+abs")

    for k in range(len(env.attrs)):
        for pick, ptag in ((min, f"min{k}"), (max, f"max{k}")):
            a_attr = env.attrs[k]
            asg = {t: pick(ns, key=lambda n: (env.cells[n][a_attr], n)) for t, ns in env.by_type.items()}
            akey = tuple(sorted(asg.items()))
            if akey in seen_asg:
                continue
            seen_asg.add(akey)
            gg = env._apply_assign(base_clean, asg)
            c = env._cost(gg)
            if c is None:
                break
            runner.elite.add(env._gkey(gg), c, gg, asg)
            if c < best[0]:
                best = (c, gg, asg, f"{orig_probe}+{ptag}")

    if best[0] < cost0 and not orig_probe.startswith("abc_"):
        c_new, g_new, asg_new, tag_new = best
        env.restart_from(g_new, asg_new, c_new)
        env._start_state = (env.gates, env.assign, env.cost, env.feat, env._key)
        env.start_probe = tag_new
        runner.log("clean_start_upgraded", before=cost0, after=c_new, probe=tag_new)
    elif best[0] < cost0:
        runner.log("clean_start_seeded", before=cost0, elite_best=best[0], probe=best[3])
    return dict(best[2])


def polish_variants(env, gates, assign, label_prefix, use_absorb=True, weights=None, penalized=()):
    """對單一映射產出的 gates 產生無損相位吸收、成本極性轉移與反相器自接變體列表 [(label, gates)]。"""
    variants = [(label_prefix, gates)]
    base_g = gates
    if use_absorb:
        g_abs = TR.absorb_inverters(env.nl, gates, assign)
        variants.append((f"{label_prefix}+abs", g_abs))
        base_g = g_abs
        if weights:
            g_pol = TR.optimize_gate_polarities(env.nl, g_abs, weights, assign)
            g_pol = TR.absorb_inverters(env.nl, g_pol, assign)
            variants.append((f"{label_prefix}+pol", g_pol))
            base_g = g_pol
    if any(x.typ == "not" and not TR._is_protected(x) for x in base_g):
        if use_absorb and "nand" in assign:
            variants.append((f"{label_prefix}+inv_smart",
                             TR.not_to_self_gate_smart(env.nl, base_g, assign["nand"])))
        if "nand" in assign:
            g_nand = TR.not_to_self_gate(base_g, assign["nand"])
            if weights:
                g_nand = TR.optimize_gate_polarities(env.nl, g_nand, weights, assign)
            variants.append((f"{label_prefix}+inv_nand", g_nand))
        if "nor" in assign:
            g_nor = TR.not_to_self_gate(base_g, assign["nor"])
            if weights:
                g_nor = TR.optimize_gate_polarities(env.nl, g_nor, weights, assign)
            variants.append((f"{label_prefix}+inv_nor", g_nor))
    if use_absorb and len(base_g) <= 2600:
        g_rs = RE.gate_level_resub(env.nl, base_g, assign, weights=weights, penalized=penalized,
                                   max_gates=2600, window_size=32, max_rounds=2)
        if len(g_rs) < len(base_g) or g_rs != base_g:
            variants.append((f"{label_prefix}+resub", g_rs))
            base_g = g_rs
    if use_absorb and len(base_g) <= 4500:
        g_cl = TR.clone_critical_fanout(env.nl, base_g, min_fo=5)
        if len(g_cl) != len(base_g):
            variants.append((f"{label_prefix}+clone", g_cl))
    return variants


def add_structure(runner, blif_text, assign, name, seen, event="struct", timeout=300, allow_cutmap=True):
    """一個新結構：多種 ABC mapping + 相位感知 EstCutMapper，再經相位吸收與極性最佳化估 cost、放進精英池。"""
    env, out = runner.env, []
    use_absorb = runner.cfg.get("absorb", True)
    weights, penalized = env.clean_gate_weights(assign) if hasattr(env, 'clean_gate_weights') else (None, set())

    raw_mapped = []
    for mname, target, pre, mp in MAPPINGS:
        g = _map(env, blif_text, assign, target, pre, mp, timeout)
        if g is None:
            runner.log(event, name=f"{name}/{mname}", ok=False)
            continue
        raw_mapped.append((mname, g))

    if allow_cutmap and runner.cfg.get("use_cutmap", True) and weights is not None:
        max_ands = runner.cfg.get("cutmap_max_ands", 3500)
        inv_pen = 1.75 if "not" in penalized else 1.0
        g_cm = CM.map_blif_cutmap(env.nl, env.cells, blif_text, assign, weights, workdir=env.workdir,
                                  pre="strash; dch", K=3, C=8, kappa=0.6, inv_w=inv_pen,
                                  max_ands=max_ands, timeout=min(timeout, 120))
        if g_cm is not None:
            raw_mapped.append(("cutmap_est", g_cm))
        if "not" not in penalized:
            g_cmi = CM.map_blif_cutmap(env.nl, env.cells, blif_text, assign, weights, workdir=env.workdir,
                                       pre="strash; dch", K=3, C=8, kappa=0.2, inv_w=2.1,
                                       max_ands=min(max_ands, 2000), timeout=min(timeout, 90))
            if g_cmi is not None:
                raw_mapped.append(("cutmap_lowinv", g_cmi))
        # 中小電路（<= 1800 AND）額外啟用動態建表 K=4 超閘切割映射，自動組合最便宜的 4 輸入複合結構
        g_cm4 = CM.map_blif_cutmap(env.nl, env.cells, blif_text, assign, weights, workdir=env.workdir,
                                   pre="strash; dch", K=4, C=8, kappa=0.4, inv_w=inv_pen,
                                   max_ands=min(max_ands, 1800), timeout=min(timeout, 100))
        if g_cm4 is not None:
            raw_mapped.append(("cutmap_k4", g_cm4))
        # ε-鬆弛時序預算面積恢復（EstDelayCutMapper，描繪 Area-Delay 帕累托甜蜜點，對 est4/8 與隱藏 STA 極有效）
        regime = getattr(runner, "landscape_regime", "general")
        relaxes = (0.12, 0.25) if regime == "timing_load_pareto" else (0.15,)
        for rlx in relaxes:
            g_cmd = CM.map_blif_cutmap_delay(
                env.nl, env.cells, blif_text, assign, weights, relax=rlx, workdir=env.workdir,
                pre="strash; dch", K=3, C=8, kappa=0.3, inv_w=1.0,
                max_ands=max_ands, timeout=min(timeout, 110),
            )
            if g_cmd is not None:
                raw_mapped.append((f"cutmap_d{int(rlx*100)}", g_cmd))

    for mname, g in raw_mapped:
        for label, gg in polish_variants(env, g, assign, f"{name}/{mname}",
                                         use_absorb=use_absorb, weights=weights, penalized=penalized):
            k = env._gkey(gg)
            if k in seen:
                continue
            seen.add(k)
            c = env._cost(gg)
            if c is None:
                continue
            runner.elite.add(k, c, gg, assign)
            out.append((c, gg, label))
            runner.log(event, name=label, gates=len(gg), cost=c)
    return out


def explore(runner):
    """探測之後、搜尋之前：修復乾淨起點 cell，產生第一批多元結構候選放進精英池。回傳候選數。"""
    env, cfg = runner.env, runner.cfg
    deadline = runner.now() + cfg["struct_frac"] * cfg["time_limit"]
    orig_probe_cost = env._start_state[2]
    clean_assign = _upgrade_clean_start(runner)

    gates0, _, _, _, key0 = env._start_state
    assign = clean_assign
    aig0 = N.to_blif(N.Netlist(env.nl.tops, env.nl.header, env.nl.inputs, env.nl.outputs, gates0))
    seen = {key0}
    cands = []      # (cost, gates, label)
    aigs = []       # (AND 數, blif, 名稱)

    def left():
        return deadline - runner.now()

    def step(name, src, opt, allow_cm=True):
        if left() < 8:
            return
        t = time.monotonic()
        r = _aig(env, src, opt, timeout=max(5, int(left())))
        runner.log("struct_aig", name=name, ands=r[1] if r else None, seconds=round(time.monotonic() - t, 1))
        if r is None:
            return
        aigs.append((r[1], r[0], name))
        cands.extend(add_structure(runner, r[0], assign, name, seen,
                                   timeout=max(5, int(left())), allow_cutmap=allow_cm))

    def deep(s, fl=""):
        return DEEP.format(T=max(5, min(cfg["deep_T"], int(left() - 15))), S=s, F=fl)

    def run_orig_and_algebraic():
        if left() >= 15:
            r_orig = _aig(env, aig0, "strash", timeout=min(60, max(5, int(left()))))
            if r_orig is not None:
                aigs.append((r_orig[1], r_orig[0], "orig_aig"))
                cands.extend(add_structure(runner, r_orig[0], assign, "orig_aig", seen,
                                           timeout=min(180, max(5, int(left())))))
        step("compress2rs", aig0, COMP_DCH)
        step("resub_deep", aig0, RESUB_DEEP)

    def run_heavy_synth():
        step("deepsyn", aig0, deep(0, ""))
        step("deepsyn_t", aig0, deep(3, "-t"))
        step("fx_synch2", aig0, FX_SYNCH)
        step("mfs", aig0, MFS)

    # 1. decision list / 環狀 priority chain 偵測（同時產生線性鏈 dlist 與對數深度樹 dlist_prefix）
    if cfg.get("dlist", True):
        t = time.monotonic()
        budget = max(cfg.get("dlist_frac", 0.05) * cfg["time_limit"], cfg.get("dlist_min", 240))
        dl_deadline = t + min(budget, 0.2 * cfg["time_limit"])
        dl_list = DLIST.rebuild_all(env, gates0, dl_deadline, cfg,
                                    log=lambda msg: runner.log("dlist_msg", msg=msg))
        runner.log("dlist", ok=bool(dl_list),
                   ands=dl_list[0][2] if dl_list else None,
                   outputs=dl_list[0][3] if dl_list else None,
                   variants=[x[0] for x in dl_list],
                   seconds=round(time.monotonic() - t, 1))
        for tag, blif_dl, ands_dl, _ in dl_list:
            aigs.append((ands_dl, blif_dl, tag))
            cands.extend(add_structure(runner, blif_dl, assign, tag, seen, timeout=300))

    # 2~4. 大電路（> 5,000 閘，如 5_1、6_1）優先執行 &deepsyn 與 &mfs 壓縮 AIG，再補做保留 XOR 樹的代數化簡
    if len(gates0) > 5000:
        run_heavy_synth()
        run_orig_and_algebraic()
    else:
        run_orig_and_algebraic()
        run_heavy_synth()

    # 5. 中小型電路（<= 2500 AND，如 1_1, 2_1, 3_1）啟用 &rrr 與 &transduction 挖掘更小邏輯盆地
    min_ands_now = min((a[0] for a in aigs), default=len(gates0))
    if min_ands_now <= 2500 and left() >= 20:
        best_src = min(aigs, key=lambda x: x[0])[1] if aigs else aig0
        rrr_t = max(8, min(25, int(left() / 2)))
        step("rrr", best_src, RRR.format(S=1, T=rrr_t))
        if min_ands_now <= 400 and left() >= 12:
            step("transduction", best_src, TRANSD.format(S=1))

    if cfg["struct_chain"] and aigs and left() >= 25:
        n, src, name = min(aigs, key=lambda x: x[0])
        n0 = min((a[0] for a in aigs if a[2] in ("mfs", "orig_aig")), default=n)
        if n < 0.92 * n0:
            step(f"{name}+deepsyn", src, deep(7, "-t"))

    if cands:
        c, g, name = min(cands, key=lambda x: x[0])
        if c < env._start_state[2] and c < cfg["struct_switch"] * orig_probe_cost:
            env.restart_from(g, assign, c)
            env._start_state = (env.gates, env.assign, env.cost, env.feat, env._key)
            env.start_probe = f"struct:{name}"
    env.assign = dict(env._start_state[1])
    runner.struct_seen = seen
    best_aig = min(aigs, key=lambda x: x[0]) if aigs else None
    runner.struct_seed_aig = best_aig[1] if best_aig else aig0
    runner.struct_seed_ands = best_aig[0] if best_aig else None
    # 第二條背景鏈優先選淺層／保留 XOR 的家族（dlist_prefix 或 compress2rs/orig_aig）
    alt = min((a for a in aigs if a[2] == "dlist_prefix"), key=lambda x: x[0], default=None)
    if alt is None:
        alt = min((a for a in aigs if a[2] in ("compress2rs", "resub_deep", "mfs") and not a[2].startswith("dlist")),
                  key=lambda x: x[0], default=None)
    if alt is None:
        alt = min((a for a in aigs if not a[2].startswith("dlist")), key=lambda x: x[0], default=None)
    if best_aig is not None and best_aig[2] != (alt[2] if alt else None) and alt is not None:
        runner.struct_seed_alt = (alt[1], alt[0])
    return len(cands)


class BgStruct:
    """背景結構縮小：bg_workers 條鏈在各自家族的 AIG 上單一 process 輪流演化（自適應回合秒數）。"""

    def __init__(self, runner):
        self.r = runner
        env, cfg = runner.env, runner.cfg
        self.dir = Path(tempfile.mkdtemp(prefix="bgstruct_", dir=env.workdir))
        atexit.register(self.stop)
        seed_aig = getattr(runner, "struct_seed_aig", None) or N.to_blif(
            N.Netlist(env.nl.tops, env.nl.header, env.nl.inputs, env.nl.outputs, env._start_state[0]))
        self.seen = getattr(runner, "struct_seen", set())
        self.aig_hashes = {hash(seed_aig)}
        self.chains = []
        alt = getattr(runner, "struct_seed_alt", None)
        if alt is not None:
            self.aig_hashes.add(hash(alt[0]))
        for i in range(cfg["bg_workers"]):
            d = self.dir / f"c{i}"
            d.mkdir()
            fam = 1 if (alt is not None and i % 2 == 1) else 0
            (d / "best.blif").write_text(alt[0] if fam else seed_aig)
            self.chains.append({"dir": d, "best": alt[1] if fam else getattr(runner, "struct_seed_ands", None),
                                "fam": fam, "stall": 0, "round": 0,
                                "seed": 1 + 37 * i + 13 * getattr(runner, "seed", 0), "restarts": 0,
                                "proc": None, "done": False, "idx": i})
        self.sync = cfg.get("bg_sync", True)
        self.flags = cfg.get("bg_deep_flags") or [""]
        self.spent = 0.0
        self.t_start = runner.now()
        self.next_chain = 0
        self.frac = cfg.get("bg_frac", 0.32)
        if not self.sync:
            for c in self.chains:
                self._launch(c)

    def _round_T(self, c, left):
        """依電路規模自適應縮放單輪秒數：小電路快速換種子多探異構拓撲，大電路保留長時深搜。"""
        b = c["best"]
        base_T = self.r.cfg["bg_T"]
        if b is not None and b <= 150:
            base_T = min(base_T, 18)
        elif b is not None and b <= 2200:
            base_T = min(base_T, 60)
        return int(min(base_T, left))

    def _script(self, c):
        left = self.r.search_deadline() - self.r.now() - 45
        if c["done"] or left < 15:
            c["done"] = True
            return None
        T = self._round_T(c, left)
        if T < 6:
            c["done"] = True
            return None
        c["round"] += 1
        s = (c["seed"] + 7 * c["round"]) % 127 + 1
        b = c["best"]
        # 五種正交合成引擎輪轉（&deepsyn / &rrr / &transduction / fx+&synch2 / &syn3+&syn4），避免單一算子飽和
        if b is not None and b <= 2200 and (c["round"] % 4 == 0):
            body = RRR.format(S=s, T=max(6, T))
        elif b is not None and b <= 250 and (c["round"] % 4 == 2):
            body = TRANSD.format(S=s)
        elif c["round"] % 5 == 3:
            body = FX_SYNCH if (b is None or b <= 18000) else SYN_HEAVY
        elif c["round"] % 5 == 4:
            body = SYN_HEAVY
        else:
            fl = self.flags[(c["idx"] + c["round"]) % len(self.flags)]
            body = DEEP.format(T=T, S=s, F=fl)
        return (f"source -s \"{flow.ABC_RC}\"; read_blif best.blif; {body}; strash; "
                f"write_blif next.blif; print_stats"), T

    def _launch(self, c):
        sc = self._script(c)
        if sc is None:
            return
        c["proc"] = subprocess.Popen([flow.ABC, "-c", sc[0]], cwd=c["dir"], stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, text=True)
        c["t"] = time.monotonic()

    def poll(self):
        if self.sync:
            return self._poll_sync()
        for i, c in enumerate(self.chains):
            p = c["proc"]
            if c["done"] or p is None or p.poll() is None:
                continue
            out = p.stdout.read()
            c["proc"] = None
            self._finish(i, c, out, p.returncode)
            self._launch(c)

    def _poll_sync(self):
        elapsed = self.r.now() - self.t_start
        if self.spent > self.frac * max(elapsed, 1.0):
            return
        live = [i for i, c in enumerate(self.chains) if not c["done"]]
        if not live:
            return
        n = len(self.chains)
        i = min(live, key=lambda j: (self.chains[j]["round"] > 0, self.chains[j]["stall"],
                                     self.chains[j]["best"] if self.chains[j]["best"] is not None else 1 << 60,
                                     (j - self.next_chain) % n))
        self.next_chain = (i + 1) % len(self.chains)
        c = self.chains[i]
        sc = self._script(c)
        if sc is None:
            return
        c["t"] = time.monotonic()
        try:
            r = subprocess.run([flow.ABC, "-c", sc[0]], cwd=c["dir"], capture_output=True, text=True,
                               timeout=sc[1] + 60)
            out, rc = r.stdout, r.returncode
        except subprocess.TimeoutExpired:
            out, rc = "", -1
        self.spent += time.monotonic() - c["t"]
        before = self._elite_best()
        self._finish(i, c, out, rc)
        cfg = self.r.cfg
        if self._elite_best() < before:
            self.frac = min(cfg.get("bg_frac_max", 0.8), self.frac + cfg.get("bg_frac_step", 0.15))
        elif c["stall"] > 0:
            self.frac = max(cfg.get("bg_frac", 0.32), self.frac - cfg.get("bg_frac_step", 0.15))
        self.r.log("struct_bg_frac", frac=round(self.frac, 2), spent=round(self.spent, 1))

    def _elite_best(self):
        top = self.r.elite.sorted()
        return top[0][1][0] if top else float("inf")

    def _finish(self, i, c, out, returncode):
        m = AND_RE.findall(out)
        nxt_path = c["dir"] / "next.blif"
        n = int(m[-1]) if m and returncode == 0 and nxt_path.exists() else None
        strict_imp = n is not None and (c["best"] is None or n < c["best"])
        # 小電路上（如 1_1 的 68 AND），同 AND 數但不同拓撲常能映射出少 2～4 顆 cell 的更優解
        iso_novel = False
        nxt_text = None
        if n is not None and not strict_imp and c["best"] is not None and c["best"] <= 220 and n <= c["best"] + 1:
            nxt_text = nxt_path.read_text()
            h = hash(nxt_text)
            if h not in self.aig_hashes:
                self.aig_hashes.add(h)
                iso_novel = True

        self.r.log("struct_bg", chain=i, round=c["round"], ands=n, improved=strict_imp,
                   iso_novel=iso_novel, seconds=round(time.monotonic() - c["t"], 1))
        if strict_imp or iso_novel:
            if nxt_text is None:
                nxt_text = nxt_path.read_text()
            self.aig_hashes.add(hash(nxt_text))
            if strict_imp or n <= c["best"]:
                c["best"] = min(c["best"], n) if c["best"] is not None else n
                nxt_path.replace(c["dir"] / "best.blif")
            if strict_imp:
                c["stall"] = 0
            else:
                c["stall"] += 1
            top = self.r.elite.sorted()
            assign = top[0][1][2] if top else self.r.env._start_state[1]
            add_structure(self.r, nxt_text, assign, f"bg{i}r{c['round']}",
                          self.seen, event="struct_bg_add")
            if c["stall"] >= self.r.cfg["bg_patience"]:
                self._restart_or_stop(i, c)
        else:
            c["stall"] += 1
            if c["stall"] >= self.r.cfg["bg_patience"]:
                self._restart_or_stop(i, c)

    def _restart_or_stop(self, i, c):
        if c["restarts"] >= self.r.cfg.get("bg_restarts", 0):
            c["done"] = True
            return
        src = min((x for x in self.chains if x["best"] is not None and x.get("fam", 0) == c.get("fam", 0)),
                  key=lambda x: x["best"], default=c)
        if src is not c:
            (c["dir"] / "best.blif").write_text((src["dir"] / "best.blif").read_text())
            c["best"] = src["best"]
        c["restarts"] += 1
        c["stall"] = 0
        c["seed"] += 17 + 29 * c["restarts"]
        self.r.log("struct_bg_restart", chain=i, restarts=c["restarts"], ands=c["best"])

    def stop(self):
        for c in getattr(self, "chains", ()):
            if c.get("proc") is not None and c["proc"].poll() is None:
                c["proc"].kill()
                c["proc"].wait()
        if getattr(self, "dir", None) is not None:
            shutil.rmtree(self.dir, ignore_errors=True)
