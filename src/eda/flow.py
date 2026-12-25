"""一個 case 的完整流程：讀 netlist → ABC 最佳化與 mapping → 寫回比賽格式 → cec → estimator。"""
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path

from . import genlib as G
from . import netlist as N

ROOT = Path(__file__).resolve().parents[2]
ABC = os.environ.get("ABC_BIN", str(Path.home() / "tools/abc/abc"))
ABC_RC = Path(ABC).resolve().parent / "abc.rc"  # resyn2、compress2rs 等 alias 定義在這裡
LIB = ROOT / "testcases/lib/lib1.json"
EST_DIR = ROOT / "testcases/cost_estimators"


def _resolve_abc():
    """動態解析 ABC 執行檔與 abc.rc（支援提交目錄內附帶 ./abc 或環境變數 ABC_BIN，符合 Q13/Q27）。"""
    env_abc = os.environ.get("ABC_BIN")
    if env_abc and Path(env_abc).exists():
        p = Path(env_abc).resolve()
        return str(p), p.parent / "abc.rc"
    for cand in (ROOT / "abc", ROOT / "bin/abc", Path.home() / "tools/abc/abc"):
        if cand.exists():
            p = cand.resolve()
            return str(p), p.parent / "abc.rc"
    return ABC, ABC_RC


def resolve_estimator(est):
    """支援整數編號（1..8 / 201..203 自動搜尋 zoo_1207）或任意相對／絕對執行檔路徑（符合 Q12.1 / Q47）。"""
    if isinstance(est, int) or (isinstance(est, str) and est.strip().isdigit()):
        eid = int(str(est).strip())
        primary = EST_DIR / f"cost_estimator_{eid}"
        if primary.exists():
            return str(primary)
        for zdir in (
            ROOT / "sandbox/zoo_1207/rl_pack/estimators",
            ROOT / "sandbox/zoo_1207/est2",
        ):
            zc = zdir / f"cost_estimator_{eid}"
            if zc.exists():
                return str(zc.resolve())
        return str(primary)
    p = Path(str(est))
    if p.exists():
        return str(p.resolve())
    cand = EST_DIR / str(est)
    if cand.exists():
        return str(cand.resolve())
    return str(p)


def default_buf_cell(cells, gates=None):
    """不依賴 data_6_f 欄位名稱挑選合法 buf cell（優先沿用現有網表 buf，否則依首個數值屬性或序號）。"""
    if gates:
        for g in gates:
            if g.typ == "buf" and g.cell in cells:
                return g.cell
    attrs = N.numeric_attrs(cells)
    a0 = attrs[0] if attrs else None
    return min((n for n, c in cells.items() if c["cell_type"] == "buf"),
               key=lambda n: N.cell_order_key(cells, n, a0))


def run_abc(script, cwd, timeout=None):
    abc_bin, abc_rc = _resolve_abc()
    cmd = f'source -s "{abc_rc}"; {script}' if abc_rc.exists() else script
    r = subprocess.run([abc_bin, "-c", cmd], cwd=cwd,
                       capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0 or "cmd error" in r.stdout or "Error" in r.stdout:
        raise RuntimeError(f"ABC failed:\n{r.stdout}\n{r.stderr}")
    return r.stdout


# 秒；逾時或無法判定一律視為不等價。design 5 有些解的 cec 超過 600 秒，可用環境變數 CEC_TIMEOUT 調長
CEC_TIMEOUT = int(os.environ.get("CEC_TIMEOUT", 600))


def _cec_once(cmd, blif_a, blif_b, cwd, timeout):
    """跑一次 ABC 等價檢查指令。回傳 True（等價）/ False（不等價）/ None（逾時或 undecided）。"""
    try:
        out = run_abc(f"{cmd} {blif_a} {blif_b}", cwd, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None
    if "Networks are equivalent" in out:
        return True
    if "NOT EQUIVALENT" in out or "are NOT" in out:
        return False
    if "ndecided" in out or "NDECIDED" in out:
        return None
    raise RuntimeError(f"cannot read {cmd} result:" + chr(10) + out)


def cec(blif_a, blif_b, cwd, timeout=CEC_TIMEOUT):
    """組合等價檢查。先用 dcec（fraig 式 sweeping，design 5 上比 cec 快約 250 倍），
    最多用 1/4 的時間；undecided 或逾時才退回 cec 用剩下的時間。"""
    t0 = time.monotonic()
    ok = _cec_once("dcec", blif_a, blif_b, cwd, max(5, int(timeout / 4)))
    if ok is not None:
        return ok
    left = timeout - (time.monotonic() - t0)
    if left < 1:
        return None
    return _cec_once("cec", blif_a, blif_b, cwd, max(1, int(left)))


def estimate(netlist_path, est_id, lib=LIB):
    est_bin = resolve_estimator(est_id)
    with tempfile.NamedTemporaryFile(suffix=".out", delete=False) as f:
        out = f.name
    try:
        cmd = [est_bin, "-library", str(Path(lib).resolve()),
               "-netlist", str(Path(netlist_path).resolve()), "-output", out]
        if Path(est_bin).is_file() and not os.access(est_bin, os.X_OK):
            cmd = ["/bin/sh"] + cmd
        r = subprocess.run(cmd, capture_output=True, text=True, check=False)
        txt = Path(out).read_text().strip() if Path(out).exists() else ""
        m = re.search(r"cost\s*=\s*([-+0-9.eE]+)", txt)
        if r.returncode != 0 or not m:
            raise RuntimeError(f"estimator {est_id} failed on {netlist_path} "
                               f"(exit {r.returncode}): {r.stderr.strip()[:200]}")
        return float(m.group(1))
    finally:
        Path(out).unlink(missing_ok=True)


def abc_optimize(nl, gates, opt_script, map_cmd, cells, genlib_text=None, workdir=None):
    """把目前的 cell netlist 交給 ABC 重新最佳化與 mapping，回傳新的 Gate 列表。"""
    cur = N.Netlist(nl.tops, nl.header, nl.inputs, nl.outputs, gates)
    buf_cell = default_buf_cell(cells, gates)
    with tempfile.TemporaryDirectory(dir=workdir) as wd:
        wd = Path(wd)
        (wd / "cur.blif").write_text(N.to_blif(cur))
        (wd / "lib.genlib").write_text(genlib_text or G.make_genlib(cells))
        run_abc(f"read_blif cur.blif; {opt_script}; read_library lib.genlib; "
                f"{map_cmd}; write_blif mapped.blif", wd)
        new, consts = N.parse_mapped_blif((wd / "mapped.blif").read_text(), cells)
    text = N.write_cell_verilog(nl, new, consts, 0, buf_cell)
    return N.parse_verilog(text, cells).gates


def write_checked(orig_path, nl, gates, out_path, cells, top_index=0, workdir=None, timeout=None):
    """把 gates 以 nl 的 header 寫成比賽格式，和 orig_path 做 cec，通過才原子寫出。回傳是否通過。"""
    orig = N.parse_verilog(Path(orig_path).read_text(), cells)
    buf_cell = default_buf_cell(cells, gates)
    text = N.write_cell_verilog(nl, gates, {}, top_index, buf_cell)
    with tempfile.TemporaryDirectory(dir=workdir) as wd:
        wd = Path(wd)
        (wd / "orig.blif").write_text(N.to_blif(orig))
        (wd / "out.blif").write_text(N.to_blif(N.parse_verilog(text, cells)))
        ok = cec("orig.blif", "out.blif", wd, timeout=timeout or CEC_TIMEOUT)
    if ok:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(str(out_p) + ".tmp")
        tmp.write_text(text)
        tmp.replace(out_p)
    return ok


def synthesize(design_path, top_index, out_path, opt_script="strash; resyn2",
               map_cmd="map", cells=None, workdir=None, genlib_text=None):
    """跑一次「最佳化 + mapping」，寫出比賽格式的 Verilog。回傳 (cec 是否通過, 閘數)。"""
    cells = cells or N.load_library(LIB)
    orig = N.parse_verilog(Path(design_path).read_text(), cells)
    buf_cell = default_buf_cell(cells)

    with tempfile.TemporaryDirectory(dir=workdir) as wd:
        wd = Path(wd)
        (wd / "orig.blif").write_text(N.to_blif(orig))
        if opt_script is None:
            by_t = {t: sorted((n for n, c in cells.items() if c["cell_type"] == t),
                              key=lambda n: N.cell_order_key(cells, n))
                    for t in N.PRIMS}
            gates = [N.Gate(g.typ, by_t[g.typ][0], g.inst, g.ins, g.out) for g in orig.gates]
            consts = {}
        else:
            (wd / "lib.genlib").write_text(genlib_text or G.make_genlib(cells))
            run_abc(f"read_blif orig.blif; {opt_script}; read_library lib.genlib; "
                    f"{map_cmd}; write_blif mapped.blif", wd)
            gates, consts = N.parse_mapped_blif((wd / "mapped.blif").read_text(), cells)
        text = N.write_cell_verilog(orig, gates, consts, top_index, buf_cell)

        back = N.parse_verilog(text, cells)
        (wd / "out.blif").write_text(N.to_blif(back))
        ok = cec("orig.blif", "out.blif", wd)
    if ok:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(str(out_p) + ".tmp")
        tmp.write_text(text)
        tmp.replace(out_p)
    return ok, len(gates)
