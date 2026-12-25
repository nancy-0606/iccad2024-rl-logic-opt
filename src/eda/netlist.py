"""比賽格式 netlist 的讀寫，以及和 ABC（BLIF）之間的轉換。

支援兩種輸入（符合官方 Q&A Q8/Q14/Q15/Q16/Q19/Q22/Q25/Q34/Q39/Q42）：
  - 原始 netlist：and/or/nand/nor/xor/xnor/not/buf 基本閘，pin 順序 (Y, A, B) 或依名稱映射
  - cell netlist：library cell（格式 {gate_type}_{number}），pin 順序 (A, B, Y) 或依名稱映射
  - library 解析：除 cell_name 與 cell_type 外，不假設屬性欄位名稱或 _f/_i 字尾，自動解析任意數量的整數與浮點屬性。
常數 1'b0、1'b1 可以出現在閘的輸入。
"""
import json
import math
import re
from dataclasses import dataclass, field

PRIMS = ("and", "or", "nand", "nor", "xor", "xnor", "not", "buf")
CONST = {"1'b0": "0", "1'b1": "1"}
OUT_PIN_NAMES = {"Y", "O", "OUT", "Z", "ZN", "Q", "QN", "SO"}

# 每種閘在 BLIF 中的 on-set
BLIF_ROWS = {
    "and": ["11 1"],
    "or": ["1- 1", "-1 1"],
    "nand": ["0- 1", "-0 1"],
    "nor": ["00 1"],
    "xor": ["01 1", "10 1"],
    "xnor": ["00 1", "11 1"],
    "not": ["0 1"],
    "buf": ["1 1"],
}


@dataclass
class Gate:
    typ: str          # 閘種類（and、or...）
    cell: str | None  # library cell 名稱；原始 netlist 為 None
    inst: str
    ins: list
    out: str


@dataclass
class Netlist:
    tops: list            # top module 名稱；第 0 個是檔案中有效的那個
    header: str           # module 行到 input/output 宣告為止的原文（不含 wire）
    inputs: list
    outputs: list
    gates: list = field(default_factory=list)


def _parse_attr_val(k, v):
    if k in ("cell_name", "cell_type"):
        return str(v)
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, int):
        return v
    if isinstance(v, float):
        return v
    if k.endswith("_f"):
        return float(v)
    if k.endswith("_i"):
        return int(float(v))
    if isinstance(v, str):
        s = v.strip()
        if re.match(r"^[+-]?\d+$", s):
            return int(s)
        try:
            fv = float(s)
            if math.isfinite(fv):
                return fv
        except ValueError:
            pass
    return v


def load_library(path):
    """讀取 JSON 格式 library，相容任意欄位名稱與任意數量之 int/float 屬性（Q8, Q15.1, Q42）。"""
    with open(path) as f:
        lib = json.load(f)
    cells = {}
    for c in lib["cells"]:
        attrs = {k: _parse_attr_val(k, v) for k, v in c.items()}
        cells[c["cell_name"]] = attrs
    return cells


def numeric_attrs(cells):
    """回傳 library 所有數值型屬性欄位名稱（保留原 JSON 欄位順序，無須依賴 _f/_i 字尾）。"""
    if not cells:
        return []
    first = next(iter(cells.values()))
    out = []
    for k, v in first.items():
        if k in ("cell_name", "cell_type") or k.startswith("_"):
            continue
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            if all(isinstance(c.get(k), (int, float)) and math.isfinite(float(c[k])) for c in cells.values()):
                out.append(k)
    return out


def cell_order_key(cells, name, attr=None):
    """通用 cell 排序鍵：優先依指定數值屬性排序，若無屬性則依 Q34 {gate_type}_{number} 序號排序。"""
    m = re.search(r"_(\d+)$", name)
    idx = int(m.group(1)) if m else 0
    if attr and attr in cells.get(name, {}):
        return (float(cells[name][attr]), idx, name)
    return (idx, name)


def _names(s):
    return [x for x in re.split(r"[\s,]+", s.strip()) if x]


def _split_pins(args_str, is_prim, want):
    """支援位置連接與命名連接 .port(net)（符合 Q16 / Q25）。"""
    raw = [p.strip() for p in args_str.split(",") if p.strip()]
    if len(raw) != want:
        raise ValueError(f"expected {want} pins, got {len(raw)}: {args_str[:80]}")
    if not raw[0].startswith("."):
        if is_prim:
            return raw[1:], raw[0]
        return raw[:-1], raw[-1]
    named = []
    for p in raw:
        m = re.match(r"^\.\s*(\w+)\s*\(\s*([^)]+?)\s*\)$", p)
        if not m:
            raise ValueError(f"cannot parse named pin: {p}")
        named.append((m.group(1), m.group(2).strip()))
    out_net = None
    ins = []
    for pname, pnet in named:
        if pname.upper() in OUT_PIN_NAMES and out_net is None:
            out_net = pnet
        else:
            ins.append(pnet)
    if out_net is None:
        if is_prim:
            out_net, ins = named[0][1], [x[1] for x in named[1:]]
        else:
            out_net, ins = named[-1][1], [x[1] for x in named[:-1]]
    return ins, out_net


def parse_verilog(text, cells=None):
    """讀比賽格式的 Verilog。cells 是 load_library 的結果，用來辨識 cell 種類。"""
    clean_no_block = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    tops = re.findall(r"^\s*(?://\s*)?module\s+(\w+)", clean_no_block, re.M)
    body = re.sub(r"//[^\n]*", "", clean_no_block)
    stmts = [s.strip() for s in body.split(";")]

    inputs, outputs, gates = [], [], []
    header_parts = []
    for s in stmts:
        if not s or s == "endmodule":
            continue
        kw = s.split(None, 1)[0]
        if kw == "module":
            header_parts.append(s)
        elif kw == "input":
            inputs += _names(s[len("input"):])
            header_parts.append(s)
        elif kw == "output":
            outputs += _names(s[len("output"):])
            header_parts.append(s)
        elif kw == "wire":
            pass
        elif kw == "endmodule":
            pass
        else:
            m = re.match(r"(\w+)\s+(\w+)\s*\((.*)\)\s*$", s, re.S)
            if not m:
                raise ValueError(f"cannot parse statement: {s[:80]}")
            name, inst, args = m.groups()
            is_prim = name in PRIMS
            if is_prim:
                typ = name
            elif cells and name in cells:
                typ = cells[name]["cell_type"]
            else:
                # Q34 保底：若未傳 cells 但名稱符合 {gate_type}_{number}
                pfx = name.rsplit("_", 1)[0] if "_" in name else ""
                if cells is None and pfx in PRIMS and name.rsplit("_", 1)[1].isdigit():
                    typ = pfx
                else:
                    raise ValueError(f"unknown gate/cell: {name}")
            want = 2 if typ in ("not", "buf") else 3
            ins, out_net = _split_pins(args, is_prim=is_prim, want=want)
            gates.append(Gate(typ, None if is_prim else name, inst, ins, out_net))
    header = " ;\n".join(header_parts) + " ;\n"
    return Netlist(tops, header, inputs, outputs, gates)


def to_blif(nl, model="top"):
    """轉成 BLIF（每個閘一個 .names），給 ABC 讀。"""
    lines = [f".model {model}", ".inputs " + " ".join(nl.inputs),
             ".outputs " + " ".join(nl.outputs)]
    used_const = set()

    def net(x):
        if x in CONST:
            used_const.add(x)
            return "__const" + CONST[x]
        return x

    for g in nl.gates:
        lines.append(".names " + " ".join(net(i) for i in g.ins) + " " + net(g.out))
        lines += BLIF_ROWS[g.typ]
    for c in sorted(used_const):
        lines.append(f".names __const{CONST[c]}")
        if CONST[c] == "1":
            lines.append("1")
    lines.append(".end")
    return "\n".join(lines) + "\n"


def parse_mapped_blif(text, cells):
    """讀 ABC map 後 write_blif 的結果（.gate 行），回傳 Gate 列表與常數 net。"""
    text = re.sub(r"\\\n", " ", text)
    gates, const_nets = [], {}
    for line in text.splitlines():
        t = line.split()
        if not t or t[0] != ".gate":
            if t and t[0] == ".names":
                raise ValueError("mapped BLIF still contains .names: " + line)
            continue
        cell = t[1]
        pins = dict(p.split("=", 1) for p in t[2:])
        if cell in ("__CONST0", "__CONST1"):
            const_nets[pins["Y"]] = "1'b0" if cell == "__CONST0" else "1'b1"
            continue
        typ = cells[cell]["cell_type"]
        ins = [pins["A"]] if typ in ("not", "buf") else [pins["A"], pins["B"]]
        gates.append(Gate(typ, cell, f"g{len(gates)}", ins, pins["Y"]))
    return gates, const_nets


def write_cell_verilog(orig, gates, const_nets, top_index, buf_cell):
    """用原始 netlist 的 header（top-module 與 PI/PO 宣告原樣保留，符合 Q19/Q39）寫出 cell netlist。"""
    idx = top_index if 0 <= top_index < len(orig.tops) else 0
    header = re.sub(r"\bmodule\s+\w+", f"module {orig.tops[idx]}", orig.header, count=1)
    ports = set(orig.inputs) | set(orig.outputs)
    used_insts = {g.inst for g in gates}

    def net(x):
        return const_nets.get(x, x)

    body, wires, n = [], [], len(gates)
    for g in gates:
        body.append(f"    {g.cell} {g.inst} ( {' , '.join(net(i) for i in g.ins + [g.out])} );")
    # 由常數直接驅動的 PO：接一個 buffer
    for po in orig.outputs:
        if po in const_nets:
            while f"g{n}" in used_insts:
                n += 1
            used_insts.add(f"g{n}")
            body.append(f"    {buf_cell} g{n} ( {const_nets[po]} , {po} );")
            n += 1
    seen = set()
    for g in gates:
        for x in g.ins + [g.out]:
            if x not in ports and x not in const_nets and x not in CONST and x not in seen:
                seen.add(x)
                wires.append(x)
    out = [header.rstrip()]
    if wires:
        out.append("    wire " + " , ".join(wires) + " ;")
    out += body
    out.append("endmodule")
    return "\n".join(out) + "\n"
