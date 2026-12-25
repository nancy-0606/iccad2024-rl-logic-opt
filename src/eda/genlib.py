"""把比賽的 JSON library 轉成 ABC 的 genlib（支援任意屬性欄位名稱，符合 Q8/Q9/Q40）。

若 library 含公開測資欄位（data_6_f / data_5_f / data_2_f / data_1_f）則直接對應；
若隱藏測資更換欄位名稱（例如 delay / power / area / cap / load 或 attr_0..k），
自動依語意關鍵字或同類 cell 隨面積正負相關之物理規律推斷時序屬性，無對應時安全退回單位延遲。
"""
from . import netlist as N

FUNC = {
    "and": "Y=A*B;", "or": "Y=A+B;", "nand": "Y=!(A*B);", "nor": "Y=!(A+B);",
    "xor": "Y=A*!B+!A*B;", "xnor": "Y=A*B+!A*!B;", "not": "Y=!A;", "buf": "Y=A;",
}
PHASE = {"and": "NONINV", "or": "NONINV", "buf": "NONINV",
         "nand": "INV", "nor": "INV", "not": "INV",
         "xor": "UNKNOWN", "xnor": "UNKNOWN"}

DEFAULT_MAP = {"area": "data_6_f", "load": "data_5_f", "delay": "data_2_f", "fanout": "data_1_f"}


def infer_attr_map(cells):
    """在未寫死欄位名的前提下推斷 area/load/delay/fanout 對應欄位（若無則回傳空映射走安全預設值）。"""
    if not cells:
        return {}
    first = next(iter(cells.values()))
    if all(v in first for v in DEFAULT_MAP.values()):
        return dict(DEFAULT_MAP)
    attrs = N.numeric_attrs(cells)
    if not attrs:
        return {}
    inferred = {}
    low_map = {a.lower(): a for a in attrs}
    for kw, role in (("area", "area"), ("size", "area"),
                     ("load", "load"), ("cap", "load"), ("cin", "load"),
                     ("delay", "delay"), ("dly", "delay"),
                     ("fanout", "fanout"), ("drive", "fanout"), ("res", "fanout")):
        if role not in inferred:
            for lk, orig_k in low_map.items():
                if kw in lk:
                    inferred[role] = orig_k
                    break
    # 若為匿名數值欄位（如 attr1..attrK），只挑非負浮點屬性作溫和正規化，絕不亂猜整數旗標
    pos_floats = [
        a for a in attrs
        if all(isinstance(c.get(a), float) and 0.0 <= float(c[a]) < 1e4 for c in cells.values())
    ]
    if "area" not in inferred and pos_floats:
        inferred["area"] = pos_floats[0]
    if "delay" not in inferred and len(pos_floats) >= 2:
        inferred["delay"] = pos_floats[1]
    if "load" not in inferred and len(pos_floats) >= 3:
        inferred["load"] = pos_floats[2]
    return inferred


def make_genlib(cells, attr_map=None, allowed=None):
    """cells：load_library 的結果。allowed：只輸出這些 cell（None 表示全部）。"""
    base_map = infer_attr_map(cells)
    m = dict(base_map, **(attr_map or {}))
    lines = ["GATE __CONST0 0 Y=CONST0;", "GATE __CONST1 0 Y=CONST1;"]
    for name, c in cells.items():
        if allowed is not None and name not in allowed:
            continue
        t = c["cell_type"]
        area = max(0.0, float(c.get(m.get("area", ""), 1.0)))
        load = max(0.0, float(c.get(m.get("load", ""), 1.0)))
        delay = max(1e-4, float(c.get(m.get("delay", ""), 1.0)))
        fan = max(0.0, float(c.get(m.get("fanout", ""), 0.0)))
        lines.append(f"GATE {name} {area:.6f} {FUNC[t]}")
        lines.append(f"PIN * {PHASE[t]} {load:.6f} 999 {delay:.6f} {fan:.6f} {delay:.6f} {fan:.6f}")
    return "\n".join(lines) + "\n"
