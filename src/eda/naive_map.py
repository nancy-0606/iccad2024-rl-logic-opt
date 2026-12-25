#!/usr/bin/env python3
"""把原始 netlist（and/or/xor... 基本閘）逐一換成 library cell。

每個基本閘直接對應到同種類的一個 cell（預設 <type>_1），不做任何最佳化。
用途：取得「原始 cost」，以及當作最簡單的合法輸出。
解析與輸出都用 netlist.py，pin 順序（基本閘 Y,A,B → cell A,B,Y）在那裡處理。

用法：
  python3 src/eda/naive_map.py -netlist testcases/netlists/design1.v \
      -library testcases/lib/lib1.json -output out.v [--top 0|1|2] [--cell-suffix 1]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.eda import netlist as N  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-netlist", required=True)
    ap.add_argument("-library", required=True)
    ap.add_argument("-output", required=True)
    ap.add_argument("--top", type=int, default=0, help="使用第幾個 top module 名稱（0、1、2）")
    ap.add_argument("--cell-suffix", default="1", help="每種閘用 <type>_<suffix> 這個 cell")
    a = ap.parse_args()

    cells = N.load_library(a.library)
    nl = N.parse_verilog(Path(a.netlist).read_text(), cells)
    if a.top >= len(nl.tops):
        sys.exit(f"top index {a.top} out of range: {nl.tops}")
    gates = []
    for g in nl.gates:
        cell = f"{g.typ}_{a.cell_suffix}"
        if cell not in cells:
            sys.exit(f"cell {cell} not in library")
        gates.append(N.Gate(g.typ, cell, g.inst, g.ins, g.out))
    buf = min((n for n, c in cells.items() if c["cell_type"] == "buf"), key=lambda n: n)
    Path(a.output).write_text(N.write_cell_verilog(nl, gates, {}, a.top, buf))


if __name__ == "__main__":
    main()
