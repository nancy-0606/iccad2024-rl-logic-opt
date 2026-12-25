#!/usr/bin/env python3
"""比賽規則下跑一個 case（單一 process、嚴格單執行緒 CPU <= 100%、牆鐘時間上限）。

同時支援兩種命令列格式：
  1. 官方 ICCAD 2024 Problem A 評測格式（Q47 / Q48）：
     ./cadaxxxx_final -cost_function <est_bin> -library <lib.json> -netlist <in.v> -output <out.v>
  2. 專題內部實驗格式（完全相容 eval_online.py）：
     .venv/bin/python scripts/run_case.py --netlist testcases/netlists/design1.v --top 0 --estimator 1 \
         --model runs/ppo_v2b_s0/model.zip --time 10800 --struct --wrap --out out/1_1_e1.v
"""
import os

# Q32 / Q33 / Q37 / Q45 / Q46：在載入 numpy / torch / scipy 前強制鎖定所有數值函式庫為單一執行緒
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS",
           "TOKENIZERS_PARALLELISM"):
    os.environ[_k] = "1"

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def run_one(netlist, top, est, model_path, out, log=None, cfg=None, seed=0, method="A", library=None):
    import torch
    from sb3_contrib import MaskablePPO

    from src.eda import flow
    from src.online.runner import OnlineRunner
    from src.rl.env import ACTION_NAMES_V2, LogicOptEnv

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    lib_path = Path(library).resolve() if library else flow.LIB
    netlist_path = Path(netlist).resolve()
    out_path = Path(out).resolve()
    est_arg = int(est) if (isinstance(est, int) or (isinstance(est, str) and est.strip().isdigit())) else str(Path(est).resolve())

    model = MaskablePPO.load(str(model_path), device="cpu")
    model.set_random_seed(seed)
    v2 = model.action_space.n == len(ACTION_NAMES_V2)
    case = (str(netlist_path), int(top), est_arg)
    env = LogicOptEnv([case], library=lib_path, max_steps=20, budget=10**9, ep_budget=150,
                      seed=seed, v2=v2, cost_cache=True)
    if method == "A":
        runner = OnlineRunner(env, model, out_path, log, cfg, seed)
    elif method == "B":
        from src.online.finetune import FineTuneRunner
        runner = FineTuneRunner(env, model, out_path, log, cfg, seed, model_path=str(model_path))
    elif method == "C":
        from src.online.beam import BeamRunner
        runner = BeamRunner(env, model, out_path, log, cfg, seed)
    else:
        raise ValueError(f"method {method}")
    return runner.run(case)


def main():
    ap = argparse.ArgumentParser()
    # 同時相容官方單橫線（-cost_function / -library / -netlist / -output）與專題雙橫線介面
    ap.add_argument("--netlist", "-netlist", required=True)
    ap.add_argument("--top", type=int, default=0)
    ap.add_argument("--estimator", "-cost_function", "--cost_function", required=True,
                    help="整數編號（1..8）或 cost_estimator 執行檔相對／絕對路徑")
    ap.add_argument("--library", "-library", default=None,
                    help="JSON library 檔案路徑（預設為 testcases/lib/lib1.json）")
    ap.add_argument("--model", default=str(ROOT / "runs/ppo_v2b_s0/model.zip"))
    ap.add_argument("--time", type=float, default=10700.0)
    ap.add_argument("--out", "-output", "--output", required=True)
    ap.add_argument("--log", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--method", default="A")
    ap.add_argument("--struct", action="store_true", help="開啟結構探索多起點")
    ap.add_argument("--wrap", action="store_true", help="開啟 PI 包裝探測")
    ap.add_argument("--official", action="store_true", help="官方單一指令模式（預設自動開啟 --struct --wrap）")
    a = ap.parse_args()
    use_struct = True if a.official else a.struct
    use_wrap = True if a.official else a.wrap
    res = run_one(
        a.netlist, a.top, a.estimator, a.model, a.out, a.log,
        {"time_limit": a.time, "struct": use_struct, "wrap": use_wrap, "bg_sync": True},
        a.seed, a.method, library=a.library,
    )
    res.pop("curve", None)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
