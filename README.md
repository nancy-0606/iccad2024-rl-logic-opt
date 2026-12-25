# IEDA 期末專題：RL Logic Optimization（ICCAD 2024 CAD Contest Problem A）

以 MaskablePPO（sb3-contrib）學習 ABC 操作、cell 選擇與局部改寫的序列，在黑盒 cost estimator 下最小化 cost，並用 ABC `cec` 保證輸出與原 netlist 功能等價。

本 repo 是期末繳交版本的精簡版：只保留執行與訓練需要的檔案，程式碼和繳交版本相同，沒有放實驗紀錄與分析腳本。

## 1. How to Compile your Code
主程式是 Python，不需要編譯；只有 ABC 需要從原始碼編譯一次。

```bash
# 在本資料夾（cadaxxxx_final 所在的資料夾）執行
git clone https://github.com/berkeley-abc/abc.git abc_src
cd abc_src && git checkout bde1659cf7bf2b355624c3599cb58e9b6e474f13   # 我們使用的版本
make -j8 ABC_USE_NO_READLINE=1 abc
cp abc abc.rc ..          # 程式需要 abc 與同資料夾的 abc.rc（resyn2、compress2rs 等 alias）
cd ..
```
找 ABC 的順序：`ABC_BIN` 環境變數 → `./abc` → `./bin/abc` → `~/tools/abc/abc` → PATH 上的 `abc`。

## 2. If any Package/Environment is Required
- Linux x86_64（Windows 請用 WSL2）。已在 EDA Union 用下面的 uv 方式從頭安裝並執行測試。
- Python 3.12 以上，套件見 `requirements.txt`（PyTorch 用 CPU 版）：
  ```bash
  python3 -m venv .venv
  .venv/bin/pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
  ```
  若系統沒有 `python3-venv` 或 pip（例如 EDA Union），改用 uv（不需要 root）：
  ```bash
  curl -LsSf https://astral.sh/uv/install.sh | sh        # 安裝到 ~/.local/bin
  export PATH=$HOME/.local/bin:$PATH
  uv venv .venv --python 3.12
  uv pip install --python .venv/bin/python -r requirements.txt \
      --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
  ```
  `cadaxxxx_final` 會自動使用本資料夾的 `.venv`；沒有的話用 PATH 上的 `python3`。
- 編譯 ABC 需要 `gcc`、`make`、`git`。
- 官方 testcase、library 與 cost estimator 不包含在內，請從 https://www.iccad-contest.org/2024/Problems.html 下載（cost estimator 7/29 版）。
  下載後解壓到 `testcases/`；壓縮檔最外層是 `release/`，要去掉這一層：
  ```bash
  tar xzf <下載的壓縮檔>.tar.gz -C testcases --strip-components=1   # 得到 testcases/lib、netlists、cost_estimators
  ```
- 已訓練好的 PPO 模型在 `runs/ppo_v2b_s0/model.zip`，執行時不需要重新訓練（RL policy 為離線訓練）。

## 3. Execution Command
官方格式（單一 process、單執行緒，預設時間上限 10700 秒，比 3 小時少 100 秒，保留收尾時間）：
```bash
./cadaxxxx_final -cost_function <cost_estimator> -library <lib.json> -netlist <design.v> -output <design_optimized.v>
```
例：
```bash
./cadaxxxx_final -cost_function testcases/cost_estimators/cost_estimator_1 \
                 -library testcases/lib/lib1.json \
                 -netlist testcases/netlists/design1.v -output out/design1_e1.v
```
- 每個 design 有 3 個 top module 名稱（電路相同，編碼的 constraint 不同），預設只跑第一個；其他兩個要加 `--top 1` 或 `--top 2`。
- 快速測試可以加 `--time 120`（秒）縮短時間上限。
- 輸出前會用 ABC `cec` 驗證與原 netlist 等價；最後在標準輸出印一行 JSON（cost、驗證結果、時間）。

## 4. Differences from Others' Work
所有程式碼由本組撰寫(AI協助)，沒有改寫自其他作者的實作。以下第三方工具與套件都是原樣使用、未修改：
| 名稱 | 用途 | 我們做的部分 |
|---|---|---|
| ABC（Berkeley，berkeley-abc/abc） | 邏輯合成、technology mapping、`cec` 等價檢查 | 從 cell library 產生 genlib、串接 ABC 指令序列、解析輸出與 Verilog 讀寫 |
| Stable-Baselines3 / sb3-contrib（MaskablePPO） | PPO 演算法 | Gym 環境、action 定義與 masking、observation、reward 設計、訓練與線上搜尋流程 |
| PyTorch、Gymnasium、NumPy | 神經網路與環境介面 | — |
| ICCAD 2024 Problem A 官方 testcase 與 cost estimator | 評分用的黑盒 cost | 只呼叫，不包含在繳交檔案中 |

## 資料夾結構
| 路徑 | 內容 |
|---|---|
| `cadaxxxx_final` | 官方格式的執行入口 |
| `scripts/run_case.py` | 單一 case 的完整流程（被 `cadaxxxx_final` 呼叫） |
| `src/eda/` | library 轉 genlib、ABC 串接、Verilog 讀寫、`cec`、cell 選擇、局部改寫、sizing |
| `src/rl/` | Gym 環境、action masking、PPO |
| `src/online/` | 線上搜尋（PPO + UCB） |
| `scripts/train_ppo.py` | 離線訓練 PPO 用的程式（執行時不需要） |
| `runs/ppo_v2b_s0/` | 已訓練的模型與訓練設定 |
| `testcases/` | 放官方 testcase 的位置，見 `testcases/README.md` |

第 8 組：章乃心（[@nancy-0606](https://github.com/nancy-0606)）、王渤穎（[@ballywang0207](https://github.com/ballywang0207)）、徐丞儀（[@JamesHsu-porcupine](https://github.com/JamesHsu-porcupine)）。
