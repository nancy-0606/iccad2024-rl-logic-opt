# testcases

官方 testcase 與 cost estimator 從 https://www.iccad-contest.org/2024/Problems.html 下載後放在這裡。
此資料夾內容不進 git（見 `.gitignore`），每個組員各自下載。

使用題目頁「cost estimator」連結的 **7/29 版**（比「case1」連結的 5/13 版新：estimator 有更新，並多了 toy_case3、4）。

```
testcases/
  README                    # 官方說明
  lib/lib1.json             # cell library（72 個 cell）
  cost_estimators/          # cost_estimator_1 ~ 8（Linux 執行檔，在 WSL 執行）
  netlists/                 # design1.v ~ design6.v，每個檔案有 3 個 top module 名稱
  examples/                 # toy_case1.v ~ toy_case4.v（輸出格式範例）
  docs/                     # 題目規格 PDF、Q&A PDF
  _download/                # 原始壓縮檔
```
