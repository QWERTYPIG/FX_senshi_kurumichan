# AdaBoost 與盤前反彈規則

本目錄提供可由專案 manager 訓練與執行的 AdaBoost 和盤前反彈規則。兩種策略都預測
股票從調整後開盤到調整後收盤為漲（1）或跌／持平（0），並依模板的 50 支股票順序和
日期欄位輸出 `id,YYYY-MM-DD,...` CSV。

## 安裝與執行

在 repo 根目錄建立環境並安裝本模型鎖定的套件版本：

```sh
python -m venv .venv
.venv/bin/python -m pip install -r model/ADAboost/requirements.txt
```

訓練：

```sh
.venv/bin/python model/ADAboost/train.py
```

使用 manager 提供的模板預測時，`MANAGER_DATA_DIR`、`MANAGER_BASIC_DATA_DIR`、
`MANAGER_TEMPLATE` 與 `MANAGER_OUTPUT` 會自動生效。也可以手動指定日期或模板：

```sh
.venv/bin/python model/ADAboost/predict.py \
  --date 2026-11-20 \
  --output model/ADAboost/prediction.csv

.venv/bin/python model/ADAboost/predict.py \
  --template /path/to/sample_submission.csv \
  --output model/ADAboost/prediction.csv
```

`usage.txt` 第一行執行預測，第二行重新訓練。第一次預測前須先成功訓練。
手動指定的預測日期須晚於本次模型的訓練截止日，上例對應訓練至 2026-11-19 的版本。

## 資料讀取

- `MANAGER_BASIC_DATA_DIR`（預設 `basic_data/`）提供長期歷史。
- `MANAGER_DATA_DIR`（預設 `data/`）提供每日更新資料。
- 台股行情讀取兩個目錄的 `market/*.csv`。盤前反彈規則另讀取兩個目錄的
  `global/global_data.csv` 中的 `^GSPC` 欄。日期重疊時，以每日更新資料的整列為準。
- 訓練使用兩個目錄中找到的所有股票；驗證、test 與輸出只使用
  `model/all_down/all_down.csv` 指定的 50 支及其順序。
- `--train-end YYYY-MM-DD` 可限制最後一個訓練標籤日，適合歷史回測。未指定時會
  訓練至資料中最新的有效價格日。

訓練前至少應能看到以下檔案結構；目錄只有名稱、沒有 `*.csv` 仍無法訓練：

```text
basic_data/market/<stock_id>.csv   # 2020 年起的課程歷史資料
data/market/<stock_id>.csv         # manager 下載的近期更新資料
```

可先檢查：

```sh
find basic_data/market data/market -maxdepth 1 -name '*.csv' | head
```

若透過 manager 同步 `data/`，repo 根目錄的 `.env` 必須有課程提供的
`data_access_key`；缺少金鑰時 manager 無法下載資料。`basic_data/` 的長期訓練集仍需
由課程下載內容放入上述結構。資料放在其他位置時，直接指定：

```sh
.venv/bin/python model/ADAboost/train.py \
  --history-dir /path/to/basic_data \
  --data-dir /path/to/data
```

資料中的無效價格（非正數）和負成交量會在 rolling 計算前移除。程式不使用來源中
可能存在的 `y` 欄，而是依 final.pdf 定義重新計算：

```text
intraday_return = adj_close / adj_open - 1
label = 1 if intraday_return > 0 else 0
```

## 防止 look-ahead leakage

AdaBoost 的個股特徵在來源日期收盤後計算，再以 `merge_asof` 且
`allow_exact_matches=False` 合併至預測日。因此日期 `t` 的輸入只可能來自嚴格早於
`t` 的最近有效行情；不會使用 `t` 日的開、高、低、收、成交量或技術指標。
特徵包含：

- 前期盤中報酬、1/2/5/10/20 日收盤報酬、跳空與日內振幅。
- 5/20 日報酬均值與波動度。
- 成交量變化、5/20 日量比與成交金額。
- RSI、SMA、布林通道位置／寬度、MACD、ATR、外資持股比率；來源缺欄時保留 NaN。
- 星期、月份及上一筆有效行情距預測日的天數。

缺失值的中位數與 missing indicators 僅由每次訓練區間估計。推論若沒有先前行情，
或最近行情距預測日超過 10 個日曆日，會直接拒絕輸出，避免默默使用過期資料。

## AdaBoost 與準確率

模型為 `AdaBoostClassifier`，預設使用 5 棵深度 1 的決策樹，學習率 0.5。用同一組樹的設定
比較兩種初始樣本權重，第一種等權，第二種將含訓練截止日的最近 14 個日曆日乘以 2。
每折、測試前訓練和部署重訓都用各自的最後標籤日。可用 `--recent-weight` 調整比較倍數，
設為 1 時只訓練等權版本。

每個候選先產生 walk-forward 樣本外預測，再用合併驗證資料選出準確率最高的門檻與候選。
候選準確率相同時，先取各折準確率波動較小的方案，再優先取較小的近期權重。
相同模型分數的樣本會整組判斷，以符合實際推論的 `>= threshold` 規則。
每折與最終測試都列出錯誤率、判漲比例、全猜跌準確率，以及官方分數：

```text
score = mean((2 * prediction - 1) * intraday_return)
```

可重複指定自訂的 `max_depth / n_estimators / learning_rate`，每組仍會比較兩種權重：

```sh
.venv/bin/python model/ADAboost/train.py \
  --candidate 1,100,0.05 \
  --candidate 2,150,0.05
```

## 盤前反彈規則與策略選擇

當比賽資料中預測日的 `^GSPC` 有有效數值，且相對上一個台股交易日當時可取得的
指數值下跌**超過 2.5%**，就對 50 支股票輸出 `1`，其他情況輸出 `0`。這個欄位依
[專案的美股日期約定](../gru_sequence/DESIGN.md#global-inputs) 代表台股開盤前已完成的
美股行情。預測日的 `^GSPC` 缺值或為無效占位值時，規則維持全猜跌。

訓練在相同的 5 折驗證資料比較兩種策略。盤前反彈規則的準確率必須同時高於 AdaBoost
和全猜跌，才會在 `metadata.json` 設定 `decision_strategy=market_rebound`，其餘情況
使用 AdaBoost。保留測試期的成績只用於報告。

## 時間驗證

預設按「唯一交易日」切分，而不是隨機打散股票列：

1. 最後 20 個交易日保留為一次性的 final test。
2. test 之前建立 5 個 expanding-window folds，每折驗證連續 20 個交易日。
3. 每個候選只用各 fold 之前的資料訓練，再依 5 折合併的 OOF 準確率選決策閾值與候選。
4. 選定參數後用 test 前全部資料訓練並只評估 test 一次。
5. 最後以全部允許歷史重訓部署模型；test 成績仍來自重訓前模型。

歷史不足時可調整 `--cv-folds`、`--valid-days`、`--test-days`、`--min-train-days`。
驗證和 test 只衡量目標 50 支，模型訓練則使用資料中的所有股票。

## 2026-11-19 版本的歷史結果

這次重訓選用了盤前反彈規則。下表的驗證與測試都以相同股票和日期計算錯誤率。

| 區間 | 盤前反彈規則 | AdaBoost | 全猜跌 |
| --- | ---: | ---: | ---: |
| 2026-05-27 至 10-20（5 折驗證，5,000 筆） | **47.02%** | 47.54% | 47.54% |
| 2026-10-21 至 11-19（最後 20 個交易日，1,000 筆） | **37.00%** | 40.80% | 40.80% |

最後 20 個交易日的官方分數由全猜跌的 **+0.662%** 提升至 **+1.039%**。
該區間只有 11 月 6 日觸發，當天 50 支股票中有 44 支上漲。

在 2026-01-02 至 11-19 的 212 個交易日回看同一規則，錯誤率為 **44.19%**，全猜跌為
**44.79%**。這段期間包含上表的驗證和測試日期，總共只觸發 2 天。這些改善集中在少數
事件，尚待後續交易日驗證。本機這次回看的結果另存於 `artifacts/rebound_retrospective.json`。

## 產物

訓練後 `artifacts/` 包含：

- `model.joblib` 儲存重訓的 AdaBoost 模型。盤前反彈規則直接讀取盤前指數。
- `metadata.json` 記錄部署策略、訓練截止日、驗證折數、參數及股票清單。
- `metrics.json` 記錄各候選、各折和保留測試結果，包含全猜跌基準。
- `candidate_metrics.csv`：候選參數的彙總，便於報告製表。
- `validation_predictions.csv`、`test_predictions.csv`：樣本外逐筆預測。

預測日期必須晚於 `metadata.json` 的 `trained_through`。歷史區間請使用已保存的
validation/test 預測評估，或另設 `--train-end` 及 `--artifacts-dir` 重訓，不能用最新
部署模型回算後宣稱是樣本外結果。

若 manager 無法登入競賽網站，它會依 repo 的通用規則退回 Phase 1 模板。此時最新
Phase 2 模型會拒絕預測，因為模板日期早於模型訓練截止日。應先在 repo 根目錄 `.env`
設定 `email`、`passwd`、`data_access_key` 並同步，取得目前開放場次的 daily template；
不可關閉日期檢查。若目的確實是 Phase 1 回測，請使用獨立 artifacts：

```sh
.venv/bin/python model/ADAboost/train.py \
  --train-end 2026-05-31 \
  --artifacts-dir model/ADAboost/artifacts_phase1
.venv/bin/python model/ADAboost/predict.py \
  --template model/all_down/all_down.csv \
  --artifacts-dir model/ADAboost/artifacts_phase1 \
  --output model/ADAboost/prediction_phase1.csv
```

## 測試

測試完全使用暫存合成資料，不會修改正式資料：

```sh
.venv/bin/python -m unittest discover -s model/ADAboost/tests -v
```

測試涵蓋因果時間邊界、歷史／更新合併、盤前指數缺漏、模板驗證、walk-forward 切分，
以及一輪小型端到端訓練和 0/1 CSV 預測。

參考：scikit-learn `AdaBoostClassifier` 與 Freund and Schapire (1997),
“A Decision-Theoretic Generalization of On-Line Learning and an Application to Boosting.”
