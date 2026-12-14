# Uniform blending

四個模型各一票，對每個股票與日期分別投票：

- `ADAboost`
- `gru_sequence`
- `lightgbm_baseline`
- `logistic_regression`

3 或 4 票上漲時輸出 1，0 或 1 票上漲時輸出 0。2 比 2 平票時採用 manager 下拉選單指定模型在該股票日的預測。預設平票模型為 `lightgbm_baseline`，選項會保存於 `manager_data/manager.json` 的 `uniformBlending.tieBreakModel`。

Manager 會先完成四個來源模型，再計算 blending。按本模型的「重新訓練＋預測」會依序重訓四個來源模型後重新投票。「產生預測」會使用四個模型最新一次成功執行、且資料版本相符的已封存 CSV。來源股票順序與日期也必須符合目前模板，缺少任一模型、來源失敗、舊版資料或日期不符時，該次 blending 會顯示失敗原因。

更改平票模型或手動重新執行任一來源模型後，manager 會排入新的 blending 預測。同步會判斷來源 run ID 與平票設定是否改變，來源不變時可沿用最新 blending。已過期的來源對應或平票設定會在提交前再次檢查。

模型輸出 `model/uniform_blending/prediction.csv`，並依既有流程封存 CSV、Log、分數及 `blend_inputs.json`。Manifest 記錄來源模型的 run ID、檔案路徑與此次平票設定，供重現結果。可將本模型選為最終提交模型，08:30 批次會將它放在最後並追蹤官方分數。

`usage.txt` 的預測指令讀取 manager 注入的 `MANAGER_BLEND_INPUTS`、`MANAGER_TEMPLATE` 與 `MANAGER_OUTPUT`。第二行保留模型介面，由 manager 處理四個來源模型的重訓相依關係。

離線測試：

```sh
.venv/bin/python -m unittest discover -s tests -p 'test_uniform_blending.py' -v
```
