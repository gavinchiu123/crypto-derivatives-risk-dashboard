# 加密貨幣衍生品市場風控 Dashboard

**Gavin Chiu｜作品集 03｜量化風控研究原型**

[互動式 Dashboard](https://gavinchiu123.github.io/crypto-derivatives-risk-dashboard/) · [English README](README.md)

**公開版全部使用獨立生成的合成資料。** 非真實交易所行情、非即時監控、非投資訊號。原始 OKX 研究資料、HTML、回測及私人求職資料不公開；原始擷取程式保留供審閱，公開 CLI 僅允許指定離線輸入。

## 研究架構

資料 → 特徵與時間對齊 → 六維度風險評分 → 規則式預警 → VaR／ES 回測 → Dashboard → 事件復盤。

六維度權重：波動率25%、流動性25%、未平倉量20%、資金費率15%、價格偏離10%、成交量5%。候選權重與門檻並非交易所標準或校準後機率。歷史流動性及價格偏離缺失，因此歷史核心最高65分，不與完整100分比較；必要資料缺失保留 UNKNOWN。

## 公開示範結果（非真實市場）

| 項目 | 合成資料結果 |
|---|---|
| 每小時觀測值 | 360 |
| 95% VaR 超越 | 20/311（6.43%），目標5% |
| 歷史規則狀態核對 | 2,520/2,520；非預測準確率 |
| 500萬 USDT 賣方成交比例 | 74%；人工設定的示範情境，非真實交易 |

## 本機重現

```bash
python -m pip install -r requirements.txt
python make_demo.py --out demo_input.zip
python P03_STEP01_12.py --source demo_input.zip --out reproduced
```

開啟 `reproduced/step09_11/dashboard_v2.html`。公開示範驗證 STEP 09–11 的離線流程，並非驗證 STEP 01–08 的網路資料擷取與完整訂單簿模擬。流動性及價格偏離快照分數、深度及成交比例為人工設定的示例；歷史特徵及回測由合成資料計算。

## 限制與聲明

缺乏真實清算標籤及獨立樣本外驗證；VaR 超越可能存在序列相依；ES 未正式校準。原始 OI 發布延遲為假設；靜態訂單簿不包含撤單、補單及費用等因素。本專案由 AI 協助設計與開發，作者執行、檢視成果並學習風控解讀。不代表交易所正式任職、部署或投資建議。參考 [OKX API 協議第9.4條](https://www.okx.com/zh-hant/help/okx-api-agreement)，未確認授權前不得將原始資料發布至公開網站。
