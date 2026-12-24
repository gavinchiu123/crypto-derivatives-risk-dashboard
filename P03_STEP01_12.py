# -*- coding: utf-8 -*-
"""Portfolio 03 | STEP 01–12 可重現研究原型。
離線：python P03_STEP01_12.py --source Portfolio_03_STEP01_08.zip --out results
重新取得公開市場資料：python P03_STEP01_12.py --out results
只讀公開資料，不交易。STEP 12 求職文件由作品集附件提供。
"""
import argparse
import sys
import shutil
from pathlib import Path
import pandas as pd

# STEP 01–08：保留原始繁體中文註解與程式行為；只在未指定離線 ZIP 時執行。
def acquire_and_score(output_dir):
    # -*- coding: utf-8 -*-
    """
    作品集 03｜Crypto Derivatives Market Risk Dashboard（STEP 01–08）
    版本：V0.2 整合教學版｜資料來源：OKX Public API｜交易對：BTC-USDT-SWAP

    執行方式（Google Colab）：
      1. %pip install -q requests pandas numpy duckdb plotly
      2. 上傳本檔 P03_STEP01_08.py
      3. %run P03_STEP01_08.py
    不需要先執行舊 Notebook 的任何 Cell，也不需要 API Key。
    本程式只讀取公開市場資料，不下單、不存取帳戶。
    輸出為單次執行快照，不是持續運作的即時監控系統。
    STEP 09 回測、STEP 10 進階 Dashboard 尚未包含。
    """

    # ============================================================
    # STEP 01｜風控框架與開發環境（原 Cell 01–02）
    # 目的：統一商品、時間尺度、資料量、儲存位置及候選模型假設。
    # ============================================================
    from pathlib import Path
    from concurrent.futures import ThreadPoolExecutor
    import json
    import time
    import requests
    import numpy as np
    import pandas as pd
    import duckdb
    from plotly.subplots import make_subplots
    import plotly.graph_objects as go
    from IPython.display import display

    EXCHANGE = 'OKX'
    BASE_URL = 'https://www.okx.com'
    SYMBOL = 'BTC-USDT-SWAP'
    INDEX_SYMBOL = 'BTC-USDT'
    INTERVAL = '1H'
    CANDLE_LIMIT = 300
    OI_LIMIT = 100
    FUNDING_LIMIT = 100
    BOOK_LEVELS = 400
    MAX_SNAPSHOT_AGE_SECONDS = 5  # 教學門檻，非交易所官方標準
    # Colab 儲存於 /content；本機執行則使用目前工作目錄。
    OUT = output_dir
    OUT.mkdir(parents=True, exist_ok=True)
    RUN_STARTED = pd.Timestamp.now(tz='UTC')
    print('STEP 01｜環境準備完成', EXCHANGE, SYMBOL, RUN_STARTED)

    # ============================================================
    # STEP 02-A｜API 設定及連線（原 Cell 03–05、08）
    # 目的：集中處理 HTTP 錯誤、API 業務錯誤與空資料。
    # 只對暫時性網路錯誤重試；451/403 不繞過服務地區限制。
    # ============================================================
    api_log = []
    raw_frames = {}

    def get_okx_data(endpoint, params=None):
        """取得公開資料，檢查 HTTP status、OKX code 及 data。"""
        for attempt in range(3):
            try:
                response = requests.get(BASE_URL + endpoint, params=params, timeout=15)
                response.raise_for_status()
                result = response.json()
                if result.get('code') != '0' or not result.get('data'):
                    raise ValueError(f'OKX API error / empty data: {result}')
                api_log.append({'endpoint': endpoint, 'received_at': pd.Timestamp.now(tz='UTC'), 'status': 'PASS', 'detail': ''})
                return result['data']
            except (requests.Timeout, requests.ConnectionError, requests.HTTPError) as exc:
                status = exc.response.status_code if isinstance(exc, requests.HTTPError) and exc.response is not None else None
                if attempt < 2 and (status is None or status == 429 or status >= 500):
                    time.sleep(1 + attempt)
                    continue
                api_log.append({'endpoint': endpoint, 'received_at': pd.Timestamp.now(tz='UTC'), 'status': 'FAIL', 'detail': str(exc)})
                raise RuntimeError(f'{endpoint}: {exc}') from exc
            except (ValueError, TypeError) as exc:
                api_log.append({'endpoint': endpoint, 'received_at': pd.Timestamp.now(tz='UTC'), 'status': 'FAIL', 'detail': str(exc)})
                raise

    def utc_ms(values):
        """API 毫秒時間戳記轉成 UTC；無效資料保留 NaT。"""
        return pd.to_datetime(pd.to_numeric(values, errors='coerce'), unit='ms', utc=True, errors='coerce')

    def capture(name, endpoint, params=None, columns=None):
        """保留 API 原始資料及收到資料的時間，便於稽核。"""
        data = get_okx_data(endpoint, params)
        received = pd.Timestamp.now(tz='UTC')
        frame = pd.DataFrame(data, columns=columns)
        raw_frames[name] = frame.assign(received_at=received, exchange=EXCHANGE, symbol=SYMBOL)
        return data, frame, received

    def optional_capture(name, endpoint, params=None):
        """快照失敗時先保留錯誤，避免中斷歷史分析；STEP 08 會重新取得。"""
        try:
            return capture(name, endpoint, params)
        except Exception as exc:
            print(f'WARNING｜{name}: {exc}')
            return [], pd.DataFrame(), pd.NaT

    _, server_df, _ = capture('server_time', '/api/v5/public/time')
    print('STEP 02-A｜OKX server UTC:', utc_ms(server_df['ts']).iloc[0])

    # ============================================================
    # STEP 02-B｜三大價格（原 Cell 05–10）
    # Mark：清算參考價格；Index：現貨基準；Last：最近成交價。
    # 先保存各自時間，不能把不同時間的價格直接視為同步。
    # ============================================================
    price_records = []
    for name, endpoint, params, field in [
        ('mark', '/api/v5/public/mark-price', {'instType':'SWAP','instId':SYMBOL}, 'markPx'),
        ('index', '/api/v5/market/index-tickers', {'instId':INDEX_SYMBOL}, 'idxPx'),
        ('ticker', '/api/v5/market/ticker', {'instId':SYMBOL}, 'last')]:
        data, _, received = optional_capture('initial_'+name, endpoint, params)
        if data:
            price_records.append({'price_type':name,'price':pd.to_numeric(data[0].get(field),errors='coerce'), 'timestamp':utc_ms(data[0].get('ts')), 'received_at':received})
    price_df = pd.DataFrame(price_records, columns=['price_type','price','timestamp','received_at'])
    price_df['exchange'], price_df['symbol'] = EXCHANGE, SYMBOL
    if len(price_df)==3 and price_df.timestamp.notna().all():
        gap=(price_df.timestamp.max()-price_df.timestamp.min()).total_seconds()
        print('STEP 02-B｜初始三價時間差（秒）:', gap, 'PASS' if gap<=MAX_SNAPSHOT_AGE_SECONDS else 'WARNING')
    else:
        print('STEP 02-B｜初始三價不完整，偏離評估留待 STEP 08')
    display(price_df)

    # ============================================================
    # STEP 02-C｜即時與歷史資金費率（原 Cell 11–15）
    # 即時預估費率與歷史實際結算費率分開，避免前視偏差。
    # ============================================================
    funding_data, funding_raw_df, _ = optional_capture('funding_current', '/api/v5/public/funding-rate', {'instId':SYMBOL})
    if funding_data:
        funding = funding_data[0]
        current_funding_rate = pd.to_numeric(funding.get('fundingRate'),errors='coerce')
        funding_time = utc_ms(funding.get('fundingTime'))
        next_funding_time = utc_ms(funding.get('nextFundingTime'))
        funding_interval_hours = (next_funding_time-funding_time).total_seconds()/3600
        print('STEP 02-C｜目前公布費率 (%) / bps / 結算間隔 (h):', current_funding_rate*100, current_funding_rate*10000, funding_interval_hours)
    funding_history, funding_history_raw_df, _ = capture('funding_history_raw', '/api/v5/public/funding-rate-history', {'instId':SYMBOL,'limit':str(FUNDING_LIMIT)})
    funding_df = funding_history_raw_df.copy()
    funding_df['fundingTime'] = utc_ms(funding_df['fundingTime'])
    for col in ['fundingRate','realizedRate']:
        funding_df[col] = pd.to_numeric(funding_df[col],errors='coerce')
    funding_df = funding_df.sort_values('fundingTime').reset_index(drop=True)
    funding_df['funding_rate_pct'] = funding_df.realizedRate*100
    funding_df['funding_rate_bps'] = funding_df.realizedRate*10000
    funding_df['interval_hours'] = funding_df.fundingTime.diff().dt.total_seconds()/3600
    print('STEP 02-C｜歷史費率統計（%）'); display(funding_df.funding_rate_pct.describe())

    # ============================================================
    # STEP 02-D｜未平倉量（原 Cell 16–21）
    # 以合約張數衡量部位淨變化；美元價值會受價格變動影響。
    # ============================================================
    oi_data, oi_raw_df, _ = optional_capture('oi_current','/api/v5/public/open-interest',{'instType':'SWAP','instId':SYMBOL})
    if oi_data:
        display(oi_raw_df[['oi','oiCcy','oiUsd','ts']])
    oi_history, oi_history_raw_df, _ = capture('oi_history_raw','/api/v5/rubik/stat/contracts/open-interest-history',{'instId':SYMBOL,'period':INTERVAL,'limit':str(OI_LIMIT)}, ['timestamp','oi_contracts','oi_btc','oi_usd'])
    oi_df=oi_history_raw_df.copy()
    oi_df['timestamp']=utc_ms(oi_df.timestamp)
    for col in ['oi_contracts','oi_btc','oi_usd']:
        oi_df[col]=pd.to_numeric(oi_df[col],errors='coerce')
    oi_df=oi_df.sort_values('timestamp').reset_index(drop=True)
    oi_df['exchange'],oi_df['symbol']=EXCHANGE,SYMBOL
    # OI 變化率統一在 STEP 06 乾淨小時網格計算，避免重複邏輯。
    print('STEP 02-D｜歷史 OI 筆數:',len(oi_df)); display(oi_df.tail(3))

    # ============================================================
    # STEP 02-E｜OHLCV（原 Cell 22–28）
    # 只使用已完成 K 線；開盤時間加一小時才是收盤可用時間。
    # 報酬率、振幅與 RVOL 統一在 STEP 06 計算。
    # ============================================================
    candle_data,candle_raw_df,_=capture('candle_raw','/api/v5/market/candles',{'instId':SYMBOL,'bar':INTERVAL,'limit':str(CANDLE_LIMIT)},['timestamp','open','high','low','close','volume_contracts','volume_btc','volume_usdt','confirm'])
    candle_df=candle_raw_df.copy()
    candle_df['timestamp']=utc_ms(candle_df.timestamp)
    for col in ['open','high','low','close','volume_contracts','volume_btc','volume_usdt']:
        candle_df[col]=pd.to_numeric(candle_df[col],errors='coerce')
    candle_df=candle_df[candle_df.confirm.astype(str).eq('1')].sort_values('timestamp').reset_index(drop=True)
    candle_df['close_time']=candle_df.timestamp+pd.Timedelta(hours=1)
    candle_df['exchange'],candle_df['symbol']=EXCHANGE,SYMBOL
    print('STEP 02-E｜已完成 K 線:',len(candle_df),'/',len(candle_raw_df))

    # ============================================================
    # STEP 02-F｜合約規格與流動性函數（原 Cell 29–36）
    # 先取得合約面值，再將張數換算為 BTC；實際訂單簿、價差、
    # 深度及滑價集中於 STEP 08 取得最新快照後計算，避免資料過期。
    # ============================================================
    instrument_data,instrument_df,_=optional_capture('instrument_info','/api/v5/public/instruments',{'instType':'SWAP','instId':SYMBOL})
    instrument=instrument_data[0] if instrument_data else {}
    if instrument:
        display(instrument_df[['instId','ctType','ctVal','ctMult','ctValCcy','tickSz','lotSz']].T)

    def estimate_slippage(side,target_btc,bids,asks,reference_price):
        """模擬市價單依價格優先逐檔成交；不足時完整滑價保留 NaN。"""
        if side not in ['BUY','SELL'] or not np.isfinite([target_btc,reference_price]).all() or min(target_btc,reference_price)<=0:
            raise ValueError('Invalid slippage input')
        book=(asks if side=='BUY' else bids).sort_values('price',ascending=side=='BUY')
        remaining=target_btc; cost=0.; filled=0.
        for row in book.itertuples():
            qty=min(remaining,row.size_btc)
            filled+=qty; cost+=qty*row.price; remaining-=qty
            if remaining<=1e-10: break
        avg=cost/filled if filled>0 else np.nan
        slip=((avg/reference_price-1) if side=='BUY' else (1-avg/reference_price))*100
        full=remaining<=1e-10
        return {'side':side,'target_btc':target_btc,'filled_btc':filled,'fill_ratio_pct':min(100.,filled/target_btc*100),'average_price':avg,'partial_fill_slippage_pct':slip,'estimated_slippage_pct':slip if full else np.nan,'fully_filled':full}

    print('STEP 02｜基礎資料與流動性函數準備完成')

    # ============================================================
    # STEP 03｜資料清洗、SQL 與時間序列對齊
    # 目的：排除錯誤資料，建立每小時網格，只使用當時已知的資訊。
    # ============================================================
    quality = []
    def clean(df, time, numeric, name, positive=(), nonnegative=()):
        x = df[[time]+list(numeric)].copy()
        x[time] = pd.to_datetime(x[time], utc=True, errors='coerce')
        for c in numeric:
            x[c] = pd.to_numeric(x[c], errors='coerce')
        bad = x[time].isna() | ~np.isfinite(x[list(numeric)]).all(axis=1)
        for c in positive: bad |= x[c].le(0)
        for c in nonnegative: bad |= x[c].lt(0)
        dup = x[time].duplicated(keep=False)
        quality.append(dict(table=name, input_rows=len(x), invalid_rows=int(bad.sum()), duplicate_rows=int(dup.sum())))
        # 拒絕所有時間戳記重複的資料；原始資料另存，方便追查。
        return x.loc[~(bad|dup)].sort_values(time).reset_index(drop=True)

    c0 = candle_df.copy()
    c0 = c0[c0['confirm'].astype(str).eq('1')]
    c = clean(c0, 'close_time', ['open','high','low','close','volume_usdt'], 'candles', ['open','high','low','close'], ['volume_usdt'])
    valid = (c.high >= c[['open','close','low']].max(axis=1)) & (c.low <= c[['open','close','high']].min(axis=1)) & (c.close_time == c.close_time.dt.floor('h')) & (c.close_time <= pd.Timestamp.now(tz='UTC'))
    quality.append(dict(table='candle_business_rules',input_rows=len(c),invalid_rows=int((~valid).sum()),duplicate_rows=0))
    c = c[valid].copy()
    o = clean(oi_df, 'timestamp', ['oi_contracts'], 'oi', ['oi_contracts'])
    oi_grid_ok=o.timestamp.eq(o.timestamp.dt.floor('h'))
    quality.append(dict(table='oi_hourly_grid',input_rows=len(o),invalid_rows=int((~oi_grid_ok).sum()),duplicate_rows=0))
    o = o[oi_grid_ok].copy()
    f = clean(funding_df, 'fundingTime', ['realizedRate'], 'funding')
    future_funding = f.fundingTime > pd.Timestamp.now(tz='UTC')
    quality.append(dict(table='funding_future_time',input_rows=len(f),invalid_rows=int(future_funding.sum()),duplicate_rows=0))
    f = f[~future_funding].copy()
    if c.empty or o.empty or f.empty: raise ValueError('Required historical data missing after validation')

    # 結算時間差也可能是漏資料，故僅視為推定週期，不當成官方證實的週期。
    f['funding_interval_h_assumed'] = f.fundingTime.diff().dt.total_seconds()/3600
    f['funding_interval_h_assumed'] = f.funding_interval_h_assumed.where(f.funding_interval_h_assumed.isin([1,2,4,6,8]))
    # 單次費率轉每日等效百分比，便於比較不同週期；非實際未來成本。
    f['funding_daily_pct'] = f.realizedRate * 100 * 24 / f.funding_interval_h_assumed
    # 使用先前 30 次結算（至少 20 筆）估計平均與標準差，不含目前值。
    fr = f.funding_daily_pct
    f['funding_z'] = (fr-fr.shift(1).rolling(30,min_periods=20).mean()) / fr.shift(1).rolling(30,min_periods=20).std().replace(0,np.nan)
    f['funding_z'] = f.funding_z.replace([np.inf,-np.inf],np.nan)
    f['funding_available'] = f.fundingTime + pd.Timedelta(seconds=1)
    # 歷史 OI 公布延遲未知，暫假設時間戳記後一小時才可使用。
    o['oi_available'] = o.timestamp + pd.Timedelta(hours=1)
    # OI 精確時間連接，不將舊觀測值當成新資料。
    grid = pd.date_range(c.close_time.min(),c.close_time.max(),freq='h',tz='UTC',name='asof_time')
    m = c.set_index('close_time').reindex(grid).reset_index()
    m = m.merge(o.rename(columns={'timestamp':'oi_source_time'}),left_on='asof_time',right_on='oi_available',how='left',validate='one_to_one')
    m = pd.merge_asof(m.sort_values('asof_time'),f[['fundingTime','funding_available','funding_interval_h_assumed','funding_daily_pct','funding_z']].sort_values('funding_available'),left_on='asof_time',right_on='funding_available',direction='backward',tolerance=pd.Timedelta(hours=8))
    # 不用零填補缺失，也不使用未來資料向前補值。
    assert (m.oi_available.dropna() <= m.loc[m.oi_available.notna(),'asof_time']).all()
    assert (m.funding_available.dropna() <= m.loc[m.funding_available.notna(),'asof_time']).all()
    quality.append(dict(table='hourly_grid',input_rows=len(m),invalid_rows=int(m.close.isna().sum()),duplicate_rows=0))
    quality_df = pd.DataFrame(quality)

    # 將原始、暫存與驗證資料分層。每次執行覆蓋本次資料表，不是長期累積。
    db = duckdb.connect(str(OUT/'market_risk_03_08.duckdb'))
    db.execute("SET TimeZone='UTC'")
    def save_table(name, df):
        db.register('_p03_source',df)
        try: db.execute(f'CREATE OR REPLACE TABLE {name} AS SELECT * FROM _p03_source')
        finally: db.unregister('_p03_source')
    for name, frame in [('stg_candles',candle_df),('stg_oi',oi_df),('stg_funding',funding_df),('validated_candles',c),('validated_oi',o),('validated_funding',f),('quality_report',quality_df)]: save_table(name,frame)
    for name,frame in raw_frames.items(): save_table('raw_'+name,frame)
    save_table('initial_price_snapshot',price_df)
    print('STEP 03 — quality report'); display(quality_df)

    # ============================================================
    # STEP 04 / 06｜探索性分析及基礎特徵工程
    # 先建立報酬率、OI 變動率、振幅與 RVOL，供 EDA 及 Dashboard 共用。
    # shift(h) 在完整小時網格代表 h 小時；rolling 使用過去資料，不隱式補值。
    # ============================================================
    for h in [1,4,24]:
        m[f'return_{h}h_pct'] = (m.close/m.close.shift(h)-1)*100
        m[f'oi_change_{h}h_pct'] = (m.oi_contracts/m.oi_contracts.shift(h)-1)*100
    m['intrabar_range_pct']=(m.high-m.low)/m.open*100
    # RVOL：目前每小時成交金額 / 先前 24H、7D、30D 均值。樣本不足時保留 NaN。
    for h in [24,168,720]:
        baseline=m.volume_usdt.shift(1).rolling(h,min_periods=h).mean()
        m[f'rvol_{h}h']=m.volume_usdt/baseline.where(baseline>0)
    m=m.replace([np.inf,-np.inf],np.nan)
    eda_cols=['return_1h_pct','oi_change_1h_pct','funding_daily_pct','rvol_24h','intrabar_range_pct']
    eda_stats=m[eda_cols].describe().T.reset_index(names='feature')
    correlation=m[eda_cols].corr(min_periods=20)
    print('STEP 04 — distributions'); display(eda_stats); display(correlation)
    save_table('eda_stats',eda_stats)
    correlation.to_csv(OUT/'correlation.csv')

    # ============================================================
    # STEP 05｜Dashboard V1：四張歷史市場圖表，輸出可離線開啟的 HTML。
    # ============================================================
    fig=make_subplots(rows=4,cols=1,shared_xaxes=True,vertical_spacing=.04,subplot_titles=['BTC perpetual close (USDT)','OI contracts (availability aligned)','Last settled funding, daily equivalent (%)','Relative volume (24h baseline)'])
    for row,col,label in [(1,'close','Price'),(2,'oi_contracts','OI'),(3,'funding_daily_pct','Funding'),(4,'rvol_24h','RVOL')]:
        fig.add_trace(go.Scatter(x=m.asof_time.tolist(),y=m[col].tolist(),name=label,mode='lines',connectgaps=False),row=row,col=1)
    fig.update_layout(height=950,template='plotly_white',title='Portfolio 03 | Market Monitor V1 — historical, UTC',showlegend=False)
    fig.write_html(str(OUT/'dashboard_v1.html'),include_plotlyjs=True)
    print('STEP 05 — dashboard_v1.html saved')

    # ============================================================
    # STEP 07｜量化模型：滾動 Z-score、24H 尺度波動率、歷史 VaR 與 ES。
    # VaR/ES 使用截至前一小時的損失樣本；長部位示範，非最大損失。
    # ============================================================
    r = m.return_1h_pct
    m['realized_vol_24h_pct'] = r.rolling(24,min_periods=24).std(ddof=1)*np.sqrt(24)
    for col,new in [('oi_change_1h_pct','oi_z_1h'),('return_1h_pct','return_z_1h')]:
        prev=m[col].shift(1).rolling(48,min_periods=36)
        m[new]=(m[col]-prev.mean())/prev.std().replace(0,np.nan)
    # 以過去 72 個小時為窗口，至少 48 筆有效樣本；尾部估計仍不穩定。
    loss=-r.shift(1)
    m['var95_1h_pct']=loss.rolling(72,min_periods=48).quantile(.95).clip(lower=0)
    def es95(a):
        a=a[np.isfinite(a)]
        if len(a)<48:return np.nan
        # 取最差 ceil(5% × 樣本數) 筆損失平均：有限樣本 ES 近似。
        k=max(1,int(np.ceil(.05*len(a))))
        return max(0.,float(np.sort(a)[-k:].mean()))
    m['es95_1h_pct']=loss.rolling(72,min_periods=48).apply(es95,raw=True)
    m['var95_1h_usdt_100k']=m.var95_1h_pct*1000
    m['es95_1h_usdt_100k']=m.es95_1h_pct*1000
    m=m.replace([np.inf,-np.inf],np.nan)

    # ============================================================
    # STEP 08｜風險評分及警報：規則式模型，可解釋且可稽核。
    # 所有權重、門檻都是候選參數，尚未回測，不是 OKX 官方規則。
    # ============================================================
    WEIGHTS={'volatility':25,'liquidity':25,'position':20,'funding':15,'dislocation':10,'volume':5}
    # 每跨過一個門檻增加 25 分；取最嚴重的子特徵，避免同類指標重複加總。
    def tier(value, cuts):
        if not np.isfinite(value): return np.nan
        return float(25*sum(value>=v for v in cuts))
    def peak(*values):
        vals=[v for v in values if np.isfinite(v)]
        return max(vals) if vals else np.nan
    def funding_score(v,z):
        if not np.isfinite(v):return np.nan
        return peak(tier(abs(v),[.06,.15,.30,.60]),tier(abs(z),[1,2,3,4]))
    def volume_score(v):
        if not np.isfinite(v):return np.nan
        return max(tier(v,[1.5,2,3,5]), 75 if v<=.15 else 50 if v<=.3 else 25 if v<=.5 else 0)
    m['score_volatility']=[peak(tier(abs(a),[1,2,3,5]),tier(b,[2,4,6,10])) for a,b in zip(r,m.realized_vol_24h_pct)]
    # 波動模組同時要求當前報酬率與滾動波動率有效。
    m.loc[m[['return_1h_pct','realized_vol_24h_pct']].isna().any(axis=1),'score_volatility']=np.nan
    m['score_position']=[peak(tier(abs(v),[2,5,10,20]),tier(abs(z),[1,2,3,4])) if np.isfinite(v) else np.nan for v,z in zip(m.oi_change_1h_pct,m.oi_z_1h)]
    m['score_funding']=[funding_score(v,z) for v,z in zip(m.funding_daily_pct,m.funding_z)]
    m['score_volume']=m.rvol_24h.map(volume_score)
    core=['volatility','position','funding','volume']
    corecols=['score_'+k for k in core]
    m['historical_coverage_pct']=sum(m['score_'+k].notna().astype(int)*WEIGHTS[k] for k in core)
    m['historical_partial_points_65']=sum(m['score_'+k]*WEIGHTS[k]/100 for k in core)
    # 缺少必要模組時保留 NaN；歷史部分分數不能冒充完整分數。

    def grade(v):
        if not np.isfinite(v):return 'UNKNOWN'
        return ['NORMAL','LOW','MEDIUM','HIGH','CRITICAL'][min(4,int(v//20))]

    def decide(row, rule, cols, test, severity):
        vals=[row.get(c,np.nan) for c in cols]
        if not all(np.isfinite(v) for v in vals): return (rule,'UNKNOWN','')
        return (rule,'TRIGGERED' if test(*vals) else 'CLEAR',severity if test(*vals) else '')

    # 多因子警報：AND 條件需同時成立；缺值為 UNKNOWN 而非 CLEAR。
    # R003/R004 只是清算壓力代理，無實際清算標籤。
    def historical_rules(row):
        return [
          decide(row,'R001',['funding_daily_pct','oi_change_1h_pct'],lambda f,o:f>=.30 and o>=5,'HIGH'),
          decide(row,'R002',['funding_daily_pct','oi_change_1h_pct'],lambda f,o:f<=-.30 and o>=5,'HIGH'),
          decide(row,'R003',['return_1h_pct','oi_change_1h_pct','rvol_24h'],lambda r,o,v:r<=-3 and o<=-10 and v>=3,'HIGH'),
          decide(row,'R004',['return_1h_pct','oi_change_1h_pct','rvol_24h'],lambda r,o,v:r>=3 and o<=-10 and v>=3,'HIGH'),
          decide(row,'R007',['intrabar_range_pct'],lambda r:r>=5,'HIGH'),
          decide(row,'R008',['rvol_24h'],lambda v:v>=3 or v<=.3,'MEDIUM'),
          decide(row,'R009',['oi_change_1h_pct'],lambda o:abs(o)>=10,'HIGH')]
    alerts=[]
    for row in m.to_dict('records'):
        for rule,status,severity in historical_rules(row):
            alerts.append(dict(asof_time=row['asof_time'],rule_id=rule,status=status,severity=severity,scope='historical_assumed_availability'))
    alerts_df=pd.DataFrame(alerts)

    # STEP 08-B｜平行取得新價格與訂單簿快照，不使用 STEP 02 舊價格評分。
    def fetch(endpoint,params):
        d=get_okx_data(endpoint,params)[0]
        return d,pd.Timestamp.now(tz='UTC')
    requests_spec={
     'mark':('/api/v5/public/mark-price',{'instType':'SWAP','instId':SYMBOL}),
     'index':('/api/v5/market/index-tickers',{'instId':INDEX_SYMBOL}),
     'ticker':('/api/v5/market/ticker',{'instId':SYMBOL}),
     'book':('/api/v5/market/books',{'instId':SYMBOL,'sz':str(BOOK_LEVELS)})}
    errors=[]; snap={}
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures={k:pool.submit(fetch,*spec) for k,spec in requests_spec.items()}
        for k,fut in futures.items():
            try:snap[k]=fut.result()
            except Exception as e:errors.append(f'{k}: {e}')
    now=pd.Timestamp.now(tz='UTC')
    # 原始即時回應以 JSON 保存，供追溯來源及時間。
    (OUT/'live_raw_snapshot.json').write_text(json.dumps({k:{'data':v[0],'received_at':str(v[1])} for k,v in snap.items()},ensure_ascii=False,indent=2),encoding='utf-8')
    live={'evaluated_at':now,'score_liquidity':np.nan,'score_dislocation':np.nan,'spread_bps':np.nan,'bid_depth_0_1pct_usdt':np.nan,'ask_depth_0_1pct_usdt':np.nan,'obi_0_1pct':np.nan,'buy_1m_slippage_pct':np.nan,'sell_1m_slippage_pct':np.nan,'fill_insufficient':np.nan,'last_index_deviation_pct':np.nan,'mark_index_deviation_pct':np.nan,'last_mark_deviation_pct':np.nan}
    def ts(d):return pd.to_datetime(int(d['ts']),unit='ms',utc=True)
    def fresh(k):
        d,received=snap[k]
        return 0<=(received-ts(d)).total_seconds()<=MAX_SNAPSHOT_AGE_SECONDS and 0<=(now-ts(d)).total_seconds()<=MAX_SNAPSHOT_AGE_SECONDS
    try:
        if not all(fresh(k) for k in ['mark','index','ticker']):raise ValueError('Price snapshot stale')
        times=[ts(snap[k][0]) for k in ['mark','index','ticker']]
        live.update(mark_source_time=times[0],index_source_time=times[1],last_source_time=times[2])
        if (max(times)-min(times)).total_seconds()>5:raise ValueError('Price timestamp mismatch')
        mark,index,last=[float(snap[k][0][field]) for k,field in [('mark','markPx'),('index','idxPx'),('ticker','last')]]
        if not all(np.isfinite(x) and x>0 for x in [mark,index,last]):raise ValueError('Invalid prices')
        live.update(mark_price=mark,index_price=index,last_price=last)
        live.update(last_index_deviation_pct=(last/index-1)*100,mark_index_deviation_pct=(mark/index-1)*100,last_mark_deviation_pct=(last/mark-1)*100)
        live['score_dislocation']=peak(*[tier(abs(live[k]),[.2,.5,1,2]) for k in ['last_index_deviation_pct','mark_index_deviation_pct','last_mark_deviation_pct']])
    except Exception as e:errors.append(f'price validation: {e}')
    depth_df=pd.DataFrame(columns=['price_band_pct','bid_depth_usdt','ask_depth_usdt','total_depth_usdt','bid_coverage','ask_coverage','full_coverage','order_book_imbalance','timestamp','exchange','symbol'])
    bids_df=pd.DataFrame(columns=['price','size_contracts','size_btc','notional_usdt','timestamp','exchange','symbol'])
    asks_df=bids_df.copy()
    slippage_df=pd.DataFrame(columns=['side','target_btc','filled_btc','fill_ratio_pct','average_price','estimated_slippage_pct','fully_filled','target_notional_usdt','timestamp','exchange','symbol'])
    try:
        if not fresh('book'):raise ValueError('Order book stale')
        b=snap['book'][0]
        live['book_source_time']=ts(b)
        if instrument['ctType']!='linear' or instrument['ctValCcy']!='BTC' or float(instrument['ctMult'])!=1:raise ValueError('Unsupported contract')
        ct=float(instrument['ctVal'])
        if not np.isfinite(ct) or ct<=0:raise ValueError('Invalid contract value')
        def book_frame(side,ascending):
            q=pd.DataFrame(b[side],columns=['price','size_contracts','unused','count'])
            q[['price','size_contracts']]=q[['price','size_contracts']].astype(float)
            if q.empty or not np.isfinite(q[['price','size_contracts']]).all().all() or (q[['price','size_contracts']]<=0).any().any() or q.price.duplicated().any():raise ValueError('Bad book levels')
            q['size_btc']=q.size_contracts*ct
            q['notional_usdt']=q.price*q.size_btc
            return q.sort_values('price',ascending=ascending)
        bids,asks=book_frame('bids',False),book_frame('asks',True)
        bid,ask=bids.price.iloc[0],asks.price.iloc[0]
        if ask<=bid:raise ValueError('Crossed book')
        mid=(bid+ask)/2
        spread=(ask-bid)/mid*10000
        live['spread_bps']=spread
        live.update(best_bid=bid,best_ask=ask,mid_price=mid)
        # 多價格區間深度：涵蓋不足僅是觀察下限，不可當成完整深度。
        depth_records=[]
        for band in [.001,.005,.01]:
            lo,hi=mid*(1-band),mid*(1+band)
            bd=bids.loc[bids.price>=lo,'notional_usdt'].sum()
            ad=asks.loc[asks.price<=hi,'notional_usdt'].sum()
            bc=bool(bids.price.min()<=lo); ac=bool(asks.price.max()>=hi)
            covered=bc and ac
            depth_records.append(dict(price_band_pct=band*100,bid_depth_usdt=bd,ask_depth_usdt=ad,total_depth_usdt=bd+ad,bid_coverage=bc,ask_coverage=ac,full_coverage=covered,order_book_imbalance=(bd-ad)/(bd+ad) if covered and bd+ad>0 else np.nan))
        depth_df=pd.DataFrame(depth_records).assign(timestamp=ts(b),exchange=EXCHANGE,symbol=SYMBOL)
        bids_df=bids.assign(timestamp=ts(b),exchange=EXCHANGE,symbol=SYMBOL)
        asks_df=asks.assign(timestamp=ts(b),exchange=EXCHANGE,symbol=SYMBOL)
        near=depth_records[0]; bd=near['bid_depth_usdt']; ad=near['ask_depth_usdt']
        live.update(depth_coverage_0_1pct=near['full_coverage'],bid_depth_0_1pct_usdt=bd,ask_depth_0_1pct_usdt=ad,obi_0_1pct=near['order_book_imbalance'])
        # 10萬、50萬、100萬、500萬 U 雙向滑價壓力測試。名目價值以 mid 換算，非實際成交金額。
        stress=[]
        for amount in [100000,500000,1000000,5000000]:
            for side in ['BUY','SELL']:
                rec=estimate_slippage(side,amount/mid,bids,asks,mid)
                stress.append(dict(rec,target_notional_usdt=amount,timestamp=ts(b),exchange=EXCHANGE,symbol=SYMBOL))
        slippage_df=pd.DataFrame(stress)
        sims={r['side']:r for r in stress if r['target_notional_usdt']==1000000}
        insufficient=not all(x['fully_filled'] for x in sims.values())
        live.update(buy_1m_slippage_pct=sims['BUY']['estimated_slippage_pct'],sell_1m_slippage_pct=sims['SELL']['estimated_slippage_pct'],fill_insufficient=float(insufficient))
        # 即使深度區間不完整，仍保留承接不足的獨立警報；完整模組分數則保持未知。
        if not near['full_coverage'] or bd+ad<=0:
            errors.append('Incomplete or empty ±0.1% depth; liquidity score unavailable')
        else:
            ratio=1e6/min(bd,ad) if min(bd,ad)>0 else np.inf
            depth_score=100 if np.isinf(ratio) else tier(ratio,[.25,.5,1,2])
            live['score_liquidity']=100 if insufficient else peak(depth_score,tier(spread,[1,2,5,10]),tier(max(live['buy_1m_slippage_pct'],live['sell_1m_slippage_pct']),[.05,.1,.3,.5]))
    except Exception as e:errors.append(f'book validation: {e}')
    # 歷史模組使用最近完成小時；即時模組使用最新快照。
    # 保留各自來源時間；此為混合頻率評分，不是逐筆同步風險分數。
    latest=m.iloc[-1]
    hour_age=(now-latest.asof_time).total_seconds()/60
    live['historical_asof']=latest.asof_time
    live['historical_age_min']=hour_age
    live['oi_source_time']=latest.oi_source_time
    live['funding_source_time']=latest.fundingTime
    for k in core:live['score_'+k]=latest['score_'+k] if 0<=hour_age<=75 else np.nan
    # 僅當六個模組全部有效才計算完整 0–100 分。
    live['coverage_pct']=sum(w for k,w in WEIGHTS.items() if np.isfinite(live['score_'+k]))
    live['market_risk_score']=sum(live['score_'+k]*w/100 for k,w in WEIGHTS.items()) if live['coverage_pct']==100 else np.nan
    live['risk_grade']=grade(live['market_risk_score'])
    live['data_health']='PASS' if live['coverage_pct']==100 and not errors else 'DEGRADED'
    live['diagnostics']='; '.join(errors)
    live_df=pd.DataFrame([live])
    live_alerts=[]
    # 最近完成小時仍在可接受時間內才呈現歷史規則。
    for rule,status,severity in historical_rules(latest):
        if not 0<=hour_age<=75:status,severity='UNKNOWN',''
        live_alerts.append((rule,status,severity))
    live_alerts += [decide(live,'R005',['score_liquidity'],lambda v:v>=50,'HIGH'),decide(live,'R006',['last_index_deviation_pct'],lambda v:abs(v)>=.5,'HIGH'),('R010','CLEAR' if live['data_health']=='PASS' else 'TRIGGERED','' if live['data_health']=='PASS' else 'HIGH')]
    live_alerts_df=pd.DataFrame(live_alerts,columns=['rule_id','status','severity'])
    live_alerts_df['evaluated_at']=now
    live_alerts_df['scope']='mixed_frequency_snapshot'
    # 承接不足獨立升級，不受加權分數限制。
    if live.get('fill_insufficient')==1:
        live_alerts_df.loc[live_alerts_df.rule_id.eq('R005'),['status','severity']]=['TRIGGERED','CRITICAL']
    # 保存原 Cell 30–36 的完整產物；空表代表本次快照無法計算。
    extra_frames={'order_book_bids':bids_df,'order_book_asks':asks_df,'market_depth':depth_df,'slippage_test':slippage_df,'api_log':pd.DataFrame(api_log),'initial_price_snapshot':price_df}
    for name,frame in extra_frames.items():
        save_table(name,frame)
        frame.to_csv(OUT/f'{name}.csv',index=False)
    for name,frame in [('market_risk_features',m),('historical_alerts',alerts_df),('latest_risk_snapshot',live_df),('latest_alerts',live_alerts_df)]:save_table(name,frame)
    for name,frame in [('market_risk_features',m),('historical_alerts',alerts_df),('latest_risk_snapshot',live_df),('latest_alerts',live_alerts_df),('quality_report',quality_df),('eda_stats',eda_stats)]:frame.to_csv(OUT/f'{name}.csv',index=False)
    # 匯出自動欄位清冊，尚非完整業務語意資料字典。
    frames={'market_risk_features':m,'latest_risk_snapshot':live_df,'historical_alerts':alerts_df,'latest_alerts':live_alerts_df,**extra_frames,**{'raw_'+k:v for k,v in raw_frames.items()}}
    dictionary=pd.DataFrame([{'table':t,'column':k,'dtype':str(df[k].dtype),'missing':int(df[k].isna().sum())} for t,df in frames.items() for k in df])
    save_table('data_dictionary',dictionary);dictionary.to_csv(OUT/'data_dictionary.csv',index=False)
    with open(OUT/'model_config.json','w') as fh:json.dump({'version':'0.2','weights':WEIGHTS,'historical_max_points':65,'oi_assumed_delay_h':1,'funding_assumed_delay_seconds':1,'funding_assumed_intervals_h':[1,2,4,6,8],'candle_limit':CANDLE_LIMIT,'oi_limit':OI_LIMIT,'funding_limit':FUNDING_LIMIT,'funding_max_age_h':8,'live_max_age_seconds':MAX_SNAPSHOT_AGE_SECONDS,'historical_max_age_min':75,'thresholds':'Candidate rules in source; not backtested','historical_liquidity_and_dislocation':'Unavailable'},fh,indent=2)
    print('STEP 06–08 — feature coverage and latest risk snapshot')
    display(m[['asof_time','realized_vol_24h_pct','var95_1h_pct','es95_1h_pct','historical_coverage_pct','historical_partial_points_65']].tail())
    display(live_df.T);display(live_alerts_df)
    print('STEP 02-F / 08｜市場深度及滑價模擬'); display(depth_df);display(slippage_df)
    print('SQL — historical triggered alerts:')
    display(db.execute("SELECT rule_id, COUNT(*) AS event_bars FROM historical_alerts WHERE status='TRIGGERED' GROUP BY rule_id ORDER BY event_bars DESC").df())
    # 將暫存寫入資料庫檔案並關閉連線；資料夾可整體下載備份。
    db.execute('CHECKPOINT');db.close()
    print('STEP 01–08 execution finished. Review quality and UNKNOWN statuses before acceptance.')
    print('Output folder:', OUT)
    print('\n'.join(sorted(p.name for p in OUT.iterdir())))


# STEP 09–10：離線回測及視覺化，沿用既有 ZIP，不重抓歷史資料。
def validate_and_visualize(source, output_dir):
    # -*- coding: utf-8 -*-
    """Portfolio 03 | STEP 09–10 離線回測與 Dashboard V2。
    用法：python P03_STEP09_10.py Portfolio_03_STEP01_08.zip --out portfolio_03_step09_10
    Colab：%run P03_STEP09_10.py /content/Portfolio_03_STEP01_08.zip --out /content/portfolio_03_step09_10
    不重新呼叫交易所 API；只讀取已保存的市場快照與歷史資料。
    """
    import argparse, io, json, zipfile, html
    from pathlib import Path
    import numpy as np
    import pandas as pd
    from scipy.stats import binomtest
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    # STEP 09-A | 載入已保存的資料與模型設定，避免回測時覆蓋原始資料。
    from types import SimpleNamespace
    args=SimpleNamespace(source=source,out=output_dir)
    out=args.out; out.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(args.source) as z:
        def read(name): return pd.read_csv(io.BytesIO(z.read(name)))
        m=read('market_risk_features.csv'); alerts=read('historical_alerts.csv')
        live=read('latest_risk_snapshot.csv').iloc[0]; la=read('latest_alerts.csv')
        stress=read('slippage_test.csv'); depth=read('market_depth.csv')
        quality=read('quality_report.csv'); api=read('api_log.csv')
        config=json.loads(z.read('model_config.json'))
    for c in ['asof_time','oi_available','funding_available']:
        m[c]=pd.to_datetime(m[c],utc=True,errors='coerce')
    m=m.sort_values('asof_time').reset_index(drop=True)
    assert m.asof_time.notna().all() and not m.asof_time.duplicated().any()
    assert m.asof_time.diff().dropna().eq(pd.Timedelta(hours=1)).all()
    assert (m.oi_available.dropna()<=m.loc[m.oi_available.notna(),'asof_time']).all()
    assert (m.funding_available.dropna()<=m.loc[m.funding_available.notna(),'asof_time']).all()
    weights=config['weights']; assert sum(weights.values())==100
    if int(live.coverage_pct)==100:
        assert np.isclose(sum(float(live['score_'+k])*w/100 for k,w in weights.items()),live.market_risk_score)

    # STEP 09-B | VaR 回測：原始模型用 t-1 及更早的報酬，故與 t 小時結束時的實際損失比較。
    # 注意此處 t 是損失實現時間，不是預測發布時間；不得把同一筆預測向後再移一小時。
    r=m.return_1h_pct; loss=-r
    reproduced=loss.shift(1).rolling(72,min_periods=48).quantile(.95).clip(lower=0)
    assert np.allclose(reproduced,m.var95_1h_pct,equal_nan=True)
    v=m.loc[loss.notna() & reproduced.notna(),['asof_time','return_1h_pct','var95_1h_pct','es95_1h_pct']].copy()
    v['forecast_origin']=v.asof_time-pd.Timedelta(hours=1)
    v['loss_pct']=-v.return_1h_pct; v['breach']=v.loss_pct>v.var95_1h_pct
    v.to_csv(out/'var_backtest.csv',index=False)

    def coverage_stats(x,label):
        n=len(x); k=int(x.breach.sum()); test=binomtest(k,n,.05) if n else None
        ci=test.proportion_ci(.95) if n else None
        return dict(segment=label,n=n,breaches=k,expected=n*.05,breach_rate_pct=k/n*100 if n else np.nan,
                    exact_binomial_p=test.pvalue if n else np.nan,ci95_low_pct=ci.low*100 if n else np.nan,ci95_high_pct=ci.high*100 if n else np.nan,
                    mean_breach_loss_pct=x.loc[x.breach,'loss_pct'].mean(),mean_es_on_breach_pct=x.loc[x.breach,'es95_1h_pct'].mean())
    cut=int(len(v)*.7)
    var_summary=pd.DataFrame([coverage_stats(v,'all'),coverage_stats(v.iloc[:cut],'first_70pct'),coverage_stats(v.iloc[cut:],'last_30pct')])
    var_summary.to_csv(out/'var_summary.csv',index=False)

    # STEP 09-C | 同一評估期間比較不同 VaR 歷史窗口，避免不同樣本期間造成不公平比較。
    # 這是探索性敏感度分析，不選出最佳窗口，也不宣稱樣本外驗證。
    preds={h:loss.shift(1).rolling(h,min_periods=h).quantile(.95).clip(lower=0) for h in [48,72,96,168]}
    common=loss.notna() & pd.DataFrame(preds).notna().all(axis=1)
    sens=pd.DataFrame([dict(window_h=h,n=int(common.sum()),breaches=int(((loss>p)&common).sum()),breach_rate_pct=float((loss[common]>p[common]).mean()*100)) for h,p in preds.items()])
    sens.to_csv(out/'var_sensitivity.csv',index=False)

    # STEP 09-D | 歷史規則評估：UNKNOWN 不納入可評估分母；無事件標籤，不能計算 precision/recall。
    summary=alerts.groupby(['rule_id','status']).size().unstack(fill_value=0).reindex(columns=['CLEAR','TRIGGERED','UNKNOWN'],fill_value=0)
    summary['eligible']=summary.CLEAR+summary.TRIGGERED
    summary['trigger_rate_pct']=100*summary.TRIGGERED/summary.eligible.replace(0,np.nan)
    summary.reset_index().to_csv(out/'alert_summary.csv',index=False)
    # 三種 OI 門檻、三種價格門檻及兩種相對量門檻；固定可評估樣本，不調參求最佳結果。
    e=m.dropna(subset=['return_1h_pct','oi_change_1h_pct','rvol_24h'])
    rows=[]
    for price in [2,3,4]:
        for oi in [2,5,10]:
            for volume in [2,3]:
                base=(e.oi_change_1h_pct<=-oi)&(e.rvol_24h>=volume)
                rows.append(dict(price_threshold_pct=price,oi_drop_threshold_pct=oi,rvol_threshold=volume,n=len(e),long_stress=int((base&(e.return_1h_pct<=-price)).sum()),short_stress=int((base&(e.return_1h_pct>=price)).sum())))
    pd.DataFrame(rows).to_csv(out/'rule_sensitivity.csv',index=False)

    # STEP 09-E | 重新實作七項歷史規則，逐行核對原始警報是否一致。
    rules={
     'R001':(['funding_daily_pct','oi_change_1h_pct'],lambda f,o:(f>=.30)&(o>=5)),
     'R002':(['funding_daily_pct','oi_change_1h_pct'],lambda f,o:(f<=-.30)&(o>=5)),
     'R003':(['return_1h_pct','oi_change_1h_pct','rvol_24h'],lambda r,o,v:(r<=-3)&(o<=-10)&(v>=3)),
     'R004':(['return_1h_pct','oi_change_1h_pct','rvol_24h'],lambda r,o,v:(r>=3)&(o<=-10)&(v>=3)),
     'R007':(['intrabar_range_pct'],lambda r:r>=5),
     'R008':(['rvol_24h'],lambda v:(v>=3)|(v<=.3)),
     'R009':(['oi_change_1h_pct'],lambda o:abs(o)>=10)}
    recs=[]
    for rule,(cols,fn) in rules.items():
        valid=m[cols].notna().all(axis=1); hit=fn(*(m[c] for c in cols))
        recs.append(pd.DataFrame({'asof_time':m.asof_time,'rule_id':rule,'recomputed':np.where(valid,np.where(hit,'TRIGGERED','CLEAR'),'UNKNOWN')}))
    check=pd.concat(recs); original=alerts.copy(); original.asof_time=pd.to_datetime(original.asof_time,utc=True)
    check=check.merge(original[['asof_time','rule_id','status']],on=['asof_time','rule_id'],how='outer',validate='one_to_one')
    check['match']=check.recomputed.eq(check.status); check.to_csv(out/'rule_reconciliation.csv',index=False)
    assert check['match'].all()

    # STEP 09-F | R011：大型壓力測試的觀察範圍不足提示，與 R005 的核心 100 萬 U 警報分開。
    # 不能據有限檔位推斷整個市場沒有更多流動性；不更改原始模型分數。
    # Alert detail 同時寫入 CSV 與網頁，缺值時保留原判定。
    def val(x, n=2, unit='%'):
        return f'{x:,.{n}f}{unit}' if pd.notna(x) else '無資料'
    row=m.iloc[-1]
    fund=val(row.funding_daily_pct,5)
    oi=val(row.oi_change_1h_pct)
    ret=val(row.return_1h_pct)
    rv=val(row.rvol_24h,2,'×')
    liq=val(live.score_liquidity,0,'')
    reasons={
        'R001':f'多頭擁擠｜日化費率 {fund} · OI 1h {oi}｜費率 ≥ 0.30% 且 OI ≥ 5%',
        'R002':f'空頭擁擠｜日化費率 {fund} · OI 1h {oi}｜費率 ≤ −0.30% 且 OI ≥ 5%',
        'R003':f'多頭清算壓力｜1h {ret} · OI {oi} · RVOL {rv}｜報酬 ≤ −3%、OI ≤ −10% 且量比 ≥ 3×',
        'R004':f'空頭清算壓力｜1h {ret} · OI {oi} · RVOL {rv}｜報酬 ≥ 3%、OI ≤ −10% 且量比 ≥ 3×',
        'R005':f'流動性｜評分 {liq} / 100 · 100 萬 USDT 測試｜≥ 50 分觸發，任一方向無法全額成交升為 CRITICAL',
        'R006':f'成交價偏離｜Last / Index − 1 為 {val(live.last_index_deviation_pct,4)}｜絕對值 ≥ 0.50%',
        'R007':f'價格振幅｜1h {val(row.intrabar_range_pct)}｜振幅 ≥ 5%',
        'R008':f'成交量異常｜RVOL {rv}｜量比 ≥ 3× 或 ≤ 0.30×',
        'R009':f'持倉異動｜OI 1h {oi}｜變動絕對值 ≥ 10%',
        'R010':f'資料品質｜{live.data_health} · 覆蓋率 {val(live.coverage_pct,0)}｜非 PASS 觸發'
                + (f' · {live.diagnostics}' if pd.notna(live.diagnostics) else '')
    }
    la['detail']=la.rule_id.map(reasons)
    la.loc[la.status.eq('UNKNOWN'),'detail']='資料不足或逾時，無法判定。'+la.detail
    large=stress[stress.target_notional_usdt.eq(5_000_000)]
    for side in ['BUY','SELL']:
        ss=large[large.side.eq(side)]
        if len(ss)!=1 or pd.isna(ss.iloc[0].fill_ratio_pct): status='UNKNOWN'; detail='Missing stress result'
        else:
            ratio=float(ss.iloc[0].fill_ratio_pct); status='ADVISORY' if ratio<99.999 else 'CLEAR'
            detail=f'{side} · 500 萬 USDT｜可見委託簿模擬成交率 {ratio:.2f}% · 低於 99.999% 提示'
        la=pd.concat([la,pd.DataFrame([dict(rule_id='R011_'+side,status=status,severity='ADVISORY' if status=='ADVISORY' else '',evaluated_at=live.evaluated_at,scope='displayed_book_stress',detail=detail)])],ignore_index=True)
    la.to_csv(out/'latest_alerts_v2.csv',index=False)
    # 最劇烈的一小時：僅作資料內部事件復盤，不將其冒充已查證的外部新聞或清算事件。
    event=m.loc[m.return_1h_pct.idxmin()].to_frame().T
    event.to_csv(out/'worst_hour_case.csv',index=False)

    # STEP 10 | 產生離線 Dashboard V2。歷史核心 0–65 分與完整 0–100 分分開顯示。
    # 資料時間固定於 ZIP 快照，開啟 HTML 不會自動刷新。
    fig=make_subplots(rows=5,cols=1,shared_xaxes=True,vertical_spacing=.045,subplot_titles=['Perpetual close (USDT)','OI contracts | assumed publication delay','Settled funding daily equivalent (%)','Core risk points (0–65) / coverage (%)','1H loss vs historical VaR and ES (%)'])
    for row,col,name in [(1,'close','Close'),(2,'oi_contracts','OI'),(3,'funding_daily_pct','Funding'),(4,'historical_partial_points_65','Core points'),(4,'historical_coverage_pct','Coverage %')]:
        fig.add_trace(go.Scatter(x=m.asof_time,y=m[col],name=name,mode='lines',connectgaps=False),row=row,col=1)
    for col,name in [('loss_pct','Observed loss'),('var95_1h_pct','95% VaR'),('es95_1h_pct','95% ES')]:
        fig.add_trace(go.Scatter(x=v.asof_time,y=v[col],name=name,mode='lines'),row=5,col=1)
    fig.add_trace(go.Scatter(x=v.loc[v.breach,'asof_time'],y=v.loc[v.breach,'loss_pct'],name='VaR exceedance',mode='markers',marker=dict(color='#ef8468',size=7)),row=5,col=1)
    fig.update_layout(template='plotly_dark',height=1220,paper_bgcolor='#111a28',plot_bgcolor='#111a28',margin=dict(l=55,r=20,t=55,b=30),legend=dict(orientation='h',y=-.035))
    fig.update_yaxes(range=[0,100],row=4,col=1)
    for i in range(1,6):fig.update_xaxes(title_text='UTC' if i==5 else None,row=i,col=1)
    chart=fig.to_html(full_html=False,include_plotlyjs=True,config={'responsive':True,'displaylogo':False})
    li=make_subplots(rows=1,cols=2,subplot_titles=['Observed-book fill ratio (%)','Full-fill slippage (%)'])
    for side in ['BUY','SELL']:
        s=stress[stress.side.eq(side)]; labels=[f'{n/1000:,.0f}K' for n in s.target_notional_usdt]
        li.add_trace(go.Bar(x=labels,y=s.fill_ratio_pct,name=side),row=1,col=1)
        li.add_trace(go.Bar(x=labels,y=s.estimated_slippage_pct,name=side,showlegend=False),row=1,col=2)
    li.update_yaxes(range=[0,105],row=1,col=1); li.update_layout(template='plotly_dark',height=380,barmode='group',paper_bgcolor='#111a28',plot_bgcolor='#111a28',margin=dict(l=40,r=20,t=55,b=30))
    li_chart=li.to_html(full_html=False,include_plotlyjs=False,config={'responsive':True,'displaylogo':False})
    def esc(x):return html.escape(str(x))
    def fmt(x,d=2):return f'{x:,.{d}f}' if pd.notna(x) else 'N/A'
    def table(df):return df.to_html(index=False,border=0,na_rep='—',float_format=lambda x:f'{x:,.4f}',escape=True)
    def kpi(label,value,note=''):return f'<div class="kpi"><small>{esc(label)}</small><strong>{esc(value)}</strong><span>{esc(note)}</span></div>'
    score=var_summary.iloc[0]; grade=live.risk_grade
    kpis=''.join([kpi('Market risk score',fmt(live.market_risk_score)+' / 100',grade+' · candidate model'),kpi('Module coverage',fmt(live.coverage_pct,0)+'%','Mixed-frequency snapshot'),kpi('Last Price',fmt(live.get('last_price'),1),'USDT · Saved price'),kpi('VaR exceedance',fmt(score.breach_rate_pct,1)+'%',f'{int(score.breaches)}/{int(score.n)} · target 5%')])
    bars=''.join(f'<div class="factor"><span>{esc(k)} · {w}% weight</span><b>{fmt(live["score_"+k],0)}</b><div class="track"><i style="width:{float(live["score_"+k]) if pd.notna(live["score_"+k]) else 0}%"></i></div></div>' for k,w in weights.items())
    page='''<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>P03 | Market Risk V2</title><style>
    *{box-sizing:border-box}body{margin:0;background:#0b1220;color:#e1eaf6;font:15px/1.6 system-ui,sans-serif}main{max-width:1240px;margin:auto;padding:28px}h1{font-size:32px;line-height:1.15;margin:8px 0}h2{font-size:20px;margin:0 0 15px}p{color:#b3c0d1}.eyebrow,small{color:#9cb0c6;letter-spacing:.06em}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(205px,1fr));gap:12px}.kpi,section{background:#111a28;border:1px solid #29384c;border-radius:12px;padding:20px;margin-bottom:15px}.kpi strong{font-size:29px;display:block;line-height:1.5}.kpi span{color:#a8b6c9;font-size:12px}.factor{margin:12px 0}.factor b{float:right}.track{height:8px;background:#243348;border-radius:5px;overflow:hidden}.track i{display:block;height:100%;background:#75a9db}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:13px}td,th{padding:9px;text-align:left;border-bottom:1px solid #29384c;white-space:nowrap}th{color:#9cb0c6}.notice{border-left:4px solid #e7b86e;padding:4px 12px;color:#eed6ae}footer{color:#9cb0c6;font-size:12px} @media(max-width:600px){main{padding:12px}h1{font-size:25px}section{padding:12px}}</style><main>'''
    page+=f'<div class="eyebrow">PORTFOLIO 03 / MARKET RISK INTELLIGENCE / V2</div><h1>Crypto Derivatives Risk Monitor</h1><p>OKX · BTC-USDT-SWAP · saved snapshot {esc(live.evaluated_at)} · UTC · OFFLINE / NOT LIVE</p><div class="grid">{kpis}</div>'
    page+=f'<section><h2>01 / Risk factor breakdown</h2>{bars}<p>Original V0.2 candidate score; no recalibration. Historical components and instantaneous book quotes have different timestamps.</p></section>'
    # 顯示快照價格，模擬器僅在頁面內運算，不覆寫歷史資料。
    prices=''.join(kpi(label,val(live.get(key),1,''),note) for label,key,note in [
        ('Last Price','last_price','最新成交價 · USDT'),('Mark Price','mark_price','標記價格 · USDT'),
        ('Index Price','index_price','指數價格 · USDT')])
    prices+=kpi('Last vs Index',val(live.last_index_deviation_pct,4),'R006 · ±0.50%')
    base=live.get('index_price')
    if pd.isna(base) or base<=0: base=row.close
    page+=f'<section id="alerts"><h2>02 / Alert Center</h2><div class="grid">{prices}</div>'
    page+=f'<p>快照 · {esc(live.evaluated_at)}<br>小時指標截至 {esc(m.iloc[-1].asof_time)} · 清算壓力為代理訊號</p>'
    page+='<div class="scroll">'+table(la.sort_values("rule_id")[["rule_id","status","severity","detail"]])+'</div>'
    page+='<p>R011 比較 500 萬 USDT 委託與可見深度。低於 99.999% 時提示，實際成交仍取決於當時掛單。</p></section>'
    page+='''
    <style>
    #alerts td:last-child{white-space:normal;min-width:260px;line-height:1.75}
    #alerts td:first-child{font-weight:700;color:#aaceff}
    #alerts td:nth-child(2){color:#65dbc2}
    #alerts tr:has(.warn){background:#302621}
    #alerts td.warn,#lab .warn{color:#ffc178}
    #alerts tr:hover{background:#1b2b40}
    #alerts tr td:last-child{overflow-wrap:anywhere}
    #lab{border-color:#366887}
    #lab label{display:inline-block;margin:5px 14px 14px 0;color:#b6cbe4}
    #lab select,#lab input{display:block;margin-top:6px;padding:10px;border:1px solid #476182;border-radius:7px;background:#0b1220;color:white;font:inherit;width:100%}
    #lab output{color:#65dbc2;font-weight:600}
    @media(max-width:760px){
    #alerts thead{display:none}#alerts tbody,#alerts table{display:block}
    #alerts tr{display:flex;flex-wrap:wrap;border-bottom:1px solid #304259;padding:8px 0}
    #alerts td{border:0;padding:4px}#alerts tr td:last-child{width:100%;min-width:0}
    .kpi strong{font-size:24px}}
    </style>
    <section id="lab"><small>SCENARIO LAB / 離線模擬</small>
    <h2>成交價與指數偏離測試</h2>
    <p>以快照指數為起點，假設一小時後的市場變動及合約價差。只測試 R006，不影響上方警報、風險分數與下方回測。</p>
    <label>情境<select id="scenario"><option>日常交易</option><option>市場同步下跌</option><option>合約急跌折價</option><option>合約急漲溢價</option></select></label>
    <label>起始指數價格（USDT）<input id="anchor" type="number" min="100" max="10000000" step="0.1" value="BASE_PRICE"></label>
    <div class="grid" id="quotes"></div><output aria-live="polite" id="verdict"></output></section>
    <script>
    (() => {
    document.querySelectorAll('#alerts td:nth-child(2)').forEach(el=>{
      if(el.textContent!=='CLEAR')el.classList.add('warn')
    });
    const $=id=>document.getElementById(id);
    // 單位為基點，依序為指數變動、標記價相對指數偏差、成交價相對指數偏差。
    const cases=[[14,-1.2,-1.6],[-412,-4.8,-8.7],[-183,-9.6,-63.7],[217,8.5,57.2]];
    const tick=x=>Math.round(x*10)/10;
    const fmt=x=>x.toLocaleString('en-US',{minimumFractionDigits:1,maximumFractionDigits:1});
    function refresh(){
      const start=$('anchor').valueAsNumber, out=$('verdict');
      $('quotes').replaceChildren();
      if(!Number.isFinite(start)||!$('anchor').validity.valid){
        out.textContent='請輸入 100 至 10,000,000 USDT，最多一位小數';return
      }
      const [move,m,l]=cases[$('scenario').selectedIndex];
      const index=tick(start*(1+move/10000)),mark=tick(index*(1+m/10000)),last=tick(index*(1+l/10000));
      const gap=(last/index-1)*100,alarm=Math.abs(Math.round(last*10)-Math.round(index*10))*200>=Math.round(index*10);
      for(const [name,price,desc] of [['Last Price',last,'成交價'],['Mark Price',mark,'標記價格'],['Index Price',index,'指數價格']]){
        const card=document.createElement('div');card.className='kpi';
        card.innerHTML='<small>'+name+'</small><strong>'+fmt(price)+'</strong><span>'+desc+' · USDT</span>';
        $('quotes').append(card)
      }
      out.className=alarm?'warn':'';
      out.textContent='R006 · '+(alarm?'TRIGGERED · HIGH':'CLEAR')+' ｜ Last vs Index '+gap.toFixed(4)+'% ｜ 指數變動 '+((index/start-1)*100).toFixed(2)+'%';
    }
    $('anchor').oninput=$('scenario').onchange=refresh;refresh()
    })()
    </script>'''.replace('BASE_PRICE',f'{base:.1f}')

    page+=f'<section><h2>03 / Market history &amp; model diagnostics</h2>{chart}<p>Core score maximum is 65; missing liquidity and dislocation history are not backfilled. OI publication delay is assumed, not verified.</p></section>'
    page+=f'<section><h2>04 / Liquidity stress testing</h2>{li_chart}<div class="scroll">{table(depth[["price_band_pct","bid_depth_usdt","ask_depth_usdt","full_coverage","order_book_imbalance"]])}</div><p>Incomplete depth is a lower bound. No full-fill slippage is shown for incomplete simulated fills.</p></section>'
    page+=f'<section><h2>05 / VaR validation &amp; sensitivity</h2><div class="scroll">{table(var_summary)}</div><p>Exact binomial p-values assume independent Bernoulli outcomes; serial dependence may invalidate that assumption. Split is descriptive only. No independent holdout or ES formal calibration.</p><div class="scroll">{table(sens)}</div></section>'
    page+=f'<section><h2>06 / Historical rule coverage</h2><div class="scroll">{table(summary.reset_index())}</div><p>No confirmed liquidation labels; alert frequency is not prediction accuracy. Reconciliation: {int(check.match.sum())}/{len(check)} statuses match.</p></section>'
    page+=f'<section><h2>07 / Data health</h2><div class="scroll">{table(quality)}</div><p>API log: {int(api.status.eq("PASS").sum())}/{len(api)} successful requests. 30-day RVOL unavailable. Historical order-book and price-dislocation observations unavailable.</p></section><footer>Research prototype · source: supplied STEP 01–08 ZIP · no independent market data verification · not a production monitoring service.</footer></main></html>'
    (out/'dashboard_v2.html').write_text(page,encoding='utf-8')
    report=dict(source=str(args.source.name),version='0.3-validation',rows=len(m),var=var_summary.to_dict('records'),rules_reconciled=int(check.match.sum()),historical_core_rows=int(m.historical_partial_points_65.notna().sum()),large_sell_fill_pct=float(large.loc[large.side.eq('SELL'),'fill_ratio_pct'].iloc[0]) if len(large.loc[large.side.eq('SELL')]) else None,limitations=['offline snapshot','historical liquidity and dislocation absent','no liquidation event labels','OI publication delay assumed','no independent out-of-sample validation'])
    (out/'validation_summary.json').write_text(json.dumps(report,indent=2,default=str),encoding='utf-8')
    print(var_summary.to_string(index=False));print(summary.to_string());print('Historical rule reconciliation:',len(check));print('Output:',out.resolve())


# STEP 11：自動擷取資料集最劇烈下跌時段及大型交易壓力情境。
# 事件成因未經外部查證，因此只報告觀測事實與模型狀態，不宣稱已確認清算。
def incident_review(output_dir):
    event = pd.read_csv(output_dir / 'worst_hour_case.csv').iloc[0]
    risk = pd.read_csv(output_dir / 'var_summary.csv').iloc[0]
    rules = pd.read_csv(output_dir / 'rule_reconciliation.csv')
    alerts = pd.read_csv(output_dir / 'latest_alerts_v2.csv')
    at = pd.Timestamp(event.asof_time)
    rules = rules[pd.to_datetime(rules.asof_time, utc=True).eq(at)]
    loss = -float(event.return_1h_pct)
    var = float(event.var95_1h_pct)
    ratio = f'{loss/var:.2f}x' if var > 0 else 'N/A'
    lines = ['# STEP 11 | Market Stress Case', '',
             f'- 區間結束 UTC: {at}; 台灣時間: {at.tz_convert("Asia/Taipei")}',
             f'- 1H 報酬率: {event.return_1h_pct:.4f}%',
             f'- 相對成交量: {event.rvol_24h:.4f}x',
             f'- 區間振幅: {event.intrabar_range_pct:.4f}%',
             f'- 95% VaR: {var:.4f}%; ES: {event.es95_1h_pct:.4f}%; 損失/VaR: {ratio}',
             f'- VaR 全樣本超越率: {risk.breach_rate_pct:.2f}% ({int(risk.breaches)}/{int(risk.n)})',
             '', '## 事件當時警報']
    lines += [f'- {r.rule_id}: {r.recomputed}' for r in rules.itertuples()]
    lines += ['', '## 最新大型交易壓力測試（不同時間的快照）']
    lines += [f'- {r.rule_id}: {r.status}; {r.detail}' for r in alerts[alerts.rule_id.str.startswith('R011')].itertuples()]
    lines += ['', '## 限制及應對', '資料集內部事件，未獨立查證成因；缺少真實清算標籤及歷史訂單簿，不能認定連鎖清算。', '提高監控頻率，檢查 OI、實際清算資料及行情來源；保留 UNKNOWN 狀態。', 'STEP 12 求職 README 與面試文件另附。']
    (output_dir / 'incident_review.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')

# 統一執行入口：保留離線重現及重新取得公開行情兩種模式。
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, help='既有 STEP 01–08 ZIP，離線重現')
    parser.add_argument('--out', type=Path, default=Path('portfolio_03_final_results'))
    args = parser.parse_args()
    out = args.out.resolve(); out.mkdir(parents=True, exist_ok=True)
    source = args.source
    if source is None:
        raw = out / 'step01_08'
        acquire_and_score(raw)
        source = Path(shutil.make_archive(str(out / 'step01_08_snapshot'), 'zip', raw))
    validate_and_visualize(source, out / 'step09_11')
    incident_review(out / 'step09_11')
    print('STEP 01–11 analytical pipeline complete. STEP 12 documentation is provided separately.')
    print('Outputs:', out)

if __name__ == '__main__':
    main()
