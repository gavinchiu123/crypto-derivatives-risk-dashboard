"""Generate a wholly synthetic offline input; no exchange data or network access."""
from pathlib import Path
import argparse, json, zipfile
import numpy as np
import pandas as pd

def build(path):
    rng=np.random.default_rng(7319); n=360
    t=pd.date_range('2020-01-01',periods=n,freq='h',tz='UTC')
    r=rng.normal(0,.65,n); r[0]=np.nan; r[180:220]*=2; r[210]=-4.8; r[310]=3.8
    oi=rng.normal(0,1.2,n); oi[210]=-13; oi[310]=-12; oi[:12]=np.nan; oi[230:242]=np.nan
    funding=rng.normal(.02,.04,n); funding[150:155]=.42; oi[150:155]=6
    vol=rng.lognormal(0,.2,n); vol[[210,310]]=6
    m=pd.DataFrame(dict(asof_time=t,return_1h_pct=r,oi_change_1h_pct=oi,funding_daily_pct=funding,close=68420.0*np.cumprod(1+np.nan_to_num(r)/100),oi_contracts=10000*np.cumprod(1+np.nan_to_num(oi)/100),intrabar_range_pct=np.abs(np.nan_to_num(r))+rng.uniform(.1,.8,n)))
    m.loc[np.isnan(oi),'oi_contracts']=np.nan
    m['rvol_24h']=vol/pd.Series(vol).shift(1).rolling(24).mean();m['oi_available']=m.asof_time.where(m.oi_contracts.notna());m['funding_available']=m.asof_time
    loss=-m.return_1h_pct.shift(1); m['var95_1h_pct']=loss.rolling(72,min_periods=48).quantile(.95).clip(lower=0)
    def es(a):
        a=a[np.isfinite(a)];return max(0.,float(np.sort(a)[-max(1,int(np.ceil(.05*len(a)))):].mean()))
    m['es95_1h_pct']=loss.rolling(72,min_periods=48).apply(es,raw=True)
    m['realized_vol_24h_pct']=m.return_1h_pct.rolling(24).std()*np.sqrt(24)
    def z(s):
        p=s.shift(1).rolling(48,min_periods=36);return (s-p.mean())/p.std().replace(0,np.nan)
    m['oi_z_1h']=z(m.oi_change_1h_pct); m['funding_z']=z(m.funding_daily_pct)
    def tier(v,cuts):return float(25*sum(v>=c for c in cuts)) if np.isfinite(v) else np.nan
    def peak(*v):return max([x for x in v if np.isfinite(x)],default=np.nan)
    m['score_volatility']=[peak(tier(abs(a),[1,2,3,5]),tier(b,[2,4,6,10])) if np.isfinite(a) and np.isfinite(b) else np.nan for a,b in zip(r,m.realized_vol_24h_pct)]
    m['score_position']=[peak(tier(abs(a),[2,5,10,20]),tier(abs(b),[1,2,3,4])) if np.isfinite(a) else np.nan for a,b in zip(oi,m.oi_z_1h)]
    m['score_funding']=[peak(tier(abs(a),[.06,.15,.30,.60]),tier(abs(b),[1,2,3,4])) for a,b in zip(funding,m.funding_z)]
    m['score_volume']=[max(tier(v,[1.5,2,3,5]),75 if v<=.15 else 50 if v<=.3 else 25 if v<=.5 else 0) if np.isfinite(v) else np.nan for v in m.rvol_24h]
    weights=dict(volatility=25,liquidity=25,position=20,funding=15,dislocation=10,volume=5)
    core=['volatility','position','funding','volume'];m['historical_coverage_pct']=sum(m['score_'+k].notna().astype(int)*weights[k] for k in core);m['historical_partial_points_65']=sum(m['score_'+k]*weights[k]/100 for k in core)
    def status(vals,hit):return 'UNKNOWN' if not all(np.isfinite(v) for v in vals) else 'TRIGGERED' if hit else 'CLEAR'
    rows=[]
    for a in m.itertuples():
        f,o,r,v,x=a.funding_daily_pct,a.oi_change_1h_pct,a.return_1h_pct,a.rvol_24h,a.intrabar_range_pct
        for rule,vals,hit in [('R001',[f,o],f>=.30 and o>=5),('R002',[f,o],f<=-.30 and o>=5),('R003',[r,o,v],r<=-3 and o<=-10 and v>=3),('R004',[r,o,v],r>=3 and o<=-10 and v>=3),('R007',[x],x>=5),('R008',[v],v>=3 or v<=.3),('R009',[o],abs(o)>=10)]:rows.append(dict(asof_time=a.asof_time,rule_id=rule,status=status(vals,hit)))
    alerts=pd.DataFrame(rows)
    # Use the last synthetic close and two small, scripted basis spreads.
    # All times, quotes and book scenarios in this file are fictional.
    last = round(float(m.close.iloc[-1]), 1)
    index = round(last / 1.00032, 1)
    mark = round(index * 1.00018, 1)
    gaps = [(a / b - 1) * 100 for a,b in ((last,index),(mark,index),(last,mark))]
    spread_bps = 0.1 / last * 10000
    stress = pd.DataFrame([
        dict(side=side, target_notional_usdt=size, fill_ratio_pct=fill, estimated_slippage_pct=slip)
        for side, cases in [
            ('BUY', [(100000,100,.003), (1000000,100,.028), (5000000,100,.34)]),
            ('SELL',[(100000,100,.005), (1000000,100,.043), (5000000,74,np.nan)])]
        for size,fill,slip in cases])
    depth = pd.DataFrame([
        dict(price_band_pct=band, bid_depth_usdt=bid, ask_depth_usdt=ask, full_coverage=full,
             order_book_imbalance=(bid-ask)/(bid+ask) if full else np.nan)
        for band,bid,ask,full in [(.1,1460000,1710000,True),(.5,2790000,3520000,True),
                                  (1.,3700000,5200000,False)]])
    # Apply the same 1M liquidity and three-price tiers as the reference engine.
    core_fill = stress[stress.target_notional_usdt.eq(1000000)]
    insufficient = bool((core_fill.fill_ratio_pct < 99.999).any())
    ratio = 1e6 / min(depth.iloc[0].bid_depth_usdt,depth.iloc[0].ask_depth_usdt)
    liq = 100. if insufficient else peak(tier(ratio,[.25,.5,1,2]),tier(spread_bps,[1,2,5,10]),
                                        tier(core_fill.estimated_slippage_pct.max(),[.05,.1,.3,.5]))
    scores = {k:float(m['score_'+k].iloc[-1]) for k in core}
    scores.update(liquidity=liq,dislocation=tier(max(map(abs,gaps)),[.2,.5,1,2]))
    coverage = sum(weights[k] for k in weights if np.isfinite(scores[k]))
    health = 'PASS' if coverage==100 else 'DEGRADED'
    score = sum(weights[k]*scores[k]/100 for k in weights)
    grade = ['NORMAL','LOW','MEDIUM','HIGH','CRITICAL'][min(4,int(score//20))] if coverage==100 else 'UNKNOWN'
    live = pd.DataFrame([dict(evaluated_at=t[-1],coverage_pct=coverage,market_risk_score=score,
        risk_grade=grade,last_price=last,index_price=index,mark_price=mark,
        last_index_deviation_pct=gaps[0],mark_index_deviation_pct=gaps[1],last_mark_deviation_pct=gaps[2],
        spread_bps=spread_bps,fill_insufficient=int(insufficient),data_health=health,diagnostics='',
        **{'score_'+k:v for k,v in scores.items()})])
    latest = alerts[alerts.asof_time.eq(t[-1])].copy()
    latest['severity'] = np.where(latest.status.eq('TRIGGERED'), np.where(latest.rule_id.eq('R008'),'MEDIUM','HIGH'),'')
    snapshot = [('R005',status([liq],liq>=50),'CRITICAL' if insufficient else 'HIGH'),
                ('R006',status([gaps[0]],abs(gaps[0])>=.5),'HIGH'),
                ('R010','CLEAR' if health=='PASS' else 'TRIGGERED','HIGH')]
    latest = pd.concat([latest,pd.DataFrame([dict(asof_time=t[-1],rule_id=k,status=st,
             severity=sev if st=='TRIGGERED' else '') for k,st,sev in snapshot])],ignore_index=True)
    latest['evaluated_at']=t[-1]
    latest['scope']='synthetic_demo'
    quality=pd.DataFrame([dict(check='source',status='SYNTHETIC',detail='Seed 7319; no exchange observations'),dict(check='missing OI',status='EXPECTED',detail='Intentionally missing observations')]); api=pd.DataFrame(columns=['status'])
    path.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as zf:
        for name,df in dict(market_risk_features=m,historical_alerts=alerts,latest_risk_snapshot=live,latest_alerts=latest,slippage_test=stress,market_depth=depth,quality_report=quality,api_log=api).items():zf.writestr(name+'.csv',df.to_csv(index=False))
        zf.writestr('model_config.json',json.dumps(dict(weights=weights,source='synthetic_demo')))
    return path
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=Path('demo_input.zip'));args=p.parse_args();print(build(args.out))
