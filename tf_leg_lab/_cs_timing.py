from pathlib import Path
import pandas as pd, numpy as np
B=str(Path(__file__).resolve().parents[1])
d=pd.read_parquet(B+r"\cs1000\out\bt_daily_imp_buf80.parquet"); d.index=pd.to_datetime(d.index)
idx=pd.read_parquet(B+r"\cs1000\out\index_daily.parquet")['close'].reindex(d.index).ffill()
def perf(r):
    r=pd.Series(r).dropna(); eq=(1+r).cumprod(); yrs=len(r)/252
    cagr=eq.iloc[-1]**(1/yrs)-1; mdd=(eq/eq.cummax()-1).min(); sd=r.std()
    return dict(cagr=round(cagr*100,2),vol=round(sd*np.sqrt(252)*100,2),mdd=round(mdd*100,2),
                calmar=round(cagr/abs(mdd),2),sharpe=round(r.mean()/sd*np.sqrt(252),2))
ma60=idx.rolling(60).mean(); ma120=idx.rolling(120).mean(); ma200=idx.rolling(200).mean()
rv=idx.pct_change().rolling(20).std()*np.sqrt(252)
def build_h(sig, hi, lo):
    h=pd.Series(np.nan,index=d.index); per=d.index.to_period('M')
    for p in per.unique():
        m=per==p; dt=d.index[m][0]
        s=sig[sig.index<dt].dropna()
        h[m]=(hi if bool(s.iloc[-1]) else lo) if len(s) else lo
    return h.ffill().bfill()
h1=build_h(idx>ma120,0.4,1.0); h2=build_h(rv>0.30,1.0,0.6); h3=build_h(idx>ma200,0.5,1.0)
tests={'基准 h=1.0':pd.Series(1.0,index=d.index),'常数 h=0.8':pd.Series(0.8,index=d.index),
 '趋势MA120：上0.4/下1.0':h1,'趋势MA200：上0.5/下1.0':h3,'波动RV30：高1.0/低0.6':h2,
 '趋势+波动平均':pd.concat([h1,h2],axis=1).mean(axis=1)}
for nm,h in tests.items():
    print(f'{nm:24s}', perf(d.r_long+h*d.r_hedge), ' 平均h %.2f'%h.mean())
print()
print('分年 h 的平均值:', {str(t.year): round(float(h1[h1.index.year==t.year].mean()),2) for t in pd.to_datetime(['2022-12-31','2023-12-31','2024-12-31','2025-12-31','2026-12-31'])})
