from pathlib import Path
import pandas as pd, numpy as np
B=str(Path(__file__).resolve().parents[1])
d=pd.read_parquet(B+r"\cs1000\out\bt_daily_imp_buf80.parquet"); d.index=pd.to_datetime(d.index)
idx=pd.read_parquet(B+r"\cs1000\out\index_daily.parquet")['close'].reindex(d.index).ffill()
def perf(r):
    r=pd.Series(r).dropna(); eq=(1+r).cumprod(); yrs=len(r)/252
    cagr=eq.iloc[-1]**(1/yrs)-1; mdd=(eq/eq.cummax()-1).min(); sd=r.std()
    return dict(cagr=cagr*100,vol=sd*np.sqrt(252)*100,mdd=mdd*100,
                calmar=cagr/abs(mdd),sharpe=r.mean()/sd*np.sqrt(252))
def h_rule(win, hi, lo):
    ma=idx.rolling(win).mean()
    h=pd.Series(np.nan,index=d.index); per=d.index.to_period('M')
    for p in per.unique():
        m=per==p; dt=d.index[m][0]
        s=(idx>ma)[(idx>ma).index<dt].dropna()
        h[m]=(hi if bool(s.iloc[-1]) else lo) if len(s) else lo
    return h.ffill().bfill()
rows=[]
for win in (100,120,150,200,250):
    for hi in (0.3,0.4,0.5,0.6,0.7):
        h=h_rule(win,hi,1.0); p=perf(d.r_long+h*d.r_hedge)
        rows.append(dict(ma=win,hi=hi,**p,havg=h.mean()))
S=pd.DataFrame(rows)
print(S.round(2).to_string(index=False))
S.to_csv(B+r"\tf_leg_lab\out\cs_sens.csv", index=False, encoding="utf-8-sig")
best=S.sort_values('calmar',ascending=False).iloc[0]
print('\n最优:', best.round(2).to_dict())
# 换挡次数
h=h_rule(200,0.5,1.0)
print('换挡次数', int((h.diff().abs()>1e-9).sum()), ' 平均h', round(h.mean(),2))
print('分年', {str(t.year): round(float(h[h.index.year==t.year].mean()),2) for t in pd.to_datetime(['2022-12-31','2023-12-31','2024-12-31','2025-12-31','2026-12-31'])})
