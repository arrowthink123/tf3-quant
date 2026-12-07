"""ag 15 分钟（1 年）Gamma 持仓开关试点：只做信号，不做期权成交。"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1])); import tf3lib
OUT=Path(__file__).resolve().parents[1] / "intraday" / "out"; CTX=256; H=16; CH=8
DB=Path(__file__).resolve().parents[1] / "db" / "tables"

def main():
    d=pd.read_parquet(DB/"futures_15m.parquet")
    d=d[(d["prod"]=="ag")&(d["source"]=="local_1m_close")&(d["contract"]=="AG0")].copy()
    d["datetime"]=pd.to_datetime(d["datetime"]); d=d.sort_values("datetime").drop_duplicates("datetime")
    g=d.set_index("datetime")
    gap=g.index.to_series().diff().dt.total_seconds().div(60).clip(5,1440)
    r=np.log(g["close"]).diff()/np.sqrt(gap/15)
    ann=np.sqrt(252*28)
    rv16=r.rolling(16,min_periods=12).std()*ann*100
    fwd=r.iloc[::-1].rolling(H,min_periods=H-2).std().iloc[::-1].shift(-1)*ann*100
    ev=np.sqrt(r.pow(2).ewm(alpha=.06,adjust=False).mean())*ann*100
    P=pd.DataFrame({"datetime":g.index,"rv_now":rv16.values,"fwd":fwd.values,"ewma":ev.values}).dropna()
    P=P.sort_values("datetime").reset_index(drop=True)
    logrv=np.log(P["rv_now"].clip(lower=.5)).to_numpy()
    jobs=[]
    for i in range(CTX,len(P),H):
        ctx=logrv[i-CTX+1:i+1]
        if not np.isfinite(ctx).all(): continue
        jobs.append((i,ctx.astype(np.float32)))
    print("jobs",len(jobs),flush=True)
    m=tf3lib.get_model(); rows=[]
    for s in range(0,len(jobs),CH):
        part=jobs[s:s+CH]; pr,_,_=tf3lib.predict(m,[j[1] for j in part],horizon=H)
        for (i,_),a in zip(part,pr):
            rows.append(dict(datetime=P.datetime.iloc[i],rv_now=P.rv_now.iloc[i],
                             fwd=P.fwd.iloc[i],ewma=P.ewma.iloc[i],
                             rv_hat=float(np.exp(np.asarray(a,float)).mean())))
    R=pd.DataFrame(rows)
    R.to_parquet(OUT/"ag15_fc.parquet",index=False)
    # 信号回测（波动率点，不含期权成本）
    R["d_tf"]=R.rv_hat-R.rv_now
    R["d_ew"]=R.ewma-R.rv_now
    def bt(sig,name):
        pos=sig; pnl=pos*(R.fwd-R.rv_now)
        return dict(name=name,n=int((pos!=0).sum()),total=float(pnl.sum()),mean=float(pnl[pos!=0].mean()) if (pos!=0).any() else np.nan,
                    hit=float(((pos>0)&(R.fwd>R.rv_now)|(pos<0)&(R.fwd<R.rv_now)).mean()),
                    sharpe=float(pnl.mean()/pnl.std()*np.sqrt(len(pnl))) if pnl.std() else np.nan,
                    maxdd=float((pnl.cumsum()-pnl.cumsum().cummax()).min()))
    res=[]
    res.append(bt(pd.Series(1,index=R.index),"always long gamma"))
    res.append(bt(pd.Series(-1,index=R.index),"always short gamma"))
    res.append(bt((R.d_tf>0).astype(int)-(R.d_tf<0).astype(int),"TimesFM ±"))
    res.append(bt((R.d_ew>0).astype(int)-(R.d_ew<0).astype(int),"EWMA ±"))
    res.append(bt((R.d_tf>0).astype(int),"TimesFM long-only"))
    res.append(bt((R.d_tf<0).astype(int)*-1,"TimesFM short-only"))
    T=pd.DataFrame(res); T.to_parquet(OUT/"ag15_eval.parquet",index=False)
    print(T.round(2).to_string(index=False))
    print("样本",R.datetime.min(),R.datetime.max(),len(R))

if __name__=="__main__": main()
