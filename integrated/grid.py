import itertools, pickle
import numpy as np, pandas as pd
import data, backtest as B

P, caps, R, _ = data.load_pnl()
st = data.load_state()
fc = pd.read_parquet(data.OUT/'fc.parquet'); fc['date']=pd.to_datetime(fc['date'])
fcw = fc.pivot_table(index='date',columns='prod',values='rv_hat').sort_index()
ivw = st.pivot_table(index='date',columns='prod',values='iv').sort_index()
rvp = fcw.rolling(52,min_periods=20).rank(pct=True)

def half(pnl):
    x=pnl.dropna(); h=len(x)//2
    def m(s):
        r=s/EQUITY if False else s/10_000_000
        return float(r.mean()/r.std()*np.sqrt(252)) if r.std() else np.nan
    return m(x.iloc[:h]), m(x.iloc[h:])
EQUITY=10_000_000

rows=[]
for w_v,w_s,w_sv,w_ss in itertools.product([0,0.5,1.0],[0.3,1.0],[0.0,0.5,1.0],[0.5,1.0]):
    W=B.build_weights(R,P,st,fc,K=10,n_s=4,w_v=w_v,w_s=w_s,w_sv=w_sv,w_ss=w_ss)
    r=B.run(P,R,W,target_vol=0.08,derisk=False,dd_control=False,fcw=fcw,ivw=ivw,rvp=rvp)
    m=B.metric(r.pnl); h1,h2=half(r.pnl)
    rows.append(dict(w_v=w_v,w_s=w_s,w_sv=w_sv,w_ss=w_ss,ann=m['ann'],sharpe=m['sharpe'],
                     maxdd=m['maxdd'],calmar=m['calmar'],h1=h1,h2=h2))
    print(rows[-1], flush=True)
X=pd.DataFrame(rows); X.to_parquet(data.OUT/'grid.parquet',index=False)
print(X.sort_values('sharpe',ascending=False).head(12).round(3).to_string())
