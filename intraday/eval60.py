"""60 分钟信号评估：persistence / EWMA / HAR / TimesFM / 平均。"""
import pickle
from pathlib import Path
import numpy as np, pandas as pd
OUT=Path(__file__).resolve().parents[1] / "intraday" / "out"

def fit(X,y):
    A=X.T@X+1e-6*np.eye(X.shape[1]); return np.linalg.solve(A,X.T@y)

def main():
    F=pd.read_parquet(OUT/"fc60.parquet"); F["datetime"]=pd.to_datetime(F["datetime"])
    P=pd.read_parquet(OUT/"panel60.parquet"); P["datetime"]=pd.to_datetime(P["datetime"])
    P=P.sort_values(["prod","datetime"]).reset_index(drop=True)
    har4,har8=[],[]
    for p,g in P.groupby("prod"):
        g=g.reset_index(drop=True)
        lf=np.log(g["fwd8"].clip(lower=.5)); l1=np.log(g["rv1"].clip(lower=.1))
        l6=np.log(g["rv6"].clip(lower=.5)); l24=np.log(g["rv24"].clip(lower=.5))
        idx={d:i for i,d in enumerate(g["datetime"])}
        pred={}
        for d in F.loc[F["prod"]==p,"datetime"]:
            i=idx.get(d)
            if i is None or i<260: pred[d]=np.nan; continue
            tr=slice(max(0,i-250), i-8)
            y=lf.iloc[tr].values; X=np.c_[np.ones(len(y)),l1.iloc[tr],l6.iloc[tr],l24.iloc[tr]]
            ok=np.isfinite(y)&np.isfinite(X).all(1)
            if ok.sum()<80: pred[d]=np.nan; continue
            c=fit(X[ok],y[ok])
            x=np.array([1,l1.iloc[i],l6.iloc[i],l24.iloc[i]])
            pred[d]=float(np.exp(x@c)) if np.isfinite(x).all() else np.nan
        F.loc[F["prod"]==p,"har8"]=F.loc[F["prod"]==p,"datetime"].map(pred)
    F["har4"]=F["har8"]  # 同一水平，用于 h=4 对比
    F["blend"]=0.5*F["rv_hat8"]+0.5*F["ewma"]
    rows=[]
    for h in [4,8]:
        tgt=f"fwd{h}"; cols={"persistence":"rv_now","EWMA":"ewma","HAR":"har8",
                             "TimesFM":f"rv_hat{h}","blend":"blend"}
        for name,c in cols.items():
            e=F[c]-F[tgt]; ok=np.isfinite(e)
            g=F[ok]
            hit=float(((g[c]>g["rv_now"])==(g[tgt]>g["rv_now"])).mean())
            rows.append(dict(h=h,method=name,n=int(ok.sum()),mae=float(np.abs(e[ok]).mean()),
                             rmse=float(np.sqrt((e[ok]**2).mean())),
                             corr=float(np.corrcoef(g[c],g[tgt])[0,1]),hit=hit))
    T=pd.DataFrame(rows)
    by=[]
    for p,g in F.groupby("prod"):
        r=dict(prod=p,n=len(g))
        for c in ["rv_now","ewma","har8","rv_hat8","blend"]:
            r[c]=float(np.nanmean(np.abs(g[c]-g["fwd8"])))
        by.append(r)
    B=pd.DataFrame(by).set_index("prod")
    B["gain_tf"]=1-B.rv_hat8/B.rv_now
    B["gain_ewma"]=1-B.ewma/B.rv_now
    B["gain_blend"]=1-B.blend/B.rv_now
    pickle.dump(dict(T=T,B=B,F=F),open(OUT/"eval60.pkl","wb"))
    pd.set_option("display.width",200)
    print(T.round(3).to_string(index=False))
    print("\n分品种增益（按 TimesFM 排序）")
    print(B.sort_values("gain_tf",ascending=False).head(8).round(2).to_string())
    print(B.sort_values("gain_tf").head(8).round(2).to_string())

if __name__=="__main__": main()
