"""TimesFM 预测 60 分钟 RV（h=8）。"""
import sys,time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1])); import tf3lib
OUT=Path(__file__).resolve().parents[1] / "intraday" / "out"; CTX=256; H=8; CH=8

def main():
    P=pd.read_parquet(OUT/"panel60.parquet"); P["datetime"]=pd.to_datetime(P["datetime"])
    jobs=[]
    for p,g in P.groupby("prod"):
        g=g.sort_values("datetime").reset_index(drop=True)
        rv=np.log(g["rv6"].clip(lower=.5))
        arr=rv.to_numpy()
        for i in range(CTX,len(g),8):
            if not np.isfinite(g["fwd4"].iloc[i]) or not np.isfinite(g["fwd8"].iloc[i]): continue
            ctx=arr[i-CTX+1:i+1]
            if not np.isfinite(ctx).all(): continue
            jobs.append(dict(datetime=g["datetime"].iloc[i],prod=p,ctx=ctx.astype(np.float32),
                             rv_now=float(g["rv6"].iloc[i]),ewma=float(g["ewma"].iloc[i]),
                             fwd4=float(g["fwd4"].iloc[i]),fwd8=float(g["fwd8"].iloc[i])))
    print("jobs",len(jobs),flush=True)
    m=tf3lib.get_model(); print("loaded",flush=True)
    rows=[]
    for s in range(0,len(jobs),CH):
        part=jobs[s:s+CH]
        pr,_,_=tf3lib.predict(m,[j["ctx"] for j in part],horizon=H)
        for j,a in zip(part,pr):
            a=np.exp(np.asarray(a,float))
            rows.append(dict(datetime=j["datetime"],prod=j["prod"],rv_hat4=float(a[:4].mean()),
                             rv_hat8=float(a.mean()),rv_now=j["rv_now"],ewma=j["ewma"],
                             fwd4=j["fwd4"],fwd8=j["fwd8"]))
        if len(rows)>=1500:
            f=OUT/"fc60.parquet"; old=pd.read_parquet(f) if f.exists() else pd.DataFrame()
            pd.concat([old,pd.DataFrame(rows)],ignore_index=True).drop_duplicates(["datetime","prod"],keep="last").to_parquet(f,index=False)
            rows.clear(); print(f"  {s+len(part)}/{len(jobs)} {time.time():.0f}",flush=True)
    if rows:
        f=OUT/"fc60.parquet"; old=pd.read_parquet(f) if f.exists() else pd.DataFrame()
        pd.concat([old,pd.DataFrame(rows)],ignore_index=True).drop_duplicates(["datetime","prod"],keep="last").to_parquet(f,index=False)
    print("done",flush=True)
if __name__=="__main__": main()
