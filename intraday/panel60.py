"""60 分钟面板：对数收益 / RV / EWMA / 未来 RV。"""
from pathlib import Path
import numpy as np, pandas as pd
OUT=Path(__file__).resolve().parents[1] / "intraday" / "out"; OUT.mkdir(parents=True,exist_ok=True)
D=Path(__file__).resolve().parents[1] / "db" / "tables"

def main():
    d=pd.read_parquet(D/"futures_60m.parquet")
    d=d[d["contract"].str.match(r"^[A-Za-z]+0$", na=False)].copy()
    d["datetime"]=pd.to_datetime(d["datetime"]); d=d.sort_values(["prod","datetime"])
    rows=[]
    for p,g in d.groupby("prod"):
        g=g.drop_duplicates("datetime").set_index("datetime")
        if len(g)<400: continue
        gap=g.index.to_series().diff().dt.total_seconds().div(60).clip(10, 1440)
        # 把不同间隔的收益折算成“每 60 分钟”等效收益，避免隔夜/午休造成缺失
        r=np.log(g["close"]).diff()/np.sqrt(gap/60)
        days=g.index.normalize()
        bpd=float(pd.Series(days).value_counts().median())
        ann=np.sqrt(252*bpd)
        rv1=(r.abs()*ann*100)
        rv6=r.rolling(6,min_periods=4).std()*ann*100
        rv24=r.rolling(24,min_periods=16).std()*ann*100
        ev=np.sqrt(r.pow(2).ewm(alpha=0.06,adjust=False).mean())*ann*100
        def fwd(h):
            return r.iloc[::-1].rolling(h,min_periods=max(2,h-1)).std().iloc[::-1].shift(-1)*ann*100
        df=pd.DataFrame({"datetime":g.index,"prod":p,"close":g["close"].values,
                         "ret":r.values,"rv1":rv1.values,"rv6":rv6.values,
                         "rv24":rv24.values,"ewma":ev.values,
                         "fwd4":fwd(4).values,"fwd8":fwd(8).values,"bpd":bpd})
        rows.append(df)
    P=pd.concat(rows,ignore_index=True).sort_values(["prod","datetime"])
    P.to_parquet(OUT/"panel60.parquet",index=False)
    print(f"prods {P['prod'].nunique()} rows {len(P):,} {P.datetime.min()} ~ {P.datetime.max()}")
    print(P.groupby('prod').agg(n=('datetime','size'),bpd=('bpd','first')).describe().round(1).to_string())

if __name__=="__main__": main()
