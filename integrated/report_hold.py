"""缩短持仓/提高频率：大白话小报告。"""
from __future__ import annotations
import base64, io, pickle, subprocess
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
OUT = Path(__file__).resolve().parents[1] / "integrated" / "out"
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
NAVY, RED, GREEN, AMBER, GREY, BLUE = "#1f3a5f","#c0392b","#1e8449","#b9770e","#7f8c8d","#2874a6"
plt.rcParams["font.sans-serif"]=["Microsoft YaHei","SimHei"]; plt.rcParams["axes.unicode_minus"]=False
plt.rcParams["figure.dpi"]=150; plt.rcParams["savefig.bbox"]="tight"; plt.rcParams["axes.grid"]=True; plt.rcParams["grid.alpha"]=.22
NAME={"base":"持有到期（31天）","hold5":"强制持有5天","hold10":"强制持有10天","hold20":"强制持有20天"}
CSS="""@page{size:A4;margin:14mm 12mm}body{font-family:"Microsoft YaHei";font-size:10.5pt;line-height:1.68;color:#1a202c}h1{font-size:21pt;border-bottom:3px solid #1f3a5f;padding-bottom:8px}h2{font-size:14.5pt;margin-top:26px;color:#1f3a5f;border-left:5px solid #1f3a5f;padding-left:8px}table{border-collapse:collapse;width:100%;font-size:8.9pt;margin:10px 0 14px}th,td{border:1px solid #cbd5e0;padding:4px 6px}th{background:#edf2f7;text-align:center}td{text-align:right}td:first-child,th:first-child{text-align:left}img{width:100%;max-width:940px;margin:6px 0 2px}.cap{color:#4a5568;font-size:8.8pt;margin:0 0 16px;text-align:center}.note{background:#fffaf0;border:1px solid #f6e05e;border-radius:6px;padding:8px 12px;font-size:9.4pt}.tag{display:inline-block;background:#1f3a5f;color:#fff;padding:1px 7px;border-radius:10px;font-size:8.4pt;margin-right:6px}"""
def b64(f):
    b=io.BytesIO(); f.savefig(b,format="png",dpi=150,facecolor="white"); plt.close(f)
    return "data:image/png;base64,"+base64.b64encode(b.getvalue()).decode()
def tbl(d,pct=()):
    cs=list(d.columns); out=["<table><tr>"+"".join(f"<th>{c}</th>" for c in cs)+"</tr>"]
    for _,r in d.iterrows():
        cells=[]
        for c in cs:
            v=r[c]
            if isinstance(v,(float,np.floating)):
                if np.isnan(v): cells.append("")
                elif c in pct: cells.append(f"{v*100:.1f}%")
                else: cells.append(f"{v:.2f}")
            else: cells.append(str(v))
        out.append("<tr>"+"".join(f"<td>{c}</td>" for c in cells)+"</tr>")
    return "\n".join(out)+"</table>"
def main():
    A=pickle.load(open(OUT/"mtm_analysis.pkl","rb")); tab=A["tab"]
    keys=["base","hold5","hold10","hold20"]; t=tab.loc[keys]
    F=pd.read_parquet(OUT/"freq_test.parquet")
    fig,ax=plt.subplots(figsize=(7.6,3.0))
    ax.bar([NAME[k] for k in keys], t["total_pnl"]/1e6, color=[GREY,RED,AMBER,GREEN])
    for i,v in enumerate(t["total_pnl"]/1e6): ax.text(i,v+(.1 if v>=0 else -.25),f"{v:.2f}",ha="center",fontsize=8)
    ax.axhline(0,color="k",lw=.8); ax.set_ylabel("累计盈亏（百万元）")
    ax.set_title("图 1  持仓越短，累计盈亏越低",fontsize=10.5,loc="left"); fig1=b64(fig)
    fig,axs=plt.subplots(1,2,figsize=(9.4,3.0)); x=np.arange(len(keys))
    axs[0].bar(x,t["sharpe"],color=[GREY,RED,AMBER,GREEN]); axs[0].axhline(0,color="k",lw=.8)
    axs[0].set_xticks(x,[NAME[k] for k in keys],rotation=15,fontsize=7); axs[0].set_ylabel("夏普"); axs[0].set_title("风险调整后",fontsize=9.5)
    axs[1].bar(x,t["cost"]/1e6,color=[GREY,RED,AMBER,GREEN]); axs[1].set_xticks(x,[NAME[k] for k in keys],rotation=15,fontsize=7)
    axs[1].set_ylabel("成本（百万元）"); axs[1].set_title("交易成本",fontsize=9.5); fig2=b64(fig)
    fig,ax=plt.subplots(figsize=(7.4,3.0))
    ax.plot(F.step,F.sharpe,"o-",color=NAVY,lw=1.5,label="夏普（未扣换手成本）")
    for _,r in F.iterrows(): ax.annotate(f"{r.sharpe:.2f}\n换手{r.turnover:.2f}",(r.step,r.sharpe),fontsize=7,xytext=(4,4),textcoords="offset points")
    ax.set_xlabel("调仓间隔（交易日）"); ax.set_ylabel("夏普"); ax.legend(fontsize=8)
    ax.set_title("图 3  组合调仓频率：日频最高，但没扣换手成本",fontsize=10.5,loc="left"); fig3=b64(fig)
    show=t[["total_pnl","ann","sharpe","maxdd","calmar","trades","cost","hold"]].copy()
    show["total_pnl"]=show["total_pnl"]/1e6
    show["cost"]=show["cost"]/1e6
    show.columns=["累计盈亏(百万)","年化","夏普","最大回撤","Calmar","交易笔数","成本(百万)","平均持有天数"]
    show=show.reset_index().rename(columns={"index":"方案"}); show["方案"]=show["方案"].map(NAME)
    st=tbl(show,pct=("年化","最大回撤"))
    ft=F.copy(); ft.columns=["调仓间隔(日)","年化","夏普","最大回撤","Calmar","调仓次数","单次换手"]
    ft=ft[["调仓间隔(日)","年化","夏普","最大回撤","Calmar","调仓次数","单次换手"]]
    ft_t=tbl(ft,pct=("年化","最大回撤"))
    html=f"""<!doctype html><html><head><meta charset="utf-8"><title>缩短持仓/提高频率</title><style>{CSS}</style></head><body>
<h1>缩短持仓、提高交易频率：有增益吗？</h1>
<blockquote><span class="tag">大白话</span> 18 品种 × 24 个日频策略 · 2021-02~2026-10 · 同一套组合配权</blockquote>
<h2>0. 一句话结论</h2>
<p><b>没有增益，反而更差。</b>把持仓从“到期（平均 31 天）”压到 5 天，累计盈亏从
<b>{t.loc['base','total_pnl']/1e6:.2f} 百万</b>变成 <b>{t.loc['hold5','total_pnl']/1e6:.2f} 百万</b>，
成本从 {t.loc['base','cost']/1e6:.2f} 百万涨到 {t.loc['hold5','cost']/1e6:.2f} 百万；
10 天版盈亏减半、夏普持平；20 天版也不如到期。
提高组合调仓频率（5 天→1 天）在“不扣换手成本”时夏普更高，但换手翻 2.5 倍，扣成本后大概率不成立。</p>
<h2>1. 测试一：缩短单笔持仓</h2>
{st}
<img src="{fig1}"><div class="cap">图 1：持仓 5 天把利润打没；10 天减半；20 天也不如到期</div>
<img src="{fig2}"><div class="cap">图 2：持仓越短，交易成本越高、夏普越差</div>
<p><b>为什么</b>：卖期权的利润主要来自“最后三周”的时间价值衰减（theta）；提前平仓等于把最肥的一段让掉，
还要多付一次平仓/重开成本。5 天版交易笔数 1.86 万（到期版 1.1 万），成本 3.86 百万（到期版 1.33 百万）。</p>
<h2>2. 测试二：提高组合调仓频率</h2>
{ft_t}
<img src="{fig3}"><div class="cap">图 3：日频调仓夏普最高，但换手成本没算进去</div>
<p><b>为什么</b>：日频调仓能更快跟上品种/策略的强弱切换，所以“毛收益”更好；
但每次调仓都要买卖期权，换手是 5 天版的 2.5 倍。按单边 5~10bp 的期权成本估算，
日频每年多付 4~8% 的成本，优势会被吃光。而且结果不单调（5 天比 10 天还差），说明对路径很敏感，不稳健。</p>
<h2>3. 数据条件：能不能再快？</h2>
<ul>
<li>当前日频数据能测的最短持仓是 <b>1 天</b>（逐日盯市），再快就需要分钟级期权报价。</li>
<li>免费 15 分钟期货只有约 <b>1 个月</b>（本地 35 天、新浪约 1023 根）；15 分钟期权免费源基本拿不到。</li>
<li>所以“15 分钟/日内”暂时只能做<b>信号试点</b>，不能做严肃回测；要做得买 1~2 年分钟级期权链。</li>
</ul>
<h2>4. 建议</h2>
<ol>
<li><b>卖方保持“持有到期或 10 天以上”</b>，不要为了频率而提前平仓。</li>
<li><b>组合调仓保持 5 个交易日</b>；最多在“门控翻转/事件”时做临时调整，不要改日频。</li>
<li><b>想提高周转</b>：不是缩短单笔，而是<b>增加品种/策略的覆盖</b>（同一时间更多独立仓位），这样不牺牲 theta。</li>
<li><b>想真正做短线</b>：先用 ETF/股指期权（价差小）做 1 个月试点，再考虑买分钟数据。</li>
</ol>
<h2>5. 局限</h2>
<ol><li>组合调仓频率测试没有扣“换仓成本”，只用于看毛收益方向。</li>
<li>持仓测试用“强制平仓 + 5 日冷却”，不是逐日动态调仓。</li>
<li>样本 2021-2026；极端行情下结论可能变化。</li></ol>
<blockquote>免责：以上为策略研究记录，不构成投资建议。</blockquote>
</body></html>"""
    p=OUT/"hold_report.html"; p.write_text(html,encoding="utf-8"); print("HTML",p)
    pdf=OUT/"TimesFM3.0_持仓周期与调仓频率.pdf"
    subprocess.run([EDGE,"--headless=new",f"--print-to-pdf={pdf}","--no-pdf-header-footer",p.as_uri()],check=False,timeout=180)
    print("PDF",pdf,pdf.stat().st_size/1e6 if pdf.exists() else "FAIL")
if __name__=="__main__": main()
