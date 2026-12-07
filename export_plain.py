"""把 markdown 大白话报告导出成 HTML + PDF（Edge headless，和之前的简报同一套流程）。

用法：
    python export_plain.py 今日工作总结_大白话.md
"""
import os
import subprocess
import sys

import re

import markdown as mdlib

BASE = os.path.dirname(os.path.abspath(__file__))
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"

CSS = """
@page { size: A4; margin: 15mm 13mm; }
body { font-family: "Microsoft YaHei", sans-serif; font-size: 10.8pt; line-height: 1.68; color:#1a202c; }
h1 { font-size: 21pt; border-bottom: 3px solid #2b6cb0; padding-bottom: 8px; margin-bottom: 6px; }
h2 { font-size: 14.5pt; margin-top: 26px; color:#2b6cb0; border-left: 5px solid #2b6cb0; padding-left: 8px; }
h3 { font-size: 11.5pt; margin-top: 18px; color:#2d3748; page-break-after: avoid; }
table { border-collapse: collapse; width: 100%; font-size: 8.8pt; margin: 10px 0 16px; }
th, td { border: 1px solid #cbd5e0; padding: 4px 6px; vertical-align: top; }
th { background: #edf2f7; text-align: center; }
td:first-child { text-align: left; }
td { text-align: left; }
code { background: #f7fafc; padding: 0 3px; font-size: 9.2pt; }
blockquote { border-left: 4px solid #cbd5e0; margin: 10px 0; padding: 6px 12px; color:#2d3748; background:#f7fafc; }
strong { color: #1a365d; }
hr { border: none; border-top: 1px solid #e2e8f0; margin: 22px 0; }
img { margin: 8px 0 16px; width: 100%; max-width: 960px; }
.cover { text-align:center; margin: 26px 0 8px; }
.cover .sub { color:#4a5568; font-size: 10pt; }
"""

FIGCAP = [("figA_cross_product.png", "图 1：8 个商品品种，价格预测全部跑不赢「明天跟今天一样」"),
          ("figB_targets.png", "图 2：换成「橡皮筋型」题目后，分数立刻上来（>0 才是赢）"),
          ("figC_equity.png", "图 3：波动率择时的净值 —— 降波动做到了，提夏普没做到"),
          ("figC_calibration.png", "图 4：波动率预测是真的（点大致贴着 45° 线）"),
          ("figD_trades.png", "图 5：日历价差净值（理想成交假设；反向做就亏，说明方向是真的）"),
          ("figE_overlay.png", "图 6：derisk-only 的收益/回撤前沿（方块 = 不叠加）")]


def build(md_path):
    body = mdlib.markdown(open(md_path, encoding="utf-8").read(),
                          extensions=["tables", "fenced_code", "toc"])
    body = re.sub(r"^\s*<h1[^>]*>.*?</h1>", "", body, count=1, flags=re.S)  # 封面已有主标题
    figs = "".join(
        f'<div style="page-break-inside:avoid;margin-bottom:14px">'
        f'<h3>{cap}</h3><img src="outputs/{f}"></div>'
        if os.path.exists(os.path.join(BASE, "outputs", f)) else ""
        for f, cap in FIGCAP)
    html = f"""<!doctype html><html><head><meta charset="utf-8">
<title>TimesFM 3.0 今日工作总结（大白话版）</title>
<style>{CSS}</style></head><body>
<div class="cover"><h1 style="border:none">TimesFM 3.0 今日工作总结<br>（大白话版）</h1>
<div class="sub">A/B/C 三项扩展 + B2 落地与风控叠加 ｜ 2026-11-12</div></div>
{body}
<h2>附：关键图</h2>
{figs}
</body></html>"""
    html_path = os.path.splitext(md_path)[0] + ".html"
    open(html_path, "w", encoding="utf-8").write(html)

    pdf_path = os.path.join(BASE, "TimesFM3.0_今日工作总结_大白话版.pdf")
    if os.path.exists(EDGE):
        subprocess.run([EDGE, "--headless=new", f"--print-to-pdf={pdf_path}",
                        "--no-pdf-header-footer", "file:///" + html_path.replace("\\", "/")],
                       check=False, capture_output=True)
    return html_path, pdf_path if os.path.exists(pdf_path) else None


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else "今日工作总结_大白话.md"
    print("html ->", build(os.path.join(BASE, src))[0])
    print("pdf  ->", build(os.path.join(BASE, src))[1])
