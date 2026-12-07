'use strict';

/* ---------------- 小工具 ---------------- */
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? '').replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const num = (v, d = 0) => (v === null || v === undefined || v === '') ? '-' :
  Number(v).toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d });
const pct = (v, d = 2) => (v === null || v === undefined) ? '-' : (Number(v) * 100).toFixed(d) + '%';
const sgn = (v, cls = '') => `<span class="${cls}">${v}</span>`;
const numColor = (v) => Number(v) > 0 ? 'var(--ok)' : (Number(v) < 0 ? 'var(--bad)' : 'var(--dim)');

function table(rows, head, cls = '') {
  if (!rows || !rows.length) return '<div class="empty">暂无数据</div>';
  const clsOf = (x) => {
    const o = (typeof x === 'object') ? x : { t: x };
    return [o.r ? 'r' : '', o.wrap ? 'wrap' : ''].filter(Boolean).join(' ');
  };
  const txt = (x) => (typeof x === 'object') ? (x.t ?? '') : x;
  const h = head.map((x) => `<th class="${clsOf(x)}">${esc(txt(x))}</th>`).join('');
  const b = rows.map((r) => '<tr>' + r.map((c, i) =>
    `<td class="${head[i] ? clsOf(head[i]) : ''}">${c}</td>`).join('') + '</tr>').join('');
  return `<div class="scroll"><table class="${cls}"><thead><tr>${h}</tr></thead><tbody>${b}</tbody></table></div>`;
}

function cards(items) {
  return items.map((x) =>
    `<div class="stat"><label>${esc(x.label)}</label><b style="${x.color ? 'color:' + x.color : ''}">${x.value}</b>` +
    (x.hint ? `<small>${esc(x.hint)}</small>` : '') + '</div>').join('');
}

/* ---------------- 图表 ---------------- */
function hbar(box, items, opt = {}) {
  if (!items.length) { box.innerHTML = '<div class="empty">暂无数据</div>'; return; }
  const max = Math.max(...items.map((d) => Math.abs(d.value)), 1e-9);
  const rowH = 22, padL = Number(opt.padL || 122), padR = 62, W = 620;
  const H = items.length * rowH + 8;
  const body = items.map((d, i) => {
    const y = i * rowH + 4;
    const w = Math.max(1.5, (Math.abs(d.value) / max) * (W - padL - padR));
    const col = d.color || (opt.color || 'var(--acc)');
    return `<text class="bar-label" x="0" y="${y + 13}">${esc(d.label)}</text>
      <rect x="${padL}" y="${y + 3}" width="${w}" height="${rowH - 9}" rx="3" fill="${col}" opacity="${d.dim ? .45 : .85}"></rect>
      <text class="bar-val" x="${W - 2}" y="${y + 13}" text-anchor="end">${esc(fmtVal(d.value, opt))}</text>`;
  }).join('');
  box.innerHTML = `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" style="height:${H}px">${body}</svg>`;
}

function fmtVal(v, opt) {
  if (opt.money) return num(v, 0);
  if (opt.pct) return pct(v, 2);
  if (Math.abs(v) >= 1000) return num(v, 0);
  if (Math.abs(v) >= 1) return num(v, 2);
  return Number(v).toFixed(4);
}

function lineChart(box, xs, ys, opt = {}) {
  if (!xs || !xs.length) { box.innerHTML = '<div class="empty">暂无数据</div>'; return; }
  const W = 520, H = opt.height || 190, pad = 34;
  const ymin = Math.min(0, ...ys), ymax = Math.max(0, ...ys);
  const span = (ymax - ymin) || 1;
  const X = (x) => pad + ((x - xs[0]) / ((xs[xs.length - 1] - xs[0]) || 1)) * (W - pad - 12);
  const Y = (y) => H - pad - ((y - ymin) / span) * (H - pad - 12);
  // 按符号切段：>0 绿、<0 红
  const segs = [];
  for (let i = 0; i < xs.length; i++) {
    const cls = (opt.signColor === false) ? (opt.cls || 'profit') : (ys[i] >= 0 ? 'profit' : 'loss');
    if (!segs.length || segs[segs.length - 1].cls !== cls) segs.push({ cls, pts: [] });
    segs[segs.length - 1].pts.push(`${X(xs[i]).toFixed(1)},${Y(ys[i]).toFixed(1)}`);
  }
  const drawSegs = segs.map((sg) => `<polyline class="${sg.cls}" points="${sg.pts.join(' ')}"></polyline>`).join('');
  let extra = '';
  if (opt.breakevens) {
    extra = opt.breakevens.map((b) => `<line class="be" x1="${X(b)}" y1="12" x2="${X(b)}" y2="${H - pad}"></line>`).join('');
  }
  const zeroY = Y(0);
  const labels = opt.xlabels || [xs[0], xs[Math.floor(xs.length / 2)], xs[xs.length - 1]];
  box.innerHTML = `<svg viewBox="0 0 ${W} ${H}">
    <line class="zero" x1="${pad}" y1="${zeroY.toFixed(1)}" x2="${W - 12}" y2="${zeroY.toFixed(1)}"></line>
    <line class="axis" x1="${pad}" y1="8" x2="${pad}" y2="${H - pad}"></line>
    ${extra}
    ${drawSegs}
    <text class="bar-label" x="4" y="${Y(ymax) + 10}">${fmtVal(ymax, opt)}</text>
    <text class="bar-label" x="4" y="${Y(ymin)}">${fmtVal(ymin, opt)}</text>
    ${labels.map((l, i) => `<text class="bar-label" x="${i === 0 ? pad : (i === 1 ? W / 2 : W - 12)}" y="${H - 8}"
      text-anchor="${i === 0 ? 'start' : (i === 1 ? 'middle' : 'end')}">${esc(l)}</text>`).join('')}
  </svg>`;
}

function sparkline(box, ys, opt = {}) {
  if (!ys || ys.length < 2) { box.innerHTML = '<div class="empty">数据点不足（每隔 10 秒记一次）</div>'; return; }
  const W = 520, H = opt.height || 110, pad = 6;
  let mn = Math.min(...ys), mx = Math.max(...ys);
  if (mx - mn < Math.max(1, Math.abs(mx) * 1e-6)) {      // 全平：人为撑开 ±0.05%
    const c = mx || 1, pad2 = Math.max(1, Math.abs(c) * 0.0005);
    mn = c - pad2; mx = c + pad2;
  }
  const span = mx - mn;
  const X = (i) => pad + (i / (ys.length - 1)) * (W - pad * 2);
  const Y = (y) => H - pad - ((y - mn) / span) * (H - pad * 2);
  const pts = ys.map((y, i) => `${X(i).toFixed(1)},${Y(y).toFixed(1)}`).join(' ');
  const up = ys[ys.length - 1] >= ys[0];
  const col = opt.color || (up ? 'var(--ok)' : 'var(--bad)');
  box.innerHTML = `<svg viewBox="0 0 ${W} ${H}">
    <polyline points="${pts}" fill="none" stroke="${col}" stroke-width="2"></polyline>
    <text class="bar-label" x="${W - 4}" y="12" text-anchor="end">${num(mx, 0)}</text>
    ${ys.length > 2 ? `<text class="bar-label" x="${W - 4}" y="${H - 4}" text-anchor="end">${num(mn, 0)}</text>` : ''}
  </svg>`;
}

/* ---------------- 渲染 ---------------- */
let SNAP = null;
let TS = [];

function chips(s) {
  const seg = { continuous: ['连续交易', 'ok'], auction: ['集合竞价', 'warn'], noon_break: ['午休', ''],
    closed: ['已收盘', ''], night: ['夜盘', 'ok'], pre_open: ['盘前', ''] }[s.meta.segment] || ['-', ''];
  const col = s.data.collector || {};
  const colChip = col.running ? ['采集运行中', 'ok'] : (col.running === false ? ['采集未运行', 'warn'] : ['采集未知', '']);
  const g = s.gate || {};
  const gateChip = g.block_open ? ['闸门:暂停开仓', 'bad'] : ['闸门:正常', 'ok'];
  const halt = s.trade.halted ? ['策略已停', 'bad'] : ['策略可开仓', ''];
  const al = (s.alerts || []).length;
  const aged = s.data.latest_age;
  const fresh = (aged !== null && aged !== undefined && aged < 120) ? ['行情新鲜', 'ok'] :
    (aged === null || aged === undefined ? ['无行情', 'warn'] : [`行情滞后 ${aged}s`, 'warn']);
  const list = [
    `<span class="chip ${seg[1]}">${seg[0]}</span>`,
    `<span class="chip ${colChip[1]}">${colChip[0]}</span>`,
    `<span class="chip ${fresh[1]}">${fresh[0]}</span>`,
    `<span class="chip ${gateChip[1]}">${gateChip[0]}</span>`,
    `<span class="chip ${halt[1]}">${halt[0]}</span>`,
    `<span class="chip ${al ? 'warn' : ''}">告警 ${al}</span>`,
    `<span class="chip on">${s.meta.now.slice(11, 19)}</span>`,
  ];
  $('chips').innerHTML = list.join('');
  const dot = $('live-dot');
  dot.className = 'dot ' + (col.running ? 'live' : 'dead');
}

function kpis(s) {
  const t = s.trade;
  $('kpi-equity').textContent = t.equity ? num(t.equity, 0) : '-';
  const p = t.day_pct;
  $('kpi-pnl').textContent = p === null || p === undefined ? '-' : pct(p, 3);
  $('kpi-pnl').style.color = numColor(p);
  $('kpi-pos').textContent = Object.keys(t.positions || {}).length;
  $('kpi-fills').textContent = (t.fills || []).length;
}

function renderData(s) {
  const d = s.data;
  const col = d.collector || {};
  $('data-cards').innerHTML = cards([
    { label: '今日 tick', value: num(d.ticks), hint: `${d.instruments} 合约` },
    { label: 'tick 速率', value: d.tick_rate ? d.tick_rate.toFixed(2) + ' 条/s' : '-', hint: `近 5 分钟 · ${num(d.recent_300s || 0)} 条` },
    { label: '最新 tick', value: d.latest ? d.latest.slice(11, 19) : '-',
      hint: d.latest_age != null ? `${d.latest_age}s 前（落盘每 ${d.flush_sec || 300}s）` : '' },
    { label: '采集进程', value: col.running ? `运行中 (${col.n})` : '未运行', color: col.running ? 'var(--ok)' : 'var(--bad)' },
  ]);
  const per = Object.entries(d.per_instrument || {}).filter(([k]) => !k.startsWith('_'))
    .sort((a, b) => b[1] - a[1]).map(([k, v]) => ({ label: k, value: v }));
  hbar($('tick-chart'), per);
  $('tables').innerHTML = table((d.tables || []).map((t) => [
    esc(t.name), num(t.rows), esc(t.latest), t.size_mb < 1 ? num(t.size_mb * 1024, 0) + ' KB' : num(t.size_mb, 1) + ' MB']),
    ['表', { t: '行数', r: true }, '最新日期', { t: '大小', r: true }]);
  $('bars-days').innerHTML = table((d.bars_days || []).map((b) => [
    esc(b.date), num(b.bars), num(b.contracts)]), ['日期', { t: '根数', r: true }, { t: '合约', r: true }]);
}

function renderProducts(s) {
  const p = s.products, g = p.gate || {};
  const top = (p.products || [])[0];
  $('prod-cards').innerHTML = cards([
    { label: '品种数', value: num(p.n_products), hint: `${p.n_sleeves} 个 sleeve` },
    { label: '权重最高', value: top ? top.product : '-', hint: top ? pct(top.w, 1) : '' },
    { label: '有信号品种', value: num((p.products || []).filter((x) => x.signals > 0).length), hint: 'db 现算' },
    { label: 'TimesFM', value: g.block_open ? '暂停开仓' : `scale ${g.scale ?? 1}`, color: g.block_open ? 'var(--bad)' : 'var(--ok)' },
  ]);
  hbar($('prod-chart'), (p.products || []).slice(0, 12).map((x) => ({ label: x.product, value: x.w })),
    { pct: true, color: 'var(--purple)' });
  $('prod-table').innerHTML = table((p.products || []).map((x) => [
    `<b>${esc(x.product)}</b>`, num(x.sleeves), pct(x.w, 2),
    x.signals ? `<span class="tag ok">${x.signals} 信号</span>` : '<span class="tag">无信号</span>']),
    ['品种', { t: 'sleeve', r: true }, { t: '权重', r: true }, '状态']);
  $('sleeve-table').innerHTML = `<div style="max-width:720px">${table((p.sleeves || []).slice(0, 20).map((x) => [
    esc(x.sleeve), esc(x.product), pct(x.w, 4)]),
    ['sleeve', '品种', { t: '权重', r: true }])}</div>`;
}

function renderStrategy(s) {
  const st = s.strategy, g = st.gate || {};
  const stats = st.stats || {};
  const groups = st.groups || [];
  $('strat-cards').innerHTML = cards([
    { label: '卖方信号', value: num((st.signals || []).length), hint: `${new Set((st.signals || []).map((x) => x.product)).size} 品种` },
    { label: '报单组数', value: num(stats.groups ?? groups.length), hint: `${stats.legs ?? '-'} 腿` },
    { label: '最坏亏损合计', value: stats.worst_loss ? num(stats.worst_loss) : '-', hint: `预算 5 万/组` },
    { label: '被闸门拒', value: num((st.dropped || []).length), hint: '损失预算/保证金' },
    { label: 'TimesFM', value: g.block_open ? '暂停' : '正常', color: g.block_open ? 'var(--bad)' : 'var(--ok)', hint: g.driver || '' },
  ]);

  $('groups').innerHTML = groups.length ? groups.map((gr) => {
    const legs = table(gr.legs.map((l) => [
      `<span class="tag ${l.direction === 'sell' ? 'sell' : 'buy'}">${l.direction}</span>`,
      esc(l.instrument), l.volume, num(l.ref, 2), num(l.iv, 3), num(l.delta, 3)]),
      ['方向', '合约', { t: '手数', r: true }, { t: '参考价', r: true }, { t: 'IV', r: true }, { t: 'Δ', r: true }]);
    const risk = gr.risk || {};
    const p = gr.payoff || {};
    return `<div style="display:grid;grid-template-columns:1fr 1.1fr;gap:14px;align-items:start;margin-bottom:14px">
      <div>
        <div style="margin-bottom:6px"><b>${esc(gr.gid)}</b>
          <span class="tag">${esc(gr.product)}</span>
          <span class="tag">DTE ${gr.dte}</span>
          ${gr.aon ? '<span class="tag warn">all-or-none</span>' : ''}</div>
        <div style="color:var(--dim);font-size:12px;margin-bottom:8px">
          保证金 <b style="color:var(--txt)">${num(gr.margin)}</b> ·
          最坏亏损 <b style="color:var(--warn)">${num(risk.worst_loss)}</b>（${esc(risk.worst_loss_scenario || '-')}） ·
          权利金 <b style="color:var(--txt)">${num(risk.credit)}</b> ·
          净Δ <b style="color:var(--txt)">${num(risk.net_delta, 1)}</b></div>
        ${legs}
      </div>
      <div><div style="color:var(--dim);font-size:12px;margin-bottom:4px">到期盈亏（内在价值示意，横轴=标的价格）</div>
        <div id="po-${esc(gr.gid).replace(/[^a-zA-Z0-9]/g, '')}" class="chart"></div></div>
    </div>`;
  }).join('') : '<div class="empty">今天没有报单（0 组）</div>';

  groups.forEach((gr) => {
    const p = gr.payoff || {};
    if (p.x) {
      const id = 'po-' + gr.gid.replace(/[^a-zA-Z0-9]/g, '');
      const box = $(id);
      if (box) lineChart(box, p.x, p.y, { breakevens: p.breakevens, money: true, height: 190 });
    }
  });

  $('sig-table').innerHTML = table((st.signals || []).map((x) => [
    esc(x.product), esc(x.sleeve), x.dte, num(x.iv_pct, 2), esc(x.structure),
    `<span class="mono" style="font-size:11px">${esc(x.legs)}</span>`]),
    ['品种', 'sleeve', { t: 'DTE', r: true }, { t: 'IV分位', r: true }, '结构', '腿']);
  $('dropped').innerHTML = table((st.dropped || []).map((x) => [
    esc(x.gid), num(x.worst), esc(x.scenario), esc(x.note)]),
    ['组', { t: '最坏亏损', r: true }, '情景', '原因']);
}

function renderTrade(s) {
  const t = s.trade;
  const pos = Object.entries(t.positions || {});
  $('trade-cards').innerHTML = cards([
    { label: '权益', value: t.equity ? num(t.equity, 0) : '-', hint: t.status_file || '无会话' },
    { label: '当日', value: t.day_pct == null ? '-' : pct(t.day_pct, 3), color: numColor(t.day_pct) },
    { label: '持仓浮盈', value: t.position_profit == null ? '-' : num(t.position_profit, 0), color: numColor(t.position_profit) },
    { label: '手续费', value: t.fees == null ? '-' : num(t.fees, 0) },
    { label: '状态', value: t.halted ? '已停' : '正常', color: t.halted ? 'var(--bad)' : 'var(--ok)', hint: t.halt_reason || '' },
  ]);
  $('pos-table').innerHTML = table(pos.map(([k, v]) => [
    esc(k), num(v.qty), num(v.avg, 2), num(v.mark, 2), num(v.pnl, 0)]),
    ['合约', { t: '手数', r: true }, { t: '均价', r: true }, { t: '现价', r: true }, { t: '浮盈', r: true }]);

  const q0 = t.quote0 || {};
  $('fill-table').innerHTML = table((t.fills || []).slice().reverse().slice(0, 20).map((f) => {
    const mid = (q0[f.instrument] || {}).mid;
    let slip = '-';
    if (mid) slip = (f.direction === 'buy' ? f.price - mid : mid - f.price).toFixed(2);
    return [(f.ts || '').slice(11, 19), esc(f.instrument),
      `<span class="tag ${f.direction === 'sell' ? 'sell' : 'buy'}">${f.direction}</span>`,
      f.volume, num(f.price, 2), num(mid, 2), slip];
  }), ['时间', '合约', '方向', { t: '手数', r: true }, { t: '成交价', r: true },
    { t: '开盘mid', r: true }, { t: '滑点', r: true }]);

  $('events').innerHTML = (t.events || []).slice(-12).reverse().map((e) =>
    `<div style="display:flex;gap:8px;padding:3px 0;border-bottom:1px solid #1e2530">
      <span style="color:var(--dim);font-variant-numeric:tabular-nums">${esc((e.ts || '').slice(11, 19))}</span>
      <span style="color:var(--accent)">${esc(e.kind || '')}</span>
      <span style="color:var(--dim);font-size:11px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">
        ${esc(JSON.stringify(Object.fromEntries(Object.entries(e).filter(([k]) => !['ts', 'kind'].includes(k)))))}</span>
    </div>`).join('') || '<div class="empty">暂无事件</div>';
}

async function renderEquity() {
  try {
    const r = await fetch('/api/timeseries?tail=240');
    TS = await r.json();
    const ys = TS.map((x) => x.equity).filter((x) => x != null);
    sparkline($('equity-chart'), ys);
  } catch (e) { /* ignore */ }
}

async function renderNotify() {
  try {
    const r = await fetch('/api/notify');
    const n = await r.json();
    const chs = (n.channels || []);
    const on = Object.entries(n.rules || {}).filter(([, v]) => v).map(([k]) => k);
    const last = (n.last || []).slice().reverse()[0];
    $('notify').innerHTML = `
      <div class="kv">
        <label>通道</label><b>${chs.length ? chs.join(' / ') : '<span style="color:var(--warn)">未配置（写 dashboard/notify.json 或设 TF3_WEBHOOK）</span>'}</b>
        <label>规则</label><b style="font-size:11.5px;color:var(--dim)">${on.join(' · ') || '-'}</b>
        <label>冷静期</label><b>${n.dedup_min || 30} 分钟</b>
        <label>最近一次</label><b style="font-size:11.5px">${last ? esc((last.ts || '').slice(11, 19) + ' ' + (last.title || '')) : '还没发过'}</b>
      </div>`;
  } catch (e) {
    $('notify').innerHTML = '<div class="empty">告警模块未就绪</div>';
  }
}

function renderReport(s) {
  const r = s.report, st = r.stages || [];
  const ok = st.filter((x) => x.status === 'ok').length;
  const total = st.reduce((a, b) => a + Number(b.secs || 0), 0);
  $('rep-cards').innerHTML = cards([
    { label: '段状态', value: `${ok}/${st.length} ok`, color: ok === st.length && st.length ? 'var(--ok)' : 'var(--warn)' },
    { label: '总耗时', value: total ? total.toFixed(1) + 's' : '-', hint: '含 TimesFM 加载' },
    { label: '交易日', value: (r.manifest && r.manifest.trade_date) || '-', hint: (r.manifest && r.manifest.signal_date) || '' },
    { label: '报告', value: r.report_pdf ? 'PDF 已生成' : (r.report_md ? '仅 MD' : '未生成'), color: r.report_pdf ? 'var(--ok)' : 'var(--dim)' },
  ]);
  $('stages').innerHTML = table(st.map((x) => [
    `<b>${esc(x.name)}</b>`,
    `<span class="tag ${x.status === 'ok' ? 'ok' : (x.status === 'fail' ? 'bad' : '')}">${esc(x.status)}</span>`,
    Number(x.secs || 0).toFixed(1) + 's',
    `<div style="display:flex;align-items:center;gap:8px">
       <div style="width:110px;height:6px;background:#1e2530;border-radius:3px;overflow:hidden;flex:none">
         <div style="width:${Math.min(100, Number(x.secs || 0) / Math.max(total, 1) * 100)}%;height:100%;background:var(--acc)"></div>
       </div><span style="color:var(--dim);font-size:11px">${esc(x.detail || '')}</span></div>`]),
    ['段', '状态', { t: '耗时', r: true }, { t: '摘要', wrap: true }]);
  const files = (r.files || []);
  $('rep-files').innerHTML = files.length ? table(files.map((f) => [
    `<a href="/files?path=${encodeURIComponent(f.path)}" target="_blank">${esc(f.name)}</a>`,
    num(f.size_kb, 1) + ' KB', `<span class="mono" style="font-size:11px">${esc(f.path)}</span>`]),
    ['文件', { t: '大小', r: true }, '路径']) : '<div class="empty">还没有报告文件</div>';
}

function render() {
  const s = SNAP;
  if (!s) return;
  chips(s); kpis(s);
  renderData(s); renderProducts(s); renderStrategy(s); renderTrade(s); renderReport(s);
  renderEquity();
  if (!renderNotify._t || Date.now() - renderNotify._t > 20000) { renderNotify._t = Date.now(); renderNotify(); }
}

/* ---------------- 交互 ---------------- */
let CUR = 'data';
function showTab(name) {
  CUR = name;
  document.querySelectorAll('.tab').forEach((x) => x.classList.toggle('active', x.dataset.tab === name));
  document.querySelectorAll('.tabpane').forEach((p) => p.classList.toggle('active', p.id === 'pane-' + name));
}
document.getElementById('tabs').addEventListener('click', (e) => {
  const b = e.target.closest('.tab'); if (!b) return;
  showTab(b.dataset.tab);
  history.replaceState(null, '', '?tab=' + b.dataset.tab);
});
(function demoConfirm() {                     // ?demo=confirm：给截图/演示用，不执行任何动作
  if (!location.search.includes('demo=confirm')) return;
  setTimeout(() => askConfirm({ name: 'session.paper', broker: 'ctp', feed: 'ctp', duration: 60 },
    'demo', { action: 'session.paper', broker: 'ctp', feed: 'ctp', date: '2026-11-18',
      groups: 1, legs: 4, worst_loss: 13800, est_margin: 742952, equity: 9999820,
      orders_file: 'orders_2026-11-18.json',
      warnings: ['ctp 是真实通道：报到柜台/无限易后会产生真实持仓',
                 '最坏亏损 13,800 = 权益的 0.14%'] }), 1200);
})();

(function initTab() {
  const m = location.search.match(/tab=([a-z]+)/);
  if (m && ['data', 'products', 'strategy', 'trade', 'report'].includes(m[1])) showTab(m[1]);
})();

let JOB_TIMER = null;
function toast(msg, bad = false) {
  const t = $('toast');
  t.textContent = msg; t.className = 'toast show' + (bad ? ' bad' : '');
  setTimeout(() => { t.className = 'toast'; }, 2600);
}

async function postAction(payload) {
  const r = await fetch('/api/action', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  let body = {};
  try { body = await r.json(); } catch (e) { }
  return { status: r.status, body };
}

async function runAction(btn) {
  const name = btn.dataset.act;
  let extra = {};
  try { extra = JSON.parse(btn.dataset.extra || '{}'); } catch (e) { }
  btn.disabled = true;
  try {
    const payload = Object.assign({ name }, extra);
    const res = await postAction(payload);
    if (res.body && res.body.need_confirm) {      // 真钱/中断类：服务端要求二次确认
      askConfirm(payload, res.body.token, res.body.summary || {});
      return;
    }
    if (!res.body.ok) throw new Error(res.body.error || `HTTP ${res.status}`);
    openDrawer(res.body.job, name);
    toast(`已启动：${name}`);
  } catch (e) {
    toast(String(e.message || e), true);
  } finally {
    btn.disabled = false;
  }
}

/* ---------------- 二次确认 ---------------- */
let PENDING = null;
function askConfirm(payload, token, s) {
  PENDING = { payload, token };
  $('md-title').textContent = `确认执行：${payload.name}`;
  const rows = [
    ['通道', `${s.broker || '-'} / ${s.feed || '-'}`],
    ['交易日', s.date || '-'],
    ['报单', `${s.groups ?? '-'} 组 / ${s.legs ?? '-'} 腿` + (s.orders_file ? ` · ${s.orders_file}` : '')],
    ['最坏亏损', s.worst_loss ? num(s.worst_loss) : '-'],
    ['保证金', s.est_margin ? num(s.est_margin) : '-'],
    ['账户权益', s.equity ? num(s.equity) : '-'],
  ];
  $('md-summary').innerHTML = '<div class="kv">' + rows.map(([k, v]) =>
    `<label>${esc(k)}</label><b>${esc(v)}</b>`).join('') + '</div>';
  const w = s.warnings || [];
  $('md-warn').innerHTML = w.length
    ? `<div class="warnbox"><b>风险提示</b><ul>${w.map((x) => `<li>${esc(x)}</li>`).join('')}</ul></div>`
    : '';
  $('md-ack').checked = false;
  $('md-ok').disabled = true;
  $('md-rehearse').style.display = (payload.name.startsWith('session') || payload.name.startsWith('pipeline')) ? '' : 'none';
  $('modal').classList.add('show');
}
$('md-ack').onchange = (e) => { $('md-ok').disabled = !e.target.checked; };
$('md-cancel').onclick = () => { $('modal').classList.remove('show'); PENDING = null; };
$('md-ok').onclick = async () => {
  if (!PENDING) return;
  const { payload, token } = PENDING;
  $('modal').classList.remove('show'); PENDING = null;
  try {
    const res = await postAction(Object.assign({ confirm: token }, payload));
    if (!res.body.ok) throw new Error(res.body.error || `HTTP ${res.status}`);
    openDrawer(res.body.job, payload.name);
    toast('已确认执行');
  } catch (e) { toast(String(e.message || e), true); }
};
$('md-rehearse').onclick = async () => {
  if (!PENDING) return;
  const { payload } = PENDING;
  $('modal').classList.remove('show'); PENDING = null;
  try {
    const p2 = Object.assign({}, payload, { broker: 'paper' });
    const res = await postAction(p2);
    if (!res.body.ok) throw new Error(res.body.error || `HTTP ${res.status}`);
    openDrawer(res.body.job, p2.name + '（演练）');
    toast('已启动演练（paper）');
  } catch (e) { toast(String(e.message || e), true); }
};

function openDrawer(jobId, name) {
  $('drawer').classList.add('show');
  $('job-name').textContent = name;
  $('job-log').textContent = '';
  if (JOB_TIMER) clearInterval(JOB_TIMER);
  const tick = async () => {
    try {
      const r = await fetch('/api/jobs/' + jobId);
      const j = await r.json();
      $('job-log').textContent = (j.log || []).join('\n');
      const st = $('job-status');
      st.textContent = j.status + (j.secs ? ` ${j.secs}s` : '');
      st.className = 'badge ' + (j.status || '');
      $('job-log').scrollTop = $('job-log').scrollHeight;
      if (j.status !== 'running' && JOB_TIMER) { clearInterval(JOB_TIMER); JOB_TIMER = null; load(true); }
    } catch (e) { /* ignore */ }
  };
  tick();
  JOB_TIMER = setInterval(tick, 1000);
}
$('drawer-close').onclick = () => { $('drawer').classList.remove('show'); if (JOB_TIMER) { clearInterval(JOB_TIMER); JOB_TIMER = null; } };
document.querySelectorAll('[data-act]').forEach((b) => b.addEventListener('click', () => runAction(b)));

/* ---------------- 数据流 ---------------- */
async function load(force) {
  try {
    const r = await fetch('/api/overview');
    SNAP = await r.json();
    render();
  } catch (e) {
    console.warn('overview 失败', e);
  }
}

function connect() {
  // ?poll=1：不用 SSE（截图/PDF/内网穿透场景更稳）
  if (!window.EventSource || location.search.includes('poll=1')) {
    setInterval(load, 3000);
    return;
  }
  const es = new EventSource('/api/stream');
  let got = false;
  es.onmessage = (ev) => {
    got = true;
    try { SNAP = JSON.parse(ev.data); render(); $('live-dot').classList.add('live'); }
    catch (e) { console.warn(e); }
  };
  es.onerror = () => {
    es.close();
    setTimeout(connect, 4000);
    if (!got) setInterval(load, 3000);
  };
}

setInterval(() => { $('clock').textContent = new Date().toLocaleTimeString('zh-CN', { hour12: false }); }, 1000);
load(true);
connect();
setInterval(() => { if (!document.hidden) load(true); }, 8000);
