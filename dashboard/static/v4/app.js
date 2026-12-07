/* tf3 v4 前端：原生 JS，无依赖。图表用内联 SVG。 */
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const fmt = {
  pct: (x, d = 2) => (x == null || !isFinite(x) ? '—' : (x * 100).toFixed(d) + '%'),
  num: (x, d = 2) => (x == null || !isFinite(x) ? '—' : (+x).toFixed(d)),
  cls: x => (x > 0 ? 'pos' : x < 0 ? 'neg' : ''),
};
async function api(path, opt) {
  const r = await fetch(path, opt);
  if (!r.ok) throw new Error(await r.text());
  return r.json();
}
const post = (p, body) => api(p, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body || {}) });

/* ---------------- 极简折线图 ---------------- */
function chart(el, series, opt = {}) {
  const w = el.clientWidth || 720, h = el.clientHeight || 300;
  const pad = { l: 52, r: 12, t: 12, b: 26 };
  const all = series.flatMap(s => s.data.filter(v => isFinite(v)));
  if (!all.length) { el.innerHTML = '<div class="muted">没有数据</div>'; return; }
  let lo = Math.min(...all), hi = Math.max(...all);
  if (opt.baseline !== undefined) { lo = Math.min(lo, opt.baseline); hi = Math.max(hi, opt.baseline); }
  if (hi === lo) { hi += 1; lo -= 1; }
  const sx = i => pad.l + (w - pad.l - pad.r) * (i / Math.max(1, series[0].data.length - 1));
  const sy = v => pad.t + (h - pad.t - pad.b) * (1 - (v - lo) / (hi - lo));
  const colors = ['#4da3ff', '#31c48d', '#f5b942', '#f26d6d', '#b18cff', '#22c3d6', '#ff9f43', '#8bc34a'];
  let svg = `<svg viewBox="0 0 ${w} ${h}" preserveAspectRatio="none">`;
  for (let g = 0; g <= 4; g++) {
    const y = pad.t + (h - pad.t - pad.b) * g / 4, v = hi - (hi - lo) * g / 4;
    svg += `<line x1="${pad.l}" x2="${w - pad.r}" y1="${y}" y2="${y}" stroke="#1e2838"/>`;
    svg += `<text x="${pad.l - 6}" y="${y + 4}" fill="#7d8ca3" font-size="10" text-anchor="end">${opt.fmt ? opt.fmt(v) : v.toFixed(2)}</text>`;
  }
  if (opt.baseline !== undefined) svg += `<line x1="${pad.l}" x2="${w - pad.r}" y1="${sy(opt.baseline)}" y2="${sy(opt.baseline)}" stroke="#5a6a80" stroke-dasharray="4 4"/>`;
  if (opt.xlabels && opt.xlabels.length) {
    const n = opt.xlabels.length;
    for (let k = 0; k < 5; k++) {
      const i = Math.round((n - 1) * k / 4);
      svg += `<text x="${sx(i)}" y="${h - 8}" fill="#7d8ca3" font-size="10" text-anchor="middle">${opt.xlabels[i]}</text>`;
    }
  }
  series.forEach((s, ci) => {
    const pts = s.data.map((v, i) => (isFinite(v) ? `${sx(i)},${sy(v)}` : null)).filter(Boolean);
    svg += `<polyline fill="none" stroke="${s.color || colors[ci % colors.length]}" stroke-width="${s.w || 1.6}" points="${pts.join(' ')}" opacity=".95"/>`;
  });
  svg += `</svg>`;
  let legend = series.map((s, i) => `<span style="margin-right:12px"><i style="display:inline-block;width:9px;height:9px;border-radius:2px;background:${s.color || colors[i % colors.length]};margin-right:4px"></i>${s.name}</span>`).join('');
  el.innerHTML = svg + `<div class="hint" style="margin-top:4px">${legend}</div>`;
}

/* ---------------- 轮询任务 ---------------- */
async function poll(jid, onLog, every = 1200, onDone) {
  let seen = 0;
  while (true) {
    const j = await api(`/api/v4/job?id=${encodeURIComponent(jid)}&tail=400`);
    if (j.log && j.log.length > seen) { onLog(j.log.slice(seen)); seen = j.log.length; }
    if (j.status !== 'running') { onDone(j); return j; }
    await new Promise(r => setTimeout(r, every));
  }
}

/* ---------------- 总览 ---------------- */
async function loadOverview() {
  const ov = await api('/api/v4/overview');
  const cards = ov.cards || [];
  $('#ov-cards').innerHTML = cards.map(c =>
    `<div class="card"><div class="k">${c.k}</div><div class="v ${c.cls || ''}">${c.v}</div><div class="s">${c.s || ''}</div></div>`).join('');
  if (ov.equity) {
    const s = ov.equity.series.map(x => ({ name: x.name, data: x.data, color: x.color }));
    chart($('#ov-chart'), s, { baseline: 1, fmt: v => v.toFixed(2) });
  }
  $('#ov-jobs').innerHTML = (ov.jobs || []).map(j =>
    `<div class="job"><span class="badge">${j.name}</span><span>${j.id}</span>
     <span class="${j.status === 'done' ? 'pos' : j.status === 'error' ? 'neg' : 'warn'}">${j.status}</span>
     <span class="muted">${j.elapsed}s</span></div>`).join('') || '<div class="muted">暂无</div>';
  $('#ov-reports').innerHTML = (ov.reports || []).map(r => `<a href="/files?path=${encodeURIComponent(r)}" target="_blank">${r}</a>`).join('');
  $('#ov-notes').innerHTML = ov.notes || '';
  if (ov.combo) {
    $('#ov-chart').insertAdjacentHTML('afterend', `<div class="hint" style="margin-top:6px">${ov.combo}</div>`);
  }
}

/* ---------------- 因子库 ---------------- */
let FACTORS = [];
async function loadFactors() {
  const d = await api('/api/v4/factors?limit=500');
  FACTORS = d.items || [];
  const zoos = [...new Set(FACTORS.map(x => x.zoo))].sort();
  const themes = [...new Set(FACTORS.flatMap(x => x.theme || []))].sort();
  $('#f-zoo').innerHTML = '<option value="">全部 zoo</option>' + zoos.map(z => `<option>${z}</option>`).join('');
  $('#f-theme').innerHTML = '<option value="">全部主题</option>' + themes.map(z => `<option>${z}</option>`).join('');
  renderFactors();
}
function renderFactors() {
  const q = $('#f-q').value.trim().toLowerCase();
  let items = FACTORS.filter(x => {
    if ($('#f-zoo').value && x.zoo !== $('#f-zoo').value) return false;
    if ($('#f-theme').value && !(x.theme || []).includes($('#f-theme').value)) return false;
    if (!q) return true;
    return [x.id, x.nickname, x.notes, x.theme, x.zoo].join(' ').toLowerCase().includes(q);
  });
  const sk = $('#f-sort').value;
  items.sort((a, b) => Math.abs(b[sk] || 0) - Math.abs(a[sk] || 0));
  $('#f-count').textContent = `${items.length} / ${FACTORS.length} 个因子`;
  $('#f-table tbody').innerHTML = items.slice(0, 300).map(x => `<tr data-id="${x.id}">
    <td><b>${x.nickname || x.id}</b><div class="muted">${x.id}</div></td>
    <td><span class="badge">${x.zoo}</span></td>
    <td class="${fmt.cls(x.ic1)}">${fmt.num(x.ic1, 4)}</td>
    <td class="${fmt.cls(x.t1)}">${fmt.num(x.t1)}</td>
    <td>${fmt.num(x.ic5, 4)}</td>
    <td>${fmt.pct(x.coverage, 0)}</td>
    <td>${fmt.num(x.rank_turnover, 3)}</td></tr>`).join('');
  $$('#f-table tbody tr').forEach(tr => tr.onclick = () => showFactor(tr.dataset.id));
  if (items.length) showFactor(items[0].id);
}
async function showFactor(id) {
  const d = await api('/api/v4/factor?id=' + encodeURIComponent(id));
  const q = FACTORS.find(x => x.id === id) || {};
  const yearly = d.yearly_ic || {};
  const ys = Object.keys(yearly).sort();
  $('#f-detail').innerHTML = `
    <div class="box-h">${d.nickname || id}<span class="badge">${d.zoo}</span></div>
    <div class="muted" style="font-size:12px">${d.zoo_desc || ''}</div>
    <div class="fbox">${(d.formula || '（无公式）').replace(/\\\\/g, '\\')}</div>
    <div class="notes"><b>说明：</b>${d.notes || '—'}</div>
    <div class="notes" style="margin-top:8px">依赖列：${(d.columns || []).join(', ') || '—'} ·
      衰减期：${d.decay_horizon ?? '—'} 日 · 主题：${(d.theme || []).join(', ') || '—'}</div>
    <div class="cards" style="margin-top:10px">
      <div class="card"><div class="k">IC1</div><div class="v ${fmt.cls(q.ic1)}">${fmt.num(q.ic1, 4)}</div></div>
      <div class="card"><div class="k">t 值</div><div class="v ${fmt.cls(q.t1)}">${fmt.num(q.t1)}</div></div>
      <div class="card"><div class="k">IC5</div><div class="v">${fmt.num(q.ic5, 4)}</div></div>
      <div class="card"><div class="k">覆盖/换手</div><div class="v" style="font-size:15px">${fmt.pct(q.coverage, 0)} / ${fmt.num(q.rank_turnover, 2)}</div></div>
    </div>
    <div class="box-h" style="margin-top:10px">分年 IC<span class="hint">柱子向上=该年因子有效</span></div>
    <div id="f-year" class="chart" style="height:140px"></div>
    <div class="row"><button id="f-ask">让 pi 解释这个因子</button></div>`;
  const ys2 = ys.length ? ys.map(y => ({ name: y, data: [yearly[y]], color: yearly[y] >= 0 ? '#31c48d' : '#f26d6d' })) : [];
  // 用柱状：拼一条折线不合适，直接画 SVG 柱
  const el = $('#f-year'), w = el.clientWidth || 420, hh = 140;
  if (ys.length) {
    const vals = ys.map(y => yearly[y]);
    const mx = Math.max(0.0001, ...vals.map(Math.abs));
    const bw = (w - 20) / ys.length;
    let svg = `<svg viewBox="0 0 ${w} ${hh}">`;
    svg += `<line x1="0" x2="${w}" y1="${hh / 2}" y2="${hh / 2}" stroke="#2a3a52"/>`;
    vals.forEach((v, i) => {
      const h2 = Math.abs(v) / mx * (hh / 2 - 12);
      const y = v >= 0 ? hh / 2 - h2 : hh / 2;
      svg += `<rect x="${10 + i * bw + 2}" y="${y}" width="${Math.max(3, bw - 4)}" height="${Math.max(1, h2)}" fill="${v >= 0 ? '#31c48d' : '#f26d6d'}"/>`;
      svg += `<text x="${10 + i * bw + bw / 2}" y="${hh - 2}" fill="#7d8ca3" font-size="9" text-anchor="middle">${ys[i]}</text>`;
    });
    svg += '</svg>';
    el.innerHTML = svg;
  } else el.innerHTML = '<div class="muted">样本太短</div>';
  $('#f-ask').onclick = () => askAgent(`请解释因子 ${id}` + `（${d.nickname || ''}）：它想抓什么现象、为什么可能有效、在我们商品期货上 t=${q.t1} 意味着什么、有什么风险。`, false);
}

/* ---------------- 模型 ---------------- */
async function runModel() {
  const payload = {
    model: $('#m-model').value,
    date: $('#m-date').value.trim() || null,
    h: +$('#m-h').value || 5,
    prods: $('#m-prods').value.split(/[,，\s]+/).filter(Boolean),
  };
  $('#m-hint').textContent = '运行中…';
  const { id } = await post('/api/v4/forecast', payload);
  $('#m-cards').innerHTML = '';
  $('#m-chart').innerHTML = '<div class="muted">预测中（TimesFM 约 10~40 秒，Kronos 每品种约 1~2 秒）…</div>';
  await poll(id, l => { $('#m-hint').textContent = l[l.length - 1] || '运行中…'; }, 1500, j => {
    if (j.status === 'error') { $('#m-hint').textContent = '失败：' + j.error; return; }
    const r = j.result;
    $('#m-hint').textContent = `${r.model} · ${r.date} · h=${r.h} · ${r.items.length} 个品种`;
    const ups = r.items.filter(x => x.move > 0).length;
    $('#m-cards').innerHTML = `
      <div class="card"><div class="k">看多</div><div class="v pos">${ups}</div><div class="s">预期上涨品种数</div></div>
      <div class="card"><div class="k">看空</div><div class="v neg">${r.items.length - ups}</div><div class="s">预期下跌品种数</div></div>
      <div class="card"><div class="k">最强</div><div class="v" style="font-size:16px">${r.items[0]?.prod || '—'} ${fmt.pct(r.items[0]?.move)}</div><div class="s">模型预期收益</div></div>
      <div class="card"><div class="k">最弱</div><div class="v" style="font-size:16px">${r.items[r.items.length - 1]?.prod || '—'} ${fmt.pct(r.items[r.items.length - 1]?.move)}</div><div class="s">模型预期收益</div></div>`;
    chart($('#m-chart'), [{ name: '预期收益', data: r.items.map(x => x.move), color: '#4da3ff' }],
      { baseline: 0, fmt: v => (v * 100).toFixed(1) + '%', xlabels: r.items.map(x => x.prod) });
    $('#m-table').innerHTML = `<table><thead><tr><th>品种</th><th>预期收益</th><th>预测价</th></tr></thead><tbody>` +
      r.items.map(x => `<tr><td>${x.prod}</td><td class="${fmt.cls(x.move)}">${fmt.pct(x.move)}</td><td>${fmt.num(x.yhat)}</td></tr>`).join('') +
      '</tbody></table>';
  });
}

/* ---------------- 回测 ---------------- */
let LEGS = [];
async function loadLegs() {
  const d = await api('/api/v4/legs');
  LEGS = d.items || [];
  const preset = new Set(['sv', 'fut', 'arb', 'cs', 'bond']);
  $('#b-legs').innerHTML = LEGS.map(x => `<label data-leg="${x.leg}" class="${preset.has(x.leg) ? 'on' : ''} ${x.n < 400 ? 'dis' : ''}">
     <input type="checkbox" ${preset.has(x.leg) ? 'checked' : ''} ${x.n < 400 ? 'disabled' : ''}>
     <span>${x.label || x.leg}</span>
     <span class="fmt">C=${fmt.num(x.calmar)} · ${fmt.pct(x.cagr, 1)}</span></label>`).join('');
  $$('#b-legs label').forEach(l => l.onclick = e => {
    if (l.classList.contains('dis')) return;
    const cb = $('input', l);
    if (e.target !== cb) cb.checked = !cb.checked;
    l.classList.toggle('on', cb.checked);
  });
  $('#m-note').innerHTML = d.model_note || '';
}
function pickedLegs() {
  return $$('#b-legs label').filter(l => $('input', l).checked).map(l => l.dataset.leg);
}
async function runBacktest() {
  const payload = {
    legs: pickedLegs(), scheme: $('#b-scheme').value,
    start: $('#b-start').value.trim() || undefined,
    end: $('#b-end').value.trim() || undefined,
    train: +$('#b-train').value || undefined,
    vol_target: +$('#b-vt').value || null,
  };
  $('#b-log').textContent = '';
  const { id } = await post('/api/v4/backtest', payload);
  await poll(id, l => { $('#b-log').textContent += l.join('\n') + '\n'; $('#b-log').scrollTop = 1e9; }, 1000, j => {
    if (j.status === 'error') { $('#b-log').textContent += '\n失败：' + j.error; return; }
    renderBacktest(j.result);
  });
}
function renderBacktest(r) {
  const m = r.metrics;
  $('#b-cards').innerHTML = `
    <div class="card"><div class="k">年化收益</div><div class="v ${fmt.cls(m.cagr)}">${fmt.pct(m.cagr)}</div></div>
    <div class="card"><div class="k">最大回撤</div><div class="v neg">${fmt.pct(m.mdd)}</div></div>
    <div class="card"><div class="k">Calmar</div><div class="v">${fmt.num(m.calmar)}</div><div class="s">bootstrap P5 ${fmt.num(r.bootstrap?.P5)}</div></div>
    <div class="card"><div class="k">年化波动</div><div class="v">${fmt.pct(m.vol)}</div></div>
    <div class="card"><div class="k">DSR</div><div class="v">${fmt.num(r.dsr?.dsr, 3)}</div><div class="s">多重检验后仍显著的概率</div></div>
    <div class="card"><div class="k">样本天数</div><div class="v">${m.n}</div><div class="s">胜率 ${fmt.pct(m.win, 1)}</div></div>`;
  const s = r.series;
  chart($('#b-chart'), [
    { name: '净值', data: s.equity, color: '#4da3ff', w: 2 },
    { name: '回撤', data: s.drawdown.map(v => 1 + v), color: '#f26d6d' },
  ], { baseline: 1, fmt: v => v.toFixed(2), xlabels: s.dates });
  const att = r.attribution || {};
  const cols = ['权重', '年化收益贡献%', '风险贡献%(Euler)', '腿自身年化%', '腿自身Calmar'];
  $('#b-att').innerHTML = `<table><thead><tr><th>腿</th>${cols.map(c => `<th>${c}</th>`).join('')}</tr></thead><tbody>` +
    Object.entries(att).map(([k, v]) => `<tr><td>${k}</td>${cols.map(c => `<td class="${c.includes('贡献') ? fmt.cls(v[c]) : ''}">${fmt.num(v[c])}${c === '权重' ? '' : ''}</td>`).join('')}</tr>`).join('') + '</tbody></table>';
  $('#b-yearly').innerHTML = `<table><thead><tr><th>年</th><th>收益</th></tr></thead><tbody>` +
    Object.entries(r.yearly || {}).map(([y, v]) => `<tr><td>${y}</td><td class="${fmt.cls(v)}">${fmt.pct(v)}</td></tr>`).join('') + '</tbody></table>';
  $('#b-dd').innerHTML = `<table><thead><tr><th>峰值</th><th>谷底</th><th>修复</th><th>回撤</th><th>天数</th></tr></thead><tbody>` +
    (r.dd_table || []).map(d => `<tr><td>${d['峰值日'].slice(0, 10)}</td><td>${d['谷底日'].slice(0, 10)}</td><td>${(d['修复日'] || '').slice(0, 10)}</td><td class="neg">${d['回撤']}</td><td>${d['持续天数']}</td></tr>`).join('') + '</tbody></table>';
}

/* ---------------- 组合研究 ---------------- */
let COMBO = null;
async function loadCombos() {
  COMBO = await api('/api/v4/combo');
  const s = COMBO.summary || {};
  $('#c-meta').textContent = s.window ? `窗口 ${s.window[0]} ~ ${s.window[1]}（${s.window[2]} 天） · 评估 ${s.n_rows_total} 个组合配置` : '';
  const rows = COMBO.top || [];
  $('#c-table').innerHTML = `<table><thead><tr><th>#</th><th>组合</th><th>配权</th><th>年化</th><th>波动</th><th>回撤</th><th>Calmar</th><th>Sharpe</th></tr></thead><tbody>` +
    rows.map((x, i) => `<tr data-i="${i}"><td>${i + 1}</td><td>${x.legs}</td><td>${x.scheme}</td>
      <td class="${fmt.cls(x.cagr)}">${fmt.pct(x.cagr)}</td><td>${fmt.pct(x.vol)}</td>
      <td class="neg">${fmt.pct(x.mdd)}</td><td><b>${fmt.num(x.calmar)}</b></td><td>${fmt.num(x.sharpe)}</td></tr>`).join('') + '</tbody></table>';
  $$('#c-table tbody tr').forEach(tr => tr.onclick = () => drawCombo(+tr.dataset.i));
  if (rows.length) drawCombo(0);
  $('#c-fac').innerHTML = COMBO.factor_notes || '';
  $('#c-rob').innerHTML = COMBO.robust || '';
}
function drawCombo(i) {
  const c = (COMBO.top || [])[i];
  if (!c || !c.series) { $('#c-chart').innerHTML = '<div class="muted">该组合没有保存曲线</div>'; return; }
  const series = [{ name: c.legs + ' [' + c.scheme + ']', data: c.series, color: '#4da3ff', w: 2 }];
  if (COMBO.official_series) series.push({ name: 'tf3 官方 45/31.5/13.5/10', data: COMBO.official_series, color: '#f5b942' });
  chart($('#c-chart'), series, { baseline: 1, fmt: v => v.toFixed(2), xlabels: COMBO.dates || [] });
}

/* ---------------- pi 助手 ---------------- */
async function askAgent(prompt, tools) {
  switchTab('agent');
  $('#a-prompt').value = prompt;
  $('#a-tools').checked = !!tools;
  return runAgent();
}
async function runAgent() {
  const prompt = $('#a-prompt').value.trim();
  if (!prompt) return;
  const tools = $('#a-tools').checked;
  $('#a-log').textContent = '派发中…\n';
  const { id } = await post('/api/v4/agent', { prompt, tools });
  await poll(id, l => {
    const el = $('#a-log');
    el.textContent += l.join('');
    el.scrollTop = 1e9;
  }, 900, j => {
    const el = $('#a-log');
    el.textContent += '\n\n=== 完成 ===\n';
    if (j.status === 'error') el.textContent += '错误：' + j.error;
    else el.textContent += (j.result?.reply || '') + '\n';
    el.scrollTop = 1e9;
  });
}

/* ---------------- 术语 ---------------- */
async function loadGlossary(q = '') {
  const d = await api('/api/v4/glossary?limit=60&q=' + encodeURIComponent(q));
  $('#g-tags').innerHTML = (d.tags || []).map(t => `<span>${t}</span>`).join('');
  $$('#g-tags span').forEach(s => s.onclick = () => { $('#g-q').value = s.textContent; loadGlossary(s.textContent); });
  const terms = d.items || [];
  $('#g-list').innerHTML = terms.map((t, i) => `<div class="gcard">
      <h3>${t.t} <span class="en">${t.en || ''}</span></h3>
      <div class="one">${t.one || ''}</div>
      <div class="plain">${t.plain || ''}</div>
      ${t.num ? `<div class="num">${t.num}</div>` : ''}
      ${t.src ? `<div class="src">出处：${t.src}</div>` : ''}
      <button data-term="${t.t}">问 pi 深入解释</button></div>`).join('') || '<div class="muted">没找到，试试别的词</div>';
  $$('#g-list button').forEach(b => b.onclick = () => askAgent(
    `请用小白能懂的方式解释「${b.dataset.term}」，并结合我们 tf3 的实际数字/文件说明怎么用。`, false));
}

/* ---------------- 标签页 ---------------- */
function switchTab(name) {
  $$('.tabs button').forEach(b => b.classList.toggle('on', b.dataset.tab === name));
  $$('.pane').forEach(p => p.classList.toggle('on', p.id === 'tab-' + name));
  localStorage.setItem('v4tab', name);
  if (name === 'factors' && !FACTORS.length) loadFactors();
  if (name === 'models' && !LEGS.length) loadLegs();
  if (name === 'backtest' && !LEGS.length) loadLegs();
  if (name === 'combos' && !COMBO) loadCombos();
  if (name === 'glossary') loadGlossary($('#g-q').value);
}
$$('.tabs button').forEach(b => b.onclick = () => switchTab(b.dataset.tab));
$('#f-go').onclick = renderFactors;
$('#f-q').oninput = () => { clearTimeout(window._ft); window._ft = setTimeout(renderFactors, 220); };
$('#f-zoo').onchange = renderFactors; $('#f-theme').onchange = renderFactors; $('#f-sort').onchange = renderFactors;
$('#m-go').onclick = runModel;
$('#b-go').onclick = runBacktest;
$('#a-go').onclick = runAgent;
$('#a-clear').onclick = () => { $('#a-prompt').value = ''; $('#a-log').textContent = ''; };
$('#a-preset').onchange = e => { if (e.target.value) $('#a-prompt').value = e.target.value; };
$('#g-go').onclick = () => loadGlossary($('#g-q').value);
$('#g-q').onkeydown = e => { if (e.key === 'Enter') loadGlossary($('#g-q').value); };
setInterval(() => $('#clock').textContent = new Date().toLocaleTimeString('zh-CN'), 1000);

loadOverview();
setInterval(() => { if ($('#tab-overview').classList.contains('on')) loadOverview(); }, 15000);
const qTab = new URLSearchParams(location.search).get('tab');
const initTab = qTab || localStorage.getItem('v4tab');
if (initTab && document.querySelector(`#tab-${initTab}`)) switchTab(initTab);
