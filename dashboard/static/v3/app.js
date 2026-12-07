/* tf3 V3 · 四策略透视（纯前端，只读 /api/v3/overview） */
(function () {
  const LEGS = ['sv', 'fut', 'arb', 'cs'];
  const COLOR = { sv: '#3ddc97', fut: '#58a6ff', arb: '#b48ef7', cs: '#ffb454' };
  const MONEY = [2e6, 5e6, 1e7, 2e7, 5e7];
  const MLABEL = { 2000000: '200 万', 5000000: '500 万', 10000000: '1000 万', 20000000: '2000 万', 50000000: '5000 万' };

  const S = { d: null, scen: 'bal', leg: 'sv', cap: 1e7, cash: true, tab: 'overview', roll: 'arb~cs' };
  const _cache = {};

  const $ = (s, r) => (r || document).querySelector(s);
  const $$ = (s, r) => Array.prototype.slice.call((r || document).querySelectorAll(s));
  const esc = s => String(s === null || s === undefined ? '' : s)
    .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
  const pct = (v, d) => (v === null || v === undefined || Number.isNaN(v)) ? '-' : (v * 100).toFixed(d === undefined ? 2 : d) + '%';
  const spct = (v, d) => (v === null || v === undefined || Number.isNaN(v)) ? '-' : (v > 0 ? '+' : '') + (v * 100).toFixed(d === undefined ? 2 : d) + '%';
  const num = (v, d) => (v === null || v === undefined || Number.isNaN(v)) ? '-' : Number(v).toFixed(d === undefined ? 2 : d);
  const money = v => {
    if (v === null || v === undefined || Number.isNaN(v)) return '-';
    const a = Math.abs(v);
    if (a >= 1e8) return (v / 1e8).toFixed(2) + ' 亿';
    if (a >= 1e4) return (v / 1e4).toFixed(a >= 1e6 ? 0 : 1) + ' 万';
    return v.toFixed(0) + ' 元';
  };
  const smoney = v => (v > 0 ? '+' : '') + money(v);
  const cls = v => (v > 0 ? 'pos' : (v < 0 ? 'neg' : 'mut'));
  const cap = () => S.cap;
  const SC = () => S.d.scenarios.find(x => x.key === S.scen) || S.d.scenarios[0];
  const perf = sc => (S.cash ? sc.perf : sc.perf_no_cash);

  /* ---------------------------------------------------------------- 情景序列（前端算，支持切换现金口径） */
  function seriesOf(sc, withCash) {
    const key = sc.key + (withCash ? ':c' : ':n');
    if (_cache[key]) return _cache[key];
    const n = S.d.dates.length;
    const e = LEGS.map(k => sc.e[k] || 0);
    const rets = LEGS.map(k => S.d.legs[k].ret);
    const extra = withCash ? (sc.cash || 0) / 244 : 0;
    const nav = new Array(n), dd = new Array(n);
    const ym = S.d.dates.map(d => d.slice(0, 7));
    let v = 100, peak = 100, mKey = ym[0], mF = 0;
    const months = [];
    for (let i = 0; i < n; i++) {
      let r = extra;
      for (let j = 0; j < 4; j++) r += e[j] * rets[j][i];
      if (ym[i] !== mKey) { months.push([mKey, mF]); mKey = ym[i]; mF = 0; }
      mF = (1 + mF) * (1 + r) - 1;
      v *= (1 + r); if (v > peak) peak = v;
      nav[i] = v; dd[i] = v / peak - 1;
    }
    months.push([mKey, mF]);
    const monthly = {};
    months.forEach(p => { monthly[p[0]] = p[1]; });
    _cache[key] = { nav: nav, dd: dd, monthly: monthly };
    return _cache[key];
  }

  /* ---------------------------------------------------------------- 正负热力图 */
  function heatPN(el, rows, cols, vals, o) {
    o = o || {};
    if (!el) return;
    let mx = o.maxAbs || 0.0001;
    vals.forEach(r => r.forEach(v => { if (v !== null && v !== undefined) mx = Math.max(mx, Math.abs(v)); }));
    const labelW = o.labelW || 74;
    let html = '<div class="heat" style="grid-template-columns:' + labelW + 'px repeat(' + cols.length + ',minmax(0,1fr))">';
    html += '<div class="hh"></div>' + cols.map(c => '<div class="hh">' + esc(c.label) + '</div>').join('');
    rows.forEach((r, ri) => {
      html += '<div class="hl">' + esc(r.label) + '</div>';
      cols.forEach((c, ci) => {
        const v = (vals[ri] || [])[ci];
        if (v === null || v === undefined) { html += '<div class="hc" style="background:#111823"></div>'; return; }
        const t = Math.min(1, Math.abs(v) / mx);
        const bg = v >= 0
          ? 'rgba(255,92,92,' + (0.07 + t * 0.78).toFixed(2) + ')'      /* 赚 = 红 */
          : 'rgba(46,204,154,' + (0.07 + t * 0.78).toFixed(2) + ')';    /* 亏 = 绿 */
        html += '<div class="hc" style="background:' + bg + '" title="' + esc(r.label + ' ' + c.label + '：' + (o.fmt || (x => spct(x)))(v)) + '">' +
          ((o.text === false) ? '' : esc((o.fmt || (x => (x * 100).toFixed(1)))(v))) + '</div>';
      });
    });
    html += '</div>';
    el.innerHTML = html;
  }

  /* ---------------------------------------------------------------- 表头 */
  function renderHeader() {
    const d = S.d, sc = SC(), p = perf(sc);
    $('#chips').innerHTML =
      '<span class="chip ok"><i class="dot"></i> 数据就绪</span>' +
      '<span class="chip">' + d.period.start + ' → ' + d.period.end + '</span>' +
      '<span class="chip">' + d.period.days + ' 个交易日</span>' +
      '<span class="chip">' + LEGS.length + ' 条腿</span>' +
      '<span class="chip">更新 ' + d.ts.slice(5, 16) + '</span>' + renderCtpHeader();
    $('#hkpis').innerHTML = [
      ['年化', spct(p.annual), p.annual > 0 ? 'up' : 'down'],
      ['波动', pct(p.vol), ''],
      ['最大回撤', pct(p.mdd), 'down'],
      ['Calmar', num(p.calmar), ''],
      ['占用', pct(sc.margin, 0), '']
    ].map(x => '<div class="kpi"><label>' + x[0] + '</label><b class="' + x[2] + '">' + x[1] + '</b></div>').join('');
  }

  /* ---------------------------------------------------------------- 情景/资金选择器 */
  function renderSegs() {
    const scen = S.d.scenarios.map(s =>
      '<button data-k="' + s.key + '" class="' + (s.key === S.scen ? 'on' : '') + '">' + esc(s.name) + '</button>').join('');
    ['#ov-scen', '#cap-scen'].forEach(sel => {
      const el = $(sel);
      if (!el) return;
      el.innerHTML = scen;
      $$('button', el).forEach(b => b.onclick = () => { S.scen = b.dataset.k; S.tab === 'capital' ? renderCapital() : renderOverview(); });
    });
    const mny = MONEY.map(v => '<button data-v="' + v + '" class="' + (v === S.cap ? 'on' : '') + '">' + MLABEL[v] + '</button>').join('');
    ['#ov-cap', '#cap-money'].forEach(sel => {
      const el = $(sel);
      if (!el) return;
      el.innerHTML = mny;
      $$('button', el).forEach(b => b.onclick = () => { S.cap = +b.dataset.v; S.tab === 'capital' ? renderCapital() : renderOverview(); });
    });
    const csh = $('#ov-cash');
    if (csh) {
      $$('button', csh).forEach(b => {
        b.classList.toggle('on', (b.dataset.v === '1') === S.cash);
        b.onclick = () => { S.cash = b.dataset.v === '1'; renderTab(S.tab); };
      });
    }
  }

  /* ---------------------------------------------------------------- 图例 */
  function legendAfter(el, items) {
    if (!el) return;
    let d = el.nextElementSibling;
    if (!d || !d.classList || !d.classList.contains('chart-lg')) {
      d = document.createElement('div');
      d.className = 'legend chart-lg';
      el.parentNode.insertBefore(d, el.nextSibling);
    }
    d.innerHTML = items.map(s => '<span><i style="background:' + s.color + '"></i>' + esc(s.name) + '</span>').join('');
  }

  function donutParts(sc, c, withCash) {
    const parts = LEGS.map(k => ({
      label: S.d.legs[k].name, value: Math.max(0, (sc.contrib[k] || 0) * c), color: COLOR[k]
    }));
    if (withCash && (sc.cash || 0) > 0) {
      parts.push({ label: '闲置现金（1.5%）', value: sc.cash * c, color: '#5b6b82' });
    }
    return parts;
  }

  /* ---------------------------------------------------------------- 仿真柜台 */
  function ctpAge(sec) {
    if (sec === null || sec === undefined) return '-';
    if (sec < 90) return Math.round(sec) + ' 秒前';
    if (sec < 5400) return Math.round(sec / 60) + ' 分钟前';
    return (sec / 3600).toFixed(1) + ' 小时前';
  }

  function renderCtpHeader() {
    const c = S.d.ctp;
    if (!c) return;
    const ok = c.ok;
    const age = c.age_sec;
    const stale = age !== null && age !== undefined && age > 900;
    return '<span class="chip ' + (ok ? (stale ? 'warn' : 'ok') : 'warn') + '">' +
      (ok ? '柜台 ' + (c.trading_day || '') + ' · ' + ctpAge(age) : '柜台未同步') + '</span>';
  }

  function renderCtpOverview() {
    const d = S.d, c = d.ctp || {}, s = c.summary || {};
    const has = !!(c.ok && c.account);
    $('#ctp-kpr').innerHTML = has ? [
      ['kcard ok', '仿真柜台余额', money(s.balance), (c.broker || '') + ' / ' + (c.investor || ''), ''],
      ['kcard acc', '可用资金', money(s.available), '保证金 ' + money(s.margin) + '（' + pct(s.margin_usage, 1) + '）', ''],
      ['kcard', '持仓浮动盈亏', smoney(s.position_profit), '手续费 ' + money(s.commission), ''],
      ['kcard pur', '持仓 / 挂单', (s.position_count || 0) + ' / ' + (s.pending_orders || 0) + ' 笔',
        '委托累计 ' + (s.order_count || 0) + ' 笔', ''],
      ['kcard warn', '快照时间', ctpAge(c.age_sec), '托盘 →「同步仿真账户」刷新', '']
    ].map(x => '<div class="' + x[0] + '"><label>' + x[1] + '</label><b>' + x[2] + '</b><s>' + x[3] + '</s></div>').join('')
      : '<div class="kcard warn" style="grid-column:span 6"><label>仿真柜台</label><b>还没同步</b>' +
        '<s>' + esc(c.note || '托盘右键 →「同步仿真账户（CTP）」，或命令行 python -m execution.ctp_account') + '</s></div>';

    $('#ctp-pos-note').textContent = has
      ? c.trading_day + ' · ' + (c.positions || []).length + ' 个持仓'
      : '未同步';
    const pos = (c.positions || []);
    $('#ctp-pos-tbl').innerHTML = pos.length
      ? '<table class="tbl"><thead><tr><th>合约</th><th>方向</th><th>手数</th><th>均价</th><th>最新</th><th>浮盈</th><th>保证金</th></tr></thead><tbody>' +
        pos.map(p => '<tr><td>' + esc(p.instrument) + ' <span class="tag">' + esc(p.leg || 'fut') + '</span></td>' +
          '<td class="' + (p.direction === '多' ? 'pos' : 'neg') + '">' + p.direction + '</td>' +
          '<td>' + p.volume + '</td><td>' + num(p.avg_price, 2) + '</td>' +
          '<td>' + (p.last ? num(p.last, 2) : '—') + '</td>' +
          '<td class="' + cls(p.position_profit) + '">' + smoney(p.position_profit) + '</td>' +
          '<td>' + money(p.use_margin) + '</td></tr>').join('') + '</tbody></table>'
      : '<div class="hint">' + (has ? '当前空仓' : '未同步') + '</div>';

    // 挂单
    const pend = (c.orders || []).filter(o => ['1', '2', '3', '4'].indexOf(String(o.status_raw)) >= 0);
    $('#ctp-pend-tbl').innerHTML = pend.length
      ? '<table class="tbl" style="margin-top:8px"><thead><tr><th>挂单</th><th>方向/开平</th><th>价格</th><th>手数</th><th>状态</th><th>委托号</th></tr></thead><tbody>' +
        pend.map(o => '<tr><td>' + esc(o.instrument) + '</td><td>' + esc(o.direction + ' / ' + o.offset) + '</td>' +
          '<td>' + num(o.price, 1) + '</td><td>' + o.traded + '/' + o.volume + '</td>' +
          '<td class="mut">' + esc(o.status) + '</td><td class="mono">' + esc(o.sys_id) + '</td></tr>').join('') +
        '</tbody></table>'
      : '';

    // 今日成交
    const trades = c.trades || [];
    $('#ctp-trd-note').textContent = has
      ? trades.length + ' 笔成交 / ' + (c.orders || []).length + ' 笔委托'
      : '未同步';
    $('#ctp-trd-tbl').innerHTML = trades.length
      ? '<table class="tbl"><thead><tr><th>成交时间</th><th>合约</th><th>方向</th><th>价格</th><th>手数</th><th>成交号</th></tr></thead><tbody>' +
        trades.slice().reverse().slice(0, 10).map(t => '<tr><td class="mono">' + esc(t.time) + '</td>' +
          '<td>' + esc(t.instrument) + '</td><td>' + esc(t.direction + ' ' + t.offset) + '</td>' +
          '<td>' + num(t.price, 1) + '</td><td>' + t.volume + '</td>' +
          '<td class="mono mut">' + esc(t.trade_id) + '</td></tr>').join('') + '</tbody></table>'
      : '<div class="hint">' + (has ? '今天还没有成交' : '未同步') + '</div>';

    // 今日全部委托
    const orders = (c.orders || []).slice().sort((a, b) => String(b.time || '').localeCompare(String(a.time || '')));
    $('#ctp-ord-tbl').innerHTML = orders.length
      ? '<table class="tbl" style="margin-top:8px"><thead><tr><th>委托时间</th><th>合约</th><th>方向/开平</th><th>价格</th><th>成交/委托</th><th>状态</th></tr></thead><tbody>' +
        orders.slice(0, 12).map(o => {
          const ok = String(o.status_raw) === '0';
          const dead = String(o.status_raw) === '5';
          return '<tr><td class="mono">' + esc(o.time) + '</td><td>' + esc(o.instrument) + '</td>' +
            '<td>' + esc(o.direction + ' ' + o.offset) + '</td><td>' + num(o.price, 1) + '</td>' +
            '<td>' + o.traded + '/' + o.volume + '</td>' +
            '<td class="' + (ok ? 'pos' : dead ? 'mut' : '') + '">' + esc(o.status) + '</td></tr>';
        }).join('') + '</tbody></table>'
      : '';

    // 柜台主力合约
    const mains = c.mains || {};
    const keys = Object.keys(mains);
    const prefer = ['rb', 'hc', 'i', 'j', 'jm', 'au', 'ag', 'cu', 'al', 'zn', 'TA', 'MA', 'FG', 'SA', 'm', 'y', 'p', 'c', 'sc', 'IM', 'IC', 'IF', 'IH'];
    const order = prefer.filter(k => mains[k]).concat(keys.filter(k => prefer.indexOf(k) < 0));
    $('#ctp-main-note').textContent = keys.length
      ? '按持仓量识别 · ' + ((c.mains_ts || '').slice(5, 16)) + ' · 全量 ' + ((c.instruments || {}).count || 0) + ' 个合约'
        + (mains['IM'] ? '' : ' · ⚠ 无 IM')
      : '还没拉合约表';
    $('#ctp-main-tbl').innerHTML = keys.length
      ? '<table class="tbl"><thead><tr><th>品种</th><th>主力</th><th>持仓量</th></tr></thead><tbody>' +
        order.slice(0, 16).map(k => {
          const m = mains[k];
          return '<tr><td>' + esc(k) + '</td><td class="mono">' + esc(m.instrument) + '</td><td>' +
            Math.round(m.oi).toLocaleString() + '</td></tr>';
        }).join('') + '</tbody></table>'
      : '<div class="hint">跑 python -m execution.ctp_instruments --md-front ... 生成主力表</div>';
  }

  function renderCtpCapital() {
    const c = S.d.ctp || {}, s = c.summary || {}, a = c.account || {};
    const has = !!(c.ok && c.account);
    $('#ctp-acct-note').textContent = has
      ? (c.broker + ' / ' + c.investor + ' · ' + c.front.trade)
      : '未同步（托盘 →「同步仿真账户（CTP）」）';
    $('#ctp-acct-tbl').innerHTML = has
      ? '<table class="tbl"><tbody>' +
        '<tr><td>交易日</td><td>' + esc(c.trading_day) + '</td></tr>' +
        '<tr><td>动态权益</td><td class="' + cls(s.equity) + '">' + money(s.equity) + '</td></tr>' +
        '<tr><td>余额 / 可用</td><td>' + money(s.balance) + ' / ' + money(s.available) + '</td></tr>' +
        '<tr><td>占用保证金</td><td>' + money(s.margin) + '（' + pct(s.margin_usage, 2) + '）</td></tr>' +
        '<tr><td>持仓浮盈 / 平仓盈亏</td><td class="' + cls(s.position_profit) + '">' + smoney(s.position_profit) + ' / ' + smoney(s.close_profit) + '</td></tr>' +
        '<tr><td>手续费</td><td>' + money(s.commission) + '</td></tr>' +
        '<tr><td>快照时间</td><td>' + esc(c.ts) + '（' + ctpAge(c.age_sec) + '）</td></tr>' +
        '<tr><td>行情前置</td><td class="mono">' + esc((c.front || {}).md || '') + '</td></tr>' +
        '</tbody></table>'
      : '<div class="hint">' + esc(c.note || '未同步') + '</div>';

    // 100 万资金可行性
    const cap = has ? (s.balance || 0) : 1e6;
    const unit = { sv: 200000, fut: 120000, arb: 360000, cs: 1368000 };
    const label = { sv: '期权卖方（1 组保证金 20 万）', fut: '趋势跟踪（1 手保证金 12 万）', arb: '期权套利（1 包 36 万）', cs: '估值对冲（1 手 IM 篮子 136.8 万）' };
    const rows = ['sv', 'arb', 'fut', 'cs'].map(k => {
      const n = Math.floor(cap / unit[k]);
      return '<tr><td>' + esc(label[k]) + '</td><td>' + (n > 0 ? '<b class="pos">' + n + ' 单位</b>' : '<span class="mut">0（钱不够）</span>') +
        '</td><td>' + money(unit[k]) + '</td></tr>';
    }).join('');
    $('#ctp-feasible').innerHTML = '<table class="tbl"><thead><tr><th>策略（单跑）</th><th>最多可开</th><th>1 单位占用</th></tr></thead><tbody>' +
      rows + '<tr class="tot"><td>柜台可用资金</td><td colspan="2">' + money(cap) + '</td></tr></tbody></table>';
  }


  function renderCtpEquity() {
    const c = S.d.ctp || {};
    const hist = c.equity_history || [];
    const el = $('#c-ctp-eq');
    if (!el) return;
    $('#ctp-eq-note').textContent = hist.length
      ? hist.length + ' 个快照 · ' + (hist[0].ts || '').slice(5, 16) + ' 起'
      : '还没有历史（点托盘「同步仿真账户」开始记录）';
    if (hist.length >= 2) {
      CH.line(el, {
        labels: hist.map(h => (h.ts || '').slice(5, 16)),
        height: el.clientHeight || 180, zero: false,
        series: [{ name: '柜台动态权益', values: hist.map(h => h.equity), color: '#3ddc97', width: 2, fill: true }],
        yFmt: v => money(v)
      });
    } else {
      el.innerHTML = '<div class="hint">' + (hist.length ? '当前权益 ' + money(hist[0].equity) +
        '（再同步一次就会连成曲线）' : '暂无数据') + '</div>';
    }
    // 按策略汇总持仓
    const byLeg = { sv: { lots: 0, margin: 0, pnl: 0 }, fut: { lots: 0, margin: 0, pnl: 0 }, arb: { lots: 0, margin: 0, pnl: 0 }, cs: { lots: 0, margin: 0, pnl: 0 } };
    (c.positions || []).forEach(p => {
      const k = p.leg && byLeg[p.leg] ? p.leg : 'fut';
      byLeg[k].lots += p.volume || 0;
      byLeg[k].margin += p.use_margin || 0;
      byLeg[k].pnl += p.position_profit || 0;
    });
    const NAME = { sv: '期权卖方', fut: '趋势跟踪', arb: '期权套利', cs: '估值对冲' };
    const COLOR = { sv: '#3ddc97', fut: '#58a6ff', arb: '#b48ef7', cs: '#ffb454' };
    $('#ctp-leg-tbl').innerHTML = '<table class="tbl"><thead><tr><th>策略腿</th><th>手数</th><th>保证金</th><th>浮动盈亏</th></tr></thead><tbody>' +
      Object.keys(byLeg).map(k => '<tr><td><span style="color:' + COLOR[k] + '">■</span> ' + NAME[k] + '</td>' +
        '<td>' + byLeg[k].lots + '</td><td>' + money(byLeg[k].margin) + '</td>' +
        '<td class="' + cls(byLeg[k].pnl) + '">' + smoney(byLeg[k].pnl) + '</td></tr>').join('') +
      '</tbody></table>';
  }

  function renderCtpPlan() {
    const c = S.d.ctp || {}, plan = c.plan;
    const el = $('#c-ctp-plan');
    if (!el) return;
    if (!plan) {
      $('#ctp-plan-note').textContent = '还没有计划（python -m execution.plan_live --capital 10000000）';
      el.innerHTML = '<div class="hint">没有 plan_live.json</div>';
      $('#ctp-plan-tbl').innerHTML = '';
      return;
    }
    const NAME = { sv: '卖方', fut: '趋势', arb: '套利', cs: '对冲' };
    const legs = ['sv', 'fut', 'arb', 'cs'];
    $('#ctp-plan-note').textContent = '资金 ' + money(plan.capital) + ' · ' +
      legs.map(k => NAME[k] + ' ' + pct((plan.weights || {})[k] || 0, 0)).join(' / ') +
      ' · 生成 ' + (plan.ts || '').slice(5, 16);
    CH.bars(el, {
      height: el.clientHeight || 170, rowH: 26, labelW: 64, valW: 92, fmt: money,
      items: legs.map(k => ({
        label: NAME[k], value: (plan.legs || {})[k] ? plan.legs[k].margin : 0,
        color: { sv: '#3ddc97', fut: '#58a6ff', arb: '#b48ef7', cs: '#ffb454' }[k]
      }))
    });
    $('#ctp-plan-tbl').innerHTML = '<table class="tbl"><thead><tr><th>腿</th><th>目标资金</th><th>计划保证金</th>' +
      '<th>计划名义</th><th>标的数</th></tr></thead><tbody>' +
      legs.map(k => {
        const L = (plan.legs || {})[k] || {};
        return '<tr><td>' + NAME[k] + '</td><td>' + money(L.target) + '</td><td>' + money(L.margin) + '</td>' +
          '<td>' + money(L.notional) + '</td><td>' + (L.tickets || 0) + '</td></tr>';
      }).join('') +
      '<tr class="tot"><td>合计</td><td>' + money(plan.capital) + '</td><td>' + money((plan.total || {}).margin) + '</td>' +
      '<td>' + money((plan.total || {}).notional) + '</td><td>' + ((plan.total || {}).tickets || 0) + '</td></tr></tbody></table>' +
      ((plan.warnings || []).length ? '<p class="note">⚠ ' + plan.warnings.map(esc).join('<br>⚠ ') + '</p>' : '');

    // ---- 配仓完成度：计划手数 vs 柜台实际持仓 ----
    const tgt = {};
    ['sv', 'fut', 'arb', 'cs'].forEach(k => {
      ((plan.legs || {})[k] || { orders: [] }).orders.forEach(o => {
        const sign = String(o.direction || '').indexOf('卖') >= 0 ? -1 : 1;
        tgt[o.instrument] = (tgt[o.instrument] || 0) + sign * (o.lots || 0);
      });
    });
    const cur = {};
    (c.positions || []).forEach(p => {
      const sign = p.direction === '多' ? 1 : -1;
      cur[p.instrument] = (cur[p.instrument] || 0) + sign * p.volume;
    });
    const insts = Object.keys(tgt);
    const rowsC = insts.map(i => {
      const t = tgt[i], k = cur[i] || 0, gap = t - k;
      const done = Math.min(1, Math.abs(k) / Math.max(1, Math.abs(t)));
      const bar = '<span style="display:inline-block;width:52px;height:7px;border-radius:4px;background:#1b2534;vertical-align:middle">' +
        '<i style="display:block;height:7px;border-radius:4px;width:' + (done * 100).toFixed(0) + '%;background:' +
        (done >= 0.999 ? '#ff5c5c' : done > 0 ? '#ffb454' : '#5b6b82') + '"></i></span> ' +
        (done * 100).toFixed(0) + '%';
      return '<tr><td>' + esc(i) + '</td><td>' + (t > 0 ? '+' : '') + t + '</td><td>' + (k > 0 ? '+' : '') + k + '</td>' +
        '<td class="' + (gap ? 'mut' : '') + '">' + (gap > 0 ? '+' : '') + gap + '</td><td>' + bar + '</td></tr>';
    }).join('');
    if (insts.length) {
      $('#ctp-plan-tbl').innerHTML += '<table class="tbl" style="margin-top:8px"><thead><tr><th>配仓完成度</th><th>计划</th>' +
        '<th>实际</th><th>缺口</th><th>进度</th></tr></thead><tbody>' + rowsC + '</tbody></table>';
    }
  }

  /* ---------------------------------------------------------------- 总览 */
  function renderOverview() {
    renderSegs();
    const d = S.d, sc = SC(), p = perf(sc), p2 = sc.perf_no_cash, c = cap();
    $('#ov-scen-note').textContent = sc.note;

    const idle = Math.max(0, 1 - sc.margin);
    $('#ov-kpr').innerHTML = [
      ['kcard acc', '组合年化收益', spct(p.annual), '只算策略 ' + spct(p2.annual) + ' · 累计 ' + spct(p.total, 1), ''],
      ['kcard ok', '一年赚多少钱（' + MLABEL[c] + '）', money(c * p.annual), '按' + MLABEL[c] + '总资金', ''],
      ['kcard bad', '最大回撤', pct(p.mdd), '金额 ' + money(c * p.mdd), ''],
      ['kcard', '年化波动', pct(p.vol), 'Sharpe ' + num(p.sharpe), ''],
      ['kcard pur', 'Calmar（收益/回撤）', num(p.calmar), '月胜率 ' + pct(p.month_win, 0), ''],
      ['kcard warn', '保证金占用', pct(sc.margin, 0), '名义 ' + num(sc.expo) + '× · 闲置现金 ' + pct(idle, 0), '']
    ].map(x => '<div class="' + x[0] + '"><label>' + x[1] + '</label><b>' + x[2] + '</b><s>' + x[3] + '</s></div>').join('');

    const se = seriesOf(sc, S.cash);
    CH.line($('#c-ov-nav'), {
      labels: d.dates, height: $('#c-ov-nav').clientHeight || 300, area: true,
      series: [{ name: '组合净值', values: se.nav, color: '#58a6ff', width: 2 }],
      yFmt: v => v.toFixed(0)
    });
    CH.line($('#c-ov-dd'), {
      labels: d.dates, height: $('#c-ov-dd').clientHeight || 250,
      series: [{ name: '回撤', values: se.dd.map(v => v * 100), color: '#2ecc9a', width: 1.4, fill: true }],
      yFmt: v => v.toFixed(1) + '%'
    });

    CH.donut($('#c-ov-alloc'), {
      size: 170, width: 15, center: MLABEL[c],
      parts: LEGS.map(k => ({ label: d.legs[k].name, value: (sc.e[k] || 0) * c, color: COLOR[k] }))
    });
    $('#ov-alloc-tbl').innerHTML = '<table class="tbl"><thead><tr><th>策略</th><th>份额</th><th>名义投入</th><th>保证金</th></tr></thead><tbody>' +
      LEGS.map(k => '<tr><td><span style="color:' + COLOR[k] + '">■</span> ' + esc(d.legs[k].name) + '</td>' +
        '<td>' + pct(sc.e[k] || 0, 0) + '</td><td>' + money((sc.e[k] || 0) * c) + '</td>' +
        '<td>' + money((sc.e[k] || 0) * d.legs[k].margin_rate * c) + '</td></tr>').join('') +
      '<tr class="tot"><td>合计</td><td>' + num(sc.expo) + '×</td><td>' + money(sc.expo * c) + '</td><td>' + money(sc.margin * c) + '</td></tr></tbody></table>';

    CH.bars($('#c-ov-contrib'), {
      rowH: 28, labelW: 84, valW: 86, fmt: money,
      items: LEGS.map(k => ({ label: d.legs[k].name, value: (sc.contrib[k] || 0) * c, color: COLOR[k] }))
    });
    CH.donut($('#c-ov-contrib2'), {
      size: 150, width: 13, center: '收益构成',
      parts: donutParts(sc, c, S.cash)
    });

    CH.line($('#c-ov-legs'), {
      labels: d.dates, height: $('#c-ov-legs').clientHeight || 300,
      series: [{ name: '组合', values: se.nav, color: '#e8eef6', width: 2.2, dash: '4 3' }]
        .concat(LEGS.map(k => ({ name: d.legs[k].name, values: d.legs[k].nav, color: COLOR[k], width: 1.5 }))),
      yFmt: v => v.toFixed(0)
    });
    legendAfter($('#c-ov-legs'), [{ name: '组合', color: '#e8eef6' }]
      .concat(LEGS.map(k => ({ name: d.legs[k].name, color: COLOR[k] }))));

    CH.bars($('#c-ov-risk'), {
      rowH: 26, labelW: 84, valW: 60, fmt: v => pct(v, 1),
      items: LEGS.map(k => ({ label: d.legs[k].name, value: sc.risk[k] || 0, color: COLOR[k] }))
    });

    const names = d.corr.names, label = d.corr.label;
    heatPN($('#c-ov-corrm'), names.map(k => ({ label: label[k] })), names.map(k => ({ label: label[k].slice(0, 4) })),
      d.corr.matrix, { maxAbs: 1, labelW: 0, fmt: v => v.toFixed(2) });
    heatPN($('#ov-corr'), names.map(k => ({ label: label[k] })), names.map(k => ({ label: label[k] })),
      d.corr.matrix, { maxAbs: 1, labelW: 96, fmt: v => (v >= 0 ? '+' : '') + v.toFixed(2) });

    renderCtpOverview();
    renderCtpEquity();
    renderCtpPlan();
    $('#ov-insight').innerHTML = d.hedge.insight.map(t => '<li>' + esc(t) + '</li>').join('') +
      '<li>最差单日：' + d.hedge.worst_days[0].date + '，组合 ' + spct(d.hedge.worst_days[0].port) +
      '（' + LEGS.map(k => label[k] + ' ' + spct(d.hedge.worst_days[0].legs[k])).join(' / ') + '）。</li>';
  }

  /* ---------------------------------------------------------------- 四策略明细 */
  function renderLegs() {
    const d = S.d, sc = SC(), c = cap();
    $('#leg-cards').innerHTML = LEGS.map(k => {
      const L = d.legs[k], p = L.perf;
      return '<div class="scard ' + (k === S.leg ? 'on' : '') + '" data-k="' + k + '" style="border-left-color:' + COLOR[k] + '">' +
        '<div class="t"><b style="color:' + COLOR[k] + '">' + esc(L.name) + '</b><span class="w">' + pct(L.weight, 0) + ' 资金</span></div>' +
        '<div class="big" style="color:' + COLOR[k] + '">' + spct(p.annual) + '</div>' +
        '<div class="row"><span>波动 ' + pct(p.vol) + '</span><span>回撤 ' + pct(p.mdd) + '</span></div>' +
        '<div class="row"><span>Calmar <b>' + num(p.calmar) + '</b></span><span>Sharpe <b>' + num(p.sharpe) + '</b></span></div>' +
        '<div class="row"><span>保证金率 <b>' + pct(L.margin_rate, 0) + '</b></span><span>月胜率 <b>' + pct(p.month_win, 0) + '</b></span></div>' +
        '<div class="sk" data-k="' + k + '"></div></div>';
    }).join('');
    $$('#leg-cards .scard').forEach(el => el.onclick = () => { S.leg = el.dataset.k; renderLegs(); });
    $$('#leg-cards .sk').forEach(el => CH.spark(el, { values: d.legs[el.dataset.k].nav, color: COLOR[el.dataset.k], height: 34 }));

    const rows = LEGS.map(k => {
      const L = d.legs[k], p = L.perf;
      const expo = sc.e[k] || 0, notional = expo * c, mg = expo * L.margin_rate * c;
      const annMoney = (sc.contrib[k] || 0) * c;      return '<tr><td><span style="color:' + COLOR[k] + '">■</span> ' + esc(L.name) + '</td>' +
        '<td>' + pct(expo, 0) + '</td><td>' + money(notional) + '</td><td>' + money(mg) + '</td>' +
        '<td class="' + cls(p.annual) + '">' + spct(p.annual) + '</td><td>' + pct(p.vol) + '</td>' +
        '<td class="' + cls(p.mdd) + '">' + pct(p.mdd) + '</td><td>' + num(p.calmar) + '</td><td>' + num(p.sharpe) + '</td>' +
        '<td class="' + cls(p.worst_month) + '">' + spct(p.worst_month) + '</td><td>' + pct(p.month_win, 0) + '</td>' +
        '<td class="' + cls(annMoney) + '">' + money(annMoney) + '</td><td>' + pct(sc.risk[k] || 0, 1) + '</td>' +
        '<td>' + num(mg > 0 ? annMoney / mg : 0) + '×</td></tr>';
    }).join('');
    const tp = perf(sc);
    $('#leg-table').innerHTML = '<table class="tbl"><thead><tr><th>策略</th><th>敞口</th><th>名义投入</th><th>占用保证金</th>' +
      '<th>年化</th><th>波动</th><th>最大回撤</th><th>Calmar</th><th>Sharpe</th><th>最差月</th><th>月胜率</th>' +
      '<th>年化贡献</th><th>风险贡献</th><th>收益/保证金</th></tr></thead><tbody>' + rows +
      '<tr class="tot"><td>组合（' + esc(sc.name) + '）</td><td>' + num(sc.expo) + '×</td><td>' + money(sc.expo * c) + '</td>' +
      '<td>' + money(sc.margin * c) + '</td><td class="' + cls(tp.annual) + '">' + spct(tp.annual) + '</td>' +
      '<td>' + pct(tp.vol) + '</td><td class="' + cls(tp.mdd) + '">' + pct(tp.mdd) + '</td><td>' + num(tp.calmar) + '</td>' +
      '<td>' + num(tp.sharpe) + '</td><td class="' + cls(tp.worst_month) + '">' + spct(tp.worst_month) + '</td>' +
      '<td>' + pct(tp.month_win, 0) + '</td><td class="' + cls(tp.annual * c) + '">' + money(tp.annual * c) + '</td>' +
      '<td>100.0%</td><td>' + num(tp.annual * c / (sc.margin * c || 1)) + '×</td></tr></tbody></table>';
    $('#leg-note').textContent = '金额按「' + sc.name + '」× ' + MLABEL[c] + ' 折算；敞口>100% 表示该腿用了杠杆/资金复用（cs 的 114% 是「全额股票 + IM 保证金」）。';

    const L = d.legs[S.leg], p = L.perf;
    $('#leg-pick-name').textContent = L.name + '（' + L.full + '）';
    CH.line($('#c-leg-nav'), {
      labels: d.dates, height: $('#c-leg-nav').clientHeight || 300, area: true,
      series: [{ name: L.name, values: L.nav, color: COLOR[S.leg], width: 2 }], yFmt: v => v.toFixed(0)
    });
    CH.line($('#c-leg-dd'), {
      labels: d.dates, height: $('#c-leg-dd').clientHeight || 180,
      series: [{ name: '回撤', values: L.dd.map(v => v * 100), color: '#2ecc9a', width: 1.3, fill: true }],
      yFmt: v => v.toFixed(1) + '%'
    });

    // 月度热力图
    const years = Object.keys(L.monthly).map(k => k.slice(0, 4)).filter((v, i, a) => a.indexOf(v) === i).sort();
    const rowsH = years.map(y => ({ label: y }));
    const vals = years.map(y => {
      const arr = [];
      for (let m = 1; m <= 12; m++) {
        const key = y + '-' + String(m).padStart(2, '0');
        arr.push(L.monthly[key] === undefined ? null : L.monthly[key]);
      }
      return arr;
    });
    heatPN($('#leg-heat'), rowsH, Array.from({ length: 12 }, (_, i) => ({ label: String(i + 1) + '月' })), vals,
      { labelW: 44, fmt: v => spct(v, 1) });

    const yy = Object.keys(L.yearly).sort();
    CH.grouped($('#c-leg-year'), {
      labels: yy, height: $('#c-leg-year').clientHeight || 240, fmt: v => pct(v, 1),
      series: [{ name: L.name, values: yy.map(y => L.yearly[y]), color: COLOR[S.leg] }]
    });

    const top = Object.keys(L.perf).length && LEGS.filter(k => k !== S.leg)
      .map(k => ({ k: k, r: d.corr.matrix[LEGS.indexOf(S.leg)][LEGS.indexOf(k)] }))
      .sort((a, b) => Math.abs(b.r) - Math.abs(a.r))[0];
    const hd = d.hedge.per_leg.find(x => x.key === S.leg);
    $('#leg-desc').innerHTML = [
      '年化 ' + spct(p.annual) + '、波动 ' + pct(p.vol) + '、单位风险收益（Sharpe）' + num(p.sharpe) + '；最大回撤 ' + pct(p.mdd) + ' 出现在一次连续下跌里。',
      '最好月 ' + spct(p.best_month) + '，最差月 ' + spct(p.worst_month) + '；赚钱的月份占 ' + pct(p.month_win, 0) + '。',
      '与它关系最近的腿是「' + d.corr.label[top.k] + '」，相关系数 ' + (top.r >= 0 ? '+' : '') + top.r.toFixed(2) + '。',
      '保证金率 ' + pct(L.margin_rate, 0) + '：每 1 元名义投入要压 ' + pct(L.margin_rate, 0) + ' 的保证金，' +
      '年化收益 / 保证金 = ' + num(p.annual / L.margin_rate) + '×。',
      '组合下跌的日子里，这条腿有 ' + pct(hd.pct_up_when_port_down, 0) + ' 的天数还是赚钱的（平均贡献 ' + spct(hd.avg_contrib_when_port_down, 3) + '/天）。'
    ].map(t => '<li>' + esc(t) + '</li>').join('');
  }

  /* ---------------------------------------------------------------- 对冲关系 */
  function renderHedge() {
    const d = S.d, h = d.hedge, r = h.ratio;
    $('#hd-kpr').innerHTML = [
      ['kcard', '四条腿加权波动和', pct(r.wsum_vol), '各自单独持有的风险相加', ''],
      ['kcard acc', '组合实际波动', pct(r.port_vol), '相关一低，波动自己就掉下来', ''],
      ['kcard ok', '分散化倍数', num(r.ratio) + '×', '加权波动和 ÷ 组合波动', ''],
      ['kcard warn', '组合最大回撤', pct(r.port_mdd), '不相关的代价被摊薄', ''],
      ['kcard bad', '最差单腿回撤', pct(r.worst_leg_mdd), '趋势腿单独走会跌这么多', ''],
      ['kcard pur', '负相关腿对', String(h.pairs.filter(x => x.corr < -0.1).length) + ' / ' + h.pairs.length,
        '套利 ↔ 估值对冲 ' + d.corr.matrix[2][3].toFixed(2), '']
    ].map(x => '<div class="' + x[0] + '"><label>' + x[1] + '</label><b>' + x[2] + '</b><s>' + x[3] + '</s></div>').join('');

    const names = d.corr.names, label = d.corr.label;
    heatPN($('#hd-corr'), names.map(k => ({ label: label[k] })), names.map(k => ({ label: label[k] })),
      d.corr.matrix, { maxAbs: 1, labelW: 96, fmt: v => (v >= 0 ? '+' : '') + v.toFixed(3) });

    $('#hd-insight').innerHTML = h.insight.map(t => '<li>' + esc(t) + '</li>').join('') +
      h.per_leg.map(x => '<li>' + esc(x.name) + ' 在组合下跌日里 ' + pct(x.pct_up_when_port_down, 0) +
        ' 的天数收正，与组合相关 ' + x.corr_with_port.toFixed(2) + '。</li>').join('');

    // 滚动相关
    const sel = $('#hd-roll-sel');
    sel.innerHTML = d.rolling.pairs.map(p => '<button data-k="' + p.key + '" class="' + (p.key === S.roll ? 'on' : '') + '">' +
      esc(p.name) + '</button>').join('');
    $$('button', sel).forEach(b => b.onclick = () => { S.roll = b.dataset.k; renderHedge(); });
    // 滚动相关：只画选中的腿对（其它腿对在按钮上切换）
    const cur = d.rolling.pairs.find(p => p.key === S.roll) || d.rolling.pairs[0];
    const series = [{
      name: cur.name, values: cur.values.map(v => v === null ? null : v * 100),
      color: '#4dd6e8', width: 2
    }];
    CH.line($('#c-hd-roll'), {
      labels: d.rolling.labels, height: $('#c-hd-roll').clientHeight || 300, series: series, zero: true,
      yFmt: v => (v / 100).toFixed(2)
    });

    $('#hd-pairs').innerHTML = '<table class="tbl"><thead><tr><th>腿对</th><th>相关</th><th>同日同向</th><th>同月同向</th><th>判断</th></tr></thead><tbody>' +
      h.pairs.map(p => {
        const verdict = p.corr <= -0.15 ? '<span class="tag ok">天然对冲</span>'
          : (Math.abs(p.corr) < 0.05 ? '<span class="tag">互相独立</span>' : '<span class="tag bad">有点同向</span>');
        return '<tr><td>' + esc(p.name) + '</td><td class="' + cls(p.corr) + '">' + (p.corr >= 0 ? '+' : '') + p.corr.toFixed(3) + '</td>' +
          '<td>' + pct(p.same_day, 0) + '</td><td>' + pct(p.same_month, 0) + '</td><td>' + verdict + '</td></tr>';
      }).join('') + '</tbody></table>';

    $('#hd-eps').innerHTML = '<table class="tbl"><thead><tr><th>区间</th><th>天数</th><th>组合</th>' +
      LEGS.map(k => '<th style="color:' + COLOR[k] + '">' + esc(label[k]) + '</th>').join('') +
      '<th>救场</th></tr></thead><tbody>' +
      h.episodes.map(e => '<tr><td class="mono">' + e.start + ' → ' + e.end + '</td><td>' + e.days + '</td>' +
        '<td class="' + cls(e.port) + '">' + spct(e.port) + '</td>' +
        LEGS.map(k => '<td class="' + cls(e.legs[k]) + '">' + spct(e.legs[k], 1) + '</td>').join('') +
        '<td>' + (e.best_ret > 0 ? '<span class="tag ok">' + esc(label[e.best]) + ' ' + spct(e.best_ret, 1) + '</span>' : '<span class="tag bad">全线亏</span>') + '</td></tr>').join('') +
      '</tbody></table>';

    $('#hd-worst').innerHTML = '<table class="tbl"><thead><tr><th>日期</th><th>组合</th>' +
      LEGS.map(k => '<th style="color:' + COLOR[k] + '">' + esc(label[k]) + '</th>').join('') + '</tr></thead><tbody>' +
      h.worst_days.map(x => '<tr><td class="mono">' + x.date + '</td><td class="' + cls(x.port) + '">' + spct(x.port) + '</td>' +
        LEGS.map(k => '<td class="' + cls(x.legs[k]) + '">' + spct(x.legs[k], 3) + '</td>').join('') + '</tr>').join('') +
      '</tbody></table>';
  }

  /* ---------------------------------------------------------------- 收益分解 */
  function renderPnl() {
    const d = S.d, sc = SC(), c = cap(), se = seriesOf(sc, S.cash);
    const n = d.dates.length;
    // 累计贡献
    const cum = LEGS.map(k => {
      const ret = d.legs[k].ret, e = sc.e[k] || 0;
      let s = 0;
      const arr = new Array(n);
      for (let i = 0; i < n; i++) { s += e * ret[i] * c; arr[i] = s; }
      return { name: d.legs[k].name, values: arr, color: COLOR[k], width: 1.8 };
    });
    CH.line($('#c-pnl-cum'), {
      labels: d.dates, height: $('#c-pnl-cum').clientHeight || 300, zero: true,
      series: cum.concat([{ name: '组合累计', values: se.nav.map(v => (v - 100) / 100 * c), color: '#e8eef6', width: 2, dash: '4 3' }]),
      yFmt: v => money(v)
    });
    legendAfter($('#c-pnl-cum'), LEGS.map(k => ({ name: d.legs[k].name, color: COLOR[k] }))
      .concat([{ name: '组合累计', color: '#e8eef6' }]));

    CH.donut($('#c-pnl-donut'), {
      size: 190, width: 16, center: MLABEL[c],
      parts: donutParts(sc, c, S.cash)
    });
    const tot = LEGS.reduce((a, k) => a + Math.max(0, sc.contrib[k] || 0), 0) + (S.cash ? Math.max(0, sc.cash || 0) : 0) || 1;
    $('#pnl-donut-note').textContent = LEGS.map(k => d.legs[k].name + ' ' +
      Math.round(Math.max(0, sc.contrib[k] || 0) / tot * 100) + '%').join(' · ') +
      (S.cash ? ' · 闲置现金 ' + Math.round((sc.cash || 0) / tot * 100) + '%' : '') +
      '（年化合计 ' + money((perf(sc).annual) * c) + '）';

    // 近 24 个月
    const keys = Object.keys(se.monthly).sort().slice(-24);
    CH.grouped($('#c-pnl-month'), {
      labels: keys.map(k => k.slice(2).replace('-', '/')), height: $('#c-pnl-month').clientHeight || 300,
      fmt: v => money(v),
      series: LEGS.map(k => ({
        name: d.legs[k].name, color: COLOR[k],
        values: keys.map(m => (sc.e[k] || 0) * (d.legs[k].monthly[m] === undefined ? 0 : d.legs[k].monthly[m]) * c)
      }))
    });

    // 性价比
    CH.bars($('#c-pnl-eff'), {
      rowH: 30, labelW: 84, valW: 60, fmt: v => num(v, 2) + '×',
      items: LEGS.map(k => ({ label: d.legs[k].name, value: d.legs[k].perf.annual / (d.legs[k].perf.vol || 1), color: COLOR[k] }))
    });

    // 年度表
    const years = Object.keys(sc.yearly).sort();
    $('#pnl-year').innerHTML = '<table class="tbl"><thead><tr><th>年份</th>' +
      LEGS.map(k => '<th style="color:' + COLOR[k] + '">' + esc(d.legs[k].name) + '</th>').join('') +
      '<th>组合</th></tr></thead><tbody>' +
      years.map(y => '<tr><td>' + y + '</td>' + LEGS.map(k => {
        const v = d.legs[k].yearly[y] === undefined ? 0 : d.legs[k].yearly[y];
        const m = (sc.e[k] || 0) * v * c;
        return '<td class="' + cls(m) + '">' + money(m) + '</td>';
      }).join('') + '<td class="' + cls(sc.yearly[y]) + '"><b>' + spct(sc.yearly[y]) + '</b><br><small class="mut">' + money(sc.yearly[y] * c) + '</small></td></tr>').join('') +
      '</tbody></table>';

    // 组合月度热力图
    const yys = Object.keys(se.monthly).map(k => k.slice(0, 4)).filter((v, i, a) => a.indexOf(v) === i).sort();
    heatPN($('#pnl-heat'),
      yys.map(y => ({ label: y })),
      Array.from({ length: 12 }, (_, i) => ({ label: String(i + 1) + '月' })),
      yys.map(y => Array.from({ length: 12 }, (_, i) => {
        const k = y + '-' + String(i + 1).padStart(2, '0');
        return se.monthly[k] === undefined ? null : se.monthly[k];
      })), { labelW: 44, fmt: v => spct(v, 1) });
  }

  /* ---------------------------------------------------------------- 资金与情景 */
  function renderCapital() {
    renderSegs();
    const d = S.d, sc = SC(), c = cap(), p = perf(sc);
    const rows = LEGS.map(k => {
      const L = d.legs[k], e = sc.e[k] || 0;
      const notional = e * c, mg = e * L.margin_rate * c;
      const ann = (sc.contrib[k] || 0) * c;
      const worst = (L.perf.worst_month || 0) * e * c;
      return '<tr><td><span style="color:' + COLOR[k] + '">■</span> ' + esc(L.name) + '</td>' +
        '<td>' + pct(e, 1) + '</td><td>' + money(notional) + '</td><td>' + money(mg) + '</td>' +
        '<td class="' + cls(ann) + '">' + money(ann) + '</td>' +
        '<td>' + pct(ann / (sc.margin * c || 1), 1) + '</td>' +
        '<td>' + pct(sc.risk[k] || 0, 1) + '</td>' +
        '<td class="' + cls(worst) + '">' + money(worst) + '</td>' +
        '<td>' + num(mg > 0 ? ann / mg : 0) + '×</td></tr>';
    }).join('');
    $('#cap-table').innerHTML = '<table class="tbl"><thead><tr><th>策略</th><th>资金份额</th><th>名义投入</th>' +
      '<th>占用保证金</th><th>一年赚多少</th><th>占总收益</th><th>承担风险</th><th>最差单月</th><th>收益/保证金</th></tr></thead><tbody>' +
      rows + '<tr class="tot"><td>合计（' + esc(sc.name) + '）</td><td>' + num(sc.expo) + '×</td><td>' + money(sc.expo * c) + '</td>' +
      '<td>' + money(sc.margin * c) + '</td><td class="' + cls(p.annual * c) + '">' + money(p.annual * c) + '</td>' +
      '<td>100%</td><td>100%</td><td class="' + cls(p.worst_month * c) + '">' + money(p.worst_month * c) + '</td>' +
      '<td>' + num(p.annual / (sc.margin || 1)) + '×</td></tr></tbody></table>';

    CH.gauge($('#c-cap-gauge'), {
      value: sc.margin, min: 0, max: 1, height: 150,
      bands: [{ from: 0, to: 0.6, color: 'rgba(61,220,151,.20)' },
              { from: 0.6, to: 0.85, color: 'rgba(255,180,84,.20)' },
              { from: 0.85, to: 1, color: 'rgba(255,107,107,.20)' }],
      label: '保证金占用（绿<60% 橙<85% 红≥85%）', fmt: v => pct(v, 0),
      valueColor: sc.margin > 0.9 ? '#ff6b6b' : (sc.margin > 0.7 ? '#ffb454' : '#3ddc97')
    });
    $('#cap-mini').innerHTML = '<table class="tbl"><tbody>' +
      '<tr><td>总资金</td><td>' + money(c) + '</td></tr>' +
      '<tr><td>占用保证金</td><td>' + money(sc.margin * c) + '</td></tr>' +
      '<tr><td>闲置（吃 1.5% 现金）</td><td>' + money(Math.max(0, 1 - sc.margin) * c) + '</td></tr>' +
      '<tr><td>名义敞口合计</td><td>' + num(sc.expo) + '× 资金</td></tr>' +
      '<tr><td>年化收益</td><td class="' + cls(p.annual) + '">' + spct(p.annual) + ' / ' + money(p.annual * c) + '</td></tr>' +
      '<tr><td>最大回撤</td><td class="' + cls(p.mdd) + '">' + pct(p.mdd) + ' / ' + money(p.mdd * c) + '</td></tr>' +
      '<tr><td>Calmar</td><td>' + num(p.calmar) + '</td></tr></tbody></table>';

    $('#cap-compare').innerHTML = '<table class="tbl"><thead><tr><th>情景</th><th>年化</th><th>波动</th><th>回撤</th>' +
      '<th>Calmar</th><th>占用</th><th>一年赚</th><th>最差回撤金额</th></tr></thead><tbody>' +
      d.scenarios.map(s => {
        const q = S.cash ? s.perf : s.perf_no_cash;
        return '<tr' + (s.key === S.scen ? ' style="background:#182437"' : '') + '><td>' + esc(s.name) + '</td>' +
          '<td class="' + cls(q.annual) + '">' + spct(q.annual) + '</td><td>' + pct(q.vol) + '</td>' +
          '<td class="' + cls(q.mdd) + '">' + pct(q.mdd) + '</td><td>' + num(q.calmar) + '</td>' +
          '<td>' + pct(s.margin, 0) + '</td><td class="' + cls(q.annual) + '">' + money(q.annual * c) + '</td>' +
          '<td class="neg">' + money(q.mdd * c) + '</td></tr>';
      }).join('') + '</tbody></table>';

    CH.line($('#c-cap-nav'), {
      labels: d.dates, height: $('#c-cap-nav').clientHeight || 300,
      series: d.scenarios.map(s => ({
        name: s.name, values: seriesOf(s, S.cash).nav,
        color: s.key === S.scen ? '#4dd6e8' : '#' + ({ bal: '58a6ff', full: '3ddc97', min: 'b48ef7', max: 'ffb454' }[s.key] || '8496ad'),
        width: s.key === S.scen ? 2.4 : 1.3
      })), yFmt: v => v.toFixed(0)
    });
    legendAfter($('#c-cap-nav'), d.scenarios.map(s => ({
      name: s.name, color: s.key === S.scen ? '#4dd6e8' : '#' + ({ bal: '58a6ff', full: '3ddc97', min: 'b48ef7', max: 'ffb454' }[s.key] || '8496ad')
    })));

    renderCtpCapital();
    $('#cap-notes').innerHTML = d.notes.map(t => '· ' + esc(t)).join('<br>') +
      '<br>· 当前口径：' + (S.cash ? '含闲置保证金 1.5% 现金收益' : '只算策略收益，不计现金') + '；总资金 ' + MLABEL[c] + '。';
  }

  /* ---------------------------------------------------------------- 内嵌帧 */
  function ensureFrame(id) {
    const f = document.getElementById(id);
    if (!f) return;
    if (!f.getAttribute('src')) f.src = f.dataset.src;
  }

  function frameRefresh(id) {
    const f = document.getElementById(id);
    if (!f) return;
    if (!f.getAttribute('src')) f.src = f.dataset.src;
    else f.contentWindow.location.reload();
  }

  /* ---------------------------------------------------------------- 调度 */
  const RENDER = { overview: renderOverview, legs: renderLegs, hedge: renderHedge, pnl: renderPnl, capital: renderCapital };
  const FRAME = { live: 'fr-v1', v2: 'fr-v2' };
  const TABS = Object.keys(RENDER).concat(Object.keys(FRAME));

  function renderTab(tab) {
    S.tab = tab;
    $$('.tab').forEach(b => b.classList.toggle('on', b.dataset.tab === tab));
    $$('.pane').forEach(p => p.classList.toggle('on', p.id === 'p-' + tab));
    try {
      renderHeader();
      if (FRAME[tab]) ensureFrame(FRAME[tab]);
      if (RENDER[tab]) RENDER[tab]();
    } catch (e) {
      console.error(e);
      const pane = $('#p-' + tab);
      if (pane) pane.insertAdjacentHTML('afterbegin',
        '<div class="card" style="border-color:#7a2b2b"><h3>渲染出错</h3><p class="note">' + esc(String(e && e.message || e)) + '</p></div>');
    }
    if (history.replaceState) history.replaceState(null, '', '#' + tab);
  }

  async function refreshCtp() {
    const btn = document.querySelector('#ctp-refresh');
    if (!btn) return;
    const old = btn.textContent;
    btn.disabled = true;
    btn.textContent = '刷新中…';
    try {
      const r = await fetch('/api/action', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ name: 'ctp.live' }),
      });
      const d = await r.json();
      const jid = d && d.job;
      if (jid) {
        for (let i = 0; i < 40; i++) {
          await new Promise(s => setTimeout(s, 400));
          const j = await (await fetch('/api/jobs/' + jid, { cache: 'no-store' })).json();
          if (j && j.status && j.status !== 'running') break;
        }
      }
      const n = await (await fetch('/api/v3/overview', { cache: 'no-store' })).json();
      if (n && n.ok) {
        S.d = n;
        Object.keys(_cache).forEach(k => delete _cache[k]);
        renderTab(S.tab);
      }
      btn.textContent = '已刷新 ' + new Date().toLocaleTimeString();
    } catch (e) {
      btn.textContent = '刷新失败';
    } finally {
      setTimeout(() => { btn.disabled = false; btn.textContent = old; }, 1600);
    }
  }

  function boot() {
    fetch('/api/v3/overview', { cache: 'no-store' })
      .then(r => r.json())
      .then(d => {
        if (!d || !d.ok) throw new Error((d && d.error) || '数据接口返回异常');
        S.d = d;
        const hash = (location.hash || '').replace('#', '');
        const first = TABS.indexOf(hash) >= 0 ? hash : 'overview';
        renderTab(first);
        setInterval(() => {
          fetch('/api/v3/overview', { cache: 'no-store' }).then(r => r.json()).then(n => {
            if (n && n.ok) { S.d = n; Object.keys(_cache).forEach(k => delete _cache[k]); renderTab(S.tab); }
          }).catch(() => {});
        }, 5 * 60 * 1000);
      })
      .catch(e => {
        document.querySelector('main').innerHTML =
          '<div class="card" style="border-color:#7a2b2b"><h3>没读到数据</h3><p class="note">' +
          esc(String(e && e.message || e)) + '<br>先跑一次 <b>python -m portfolio.combine4</b> 生成 portfolio/out/legs4.parquet。</p></div>';
      });

    $$('.tab').forEach(b => b.onclick = () => renderTab(b.dataset.tab));
    const rb = document.querySelector('#ctp-refresh');
    if (rb) rb.onclick = refreshCtp;
    $$('.btn[data-frame]').forEach(b => b.onclick = () => frameRefresh(b.dataset.frame));
    let rt = null;
    window.addEventListener('resize', () => { clearTimeout(rt); rt = setTimeout(() => { if (S.d) renderTab(S.tab); }, 220); });
  }

  document.addEventListener('DOMContentLoaded', boot);
})();
