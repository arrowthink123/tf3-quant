/* tf3 V2 看板（纯展示，没有任何操作按钮） */
(function () {
  const $ = id => document.getElementById(id);
  const C = {
    blue: '#58a6ff', green: '#3ddc97', red: '#ff6b6b', amber: '#ffb454',
    purple: '#b48ef7', cyan: '#4dd6e8', gray: '#8496ad', dim: '#5d708b'
  };
  const PALETTE = [C.blue, C.green, C.cyan, C.purple, C.amber, C.red, '#7ee787', '#f778ba'];
  const S = { snap: null, ts: [], tf: null, flow: null, trend: null, tab: 'overview' };

  const esc = CH.esc;
  const fmt = CH.fmt;
  const money = CH.money;
  const pct = CH.pct;

  function dur(sec) {
    if (sec === null || sec === undefined) return '-';
    sec = Math.abs(sec);
    if (sec < 90) return Math.round(sec) + ' 秒';
    if (sec < 5400) return (sec / 60).toFixed(1) + ' 分钟';
    if (sec < 172800) return (sec / 3600).toFixed(1) + ' 小时';
    return (sec / 86400).toFixed(1) + ' 天';
  }
  const cls = v => (v > 0 ? 'up' : v < 0 ? 'down' : 'flat');
  const segName = s => ({
    closed: '收盘', trading: '交易中', lunch: '午休', pre: '盘前',
    night: '夜盘', weekend: '周末'
  })[s] || s || '-';
  const statusTag = s => {
    const m = { ok: 'ok', fail: 'bad', skip: '', rejected: 'bad', filled: 'ok' };
    return '<span class="tag ' + (m[s] || '') + '">' + esc(s) + '</span>';
  };

  async function get(url) {
    const r = await fetch(url);
    if (!r.ok) throw new Error(url + ' ' + r.status);
    return r.json();
  }

  /* ------------------------------------------------------------ 顶层 */
  function renderTop() {
    const snap = S.snap; if (!snap) return;
    const meta = snap.meta || {}, data = snap.data || {}, trade = snap.trade || {};
    const gate = snap.gate || {}, alerts = snap.alerts || [];
    const coll = data.collector || {};
    const fresh = data.latest_age;
    const freshCls = fresh === null || fresh === undefined ? '' :
      fresh <= 600 ? 'ok' : fresh <= 2400 ? 'warn' : 'bad';

    const chips = [
      '<span class="chip">' + esc(segName(meta.segment)) + '</span>',
      '<span class="chip ' + (coll.running ? 'ok' : 'bad') + '">采集' + (coll.running ? '运行中' : '未运行') +
        (coll.n ? ' · ' + coll.n + ' PID' : '') + '</span>',
      '<span class="chip ' + freshCls + '">行情滞后 ' + (fresh === null ? '-' : dur(fresh)) + '</span>',
      '<span class="chip ' + (gate.block_open ? 'bad' : 'ok') + '">闸门' + (gate.block_open ? '停开仓' : '正常') + '</span>',
      '<span class="chip">scale ' + (gate.scale === undefined ? '-' : gate.scale) + '</span>',
      '<span class="chip ' + (trade.halted ? 'bad' : '') + '">' + (trade.halted ? '已熔断' : '未熔断') + '</span>',
      '<span class="chip ' + (alerts.length ? 'warn' : '') + '">告警 ' + alerts.length + '</span>'
    ];
    $('chips').innerHTML = chips.join('');

    const eq = trade.equity, dp = trade.day_pct;
    const pos = Object.keys(trade.positions || {}).length;
    const nf = (trade.fills || []).length;
    $('kpis').innerHTML =
      '<div class="kpi"><label>权益</label><b>' + (eq ? (eq / 1e4).toFixed(1) + ' 万' : '-') + '</b></div>' +
      '<div class="kpi"><label>当日</label><b class="' + cls(dp) + '">' + (dp === undefined ? '-' : (dp * 100).toFixed(2) + '%') + '</b></div>' +
      '<div class="kpi"><label>持仓</label><b>' + pos + '</b></div>' +
      '<div class="kpi"><label>成交</label><b>' + nf + '</b></div>';
    $('dot').className = 'dot ' + (coll.running ? 'live' : '');
  }

  /* ------------------------------------------------------------ 总览 */
  function renderOverview() {
    const snap = S.snap, trade = snap.trade || {}, data = snap.data || {};
    const pts = S.ts || [];
    const eq = trade.equity || 0;
    const dayAbs = eq * (trade.day_pct || 0);
    $('ov-kpis').innerHTML = [
      k4('权益', (eq / 1e4).toFixed(1) + ' 万', '起始 1,000 万'),
      k4('当日盈亏', (dayAbs >= 0 ? '+' : '') + fmt(dayAbs, 0) + ' 元', pct(trade.day_pct, 2), cls(dayAbs)),
      k4('持仓浮盈', fmt(trade.position_profit || 0, 0) + ' 元', '逐腿 mark 计算', cls(trade.position_profit)),
      k4('手续费', fmt(trade.fees || 0, 0) + ' 元', (trade.fills || []).length + ' 笔成交')
    ].join('');

    const labels = pts.map(p => (p.ts || '').slice(11, 19));
    const eqs = pts.map(p => p.equity);
    if (pts.length >= 2) {
      CH.line($('c-equity'), {
        labels: labels,
        series: [
          { name: '权益', color: C.blue, values: eqs }
        ],
        height: 240, area: true, zero: false,
        yFmt: v => (v / 1e4).toFixed(1) + '万',
        tipFmt: v => (v / 1e4).toFixed(2) + ' 万'
      });
    } else {
      $('c-equity').innerHTML = '<div class="hint">面板刚启动，10 秒后会开始积累权益曲线</div>';
    }

    // 持仓结构
    const pos = positions();
    if (pos.length) {
      const byProd = {};
      pos.forEach(p => { byProd[p.prod || p.inst] = (byProd[p.prod || p.inst] || 0) + p.notional; });
      const parts = Object.entries(byProd).sort((a, b) => b[1] - a[1]).map(([k, v], i) => ({
        label: k, value: v, color: PALETTE[i % PALETTE.length]
      }));
      CH.donut($('c-pos-donut'), { parts: parts, center: pos.length + ' 腿', size: 150 });
      $('pos-mini').innerHTML = pos.slice(0, 5).map(p =>
        '<div class="row"><span class="dim">' + esc(p.inst) + ' ' + (p.qty > 0 ? '多' : '空') + Math.abs(p.qty) + '</span>' +
        '<span class="' + cls(p.pnl) + '">' + fmt(p.pnl, 0) + '</span></div>').join('');
    } else {
      $('c-pos-donut').innerHTML = '<div class="hint">当前无持仓</div>';
      $('pos-mini').innerHTML = '';
    }

    // 实时节奏
    const flow = S.flow;
    if (flow && flow.ok && flow.minutes.length > 1) {
      const n = Math.min(60, flow.minutes.length);
      CH.line($('c-tick-live'), {
        labels: flow.minutes.slice(-n),
        series: [{ name: 'tick/分钟', color: C.cyan, values: flow.totals.slice(-n) }],
        height: 200, area: true, zero: true
      });
    } else {
      $('c-tick-live').innerHTML = '<div class="hint">今天还没有采集数据</div>';
    }

    // 事件
    const evs = (trade.events || []).slice(-8).reverse();
    $('ov-events').innerHTML = evs.length ? evs.map(e =>
      '<div class="it"><time>' + esc((e.ts || '').slice(11, 19)) + '</time><span>' +
      esc(eventText(e)) + '</span></div>').join('') : '<div class="hint">暂无事件</div>';

    // 闸门
    const g = snap.gate || {};
    $('ov-gate').innerHTML =
      '<div class="mini">' +
      '<div class="row"><span class="dim">决策</span><b class="' + (g.block_open ? 'down' : 'up') + '">' +
        (g.block_open ? '停止开新仓' : '允许开仓') + '</b></div>' +
      '<div class="row"><span class="dim">缩放 scale</span><b>' + (g.scale === undefined ? '-' : g.scale) + '</b></div>' +
      '<div class="row"><span class="dim">驱动品种</span><b>' + esc(g.driver || '-') + '</b></div>' +
      '<div class="row"><span class="dim">理由</span><span>' + esc(g.reason || '-') + '</span></div>' +
      '<div class="row"><span class="dim">derisk</span><b>' + (g.derisk ? '是' : '否') + '</b></div>' +
      '</div>';

    // 策略篮子摘要
    const st = snap.strategy || {};
    const gs = st.groups || [];
    $('ov-basket').innerHTML =
      '<div class="mini">' +
      '<div class="row"><span class="dim">组 / 腿</span><b>' + gs.length + ' / ' + (st.stats || {}).legs + '</b></div>' +
      '<div class="row"><span class="dim">最坏亏损</span><b>' + money((st.stats || {}).worst_loss) + '</b></div>' +
      '<div class="row"><span class="dim">预估保证金</span><b>' + money((st.stats || {}).est_margin) + '</b></div>' +
      '<div class="row"><span class="dim">被拒组</span><b>' + ((st.dropped || []).length) + '</b></div>' +
      '<div class="row"><span class="dim">信号 asof</span><b>' + esc(st.signal_date || '-') + '</b></div>' +
      '</div>';

    // 告警
    const al = snap.alerts || [];
    $('ov-alerts').innerHTML = al.length ? al.slice(0, 8).map(a =>
      '<div class="it"><time>' + esc((a.ts || '').slice(11, 19)) + '</time><span>' + esc(a.msg || a.rule || '') +
      '</span></div>').join('') : '<div class="hint">无告警</div>';
  }

  function eventText(e) {
    const k = e.kind || e.type || '';
    const side = e.direction === 'sell' ? '卖' : e.direction === 'buy' ? '买' : '';
    const map = {
      orders: '载入报单 ' + (e.file || '') + ' · ' + (e.groups || 0) + ' 组',
      risk_ok: '风控通过 ' + (e.gid || ''),
      risk_drop: '风控拒单 ' + (e.gid || ''),
      gate: '闸门更新 block=' + (e.block === undefined ? '-' : e.block),
      gate_block: '闸门拦截 ' + (e.reason || ''),
      group_start: '开始执行 ' + (e.gid || '') + (e.aon ? ' · all-or-none' : ''),
      group_done: '组完成 ' + (e.gid || '') + ' · ' + (e.status || '') +
        (e.filled !== undefined ? ' ' + e.filled + '/' + e.target : ''),
      order: '报单 ' + (e.inst || '') + ' ' + side + (e.vol ? ' ' + e.vol + ' 手' : '') +
        (e.px ? ' @' + e.px : ''),
      fill: '成交 ' + (e.inst || '') + (e.px ? ' @' + e.px : '') + (e.vol ? ' ×' + e.vol : ''),
      cancel: '撤单 ' + (e.inst || ''),
      eod_flatten: '收盘强平',
      halt: '熔断 ' + (e.reason || ''),
      session_end: '会话结束 · ' + (e.reason || ''),
      session_summary: '会话汇总 · ' + (e.date || '') + ' · 成交 ' + (e.fills || 0) + ' 笔 / 权益 ' +
        (e.equity ? (e.equity / 1e4).toFixed(1) + ' 万' : '-')
    };
    if (map[k]) return map[k];
    const tail = e.gid || e.instrument || e.file || e.reason || '';
    return k + (tail ? ' · ' + tail : '');
  }

  /* ------------------------------------------------------------ 采集 */
  function renderData() {
    const d = S.snap.data || {}, flow = S.flow;
    const coll = d.collector || {};
    $('data-kpis').innerHTML = [
      k4('今日 tick', fmt(d.ticks || 0), (d.instruments || 0) + ' 合约'),
      k4('1 分钟线', fmt((d.per_instrument || {})._bars ? d.per_instrument._bars.bars1m : (d.bars || 0)), '今日写入'),
      k4('近 5 分钟', fmt(d.recent_300s || 0) + ' 条', '均速 ' + (d.tick_rate === undefined ? '-' : d.tick_rate.toFixed(2)) + ' 条/秒'),
      k4('采集进程', (coll.n || 0) + ' 个', coll.running ? '运行中' : '未运行', coll.running ? 'up' : 'down')
    ].join('');

    if (flow && flow.ok) {
      const insts = Object.keys(flow.series).filter(k => !k.startsWith('_')).sort();
      const n = Math.min(60, flow.minutes.length);
      const cols = flow.minutes.slice(-n);
      const values = insts.map(k => flow.series[k].slice(-n));
      CH.heat($('c-heat'), {
        rows: insts, cols: cols, values: values, cellW: 11, cellH: 18, labelW: 104
      });
      const totals = insts.map(k => ({ label: k, value: flow.total_by[k] || 0, color: C.blue }));
      totals.sort((a, b) => b.value - a.value);
      CH.bars($('c-inst-bars'), { items: totals, rowH: 26, labelW: 118, valW: 64 });
      const nm = Math.min(120, flow.minutes.length);
      CH.line($('c-tick-total'), {
        labels: flow.minutes.slice(-nm),
        series: [{ name: '合计 tick/分钟', color: C.cyan, values: flow.totals.slice(-nm) }],
        height: 210, area: true, zero: true
      });
    } else {
      ['c-heat', 'c-inst-bars', 'c-tick-total'].forEach(id => {
        $(id).innerHTML = '<div class="hint">今天还没有采集数据</div>';
      });
    }

    $('data-collector').innerHTML =
      row('运行中', coll.running ? '是' : '否', coll.running ? 'up' : 'down') +
      row('PID', (coll.pids || []).join(', ') || '-') +
      row('最新 tick', esc(d.latest || '-')) +
      row('滞后', dur(d.latest_age)) +
      row('落盘周期', (d.flush_sec || 300) + ' 秒') +
      row('合约数', String(d.instruments || 0));

    const rows = (d.tables || []).map(t => {
      const stale = !t.latest;
      return '<tr><td>' + esc(t.name) + '</td><td class="num">' + fmt(t.rows) + '</td>' +
        '<td>' + esc(t.latest || '-') + '</td><td class="num">' + fmt(t.size_mb, 1) + ' MB</td>' +
        '<td>' + (stale ? '<span class="tag warn">无日期</span>' : '<span class="tag ok">ok</span>') + '</td></tr>';
    }).join('');
    $('data-tables').innerHTML = '<table><thead><tr><th>表</th><th class="num">行数</th><th>最新</th><th class="num">大小</th><th></th></tr></thead><tbody>' + rows + '</tbody></table>';

    const bd = d.bars_days || [];
    $('data-bars').innerHTML = '<table><thead><tr><th>日期</th><th class="num">根数</th><th class="num">合约</th></tr></thead><tbody>' +
      bd.map(b => '<tr><td>' + esc(b.date) + '</td><td class="num">' + fmt(b.bars) + '</td><td class="num">' + (b.contracts || 0) + '</td></tr>').join('') +
      '</tbody></table><div class="hint" style="margin-top:6px">收盘后跑 merge 才会把当天 1m 线并入大表</div>';
  }

  /* ------------------------------------------------------------ 品种 */
  function renderProducts() {
    const p = S.snap.products || {}, st = S.snap.strategy || {};
    const prods = p.products || [], sleeves = p.sleeves || [];
    $('prod-kpis').innerHTML = [
      k4('品种', String(prods.length), '配权后'),
      k4('sleeve', String(p.n_sleeves || sleeves.length), '单品种多策略'),
      k4('卖方信号', String((st.signals || []).length), '今日门控通过'),
      k4('权重和', (prods.reduce((a, b) => a + (b.w || 0), 0)).toFixed(2), 'Top 后归一')
    ].join('');

    CH.bars($('c-prod-w'), {
      items: prods.slice(0, 12).map((x, i) => ({
        label: x.product, value: x.w, color: PALETTE[i % PALETTE.length],
        dim: !x.selected
      })),
      fmt: v => (v * 100).toFixed(1) + '%', labelW: 48
    });

    scatter($('c-prod-scatter'), prods);

    CH.bars($('c-sleeve-w'), {
      items: sleeves.slice(0, 20).map((s, i) => ({
        label: s.sleeve, value: s.w, color: i < 3 ? C.green : C.blue
      })),
      fmt: v => (v * 100).toFixed(1) + '%', labelW: 92, valW: 58, rowH: 22
    });

    const sigs = st.signals || [];
    if (sigs.length) {
      $('prod-signals').innerHTML = '<table><thead><tr><th>品种</th><th>sleeve</th><th class="num">DTE</th>' +
        '<th class="num">IV分位</th><th>腿</th></tr></thead><tbody>' +
        sigs.map(s => '<tr><td><b>' + esc(s.product) + '</b></td><td>' + esc(s.sleeve) + '</td>' +
          '<td class="num">' + esc(String(s.dte)) + '</td><td class="num">' + (s.iv_pct === undefined ? '-' : (s.iv_pct * 100).toFixed(0) + '%') + '</td>' +
          '<td class="mono">' + esc(s.legs) + '</td></tr>').join('') + '</tbody></table>';
    } else {
      $('prod-signals').innerHTML = '<div class="hint">今日没有新信号</div>';
    }

    $('prod-table').innerHTML = '<table><thead><tr><th>品种</th><th class="num">权重</th><th class="num">sleeve</th>' +
      '<th class="num">信号</th><th>状态</th></tr></thead><tbody>' +
      prods.map(x => '<tr><td><b>' + esc(x.product) + '</b></td><td class="num">' + ((x.w || 0) * 100).toFixed(2) + '%</td>' +
        '<td class="num">' + (x.sleeves || 0) + '</td><td class="num">' + (x.signals || 0) + '</td>' +
        '<td>' + (x.selected ? '<span class="tag ok">已配权</span>' : '<span class="tag">仅信号</span>') + '</td></tr>').join('') +
      '</tbody></table>';
  }

  function scatter(el, items) {
    if (!el) return;
    const w = Math.max(260, el.clientWidth || 420), h = 210;
    const pad = { l: 40, r: 14, t: 12, b: 26 };
    if (!items.length) { el.innerHTML = '<div class="hint">没有配权数据</div>'; return; }
    const xs = items.map(i => i.signals || 0), ys = items.map(i => (i.w || 0) * 100);
    const xMax = Math.max(1, Math.max.apply(null, xs)) * 1.15;
    const yMax = Math.max(1, Math.max.apply(null, ys)) * 1.2;
    const X = v => pad.l + v / xMax * (w - pad.l - pad.r);
    const Y = v => h - pad.b - v / yMax * (h - pad.t - pad.b);
    let s = '<svg viewBox="0 0 ' + w + ' ' + h + '" width="100%" height="' + h + '">';
    for (let k = 0; k <= 4; k++) {
      const v = yMax * k / 4, y = Y(v);
      s += '<line x1="' + pad.l + '" x2="' + (w - pad.r) + '" y1="' + y + '" y2="' + y + '" stroke="#1c2738"/>' +
        '<text x="' + (pad.l - 5) + '" y="' + (y + 3) + '" fill="#8496ad" font-size="9" text-anchor="end">' + v.toFixed(1) + '%</text>';
    }
    items.forEach((it, i) => {
      const r = 4 + Math.sqrt(it.sleeves || 1) * 2.2;
      s += '<circle cx="' + X(it.signals || 0) + '" cy="' + Y((it.w || 0) * 100) + '" r="' + r +
        '" fill="' + (it.selected ? C.green : C.blue) + '" opacity=".75"/>' +
        '<text x="' + (X(it.signals || 0) + r + 3) + '" y="' + (Y((it.w || 0) * 100) + 3) +
        '" fill="#c8d5e6" font-size="9">' + esc(it.product) + '</text>';
    });
    s += '<text x="' + (w - pad.r) + '" y="' + (h - 8) + '" fill="#5d708b" font-size="9" text-anchor="end">信号数 →</text>';
    s += '</svg>';
    el.innerHTML = s;
  }

  /* ------------------------------------------------------------ TimesFM */
  function renderTimesfm() {
    const tf = S.tf || {}, tr = S.trend || {};
    const dec = tf.decision || {};
    const age = tf.age_sec;
    $('tf-gate').innerHTML =
      '<h3>TimesFM 波动率闸门 <small>' + (tf.ts ? esc(tf.ts.replace('T', ' ')) + ' · ' + dur(age) + '前' : '') + '</small></h3>' +
      '<div class="grid g-3" style="gap:10px">' +
      '<div class="mini">' +
      row('决策', dec.block_open ? '停止开新仓' : '允许开仓', dec.block_open ? 'down' : 'up') +
      row('derisk', dec.derisk ? '是' : '否') +
      row('scale', String(dec.scale === undefined ? '-' : dec.scale)) +
      row('driver', esc(dec.driver || '-')) +
      '</div>' +
      '<div class="mini">' +
      row('模型', esc(tf.model || '-')) +
      row('预测窗口', (tf.horizon_days || '-') + ' 天') +
      row('盘中模式', tf.intraday ? '是' : '否') +
      row('理由', esc(dec.reason || '-')) +
      '</div>' +
      '<div class="chart" id="tf-scale-gauge"></div>' +
      '</div>';
    CH.gauge($('tf-scale-gauge'), {
      value: dec.scale === undefined ? 0 : dec.scale, min: 0, max: 1.2,
      bands: [{ from: 0, to: 0.5, color: 'rgba(255,107,107,.25)' },
              { from: 0.5, to: 0.85, color: 'rgba(255,180,84,.22)' },
              { from: 0.85, to: 1.2, color: 'rgba(61,220,151,.22)' }],
      valueColor: dec.scale < 0.6 ? C.red : dec.scale < 0.85 ? C.amber : C.green,
      label: '仓位缩放系数', height: 132
    });

    const syms = tf.symbols || [];
    $('tf-symbols').innerHTML = syms.map((s, i) => {
      const ratioCls = s.ratio >= 1.5 ? 'down' : s.ratio >= 1.25 ? 'warn' : 'up';
      return '<div class="card">' +
        '<h3>' + esc(s.symbol) + ' <small>asof ' + esc(s.asof || '-') + '</small></h3>' +
        '<div class="chart" id="tf-g-' + i + '"></div>' +
        '<div class="chart" id="tf-b-' + i + '"></div>' +
        '<div class="mini">' +
        row('ratio（预测/当前）', s.ratio === undefined ? '-' : s.ratio.toFixed(2), ratioCls) +
        row('252日分位', s.pct252 === undefined ? '-' : (s.pct252 * 100).toFixed(0) + '%') +
        row('未来 5 日路径', (s.rv_pred_path || []).map(v => (v * 100).toFixed(2)).join(' → ')) +
        '</div></div>';
    }).join('');

    syms.forEach((s, i) => {
      CH.gauge($('tf-g-' + i), {
        value: s.ratio === undefined ? 0 : s.ratio, min: 0, max: 2,
        bands: [{ from: 0, to: 0.625, color: 'rgba(61,220,151,.20)' },
                { from: 0.625, to: 0.75, color: 'rgba(255,180,84,.20)' },
                { from: 0.75, to: 1, color: 'rgba(255,107,107,.20)' }],
        valueColor: s.ratio >= 1.5 ? C.red : s.ratio >= 1.25 ? C.amber : C.green,
        fmt: v => v.toFixed(2), label: 'ratio（1.25 降仓 / 1.5 停开）', height: 118
      });
      CH.grouped($('tf-b-' + i), {
        labels: ['近 20 日 RV', '预测 5 日均值'],
        series: [
          { name: 'RV', color: C.blue, values: [s.rv_cur20, s.rv_pred_mean] }
        ],
        height: 150, legend: false,
        fmt: v => (v * 100).toFixed(2) + '%'
      });
      const path = s.rv_pred_path || [];
      if (path.length > 1) {
        const div = document.createElement('div');
        div.className = 'chart';
        div.style.marginTop = '6px';
        $('tf-b-' + i).parentNode.insertBefore(div, $('tf-b-' + i).nextSibling);
        CH.line(div, {
          labels: path.map((_, k) => 'D+' + (k + 1)),
          series: [{ name: '预测 RV', color: C.purple, values: path }],
          height: 100, yFmt: v => (v * 100).toFixed(2) + '%'
        });
      }
    });

    const series = tr.series || {};
    const keys = Object.keys(series);
    $('tf-trend').innerHTML = keys.length ? keys.map((k, i) =>
      '<div class="card"><h3>' + esc(k) + ' 趋势 <small>' + esc(series[k].label || '-') +
      ' · 20日 ' + (series[k].chg20 === null || series[k].chg20 === undefined ? '-' : (series[k].chg20 > 0 ? '+' : '') + series[k].chg20 + '%') +
      '</small></h3><div class="chart" id="tf-trend-' + i + '"></div></div>').join('')
      : '<div class="card"><div class="hint">没有趋势数据</div></div>';
    keys.forEach((k, i) => {
      const it = series[k];
      CH.line($('tf-trend-' + i), {
        labels: it.dates,
        series: [
          { name: '收盘', color: C.cyan, values: it.close },
          { name: 'MA20', color: C.amber, values: it.ma20, width: 1.2 },
          { name: 'MA60', color: C.purple, values: it.ma60, width: 1.2 }
        ],
        height: 170, zero: false
      });
    });

    const expl = syms.map(s => {
      const verdict = s.ratio >= 1.5 ? '超过 1.5 → 闸门直接停开新仓'
        : s.ratio >= 1.25 ? '超过 1.25 → 只降仓不加仓'
        : '低于 1.25 → 正常开仓';
      return '<div>· <b>' + esc(s.symbol) + '</b>：预测未来 5 日 RV <code>' + (s.rv_pred_mean * 100).toFixed(2) +
        '%</code>，近 20 日 RV <code>' + (s.rv_cur20 * 100).toFixed(2) + '%</code>，ratio <code>' +
        s.ratio.toFixed(2) + '</code>，' + verdict + '。</div>';
    }).join('');
    $('tf-explain').innerHTML = expl +
      '<div style="margin-top:8px" class="hint">规则：ratio = 预测 RV / 近 20 日 RV；' +
      '1.25 以上 derisk（scale 下调），1.50 以上 block_open；252 日分位 > 95% 也会拦截。' +
      'RV 是日波动率，不是价格方向；趋势只作参考。</div>';
  }

  /* ------------------------------------------------------------ 策略 */
  function renderStrategy() {
    const st = S.snap.strategy || {};
    const gs = st.groups || [], dropped = st.dropped || [];
    const stats = st.stats || {};
    $('st-kpis').innerHTML = [
      k4('篮子', String(gs.length) + ' 组', (stats.legs || 0) + ' 腿'),
      k4('最坏亏损', money(stats.worst_loss), '±25% + IV 平移'),
      k4('预估保证金', money(stats.est_margin), '逐腿'),
      k4('被拒', String(dropped.length) + ' 组', '超单组预算')
    ].join('');

    if (!gs.length) {
      $('st-groups').innerHTML = '<div class="card"><div class="hint">今天没有新开仓篮子（信号日 ' + esc(st.signal_date || '-') + '）</div></div>';
    } else {
      $('st-groups').innerHTML = gs.map((g, i) => {
        const risk = g.risk || {};
        const budget = risk.budget || 1;
        const pctBudget = Math.min(100, (risk.worst_loss || 0) / budget * 100);
        const barColor = pctBudget > 90 ? C.red : pctBudget > 60 ? C.amber : C.green;
        return '<div class="grp">' +
          '<div class="left">' +
          '<div class="hd2"><span class="gid">' + esc(g.gid) + '</span>' +
          '<span class="tag">' + esc(g.product) + '</span>' +
          '<span class="tag">' + esc(structureName(g.legs || [])) + '</span>' +
          '<span class="tag">DTE ' + esc(g.dte) + '</span>' +
          '<span class="tag">到期 ' + esc(g.expiry || '-') + '</span>' +
          (g.aon ? '<span class="tag warn">all-or-none</span>' : '') +
          '</div>' +
          '<table><thead><tr><th>腿</th><th>方向</th><th class="num">手</th><th class="num">参考价</th>' +
          '<th class="num">IV</th><th class="num">Δ</th></tr></thead><tbody>' +
          (g.legs || []).map(l => '<tr><td class="mono">' + esc(l.instrument) + '</td>' +
            '<td class="' + (l.direction === 'sell' ? 'up' : 'down') + '">' + (l.direction === 'sell' ? '卖出' : '买入') + '</td>' +
            '<td class="num">' + l.volume + '</td><td class="num">' + fmt(l.ref, 1) + '</td>' +
            '<td class="num">' + (l.iv === undefined ? '-' : (l.iv * 100).toFixed(1) + '%') + '</td>' +
            '<td class="num">' + (l.delta === undefined ? '-' : l.delta.toFixed(2)) + '</td></tr>').join('') +
          '</tbody></table>' +
          '<div class="mini">' +
          row('权利金', fmt(risk.credit || 0, 0) + ' 元') +
          row('净 Δ', (risk.net_delta === undefined ? '-' : risk.net_delta.toFixed(1)) +
              '（名义 ' + fmt(risk.net_delta_notional || 0, 1) + '）') +
          row('最坏亏损', money(risk.worst_loss) + ' / 预算 ' + money(budget)) +
          row('保证金', money(g.margin)) +
          '</div>' +
          '<div class="chart" id="st-bar-' + i + '" style="margin-top:6px"></div>' +
          '</div>' +
          '<div class="right">' +
          '<div class="chart pay" id="st-pay-' + i + '"></div>' +
          '<div class="explain">' + explainGroup(g, st) + '</div>' +
          '</div></div>';
      }).join('');

      gs.forEach((g, i) => {
        const risk = g.risk || {};
        CH.bars($('st-bar-' + i), {
          items: [
            { label: '最坏亏损', value: risk.worst_loss || 0, color: (risk.worst_loss || 0) > (risk.budget || 1) * 0.9 ? C.red : C.amber },
            { label: '预算', value: risk.budget || 0, color: '#2c405c', dim: true }
          ],
          fmt: v => money(v), labelW: 70, valW: 74, rowH: 22
        });
        const pf = g.payoff || {};
        CH.payoff($('st-pay-' + i), {
          x: pf.x, y: pf.y, breakevens: pf.breakevens || [],
          maxGain: pf.max_gain, maxLoss: pf.max_loss, height: 210,
          fmtY: v => fmt(v, 0)
        });
      });
    }

    if (dropped.length) {
      $('st-dropped').innerHTML = '<table><thead><tr><th>组</th><th class="num">最坏亏损</th>' +
        '<th class="num">预算</th><th class="num">占比</th><th>情景</th><th>原因</th></tr></thead><tbody>' +
        dropped.map(d => {
          const gBudget = (gs[0] && gs[0].risk && gs[0].risk.budget) || 50000;
          const budget = d.budget || gBudget;
          const ratio = d.worst / (budget || 1);
          return '<tr><td class="mono">' + esc(d.gid) + '</td><td class="num">' + fmt(d.worst, 0) + '</td>' +
            '<td class="num">' + fmt(budget, 0) + '</td>' +
            '<td class="num"><span class="' + (ratio > 1 ? 'down' : '') + '">' + (ratio * 100).toFixed(0) + '%</span></td>' +
            '<td>' + esc(d.scenario || '-') + '</td><td class="dim">' + esc(d.note || '') + '</td></tr>';
        }).join('') + '</tbody></table>';
    } else {
      $('st-dropped').innerHTML = '<div class="hint">没有拒单</div>';
    }
  }

  function structureName(legs) {
    const sells = legs.filter(l => l.direction === 'sell').length;
    const buys = legs.filter(l => l.direction === 'buy').length;
    const cps = new Set(legs.map(l => l.cp));
    if (sells === 2 && buys === 2 && cps.size === 2) return '铁鹰（宽跨 + 两翼）';
    if (sells === 2 && buys === 0 && cps.size === 2) return '卖出宽跨';
    if (sells === 1 && buys === 0) return '单腿卖出';
    if (sells === 1 && buys === 1 && cps.size === 1) return '价差';
    if (sells === 2 && buys === 1 && cps.size === 2) return '比率/带翼';
    return sells + ' 卖 ' + buys + ' 买';
  }

  function explainGroup(g, st) {
    const r = g.risk || {}, pf = g.payoff || {};
    const be = (pf.breakevens || []).map(x => Math.round(x)).join(' / ');
    const dte = g.dte;
    const credit = r.credit || 0;
    const ratio = credit > 0 ? (credit / Math.abs(r.worst_loss || 1)).toFixed(2) : '-';
    return '为什么做：' + esc(g.product) + ' 的卖方信号在今日通过门控（IV 分位、DTE=' + esc(dte) +
      '），按「最坏亏损 ≤ 单组预算」定手数后得到这个篮子。<br>' +
      '收益结构：先收权利金 <b>' + fmt(credit, 0) + '</b> 元；价格落在 <b>' + esc(be || '-') +
      '</b> 之间时赚满 <b>' + money(pf.max_gain) + '</b>；超出区间最多亏 <b>' + money(pf.max_loss) +
      '</b>（情景 ' + esc(r.worst_loss_scenario || '-') + '）。<br>' +
      '性价比：权利金 / 最坏亏损 = <b>' + ratio + '</b>，保证金 ' + money(g.margin) +
      '，净 Δ ' + (r.net_delta === undefined ? '-' : r.net_delta.toFixed(1)) + '。';
  }

  /* ------------------------------------------------------------ 交易 */
  function renderTrade() {
    const t = S.snap.trade || {};
    const pts = S.ts || [];
    const eq = t.equity || 0;
    const dayAbs = eq * (t.day_pct || 0);
    $('tr-kpis').innerHTML = [
      k4('权益', (eq / 1e4).toFixed(2) + ' 万', '起始 1,000 万'),
      k4('当日', (dayAbs >= 0 ? '+' : '') + fmt(dayAbs, 0) + ' 元', pct(t.day_pct, 2), cls(dayAbs)),
      k4('浮盈', fmt(t.position_profit || 0, 0) + ' 元', '未平仓', cls(t.position_profit)),
      k4('手续费', fmt(t.fees || 0, 0) + ' 元', (t.fills || []).length + ' 笔')
    ].join('');

    if (pts.length >= 2) {
      const eqs = pts.map(p => p.equity);
      const lbs = pts.map(p => (p.ts || '').slice(11, 16));
      let peak = -Infinity;
      const dd = eqs.map(v => { peak = Math.max(peak, v); return v - peak; });
      CH.line($('c-eq-dd'), {
        labels: lbs,
        series: [{ name: '权益', color: C.blue, values: eqs }],
        height: 200, area: true, zero: false,
        yFmt: v => (v / 1e4).toFixed(1) + '万',
        tipFmt: v => (v / 1e4).toFixed(2) + ' 万'
      });
      if (Math.min.apply(null, dd) < -0.5) {
        CH.line($('c-dd'), {
          labels: lbs,
          series: [{ name: '回撤', color: C.red, values: dd }],
          height: 90, area: true, zero: false,
          yFmt: v => fmt(v, 0), tipFmt: v => fmt(v, 0) + ' 元'
        });
      } else {
        $('c-dd').innerHTML = '<div class="hint">当前无回撤（相对峰值 0 元）</div>';
      }
    } else {
      $('c-eq-dd').innerHTML = '<div class="hint">等待权益时间序列（10 秒一条）</div>';
    }

    const parts = [
      { label: '已实现', value: Math.abs(t.close_profit || 0), color: C.green },
      { label: '浮动', value: Math.abs(t.position_profit || 0), color: Math.abs(t.position_profit || 0) >= 0 ? C.cyan : C.amber },
      { label: '手续费', value: Math.abs(t.fees || 0), color: C.gray }
    ].filter(p => p.value > 0);
    if (parts.length) CH.donut($('c-pnl-donut'), { parts: parts, center: (t.position_profit || 0) >= 0 ? '浮盈' : '浮亏', size: 150 });
    else $('c-pnl-donut').innerHTML = '<div class="hint">当日没有盈亏</div>';

    const pos = positions().sort((a, b) => a.pnl - b.pnl);
    CH.bars($('c-leg-pnl'), {
      items: pos.map(p => ({
        label: p.inst,
        value: p.pnl, color: p.pnl >= 0 ? C.green : C.red
      })),
      fmt: v => fmt(v, 0), labelW: 118, valW: 62, rowH: 24
    });

    const fills = (t.fills || []).slice(-16).reverse();
    const q0 = t.quote0 || {};
    $('tr-fills').innerHTML = fills.length ? '<table><thead><tr><th>时间</th><th>合约</th><th>方向</th>' +
      '<th class="num">价</th><th class="num">手</th><th class="num">滑点成本</th></tr></thead><tbody>' +
      fills.map(f => {
        const mid = (q0[f.instrument] || {}).mid;
        const dev0 = (mid === undefined || mid === null) ? null : (f.price - mid);
        const dev = dev0 === null ? null : (f.direction === 'sell' ? -dev0 : dev0);
        return '<tr><td class="dim">' + esc((f.ts || '').slice(11, 19)) + '</td>' +
          '<td class="mono">' + esc(f.instrument) + '</td>' +
          '<td class="' + (f.direction === 'sell' ? 'up' : 'down') + '">' + (f.direction === 'sell' ? '卖' : '买') + '</td>' +
          '<td class="num">' + fmt(f.price, 1) + '</td><td class="num">' + f.volume + '</td>' +
          '<td class="num ' + (dev === null ? '' : dev > 0 ? 'down' : dev < 0 ? 'up' : '') + '">' +
          (dev === null ? '-' : (dev > 0 ? '+' : '') + dev.toFixed(1)) + '</td></tr>';
      }).join('') + '</tbody></table>' : '<div class="hint">今日没有成交</div>';

    $('tr-pos').innerHTML = pos.length ? '<table><thead><tr><th>合约</th><th class="num">手</th><th class="num">均价</th>' +
      '<th class="num">现价</th><th class="num">浮盈</th></tr></thead><tbody>' +
      pos.map(p => '<tr><td class="mono">' + esc(p.inst) + '</td><td class="num">' + p.qty + '</td>' +
        '<td class="num">' + fmt(p.avg, 1) + '</td><td class="num">' + fmt(p.mark, 1) + '</td>' +
        '<td class="num ' + cls(p.pnl) + '">' + fmt(p.pnl, 0) + '</td></tr>').join('') +
      '</tbody></table>' : '<div class="hint">当前无持仓</div>';

    const evs = (t.events || []).slice(-10).reverse();
    $('tr-events').innerHTML = evs.length ? evs.map(e =>
      '<div class="it"><time>' + esc((e.ts || '').slice(11, 19)) + '</time><span>' + esc(eventText(e)) + '</span></div>').join('')
      : '<div class="hint">暂无事件</div>';

    const oms = t.oms || {};
    const by = oms.by_status || {};
    $('tr-oms').innerHTML = '<div class="mini">' +
      row('组数', String(oms.groups === undefined ? '-' : oms.groups)) +
      row('成交笔数', String(oms.fills === undefined ? '-' : oms.fills)) +
      row('成交手数', String(oms.filled_qty === undefined ? '-' : oms.filled_qty)) +
      row('状态分布', Object.keys(by).map(k => k + '×' + by[k]).join(' · ') || '-') +
      row('熔断', oms.halted ? '是' : '否') +
      '</div>';
  }

  /* ------------------------------------------------------------ 报告 */
  function renderReport() {
    const r = S.snap.report || {};
    const stages = r.stages || [];
    $('rp-stages').innerHTML = stages.length ? stages.map(s => {
      const w = Math.max(2, Math.min(100, (s.secs || 0) / 60 * 100));
      const color = s.status === 'ok' ? C.green : s.status === 'fail' ? C.red : C.gray;
      return '<div style="display:grid;grid-template-columns:56px 1fr 56px;gap:8px;align-items:center;margin:4px 0">' +
        '<span class="dim">' + esc(s.name) + '</span>' +
        '<div style="background:#141b26;border-radius:4px;height:14px;overflow:hidden">' +
        '<div style="width:' + w + '%;height:100%;background:' + color + ';opacity:.85"></div></div>' +
        '<span class="num">' + (s.secs === undefined ? '-' : s.secs + 's') + '</span></div>';
    }).join('') : '<div class="hint">还没有链路记录</div>';

    const files = r.files || [];
    $('rp-files').innerHTML = files.length ? '<table><thead><tr><th>文件</th><th class="num">大小</th></tr></thead><tbody>' +
      files.map(f => '<tr><td><a href="/files?path=' + encodeURIComponent(f.path) + '" target="_blank">' +
        esc(f.name) + '</a></td><td class="num">' + fmt(f.size_kb, 1) + ' KB</td></tr>').join('') +
      '</tbody></table>' : '<div class="hint">没有报告文件</div>';

    const m = r.manifest || {};
    const d = S.snap.data || {};
    $('rp-meta').innerHTML = '<div class="mini">' +
      row('交易日', esc(m.trade_date || '-')) +
      row('信号日', esc(m.signal_date || '-')) +
      row('模式', esc(m.mode || '-') + ' / ' + esc(m.broker || '-')) +
      row('manifest 时间', esc((m.ts || '').replace('T', ' '))) +
      row('tick', fmt(d.ticks || 0) + ' 条 / ' + (d.instruments || 0) + ' 合约') +
      '</div>';
  }

  /* ------------------------------------------------------------ 工具 */
  function positions() {
    const t = (S.snap && S.snap.trade) || {};
    return Object.entries(t.positions || {}).map(([inst, p]) => ({
      inst: inst, qty: p.qty, avg: p.avg, mark: p.mark,
      mult: p.mult || 1, pnl: p.pnl || 0, prod: p.prod,
      notional: Math.abs((p.qty || 0) * (p.mark || 0) * (p.mult || 1))
    }));
  }

  function k4(label, value, sub, colorCls) {
    return '<div class="k4"><label>' + esc(label) + '</label><b class="' + (colorCls || '') + '">' +
      esc(value) + '</b><small>' + esc(sub || '') + '</small></div>';
  }
  function row(k, v, colorCls) {
    return '<div class="row"><span class="dim">' + esc(k) + '</span><b class="' + (colorCls || '') + '">' +
      v + '</b></div>';
  }

  const RENDER = {
    overview: renderOverview, data: renderData, products: renderProducts,
    timesfm: renderTimesfm, strategy: renderStrategy, trade: renderTrade, report: renderReport
  };

  function renderActive() {
    if (!S.snap) return;
    try { RENDER[S.tab] && RENDER[S.tab](); } catch (e) { console.error(e); }
  }

  async function load() {
    const jobs = [
      get('/api/overview'),
      get('/api/timeseries?tail=240').catch(() => []),
      get('/api/v2/timesfm').catch(() => null),
      get('/api/v2/tickflow?minutes=120').catch(() => null),
      get('/api/v2/trend?days=90').catch(() => null)
    ];
    const res = await Promise.all(jobs);
    S.snap = res[0]; S.ts = res[1] || []; S.tf = res[2]; S.flow = res[3]; S.trend = res[4];
    renderTop();
    renderActive();
  }

  function setTab(name, push) {
    S.tab = name;
    if (push !== false && location.hash.slice(1) !== name) {
      try { history.replaceState(null, '', '#' + name); } catch (e) {}
    }
    document.querySelectorAll('.tab').forEach(b => b.classList.toggle('on', b.dataset.tab === name));
    document.querySelectorAll('.pane').forEach(p => p.classList.toggle('on', p.id === 'p-' + name));
    renderActive();
  }

  document.getElementById('tabs').addEventListener('click', e => {
    const b = e.target.closest('.tab');
    if (b) setTab(b.dataset.tab);
  });
  setInterval(() => {
    const el = document.getElementById('clock');
    if (el) el.textContent = new Date().toLocaleTimeString('zh-CN', { hour12: false });
  }, 1000);

  let rt = null;
  window.addEventListener('resize', () => {
    clearTimeout(rt);
    rt = setTimeout(renderActive, 250);
  });

  const initial = (location.hash || '').slice(1);
  if (initial && RENDER[initial]) setTab(initial, false);
  window.addEventListener('hashchange', () => {
    const h = (location.hash || '').slice(1);
    if (RENDER[h] && h !== S.tab) setTab(h, false);
  });

  load().catch(e => {
    document.getElementById('c-equity').innerHTML =
      '<div class="hint">加载失败：' + esc(String(e)) + '</div>';
  });
  setInterval(load, 5000);
})();
