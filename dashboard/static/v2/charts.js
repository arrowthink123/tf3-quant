/* tf3 V2 图表工具：纯 SVG，无依赖。所有函数把内容写进 container。 */
(function (global) {
  const NS = 'http://www.w3.org/2000/svg';
  const tipEl = () => document.getElementById('tip');

  const fmt = (v, d) => {
    if (v === null || v === undefined || Number.isNaN(v)) return '-';
    d = d === undefined ? 0 : d;
    return Number(v).toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d });
  };
  const pct = (v, d) => (v === null || v === undefined || Number.isNaN(v)) ? '-' : (v * 100).toFixed(d === undefined ? 1 : d) + '%';
  const money = (v, d) => (v === null || v === undefined) ? '-' : (v / 1e4).toFixed(d === undefined ? 0 : d) + ' 万';
  const esc = (s) => String(s === undefined || s === null ? '' : s)
    .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');

  function extent(series, includeZero) {
    let lo = Infinity, hi = -Infinity;
    series.forEach(s => (s.values || []).forEach(v => {
      if (v === null || v === undefined || Number.isNaN(v)) return;
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }));
    if (!isFinite(lo)) { lo = 0; hi = 1; }
    if (includeZero) { lo = Math.min(lo, 0); hi = Math.max(hi, 0); }
    if (lo === hi) { lo -= 1; hi += 1; }
    return [lo, hi];
  }

  function svgEl(w, h) {
    const s = document.createElementNS(NS, 'svg');
    s.setAttribute('viewBox', '0 0 ' + w + ' ' + h);
    s.setAttribute('width', '100%');
    s.setAttribute('height', h);
    s.style.display = 'block';
    return s;
  }

  function text(svg, x, y, str, opt) {
    opt = opt || {};
    const t = document.createElementNS(NS, 'text');
    t.setAttribute('x', x);
    t.setAttribute('y', y);
    t.setAttribute('fill', opt.fill || '#8496ad');
    t.setAttribute('font-size', opt.size || 10);
    if (opt.anchor) t.setAttribute('text-anchor', opt.anchor);
    if (opt.weight) t.setAttribute('font-weight', opt.weight);
    t.textContent = str;
    svg.appendChild(t);
    return t;
  }

  /* ---------------------------------------------------------------- 折线/面积 */
  function line(el, o) {
    if (!el) return;
    const w = Math.max(280, el.clientWidth || 600), h = o.height || 220;
    const pad = { l: o.padL || 46, r: o.padR || 12, t: 10, b: o.padB || 20 };
    const labels = o.labels || [];
    const series = (o.series || []).filter(s => s && s.values);
    const rng = extent(series, o.zero);
    let lo = rng[0], hi = rng[1];
    // 数值几乎不动的曲线（比如权益）：给一个最小可视范围，避免 y 轴标签全一样
    const minRange = Math.max(1, Math.abs(hi) * 0.002);
    if (hi - lo < minRange) {
      const mid = (hi + lo) / 2;
      lo = mid - minRange / 2;
      hi = mid + minRange / 2;
    }
    const padY = (hi - lo) * 0.08;
    lo -= padY; hi += padY;
    if (o.zero && rng[0] >= 0 && lo < 0) lo = 0;
    const iw = w - pad.l - pad.r, ih = h - pad.t - pad.b;
    const n = Math.max(2, labels.length);
    const X = i => pad.l + (n === 1 ? iw / 2 : i * iw / (n - 1));
    const Y = v => pad.t + ih - (v - lo) / (hi - lo) * ih;
    const svg = svgEl(w, h);
    for (let k = 0; k <= 4; k++) {
      const v = lo + (hi - lo) * k / 4, y = Y(v);
      const l = document.createElementNS(NS, 'line');
      l.setAttribute('x1', pad.l); l.setAttribute('x2', w - pad.r);
      l.setAttribute('y1', y); l.setAttribute('y2', y);
      l.setAttribute('stroke', '#1c2738');
      svg.appendChild(l);
      text(svg, pad.l - 6, y + 3, (o.yFmt || fmt)(v), { anchor: 'end', size: 9 });
    }
    const step = Math.max(1, Math.ceil(n / 6));
    for (let i = 0; i < n; i += step) text(svg, X(i), h - 5, labels[i], { anchor: 'middle', size: 9 });

    const defs = document.createElementNS(NS, 'defs');
    svg.appendChild(defs);
    series.forEach((s) => {
      let d = '';
      s.values.forEach((v, i) => {
        if (v === null || v === undefined || Number.isNaN(v)) return;
        d += (d ? ' L' : 'M') + X(i).toFixed(1) + ' ' + Y(v).toFixed(1);
      });
      if (!d) return;
      if (o.area || s.fill) {
        const gid = 'ag' + Math.random().toString(36).slice(2);
        const gr = document.createElementNS(NS, 'linearGradient');
        gr.setAttribute('id', gid);
        gr.setAttribute('x1', '0'); gr.setAttribute('y1', '0');
        gr.setAttribute('x2', '0'); gr.setAttribute('y2', '1');
        const st1 = document.createElementNS(NS, 'stop');
        st1.setAttribute('offset', '0'); st1.setAttribute('stop-color', s.color || '#58a6ff');
        st1.setAttribute('stop-opacity', '0.30');
        const st2 = document.createElementNS(NS, 'stop');
        st2.setAttribute('offset', '1'); st2.setAttribute('stop-color', s.color || '#58a6ff');
        st2.setAttribute('stop-opacity', '0.02');
        gr.appendChild(st1); gr.appendChild(st2); defs.appendChild(gr);
        const area = document.createElementNS(NS, 'path');
        area.setAttribute('d', d + ' L' + X(n - 1) + ' ' + Y(lo) + ' L' + X(0) + ' ' + Y(lo) + ' Z');
        area.setAttribute('fill', 'url(#' + gid + ')');
        svg.appendChild(area);
      }
      const p = document.createElementNS(NS, 'path');
      p.setAttribute('d', d);
      p.setAttribute('fill', 'none');
      p.setAttribute('stroke', s.color || '#58a6ff');
      p.setAttribute('stroke-width', s.width || 1.8);
      p.setAttribute('stroke-linejoin', 'round');
      if (s.dash) p.setAttribute('stroke-dasharray', s.dash);
      svg.appendChild(p);
    });

    const over = document.createElementNS(NS, 'rect');
    over.setAttribute('x', pad.l); over.setAttribute('y', pad.t);
    over.setAttribute('width', iw); over.setAttribute('height', ih);
    over.setAttribute('fill', 'transparent');
    svg.appendChild(over);
    const cross = document.createElementNS(NS, 'line');
    cross.setAttribute('stroke', '#3a5375');
    cross.setAttribute('y1', pad.t); cross.setAttribute('y2', pad.t + ih);
    cross.style.display = 'none';
    svg.appendChild(cross);
    const dots = series.map(s => {
      const c = document.createElementNS(NS, 'circle');
      c.setAttribute('r', 3);
      c.setAttribute('fill', s.color || '#58a6ff');
      c.setAttribute('stroke', '#0a0e14');
      c.setAttribute('stroke-width', 1.5);
      c.style.display = 'none';
      svg.appendChild(c);
      return c;
    });
    over.addEventListener('mousemove', ev => {
      const r = svg.getBoundingClientRect();
      const px = (ev.clientX - r.left) * (w / r.width);
      const i = Math.max(0, Math.min(n - 1, Math.round((px - pad.l) / (iw / Math.max(1, n - 1)))));
      cross.style.display = '';
      cross.setAttribute('x1', X(i)); cross.setAttribute('x2', X(i));
      dots.forEach((c, si) => {
        const v = series[si].values[i];
        if (v === null || v === undefined || Number.isNaN(v)) { c.style.display = 'none'; return; }
        c.style.display = '';
        c.setAttribute('cx', X(i)); c.setAttribute('cy', Y(v));
      });
      const tip = tipEl();
      if (tip) {
        tip.innerHTML = '<div class="t">' + esc(labels[i] || '') + '</div>' +
          series.map(s => '<div class="r"><span><i style="background:' + s.color + '"></i>' +
            esc(s.name || '') + '</span><b>' + (o.tipFmt || o.yFmt || fmt)(s.values[i]) + '</b></div>').join('');
        tip.classList.add('on');
        tip.style.left = Math.min(window.innerWidth - 200, ev.clientX + 14) + 'px';
        tip.style.top = Math.max(8, ev.clientY - 10) + 'px';
      }
    });
    over.addEventListener('mouseleave', () => {
      cross.style.display = 'none';
      dots.forEach(c => { c.style.display = 'none'; });
      const tip = tipEl();
      if (tip) tip.classList.remove('on');
    });
    el.innerHTML = '';
    el.appendChild(svg);
  }

  /* ---------------------------------------------------------------- 横向条 */
  function bars(el, o) {
    if (!el) return;
    const items = (o.items || []).slice();
    const rowH = o.rowH || 26, w = Math.max(240, el.clientWidth || 480);
    const h = Math.max(rowH, items.length * rowH + 8);
    const labelW = o.labelW || 74, valW = o.valW || 74;
    let max = o.max;
    if (!max) max = items.reduce((m, i) => Math.max(m, Math.abs(i.value) || 0), 0) || 1;
    const svg = svgEl(w, h);
    items.forEach((it, i) => {
      const y = i * rowH + 4, bh = rowH - 10;
      text(svg, 2, y + bh - 1, it.label, { size: 11, fill: it.dim ? '#5d708b' : '#c8d5e6' });
      const bw = Math.max(1, Math.abs(it.value) / max * (w - labelW - valW - 12));
      const r = document.createElementNS(NS, 'rect');
      r.setAttribute('x', labelW); r.setAttribute('y', y);
      r.setAttribute('width', bw); r.setAttribute('height', bh);
      r.setAttribute('rx', 3);
      r.setAttribute('fill', it.color || '#58a6ff');
      r.setAttribute('opacity', it.dim ? 0.5 : 0.9);
      svg.appendChild(r);
      text(svg, w - 2, y + bh - 1, (o.fmt || fmt)(it.value), { anchor: 'end', size: 11, fill: '#e8eef6' });
    });
    el.innerHTML = '';
    el.appendChild(svg);
  }

  /* ---------------------------------------------------------------- 竖向分组柱 */
  function grouped(el, o) {
    if (!el) return;
    const w = Math.max(260, el.clientWidth || 420), h = o.height || 200;
    const labels = o.labels || [], series = o.series || [];
    const pad = { l: 40, r: 10, t: 12, b: 22 };
    const rng = extent(series, true);
    const lo = rng[0], hi = rng[1];
    const iw = w - pad.l - pad.r, ih = h - pad.t - pad.b;
    const gw = iw / Math.max(1, labels.length);
    const bw = Math.min(22, gw / (series.length + 0.8));
    const Y = v => pad.t + ih - (v - lo) / (hi - lo) * ih;
    const svg = svgEl(w, h);
    for (let k = 0; k <= 4; k++) {
      const v = lo + (hi - lo) * k / 4, y = Y(v);
      const l = document.createElementNS(NS, 'line');
      l.setAttribute('x1', pad.l); l.setAttribute('x2', w - pad.r);
      l.setAttribute('y1', y); l.setAttribute('y2', y);
      l.setAttribute('stroke', '#1c2738');
      svg.appendChild(l);
      text(svg, pad.l - 5, y + 3, (o.fmt || fmt)(v), { anchor: 'end', size: 9 });
    }
    labels.forEach((lb, i) => {
      const cx = pad.l + gw * i + gw / 2;
      series.forEach((s, si) => {
        const v = s.values[i];
        if (v === null || v === undefined) return;
        const x = cx - (series.length * bw) / 2 + si * bw;
        const r = document.createElementNS(NS, 'rect');
        r.setAttribute('x', x);
        r.setAttribute('y', Math.min(Y(v), Y(0)));
        r.setAttribute('width', bw - 1.5);
        r.setAttribute('height', Math.max(1, Math.abs(Y(v) - Y(0))));
        r.setAttribute('rx', 2);
        r.setAttribute('fill', s.color || '#58a6ff');
        svg.appendChild(r);
      });
      text(svg, cx, h - 6, lb, { anchor: 'middle', size: 9 });
    });
    el.innerHTML = '';
    el.appendChild(svg);
    if (o.legend !== false && series.length > 1) {
      const lg = document.createElement('div');
      lg.className = 'legend';
      lg.innerHTML = series.map(s => '<span><i style="background:' + s.color + '"></i>' + esc(s.name) + '</span>').join('');
      el.appendChild(lg);
    }
  }

  /* ---------------------------------------------------------------- 仪表盘 */
  function gauge(el, o) {
    if (!el) return;
    const w = Math.max(180, el.clientWidth || 220), h = o.height || 130;
    const cx = w / 2, cy = h - 18, r = Math.min(w / 2 - 14, h - 34);
    const min = o.min === undefined ? 0 : o.min, max = o.max === undefined ? 1 : o.max;
    const frac = Math.max(0, Math.min(1, (o.value - min) / (max - min || 1)));
    const ang = f => Math.PI * (1 - f);
    const pt = (f, rr) => [cx + Math.cos(ang(f)) * rr, cy - Math.sin(ang(f)) * rr];
    const svg = svgEl(w, h);
    const arc = (f0, f1, color, width) => {
      const p0 = pt(f0, r), p1 = pt(f1, r);
      const p = document.createElementNS(NS, 'path');
      p.setAttribute('d', 'M' + p0[0] + ' ' + p0[1] + ' A' + r + ' ' + r + ' 0 ' +
        (f1 - f0 > 0.5 ? 1 : 0) + ' 1 ' + p1[0] + ' ' + p1[1]);
      p.setAttribute('fill', 'none');
      p.setAttribute('stroke', color);
      p.setAttribute('stroke-width', width || 9);
      p.setAttribute('stroke-linecap', 'round');
      svg.appendChild(p);
    };
    arc(0, 1, '#1c2738', 9);
    (o.bands || []).forEach(b => arc(b.from, b.to, b.color, 9));
    const vp = pt(frac, r - 12);
    arc(0, Math.max(0.001, frac), o.valueColor || '#58a6ff', 4);
    const dot = document.createElementNS(NS, 'circle');
    dot.setAttribute('cx', vp[0]); dot.setAttribute('cy', vp[1]);
    dot.setAttribute('r', 4); dot.setAttribute('fill', o.valueColor || '#58a6ff');
    svg.appendChild(dot);
    text(svg, cx, cy - r * 0.28, (o.fmt || fmt)(o.value),
      { anchor: 'middle', size: 17, fill: '#e8eef6', weight: 700 });
    text(svg, cx, h - 3, o.label || '', { anchor: 'middle', size: 10 });
    el.innerHTML = '';
    el.appendChild(svg);
  }

  /* ---------------------------------------------------------------- 环形图 */
  function donut(el, o) {
    if (!el) return;
    const parts = (o.parts || []).filter(p => Math.abs(p.value) > 0);
    const total = parts.reduce((a, b) => a + Math.abs(b.value), 0) || 1;
    const size = o.size || 150, R = size / 2 - 12, C = 2 * Math.PI * R;
    const svg = svgEl(size, size);
    const g = document.createElementNS(NS, 'g');
    g.setAttribute('transform', 'translate(' + size / 2 + ',' + size / 2 + ') rotate(-90)');
    let off = 0;
    parts.forEach(p => {
      const frac = Math.abs(p.value) / total;
      const c = document.createElementNS(NS, 'circle');
      c.setAttribute('r', R);
      c.setAttribute('fill', 'none');
      c.setAttribute('stroke', p.color || '#58a6ff');
      c.setAttribute('stroke-width', o.width || 14);
      c.setAttribute('stroke-dasharray', (frac * C) + ' ' + C);
      c.setAttribute('stroke-dashoffset', -off * C);
      g.appendChild(c);
      off += frac;
    });
    svg.appendChild(g);
    text(svg, size / 2, size / 2 + 4, o.center || '',
      { anchor: 'middle', size: 14, fill: '#e8eef6', weight: 700 });
    el.innerHTML = '';
    el.appendChild(svg);
    if (o.legend !== false) {
      const lg = document.createElement('div');
      lg.className = 'legend';
      lg.style.marginTop = '8px';
      lg.innerHTML = parts.slice(0, 8).map(p =>
        '<span><i style="background:' + p.color + '"></i>' + esc(p.label) + ' ' +
        Math.round(Math.abs(p.value) / total * 100) + '%</span>').join('');
      el.appendChild(lg);
    }
  }

  /* ---------------------------------------------------------------- 热力图 */
  function heat(el, o) {
    if (!el) return;
    const rows = o.rows || [], cols = o.cols || [], vals = o.values || [];
    const cw = o.cellW || 11, ch = o.cellH || 16, labelW = o.labelW || 96;
    const w = labelW + cols.length * cw + 4, h = rows.length * ch + 26;
    let max = o.max || 0;
    vals.forEach(r => r.forEach(v => { if (v > max) max = v; }));
    max = max || 1;
    const svg = svgEl(w, h);
    rows.forEach((r, ri) => {
      text(svg, 2, ri * ch + ch - 4, r, { size: 10, fill: '#a9bad1' });
      (vals[ri] || []).forEach((v, ci) => {
        const t = Math.max(0, Math.min(1, (v || 0) / max));
        const rect = document.createElementNS(NS, 'rect');
        rect.setAttribute('x', labelW + ci * cw);
        rect.setAttribute('y', ri * ch);
        rect.setAttribute('width', cw - 1);
        rect.setAttribute('height', ch - 1);
        rect.setAttribute('rx', 1.5);
        rect.setAttribute('fill', v ? 'rgba(88,166,255,' + (0.08 + t * 0.85) + ')' : '#141b26');
        rect.setAttribute('data-t', r + ' ' + cols[ci] + ': ' + v + ' 条');
        svg.appendChild(rect);
      });
    });
    const step = Math.max(1, Math.ceil(cols.length / 10));
    for (let i = 0; i < cols.length; i += step)
      text(svg, labelW + i * cw + cw / 2, h - 6, cols[i], { anchor: 'middle', size: 9 });
    svg.addEventListener('mousemove', ev => {
      const t = ev.target && ev.target.getAttribute && ev.target.getAttribute('data-t');
      const tip = tipEl();
      if (!tip) return;
      if (t) {
        tip.innerHTML = '<div class="t">' + esc(t) + '</div>';
        tip.classList.add('on');
        tip.style.left = Math.min(window.innerWidth - 160, ev.clientX + 12) + 'px';
        tip.style.top = Math.max(8, ev.clientY - 8) + 'px';
      } else tip.classList.remove('on');
    });
    svg.addEventListener('mouseleave', () => {
      const t = tipEl();
      if (t) t.classList.remove('on');
    });
    el.innerHTML = '';
    el.appendChild(svg);
  }

  /* ---------------------------------------------------------------- 到期盈亏曲线 */
  function payoff(el, o) {
    if (!el) return;
    const xs = o.x || [], ys = o.y || [];
    if (!xs.length) return;
    const w = Math.max(260, el.clientWidth || 460), h = o.height || 210;
    const pad = { l: 52, r: 12, t: 12, b: 22 };
    const lo = Math.min.apply(null, ys), hi = Math.max.apply(null, ys);
    const x0 = Math.min.apply(null, xs), x1 = Math.max.apply(null, xs);
    const X = v => pad.l + (v - x0) / (x1 - x0) * (w - pad.l - pad.r);
    const Y = v => pad.t + (h - pad.t - pad.b) * (1 - (v - lo) / (hi - lo || 1));
    const svg = svgEl(w, h);
    for (let k = 0; k <= 3; k++) {
      const v = lo + (hi - lo) * k / 3, y = Y(v);
      const l = document.createElementNS(NS, 'line');
      l.setAttribute('x1', pad.l); l.setAttribute('x2', w - pad.r);
      l.setAttribute('y1', y); l.setAttribute('y2', y);
      l.setAttribute('stroke', '#1c2738');
      svg.appendChild(l);
      text(svg, pad.l - 5, y + 3, (o.fmtY || money)(v), { anchor: 'end', size: 9 });
    }
    if (lo < 0 && hi > 0) {
      const z = document.createElementNS(NS, 'line');
      z.setAttribute('x1', pad.l); z.setAttribute('x2', w - pad.r);
      z.setAttribute('y1', Y(0)); z.setAttribute('y2', Y(0));
      z.setAttribute('stroke', '#3a5375');
      z.setAttribute('stroke-dasharray', '4 3');
      svg.appendChild(z);
      text(svg, w - pad.r, Y(0) - 4, '盈亏 0', { anchor: 'end', size: 9 });
    }
    let d = '';
    xs.forEach((v, i) => { d += (i ? ' L' : 'M') + X(v).toFixed(1) + ' ' + Y(ys[i]).toFixed(1); });
    const area = document.createElementNS(NS, 'path');
    area.setAttribute('d', d + ' L' + X(x1) + ' ' + Y(0) + ' L' + X(x0) + ' ' + Y(0) + ' Z');
    area.setAttribute('fill', 'rgba(88,166,255,.10)');
    svg.appendChild(area);
    const p = document.createElementNS(NS, 'path');
    p.setAttribute('d', d);
    p.setAttribute('fill', 'none');
    p.setAttribute('stroke', o.color || '#4dd6e8');
    p.setAttribute('stroke-width', 2);
    svg.appendChild(p);
    (o.breakevens || []).forEach(b => {
      const x = X(b);
      const l = document.createElementNS(NS, 'line');
      l.setAttribute('x1', x); l.setAttribute('x2', x);
      l.setAttribute('y1', pad.t); l.setAttribute('y2', h - pad.b);
      l.setAttribute('stroke', '#ffb454');
      l.setAttribute('stroke-dasharray', '3 3');
      svg.appendChild(l);
      text(svg, x, pad.t + 9, Math.round(b), { anchor: 'middle', size: 9, fill: '#ffb454' });
    });
    text(svg, pad.l, h - 5, '标的价格', { size: 9 });
    text(svg, w - pad.r, h - 5, '最大盈 ' + money(o.maxGain) + ' / 最大亏 ' + money(o.maxLoss),
      { anchor: 'end', size: 9 });
    el.innerHTML = '';
    el.appendChild(svg);
  }

  /* ---------------------------------------------------------------- 迷你线 */
  function spark(el, o) {
    if (!el) return;
    const vals = (o.values || []).filter(v => v !== null && v !== undefined);
    if (!vals.length) { el.innerHTML = '<div class="hint">暂无数据</div>'; return; }
    const w = Math.max(80, el.clientWidth || 120), h = o.height || 34;
    const lo = Math.min.apply(null, vals), hi = Math.max.apply(null, vals);
    const X = i => i / Math.max(1, vals.length - 1) * w;
    const Y = v => h - 3 - (v - lo) / (hi - lo || 1) * (h - 6);
    let d = '';
    vals.forEach((v, i) => { d += (i ? ' L' : 'M') + X(i).toFixed(1) + ' ' + Y(v).toFixed(1); });
    el.innerHTML = '<svg viewBox="0 0 ' + w + ' ' + h + '" width="100%" height="' + h + '">' +
      '<path d="' + d + '" fill="none" stroke="' + (o.color || '#58a6ff') + '" stroke-width="1.6"/></svg>';
  }

  global.CH = {
    line: line, bars: bars, grouped: grouped, gauge: gauge, donut: donut,
    heat: heat, payoff: payoff, spark: spark,
    fmt: fmt, pct: pct, money: money, esc: esc
  };
})(window);
