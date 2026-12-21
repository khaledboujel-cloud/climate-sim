/* ==========================================================================
   ClimateSim — interactions du site (aucune dépendance externe)
   Données : window.CLIMATESIM, généré par scripts/export_site_data.py
   ========================================================================== */
(function () {
  'use strict';

  var DATA = window.CLIMATESIM;
  var reduceMotion = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  var COLORS = {
    unet: '#4fe3c1',
    linear: '#ff8fa8',
    persistence: '#f5b84b',
    climatology: '#6aa9ff'
  };
  var LABELS = {
    unet: 'U-Net',
    linear: 'Régression linéaire',
    persistence: 'Persistance',
    climatology: 'Climatologie'
  };
  var SHORT = {
    unet: 'U-Net',
    linear: 'Linéaire',
    persistence: 'Persist.',
    climatology: 'Climato.'
  };
  var SEASONS = ['1er janv.', '1er avr.', '1er juil.', '1er oct.'];
  var SEASON_COLORS = ['#6aa9ff', '#4fe3c1', '#f5b84b', '#ff8fa8'];
  var VARS = {
    t2m: {
      label: 'Température à 2 m',
      short: 'Temp. 2 m',
      unit: 'K',
      desc: '<strong>Température à 2 m</strong> — la variable emblématique du climat. Le U-Net écrase la concurrence à 6 h, puis perd du terrain : à 72 h, la climatologie et la persistance font mieux que lui.'
    },
    msl: {
      label: 'Pression au niveau de la mer',
      short: 'Pression',
      unit: 'Pa',
      desc: '<strong>Pression au niveau de la mer</strong> — les grandes structures synoptiques. Très large avance à 6 h ; à 72 h, le U-Net reste devant, mais la climatologie et la régression linéaire ne sont pas loin.'
    },
    u10: {
      label: 'Vent zonal à 10 m',
      short: 'Vent u10',
      unit: 'm s⁻¹',
      desc: '<strong>Vent zonal à 10 m</strong> — composante est-ouest. Le U-Net domine à courte échéance ; à 72 h, la régression linéaire locale reste la meilleure méthode.'
    },
    v10: {
      label: 'Vent méridien à 10 m',
      short: 'Vent v10',
      unit: 'm s⁻¹',
      desc: '<strong>Vent méridien à 10 m</strong> — composante nord-sud. Même schéma que u10 : net avantage du U-Net à 6 h, puis la régression linéaire repasse devant à 72 h.'
    },
    z500: {
      label: 'Géopotentiel à 500 hPa',
      short: 'Géopot. z500',
      unit: 'm² s⁻²',
      desc: '<strong>Géopotentiel à 500 hPa</strong> — la variable reine de la prévision synoptique. Le U-Net conserve la meilleure RMSE à 72 h, avec une ACC nettement supérieure à celle de la persistance.'
    },
    t850: {
      label: 'Température à 850 hPa',
      short: 'Temp. 850',
      unit: 'K',
      desc: '<strong>Température à 850 hPa</strong> — les basses couches. Grosse avance à 6 h, mais à 72 h la climatologie saisonnière garde un léger avantage sur le U-Net.'
    },
    tp6: {
      label: 'Précipitations sur 6 h',
      short: 'Pluie tp6',
      unit: 'mm/6 h',
      desc: '<strong>Précipitations sur 6 h</strong> — un champ intermittent et difficile. Le U-Net gagne à 6 h, puis devient le moins bon des quatre à 72 h ; les extrêmes sont lissés.'
    }
  };

  /* ---------- Utilitaires ---------- */

  function byId(id) {
    return document.getElementById(id);
  }

  function clamp(v, lo, hi) {
    return Math.max(lo, Math.min(hi, v));
  }

  function decimalsForTicks(ticks) {
    for (var d = 0; d <= 4; d++) {
      var p = Math.pow(10, d);
      var ok = ticks.every(function (t) {
        return Math.abs(t * p - Math.round(t * p)) < 1e-6;
      });
      if (ok) return d;
    }
    return 4;
  }

  function fmtTick(v, decimals) {
    return v.toLocaleString('fr-FR', {
      minimumFractionDigits: decimals,
      maximumFractionDigits: decimals
    });
  }

  function fmt(v, sig) {
    if (v === null || v === undefined || isNaN(v)) return '—';
    if (v === 0) return '0';
    sig = sig || 3;
    var mag = Math.floor(Math.log10(Math.abs(v)));
    var dec = clamp(sig - 1 - mag, 0, 4);
    return v.toLocaleString('fr-FR', {
      minimumFractionDigits: dec,
      maximumFractionDigits: dec
    });
  }

  function niceScale(min, max, count) {
    if (min === max) {
      max = min + 1;
    }
    var raw = (max - min) / count;
    var mag = Math.pow(10, Math.floor(Math.log10(raw)));
    var norm = raw / mag;
    var step = (norm < 1.5 ? 1 : norm < 3 ? 2 : norm < 7 ? 5 : 10) * mag;
    var lo = Math.floor(min / step + 1e-9) * step;
    var hi = Math.ceil(max / step - 1e-9) * step;
    var ticks = [];
    for (var v = lo; v <= hi + step / 2; v += step) {
      ticks.push(Math.round(v / step) * step);
    }
    return { lo: lo, hi: hi, ticks: ticks };
  }

  function logTicks(lo, hi) {
    var decades = [];
    for (var e = -6; e <= 9; e++) {
      var v = Math.pow(10, e);
      if (v >= lo * 0.999 && v <= hi * 1.001) decades.push(v);
    }
    if (decades.length >= 3) return decades;
    var out = [];
    for (var ex = -6; ex <= 9; ex++) {
      [1, 2, 5].forEach(function (m) {
        var val = m * Math.pow(10, ex);
        if (val >= lo * 0.999 && val <= hi * 1.001) out.push(val);
      });
    }
    return out;
  }

  function polyline(pts) {
    return pts.map(function (p, i) {
      return (i === 0 ? 'M' : 'L') + p[0].toFixed(1) + ' ' + p[1].toFixed(1);
    }).join(' ');
  }

  /* ==========================================================================
     Navigation, révélation au défilement
     ========================================================================== */

  function initNav() {
    var toggle = byId('nav-toggle');
    var links = byId('nav-links');
    if (!toggle || !links) return;

    function close() {
      toggle.setAttribute('aria-expanded', 'false');
      toggle.setAttribute('aria-label', 'Ouvrir le menu');
      links.classList.remove('open');
    }

    toggle.addEventListener('click', function () {
      var open = toggle.getAttribute('aria-expanded') === 'true';
      toggle.setAttribute('aria-expanded', String(!open));
      toggle.setAttribute('aria-label', open ? 'Ouvrir le menu' : 'Fermer le menu');
      links.classList.toggle('open', !open);
    });

    links.addEventListener('click', function (e) {
      if (e.target.closest('a')) close();
    });

    document.addEventListener('keydown', function (e) {
      if (e.key === 'Escape') close();
    });

    document.addEventListener('click', function (e) {
      if (!links.classList.contains('open')) return;
      if (e.target.closest('#nav-links') || e.target.closest('#nav-toggle')) return;
      close();
    });

    var navLinks = Array.prototype.slice.call(links.querySelectorAll('a[href^="#"]'));
    var sections = navLinks.map(function (a) {
      return document.querySelector(a.getAttribute('href'));
    }).filter(Boolean);

    function setActive(id) {
      navLinks.forEach(function (a) {
        a.classList.toggle('active', a.getAttribute('href') === '#' + id);
      });
    }

    if ('IntersectionObserver' in window && sections.length) {
      var spy = new IntersectionObserver(function (entries) {
        entries.forEach(function (entry) {
          if (entry.isIntersecting) setActive(entry.target.id);
        });
      }, { rootMargin: '-40% 0px -55% 0px', threshold: 0 });
      sections.forEach(function (s) { spy.observe(s); });
    }
  }

  function initReveal() {
    var els = Array.prototype.slice.call(document.querySelectorAll('.reveal'));
    if (!els.length) return;
    if (!('IntersectionObserver' in window) || reduceMotion) {
      els.forEach(function (el) { el.classList.add('in'); });
      return;
    }
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (entry) {
        if (entry.isIntersecting) {
          entry.target.classList.add('in');
          io.unobserve(entry.target);
        }
      });
    }, { rootMargin: '0px 0px -8% 0px', threshold: 0.08 });
    els.forEach(function (el) { io.observe(el); });
  }

  /* ==========================================================================
     Graphique principal : scores par échéance
     ========================================================================== */

  var leadState = { varId: 't2m', metric: 'rmse', idx: 11 };
  function currentVarIndex() {
    return DATA.meta.variables.indexOf(leadState.varId);
  }

  var leadDims = null;

  function renderLeadChart() {
    var host = byId('lead-chart');
    if (!host || !DATA) return;
    var leads = DATA.meta.lead_times_hours;
    var vi = currentVarIndex();
    var meta = VARS[leadState.varId];
    var metric = leadState.metric;
    var compact = host.clientWidth > 0 && host.clientWidth < 560;
    var W = compact ? 430 : 760;
    var H = compact ? 320 : 340;
    var PAD = compact ? { l: 46, r: 12, t: 16, b: 38 } : { l: 64, r: 18, t: 16, b: 42 };

    var keys = metric === 'acc'
      ? ['unet', 'linear', 'persistence']
      : ['unet', 'linear', 'persistence', 'climatology'];

    var series = keys.map(function (key) {
      return {
        key: key,
        label: LABELS[key],
        color: COLORS[key],
        values: leads.map(function (_, i) {
          var v = DATA.methods[key][metric][i][vi];
          return (v === null || v === undefined || isNaN(v)) ? null : v;
        })
      };
    }).filter(function (s) {
      return s.values.some(function (v) { return v !== null; });
    });

    var maxVal = 0;
    series.forEach(function (s) {
      s.values.forEach(function (v) {
        if (v !== null && v > maxVal) maxVal = v;
      });
    });
    var scale = metric === 'acc'
      ? niceScale(0, Math.max(1, maxVal), 4)
      : niceScale(0, maxVal * 1.06, 4);

    var plotW = W - PAD.l - PAD.r;
    var plotH = H - PAD.t - PAD.b;
    var n = leads.length;

    function x(i) {
      return PAD.l + (i / (n - 1)) * plotW;
    }
    function y(v) {
      return PAD.t + (1 - (v - scale.lo) / (scale.hi - scale.lo)) * plotH;
    }

    var dec = decimalsForTicks(scale.ticks);
    var fs = compact ? 11.5 : 11.5;
    var parts = [];
    parts.push('<svg viewBox="0 0 ' + W + ' ' + H + '" role="presentation" focusable="false">');

    // Dégradé sous la courbe U-Net
    parts.push('<defs><linearGradient id="unet-fill" x1="0" y1="0" x2="0" y2="1">' +
      '<stop offset="0%" stop-color="#4fe3c1" stop-opacity="0.22"/>' +
      '<stop offset="100%" stop-color="#4fe3c1" stop-opacity="0"/>' +
      '</linearGradient></defs>');

    // Grille horizontale
    scale.ticks.forEach(function (t) {
      var yy = y(t).toFixed(1);
      parts.push('<line x1="' + PAD.l + '" y1="' + yy + '" x2="' + (W - PAD.r) + '" y2="' + yy +
        '" stroke="rgba(148,184,220,' + (t === scale.lo ? '0.34' : '0.11') + ')" stroke-width="1"/>');
      parts.push('<text x="' + (PAD.l - 8) + '" y="' + (parseFloat(yy) + 4) +
        '" text-anchor="end" font-family="ui-monospace,Consolas,monospace" font-size="' + fs + '" fill="#8ea4bc">' +
        fmtTick(t, dec) + '</text>');
    });

    // Axe des échéances
    leads.forEach(function (lead, i) {
      var show = compact ? (lead === 6 || lead % 24 === 0) : (lead === 6 || lead % 12 === 0);
      if (!show) return;
      var xx = x(i).toFixed(1);
      parts.push('<line x1="' + xx + '" y1="' + (H - PAD.b) + '" x2="' + xx + '" y2="' + (H - PAD.b + 5) +
        '" stroke="rgba(148,184,220,0.4)" stroke-width="1"/>');
      parts.push('<text x="' + xx + '" y="' + (H - PAD.b + 20) +
        '" text-anchor="middle" font-family="ui-monospace,Consolas,monospace" font-size="' + fs + '" fill="#8ea4bc">' +
        lead + ' h</text>');
    });

    // Titre de l'axe Y (en haut à droite)
    parts.push('<text x="' + (W - PAD.r) + '" y="' + (PAD.t - 3) + '" text-anchor="end" font-family="ui-monospace,Consolas,monospace" font-size="10" letter-spacing="1.1" fill="#6b829c">' +
      (metric === 'acc' ? 'ACC' : 'RMSE (' + meta.unit + ')') + '</text>');

    // Aire sous le U-Net (RMSE uniquement)
    var unet = series.filter(function (s) { return s.key === 'unet'; })[0];
    if (unet && metric === 'rmse') {
      var pts = unet.values.map(function (v, i) {
        return [x(i), y(v === null ? 0 : v)];
      });
      var area = polyline(pts) + ' L' + x(n - 1).toFixed(1) + ' ' + (H - PAD.b) +
        ' L' + x(0).toFixed(1) + ' ' + (H - PAD.b) + ' Z';
      parts.push('<path d="' + area + '" fill="url(#unet-fill)"/>');
    }

    // Courbes
    series.forEach(function (s) {
      var segs = [];
      var cur = [];
      s.values.forEach(function (v, i) {
        if (v === null) {
          if (cur.length) { segs.push(cur); cur = []; }
          return;
        }
        cur.push([x(i), y(v)]);
      });
      if (cur.length) segs.push(cur);
      segs.forEach(function (seg) {
        parts.push('<path d="' + polyline(seg) + '" fill="none" stroke="' + s.color +
          '" stroke-width="' + (s.key === 'unet' ? 2.8 : 2) + '" stroke-linecap="round" stroke-linejoin="round"' +
          (s.key === 'unet' ? '' : ' opacity="0.9"') + '/>');
      });
    });

    // Repère d'échéance sélectionnée
    var sx = x(leadState.idx).toFixed(1);
    parts.push('<line x1="' + sx + '" y1="' + PAD.t + '" x2="' + sx + '" y2="' + (H - PAD.b) +
      '" stroke="rgba(233,241,249,0.42)" stroke-width="1" stroke-dasharray="4 4"/>');

    series.forEach(function (s) {
      var v = s.values[leadState.idx];
      if (v === null) return;
      parts.push('<circle cx="' + sx + '" cy="' + y(v).toFixed(1) + '" r="' + (s.key === 'unet' ? 5.5 : 4) +
        '" fill="' + s.color + '" stroke="#0a1627" stroke-width="2"/>');
    });

    // Libellé de l'échéance sélectionnée, en bas du repère
    var pillText = leads[leadState.idx] + ' h';
    var pillW = 46;
    var pillX = clamp(parseFloat(sx), PAD.l + pillW / 2, W - PAD.r - pillW / 2);
    parts.push('<g transform="translate(' + (pillX - pillW / 2).toFixed(1) + ',' + (H - PAD.b - 28) + ')">' +
      '<rect width="' + pillW + '" height="20" rx="10" fill="#e9f1f9"/>' +
      '<text x="' + (pillW / 2) + '" y="14" text-anchor="middle" font-family="ui-monospace,Consolas,monospace" font-size="11" font-weight="700" fill="#06101d">' +
      pillText + '</text></g>');

    // Zone de survol
    parts.push('<rect class="hover-zone" x="' + PAD.l + '" y="' + PAD.t + '" width="' + plotW + '" height="' + plotH +
      '" fill="transparent" style="cursor: crosshair"/>');
    parts.push('</svg>');

    host.innerHTML = parts.join('');
    leadDims = { W: W, padL: PAD.l, plotW: plotW, n: n };

    // Légende
    var legend = byId('chart-legend');
    if (legend) {
      legend.innerHTML = series.map(function (s) {
        return '<span><i style="background:' + s.color + '"></i>' + s.label + '</span>';
      }).join('');
    }

    // Interaction de survol
    var svg = host.querySelector('svg');
    var zone = host.querySelector('.hover-zone');
    if (zone) {
      zone.addEventListener('pointermove', function (evt) {
        if (!leadDims) return;
        var rect = svg.getBoundingClientRect();
        var px = ((evt.clientX - rect.left) / rect.width) * leadDims.W;
        var idx = Math.round(((px - leadDims.padL) / leadDims.plotW) * (leadDims.n - 1));
        setLeadIdx(clamp(idx, 0, leadDims.n - 1));
      });
    }
  }

  function setLeadIdx(idx) {
    if (idx === leadState.idx) return;
    leadState.idx = idx;
    var leads = DATA.meta.lead_times_hours;
    var slider = byId('lead-slider');
    var out = byId('lead-output');
    if (slider && Number(slider.value) !== idx) slider.value = String(idx);
    if (slider) {
      slider.style.setProperty('--pct', (idx / (leads.length - 1)) * 100 + '%');
      slider.setAttribute('aria-valuetext', leads[idx] + ' heures');
    }
    if (out) out.textContent = leads[idx] + ' h';
    renderLeadChart();
    renderReadout();
    highlightTableRow();
  }

  function highlightTableRow() {
    var rows = document.querySelectorAll('#resultats > .wrap > .table-wrap tbody tr');
    var vi = currentVarIndex();
    Array.prototype.forEach.call(rows, function (row, i) {
      row.classList.toggle('active-var', i === vi);
    });
  }

  function renderReadout() {
    var host = byId('readout');
    var verdict = byId('verdict');
    if (!host) return;
    var vi = currentVarIndex();
    var meta = VARS[leadState.varId];
    var lead = DATA.meta.lead_times_hours[leadState.idx];
    var metric = leadState.metric;

    var keys = metric === 'acc'
      ? ['unet', 'linear', 'persistence']
      : ['unet', 'linear', 'persistence', 'climatology'];

    function val(key) {
      var v = DATA.methods[key][metric][leadState.idx][vi];
      return (v === null || v === undefined || isNaN(v)) ? null : v;
    }

    host.innerHTML = keys.map(function (key) {
      var v = val(key);
      return '<div class="readout-item' + (key === 'unet' ? ' primary' : '') + '">' +
        '<div class="readout-name"><i class="dot" style="background:' + COLORS[key] + '"></i>' + LABELS[key] + '</div>' +
        '<div class="readout-value">' + fmt(v) + '<small>' + (metric === 'acc' ? 'ACC' : meta.unit) + '</small></div>' +
        '</div>';
    }).join('');

    if (!verdict) return;
    var u = val('unet');
    var p = val('persistence');
    var baselines = ['linear', 'persistence', 'climatology'].map(function (k) {
      return { key: k, v: val(k) };
    }).filter(function (b) { return b.v !== null; });

    verdict.classList.remove('good', 'bad');
    var text;

    if (metric === 'acc') {
      var others = baselines.concat().sort(function (a, b) { return b.v - a.v; });
      var bestAcc = others[0];
      text = 'À ' + lead + ' h, le U-Net atteint une ACC de <strong>' + fmt(u) + '</strong> contre <strong>' +
        fmt(p) + '</strong> pour la persistance. ';
      if (bestAcc && bestAcc.v > u + 1e-9) {
        text += LABELS[bestAcc.key] + ' fait mieux (' + fmt(bestAcc.v) + ').';
      } else {
        text += 'C’est la meilleure ACC parmi les méthodes affichées.';
        verdict.classList.add('good');
      }
    } else {
      var delta = ((p - u) / p) * 100;
      var bestBase = baselines.concat().sort(function (a, b) { return a.v - b.v; })[0];
      if (u <= p) {
        text = 'À ' + lead + ' h, le U-Net réduit la RMSE de <strong>' + fmt(Math.abs(delta), 2) +
          ' %</strong> par rapport à la persistance (' + fmt(u) + ' ' + meta.unit + ' contre ' +
          fmt(p) + '). ';
        if (bestBase && u <= bestBase.v + 1e-9) {
          text += 'C’est aussi la meilleure des quatre méthodes à cette échéance.';
          verdict.classList.add('good');
        } else if (bestBase) {
          text += 'La meilleure méthode à cette échéance reste <strong>' + LABELS[bestBase.key] +
            '</strong> (' + fmt(bestBase.v) + ' ' + meta.unit + ').';
        }
      } else {
        text = 'À ' + lead + ' h, le U-Net fait moins bien que la persistance : RMSE de <strong>' +
          fmt(u) + ' ' + meta.unit + '</strong> contre ' + fmt(p) + ' (' + fmt(Math.abs(delta), 2) +
          ' % de plus). ';
        if (bestBase) {
          text += 'Meilleure méthode ici : <strong>' + LABELS[bestBase.key] + '</strong> (' +
            fmt(bestBase.v) + ' ' + meta.unit + ').';
        }
        verdict.classList.add('bad');
      }
    }
    verdict.innerHTML = text;
  }

  function initLeadChart() {
    if (!DATA) return;
    var tabs = byId('var-tabs');
    var metricToggle = byId('metric-toggle');
    var slider = byId('lead-slider');
    var desc = byId('var-desc');
    if (!tabs || !slider) return;

    function updateDesc() {
      var meta = VARS[leadState.varId];
      if (desc) {
        desc.innerHTML = meta.desc + ' <span class="mono" style="color:var(--faint)">Unité : ' + meta.unit + '.</span>';
      }
    }

    tabs.addEventListener('click', function (e) {
      var btn = e.target.closest('button[data-var]');
      if (!btn) return;
      leadState.varId = btn.getAttribute('data-var');
      Array.prototype.forEach.call(tabs.querySelectorAll('button'), function (b) {
        b.setAttribute('aria-pressed', String(b === btn));
      });
      updateDesc();
      renderLeadChart();
      renderReadout();
      highlightTableRow();
    });

    if (metricToggle) {
      metricToggle.addEventListener('click', function (e) {
        var btn = e.target.closest('button[data-metric]');
        if (!btn) return;
        leadState.metric = btn.getAttribute('data-metric');
        Array.prototype.forEach.call(metricToggle.querySelectorAll('button'), function (b) {
          b.setAttribute('aria-pressed', String(b === btn));
        });
        renderLeadChart();
        renderReadout();
      });
    }

    slider.addEventListener('input', function () {
      setLeadIdx(parseInt(slider.value, 10));
    });

    updateDesc();
    var last = DATA.meta.lead_times_hours.length - 1;
    slider.style.setProperty('--pct', '100%');
    slider.setAttribute('aria-valuetext', DATA.meta.lead_times_hours[last] + ' heures');
    renderLeadChart();
    renderReadout();
    highlightTableRow();
  }

  /* ==========================================================================
     Rollout 30 jours : RMSE (échelle log) et dérive de t2m
     ========================================================================== */

  var rolloutState = { varId: 't2m' };

  function renderRolloutChart() {
    var host = byId('rollout-chart');
    if (!host || !DATA) return;
    var roll = DATA.rollout;
    var vi = DATA.meta.variables.indexOf(rolloutState.varId);
    var meta = VARS[rolloutState.varId];
    var days = roll.lead_days;
    var unet = roll.rmse_unet.map(function (row) { return row[vi]; });
    var pers = roll.rmse_persistence.map(function (row) { return row[vi]; });
    var maxDay = days[days.length - 1];

    var minPos = Infinity;
    unet.concat(pers).forEach(function (v) {
      if (v > 0 && v < minPos) minPos = v;
    });
    var maxVal = Math.max.apply(null, unet.concat(pers));
    var yLo = Math.pow(10, Math.floor(Math.log10(minPos * 0.8)));
    var yHi = Math.pow(10, Math.ceil(Math.log10(maxVal * 1.25)));
    if (yHi / yLo < 10) yHi = yLo * 10;

    var compact = host.clientWidth > 0 && host.clientWidth < 520;
    var w = compact ? 400 : 640;
    var h = compact ? 330 : 360;
    var pad = compact ? { l: 44, r: 12, t: 20, b: 40 } : { l: 66, r: 18, t: 18, b: 44 };
    var plotW = w - pad.l - pad.r;
    var plotH = h - pad.t - pad.b;
    var lyLo = Math.log10(yLo);
    var lyHi = Math.log10(yHi);

    function x(d) { return pad.l + (d / maxDay) * plotW; }
    function y(v) { return pad.t + (1 - (Math.log10(v) - lyLo) / (lyHi - lyLo)) * plotH; }

    var ticks = logTicks(yLo, yHi);
    var parts = [];
    parts.push('<svg viewBox="0 0 ' + w + ' ' + h + '" role="presentation" focusable="false">');

    ticks.forEach(function (t) {
      var yy = y(t).toFixed(1);
      parts.push('<line x1="' + pad.l + '" y1="' + yy + '" x2="' + (w - pad.r) + '" y2="' + yy +
        '" stroke="rgba(148,184,220,0.12)" stroke-width="1"/>');
      var label = t >= 1 ? fmt(t, 3).replace(/,0+$/, '') : t.toLocaleString('fr-FR', { maximumFractionDigits: 3 });
      parts.push('<text x="' + (pad.l - 8) + '" y="' + (parseFloat(yy) + 4) +
        '" text-anchor="end" font-family="ui-monospace,Consolas,monospace" font-size="11.5" fill="#8ea4bc">' + label + '</text>');
    });

    for (var d = 0; d <= maxDay; d += 5) {
      var xx = x(d).toFixed(1);
      parts.push('<line x1="' + xx + '" y1="' + pad.t + '" x2="' + xx + '" y2="' + (h - pad.b) +
        '" stroke="rgba(148,184,220,0.06)" stroke-width="1"/>');
      parts.push('<text x="' + xx + '" y="' + (h - pad.b + 19) +
        '" text-anchor="middle" font-family="ui-monospace,Consolas,monospace" font-size="11.5" fill="#8ea4bc">' + d + ' j</text>');
    }

    parts.push('<text x="' + (w - pad.r) + '" y="' + (pad.t - 4) + '" text-anchor="end" font-family="ui-monospace,Consolas,monospace" font-size="10" letter-spacing="1.1" fill="#6b829c">RMSE (' + meta.unit + ') · LOG</text>');

    // Seuils de lecture : 1, 5, 10 jours
    [1, 5, 10].forEach(function (day) {
      var xx = x(day).toFixed(1);
      parts.push('<line x1="' + xx + '" y1="' + pad.t + '" x2="' + xx + '" y2="' + (h - pad.b) +
        '" stroke="rgba(233,241,249,0.2)" stroke-width="1" stroke-dasharray="3 5"/>');
      parts.push('<text x="' + (parseFloat(xx) + 4) + '" y="' + (pad.t + 12) +
        '" font-family="ui-monospace,Consolas,monospace" font-size="10.5" fill="#8ea4bc">' + day + ' j</text>');
    });

    var persPts = days.map(function (dd, i) { return [x(dd), y(pers[i])]; });
    var unetPts = days.map(function (dd, i) { return [x(dd), y(unet[i])]; });

    parts.push('<path d="' + polyline(persPts) + '" fill="none" stroke="' + COLORS.persistence + '" stroke-width="2.2" stroke-linejoin="round"/>');
    parts.push('<path d="' + polyline(unetPts) + '" fill="none" stroke="' + COLORS.unet + '" stroke-width="2.8" stroke-linejoin="round"/>');

    // Points remarquables à 1, 5, 10 et 30 jours
    [1, 5, 10, maxDay].forEach(function (day) {
      var i = days.findIndex(function (dd) { return Math.abs(dd - day) < 0.01; });
      if (i < 0) return;
      parts.push('<circle cx="' + x(days[i]).toFixed(1) + '" cy="' + y(unet[i]).toFixed(1) + '" r="4" fill="' + COLORS.unet + '" stroke="#0a1627" stroke-width="2"/>');
      parts.push('<circle cx="' + x(days[i]).toFixed(1) + '" cy="' + y(pers[i]).toFixed(1) + '" r="3.4" fill="' + COLORS.persistence + '" stroke="#0a1627" stroke-width="2"/>');
    });

    parts.push('</svg>');
    host.innerHTML = parts.join('');

    var legend = byId('rollout-legend');
    if (legend) {
      legend.innerHTML =
        '<span><i style="background:' + COLORS.unet + '"></i>U-Net · ' + fmt(unet[unet.length - 1]) + ' ' + meta.unit + ' à 30 j</span>' +
        '<span><i style="background:' + COLORS.persistence + '"></i>Persistance · ' + fmt(pers[pers.length - 1]) + ' ' + meta.unit + ' à 30 j</span>';
    }
  }

  function renderDriftChart() {
    var host = byId('drift-chart');
    if (!host || !DATA) return;
    var roll = DATA.rollout;
    var days = roll.lead_days;
    var maxDay = days[days.length - 1];
    var series = [0, 1, 2, 3].map(function (s) {
      return {
        label: SEASONS[s],
        color: SEASON_COLORS[s],
        values: days.map(function (_, i) {
          // Structure : [pas][départ][variable] — t2m est la variable d'indice 0.
          return roll.global_mean_unet[i][s][0] - roll.global_mean_truth[i][s][0];
        })
      };
    });

    var minV = Infinity;
    var maxV = -Infinity;
    series.forEach(function (s) {
      s.values.forEach(function (v) {
        if (v < minV) minV = v;
        if (v > maxV) maxV = v;
      });
    });
    var scale = niceScale(minV, maxV, 4);

    var compact = host.clientWidth > 0 && host.clientWidth < 480;
    var w = compact ? 380 : 560;
    var h = 250;
    var pad = compact ? { l: 40, r: 10, t: 20, b: 32 } : { l: 52, r: 14, t: 22, b: 34 };
    var plotW = w - pad.l - pad.r;
    var plotH = h - pad.t - pad.b;

    function x(d) { return pad.l + (d / maxDay) * plotW; }
    function y(v) { return pad.t + (1 - (v - scale.lo) / (scale.hi - scale.lo)) * plotH; }

    var dec = decimalsForTicks(scale.ticks);
    var parts = [];
    parts.push('<svg viewBox="0 0 ' + w + ' ' + h + '" role="presentation" focusable="false">');
    parts.push('<text x="' + (w - pad.r) + '" y="' + (pad.t - 7) + '" text-anchor="end" font-family="ui-monospace,Consolas,monospace" font-size="10" letter-spacing="1.1" fill="#6b829c">BIAIS MODÈLE − ERA5 (K)</text>');
    scale.ticks.forEach(function (t) {
      var yy = y(t).toFixed(1);
      parts.push('<line x1="' + pad.l + '" y1="' + yy + '" x2="' + (w - pad.r) + '" y2="' + yy +
        '" stroke="' + (t === 0 ? 'rgba(148,184,220,0.38)' : 'rgba(148,184,220,0.11)') + '" stroke-width="1"' +
        (t === 0 ? ' stroke-dasharray="4 4"' : '') + '/>');
      parts.push('<text x="' + (pad.l - 7) + '" y="' + (parseFloat(yy) + 4) +
        '" text-anchor="end" font-family="ui-monospace,Consolas,monospace" font-size="11" fill="#8ea4bc">' +
        fmtTick(t, dec) + '</text>');
    });
    for (var d = 0; d <= maxDay; d += 5) {
      var xx = x(d).toFixed(1);
      parts.push('<text x="' + xx + '" y="' + (h - pad.b + 18) +
        '" text-anchor="middle" font-family="ui-monospace,Consolas,monospace" font-size="11" fill="#8ea4bc">' + d + ' j</text>');
    }
    series.forEach(function (s) {
      var pts = s.values.map(function (v, i) { return [x(days[i]), y(v)]; });
      parts.push('<path d="' + polyline(pts) + '" fill="none" stroke="' + s.color + '" stroke-width="2.2" stroke-linejoin="round"/>');
      var li = s.values.length - 1;
      parts.push('<circle cx="' + x(days[li]).toFixed(1) + '" cy="' + y(s.values[li]).toFixed(1) + '" r="3.5" fill="' + s.color + '" stroke="#0a1627" stroke-width="2"/>');
    });
    parts.push('</svg>');
    host.innerHTML = parts.join('') +
      '<div class="chart-legend">' + series.map(function (s) {
        return '<span><i style="background:' + s.color + '"></i>' + s.label + '</span>';
      }).join('') + '</div>';
  }

  function initRollout() {
    if (!DATA) return;
    var tabs = byId('rollout-var');
    if (tabs) {
      tabs.addEventListener('click', function (e) {
        var btn = e.target.closest('button[data-rvar]');
        if (!btn) return;
        rolloutState.varId = btn.getAttribute('data-rvar');
        Array.prototype.forEach.call(tabs.querySelectorAll('button'), function (b) {
          b.setAttribute('aria-pressed', String(b === btn));
        });
        renderRolloutChart();
      });
    }
    renderRolloutChart();
    renderDriftChart();
  }

  /* ==========================================================================
     Incertitude : barres dispersion / RMSE à 72 h
     ========================================================================== */

  function initUncertainty() {
    var host = byId('ratio-bars');
    if (!host || !DATA) return;
    var ens = DATA.ensemble;
    var MAX = 1.5;
    var last = ens.lead_times_hours.length - 1;
    host.style.setProperty('--ref', (100 / MAX) + '%');
    host.innerHTML = DATA.meta.variables.map(function (id) {
      var v = ens.spread_error_ratio[id][last];
      var pct = clamp((v / MAX) * 100, 0, 100);
      return '<div class="ratio-row">' +
        '<span class="name"><b>' + id + '</b>' + VARS[id].short + '</span>' +
        '<div class="ratio-track"><div class="ratio-fill" style="width:' + pct.toFixed(1) + '%"></div>' +
        '<span class="ratio-ref" style="left:var(--ref)"></span></div>' +
        '<span class="val">' + fmt(v, 2) + '</span>' +
        '</div>';
    }).join('');
  }

  /* ==========================================================================
     Galerie : lightbox
     ========================================================================== */

  function initGallery() {
    var dialog = byId('lightbox');
    if (!dialog || typeof dialog.showModal !== 'function') return;
    var img = byId('lightbox-img');
    var caption = byId('lightbox-caption');
    var closeBtn = byId('lightbox-close');
    var lastTrigger = null;

    Array.prototype.forEach.call(document.querySelectorAll('.fig button[data-full]'), function (btn) {
      btn.addEventListener('click', function () {
        var thumb = btn.querySelector('img');
        img.src = btn.getAttribute('data-full');
        img.alt = thumb ? thumb.alt : '';
        caption.textContent = btn.getAttribute('data-caption') || '';
        lastTrigger = btn;
        dialog.showModal();
      });
    });

    function close() {
      if (dialog.open) dialog.close();
    }

    if (closeBtn) closeBtn.addEventListener('click', close);
    dialog.addEventListener('click', function (e) {
      if (e.target === dialog) close();
    });
    dialog.addEventListener('close', function () {
      if (lastTrigger) lastTrigger.focus();
    });
  }

  /* ==========================================================================
     Copie du bloc de commandes
     ========================================================================== */

  function initCopy() {
    var btn = byId('copy-btn');
    if (!btn) return;
    var label = btn.textContent;
    var timer = null;

    function done(ok) {
      btn.textContent = ok ? 'Copié ✓' : 'Copie impossible';
      clearTimeout(timer);
      timer = setTimeout(function () { btn.textContent = label; }, 2000);
    }

    btn.addEventListener('click', function () {
      var code = byId(btn.getAttribute('data-copy'));
      if (!code) return;
      var text = code.innerText.replace(/\u00a0/g, ' ');
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(text).then(function () { done(true); }, function () { done(fallback(text)); });
      } else {
        done(fallback(text));
      }
    });

    function fallback(text) {
      var ta = document.createElement('textarea');
      ta.value = text;
      ta.setAttribute('readonly', '');
      ta.style.position = 'fixed';
      ta.style.opacity = '0';
      document.body.appendChild(ta);
      ta.select();
      var ok = false;
      try { ok = document.execCommand('copy'); } catch (err) { ok = false; }
      document.body.removeChild(ta);
      return ok;
    }
  }

  /* ==========================================================================
     Canvas du hero : contours atmosphériques animés
     ========================================================================== */

  function initHeroCanvas() {
    var canvas = byId('atmo-canvas');
    if (!canvas || !canvas.getContext) return;
    var ctx = canvas.getContext('2d');
    var w = 0;
    var h = 0;
    var dpr = 1;
    var visible = true;
    var rafId = null;
    var start = null;

    function resize() {
      var rect = canvas.getBoundingClientRect();
      if (!rect.width || !rect.height) return;
      dpr = Math.min(window.devicePixelRatio || 1, 2);
      w = rect.width;
      h = rect.height;
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }

    function contour(u, k, t) {
      return 0.5 * Math.sin(u * 5.6 + t * (0.35 + k * 0.04) + k * 1.1) +
        0.28 * Math.sin(u * 11.3 - t * (0.5 + k * 0.03) + k * 2.3) +
        0.2 * Math.sin(u * 2.6 + k * 0.8 - t * 0.16) +
        0.12 * Math.sin(u * 17.0 + t * 0.3 + k * 0.5);
    }

    function draw(ts) {
      if (!w || !h) return;
      if (start === null) start = ts || 0;
      var time = reduceMotion ? 0 : ((ts || 0) - start) / 1000;

      ctx.clearRect(0, 0, w, h);

      // Halo de fond
      var glow = ctx.createRadialGradient(w * 0.62, h * 0.4, 8, w * 0.55, h * 0.5, Math.max(w, h) * 0.72);
      glow.addColorStop(0, 'rgba(79,227,193,0.20)');
      glow.addColorStop(0.45, 'rgba(106,169,255,0.08)');
      glow.addColorStop(1, 'rgba(6,15,28,0)');
      ctx.fillStyle = glow;
      ctx.fillRect(0, 0, w, h);

      // Graticule
      ctx.strokeStyle = 'rgba(148,184,220,0.09)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      for (var i = 1; i < 8; i++) {
        var gx = (w * i) / 8;
        ctx.moveTo(gx, 50);
        ctx.lineTo(gx, h - 42);
      }
      for (var j = 1; j < 5; j++) {
        var gy = 50 + ((h - 92) * j) / 5;
        ctx.moveTo(0, gy);
        ctx.lineTo(w, gy);
      }
      ctx.stroke();

      // Lignes de contour
      var top = 66;
      var bottom = h - 62;
      var count = 7;
      for (var k = 0; k < count; k++) {
        var base = top + (k / (count - 1)) * (bottom - top);
        var amp = Math.min(34, (bottom - top) * 0.085);
        ctx.beginPath();
        for (var px = 0; px <= w; px += 5) {
          var u = px / w;
          var py = base + contour(u, k, time) * amp;
          if (px === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        var grad = ctx.createLinearGradient(0, 0, w, 0);
        var a1 = 0.20 + 0.06 * Math.sin(k * 1.7);
        grad.addColorStop(0, 'rgba(79,227,193,0)');
        grad.addColorStop(0.22, 'rgba(79,227,193,' + a1.toFixed(3) + ')');
        grad.addColorStop(0.6, 'rgba(106,169,255,0.30)');
        grad.addColorStop(1, 'rgba(106,169,255,0)');
        ctx.strokeStyle = grad;
        ctx.lineWidth = k === 3 ? 1.9 : 1.1;
        ctx.stroke();
      }

      // Anomalie chaude mobile
      var hx = w * (0.6 + 0.13 * Math.sin(time * 0.32));
      var hy = h * (0.42 + 0.1 * Math.cos(time * 0.27));
      var hot = ctx.createRadialGradient(hx, hy, 0, hx, hy, Math.min(w, h) * 0.3);
      hot.addColorStop(0, 'rgba(245,184,75,0.46)');
      hot.addColorStop(0.45, 'rgba(245,184,75,0.14)');
      hot.addColorStop(1, 'rgba(245,184,75,0)');
      ctx.fillStyle = hot;
      ctx.beginPath();
      ctx.arc(hx, hy, Math.min(w, h) * 0.3, 0, Math.PI * 2);
      ctx.fill();

      // Anomalie froide
      var cx = w * (0.24 + 0.08 * Math.cos(time * 0.24 + 1));
      var cy = h * (0.6 + 0.08 * Math.sin(time * 0.3));
      var cold = ctx.createRadialGradient(cx, cy, 0, cx, cy, Math.min(w, h) * 0.32);
      cold.addColorStop(0, 'rgba(106,169,255,0.34)');
      cold.addColorStop(0.5, 'rgba(106,169,255,0.1)');
      cold.addColorStop(1, 'rgba(106,169,255,0)');
      ctx.fillStyle = cold;
      ctx.beginPath();
      ctx.arc(cx, cy, Math.min(w, h) * 0.32, 0, Math.PI * 2);
      ctx.fill();

      // Point de grille pulsant
      var ringR = 6 + 5 * (0.5 + 0.5 * Math.sin(time * 1.8));
      ctx.strokeStyle = 'rgba(233,241,249,' + (0.5 - 0.3 * Math.sin(time * 1.8) * 0.5).toFixed(3) + ')';
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.arc(hx, hy, ringR + 4, 0, Math.PI * 2);
      ctx.stroke();
      ctx.fillStyle = '#e9f1f9';
      ctx.beginPath();
      ctx.arc(hx, hy, 3.4, 0, Math.PI * 2);
      ctx.fill();
    }

    function loop(ts) {
      draw(ts);
      if (!reduceMotion && visible && !document.hidden) {
        rafId = window.requestAnimationFrame(loop);
      } else {
        rafId = null;
      }
    }

    function play() {
      if (rafId !== null) return;
      if (reduceMotion || !visible || document.hidden) {
        draw(null);
        return;
      }
      rafId = window.requestAnimationFrame(loop);
    }

    function stop() {
      if (rafId !== null) {
        window.cancelAnimationFrame(rafId);
        rafId = null;
      }
    }

    var resizeTimer = null;
    window.addEventListener('resize', function () {
      clearTimeout(resizeTimer);
      resizeTimer = setTimeout(function () {
        resize();
        draw(null);
      }, 120);
    });

    if ('IntersectionObserver' in window) {
      new IntersectionObserver(function (entries) {
        visible = entries[0].isIntersecting;
        if (visible) play();
        else stop();
      }, { threshold: 0.02 }).observe(canvas);
    }

    document.addEventListener('visibilitychange', function () {
      if (document.hidden) stop();
      else if (visible) play();
    });

    resize();
    draw(null);
    play();
  }

  /* ---------- Initialisation ---------- */

  function initChartResize() {
    var timer = null;
    window.addEventListener('resize', function () {
      clearTimeout(timer);
      timer = setTimeout(function () {
        if (!DATA) return;
        renderLeadChart();
        renderRolloutChart();
        renderDriftChart();
      }, 180);
    });
  }

  function init() {
    initNav();
    initReveal();
    initLeadChart();
    initRollout();
    initChartResize();
    initUncertainty();
    initGallery();
    initCopy();
    initHeroCanvas();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
