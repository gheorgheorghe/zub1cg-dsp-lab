// IMU HOOTL — Theme, Config Sync, Scenario Strips, HUD, FDI & Hardware Controls
function applyTheme(mode, syncMap) {
  themeMode = (mode === 'dark') ? 'dark' : 'light';
  C = PALETTES[themeMode];
  document.documentElement.dataset.theme = themeMode;
  const btn = document.getElementById('btnTheme');
  if (btn) btn.textContent = themeMode === 'dark' ? 'Light Mode' : 'Dark Mode';
  const prevMapStyle = mapStyle;
  if (syncMap) {
    if (themeMode === 'dark' && (mapStyle === 'open-street-map' || mapStyle === 'carto-positron')) {
      mapStyle = 'carto-darkmatter';
      document.getElementById('selMapStyle').value = mapStyle;
    } else if (themeMode === 'light' && mapStyle === 'carto-darkmatter') {
      mapStyle = 'open-street-map';
      document.getElementById('selMapStyle').value = mapStyle;
    }
  } else {
    document.getElementById('selMapStyle').value = mapStyle;
  }
  if (mapStyle !== prevMapStyle && typeof Plotly !== 'undefined') {
    const mapEl = document.getElementById('plotMap');
    if (mapEl) { try { Plotly.purge(mapEl); } catch (e) {} }
  }
  try { localStorage.setItem('imu_cockpit_theme', themeMode); } catch (e) {}
  if (lastState) renderState(lastState);
  if (typeof window.onFtrtThemeOrState === 'function') window.onFtrtThemeOrState(lastState);
}
applyTheme(themeMode, false);

document.getElementById('btnTheme').addEventListener('click', () => {
  applyTheme(themeMode === 'dark' ? 'light' : 'dark', true);
});
function syncAdvToggleBtn() {
  const a1 = document.getElementById('accPlRegs');
  const a2 = document.getElementById('accNavFusion');
  const anyOpen = Boolean((a1 && a1.open) || (a2 && a2.open));
  const btn = document.getElementById('btnToggleRail');
  if (btn) btn.textContent = anyOpen ? 'Collapse FPGA & Nav' : 'Expand FPGA & Nav';
}
document.getElementById('btnToggleRail').addEventListener('click', () => {
  const a1 = document.getElementById('accPlRegs');
  const a2 = document.getElementById('accNavFusion');
  const anyOpen = Boolean((a1 && a1.open) || (a2 && a2.open));
  if (a1) a1.open = !anyOpen;
  if (a2) a2.open = !anyOpen;
  syncAdvToggleBtn();
});
['accPlRegs', 'accNavFusion'].forEach(id => {
  const el = document.getElementById(id);
  if (el) el.addEventListener('toggle', syncAdvToggleBtn);
});
syncAdvToggleBtn();

async function postCfg(body) {
  cfgInFlight += 1;
  try {
    const opts = {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body)
    };
    if (typeof AbortSignal !== 'undefined' && AbortSignal.timeout) {
      opts.signal = AbortSignal.timeout(4000);
    }
    const r = await fetch('/api/config', opts);
    if (r.ok) {
      const res = await r.json();
      if (res && res.cfg) {
        syncDropdowns(res.cfg, true);
        if (lastState) {
          lastState.cfg = res.cfg;
          renderAdevAndSpec(lastState);
          renderIrPerfAndSpec(lastState);
        }
      }
      return res;
    }
  } catch (e) {
    const pm = document.getElementById('pillMode');
    pm.textContent = 'CMD RETRY: ' + (e && e.name ? e.name : 'network');
    pm.className = 'pill warn';
  } finally {
    cfgInFlight = Math.max(0, cfgInFlight - 1);
  }
  return null;
}

function syncQuickTryChips(activeSc) {
  document.querySelectorAll('#quickTryRow .quick-chip').forEach(btn => {
    btn.classList.toggle('active', btn.dataset.sc === activeSc);
  });
}
document.getElementById('selScenario').addEventListener('change', e => {
  syncQuickTryChips(e.target.value);
  const lbl = document.getElementById('lblMapTitle');
  if (lbl) lbl.textContent = 'Loading ' + e.target.options[e.target.selectedIndex].text + '…';
  postCfg({ scenario: e.target.value });
});
const selEnduranceEl = document.getElementById('selEndurance');
if (selEnduranceEl) {
  selEnduranceEl.addEventListener('change', e => {
    const ext = (e.target.value === 'true');
    const lbl = document.getElementById('lblMapTitle');
    if (lbl) lbl.textContent = ext ? 'Loading Extended / Endurance mission…' : 'Loading Standard mission…';
    postCfg({ endurance_mode: ext });
  });
}
document.querySelectorAll('#quickTryRow .quick-chip').forEach(btn => {
  btn.addEventListener('click', () => {
    const sc = btn.dataset.sc;
    if (!sc) return;
    const sel = document.getElementById('selScenario');
    if (sel && sel.value !== sc) sel.value = sc;
    awaitingResetGen = lastResetGen;
    mapZoomRev += 1;
    syncQuickTryChips(sc);
    postCfg({ scenario: sc });
  });
});

const MISSION_PHASES = {
  booster_rtls: [
    { label: '180° FLIP', t0: 0, t1: 26, tone: 'amber' },
    { label: 'BOOSTBACK BURN', t0: 26, t1: 60, tone: '' },
    { label: 'APOGEE COAST (82 km)', t0: 60, t1: 160, tone: '' },
    { label: 'ENTRY BURN · PLASMA BLACKOUT', t0: 160, t1: 210, tone: 'warn' },
    { label: 'GRID-FIN GLIDE', t0: 210, t1: 268, tone: '' },
    { label: 'HOVER-SLAM · LZ-1', t0: 268, t1: 9999, tone: 'live' }
  ],
  lunar_lander: [
    { label: 'PDI BRAKING (15 km · 1/6 g)', t0: 0, t1: 95, tone: 'amber' },
    { label: 'PITCH-OVER & TRN LOCK', t0: 95, t1: 155, tone: '' },
    { label: 'HAZARD-AVOIDANCE DIVERT', t0: 155, t1: 205, tone: 'warn' },
    { label: 'SHACKLETON RIM TOUCHDOWN', t0: 205, t1: 9999, tone: 'live' }
  ],
  hypersonic_hgv: [
    { label: 'ENTRY INTERFACE (M8.6)', t0: 0, t1: 35, tone: 'amber' },
    { label: 'PLASMA BLACKOUT (187 W/cm²)', t0: 35, t1: 348, tone: 'warn' },
    { label: 'EQUILIBRIUM GLIDE', t0: 348, t1: 640, tone: '' },
    { label: 'EDWARDS TAEM GATE', t0: 640, t1: 9999, tone: 'live' }
  ],
  mars_moi_fleet: [
    { label: 'B-PLANE APPROACH', t0: 0, t1: 160, tone: '' },
    { label: 'ECLIPSE BLACKOUT', t0: 160, t1: 180, tone: 'warn' },
    { label: 'MOI FINITE BURN (980 N)', t0: 180, t1: 480, tone: 'amber' },
    { label: 'PERIAPSIS CAPTURE (e < 1)', t0: 480, t1: 750, tone: 'live' },
    { label: '8-SAT FLEET PLANE SPLIT', t0: 750, t1: 9999, tone: 'live' }
  ],
  wingsuit: [
    { label: 'CLIFF EXIT (1,656 m)', t0: 0, t1: 14, tone: 'amber' },
    { label: 'PROXIMITY GLIDE · CLIFF SHADOW', t0: 14, t1: 82, tone: 'warn' },
    { label: '5g CANOPY FLARE', t0: 82, t1: 96, tone: 'amber' },
    { label: 'MEADOW LANDING', t0: 96, t1: 9999, tone: 'live' }
  ],
  submarine: [
    { label: 'SUBMERGED DEPART · DVL LOCK', t0: 0, t1: 650, tone: 'live' },
    { label: 'CANYON DESCENT (-320 m)', t0: 650, t1: 1900, tone: '' },
    { label: 'DEEP TRENCH · NO DVL / NO GNSS', t0: 1900, t1: 3900, tone: 'warn' },
    { label: 'PERISCOPE ASCENT (-26 m)', t0: 3900, t1: 9999, tone: 'live' }
  ],
  bqm: [
    { label: 'VANDENBERG LAUNCH', t0: 0, t1: 45, tone: 'live' },
    { label: 'PACIFIC RACETRACKS (GNSS DENIED)', t0: 45, t1: 475, tone: 'warn' },
    { label: 'SPLASHDOWN DESCENT', t0: 475, t1: 9999, tone: 'amber' }
  ],
  t38: [
    { label: 'EDWARDS TAKEOFF', t0: 0, t1: 33, tone: 'live' },
    { label: '720° DOUBLE ROLL (330 °/s)', t0: 33, t1: 41, tone: 'warn' },
    { label: '6.5g VERTICAL LOOP', t0: 41, t1: 71, tone: 'amber' },
    { label: 'IMMELMANN', t0: 71, t1: 93, tone: 'amber' },
    { label: 'SPLIT-S DIVE', t0: 93, t1: 114, tone: 'warn' },
    { label: 'CUBAN-8', t0: 114, t1: 173, tone: 'amber' },
    { label: '4-PT ROLL & 6g BFM', t0: 173, t1: 226, tone: 'warn' },
    { label: 'EDWARDS RECOVERY', t0: 226, t1: 9999, tone: 'live' }
  ],
  sf_ggb: [
    { label: 'EMBARCADERO & MARINA', t0: 0, t1: 245, tone: 'live' },
    { label: 'PRESIDIO TUNNEL · BLACKOUT', t0: 245, t1: 295, tone: 'warn' },
    { label: 'GOLDEN GATE BRIDGE', t0: 295, t1: 475, tone: 'live' },
    { label: 'ROBIN WILLIAMS TUNNEL · BLACKOUT', t0: 475, t1: 560, tone: 'warn' },
    { label: 'SAUSALITO WATERFRONT', t0: 560, t1: 9999, tone: 'live' }
  ],
  stelvio: [
    { label: 'TRAFOI APPROACH', t0: 0, t1: 180, tone: 'live' },
    { label: '48 ALPINE HAIRPINS', t0: 180, t1: 780, tone: 'amber' },
    { label: 'STELVIO SUMMIT (2,752 m)', t0: 780, t1: 9999, tone: 'live' }
  ],
  pikes_peak: [
    { label: 'TOLL GATE & FOREST', t0: 0, t1: 320, tone: 'live' },
    { label: 'GLEN COVE SWITCHBACKS', t0: 320, t1: 720, tone: 'amber' },
    { label: '4,289 m SUMMIT PUSH', t0: 720, t1: 9999, tone: 'live' }
  ],
  satellite: [
    { label: 'CALIFORNIA AOS PASS', t0: 0, t1: 120, tone: 'live' },
    { label: 'ORBITAL ROLL SLEW (±16°)', t0: 120, t1: 360, tone: 'amber' },
    { label: 'BAJA / PACIFIC LOS', t0: 360, t1: 9999, tone: '' }
  ],
  flight737: [
    { label: 'SMF DEPARTURE', t0: 0, t1: 480, tone: 'live' },
    { label: 'SIERRA NEVADA FL370', t0: 480, t1: 1550, tone: '' },
    { label: 'GREAT BASIN CRUISE (GNSS DENIED)', t0: 1550, t1: 9999, tone: 'warn' }
  ]
};
let lastPhaseHtmlKey = '';
document.getElementById('phaseBadgeBar').addEventListener('click', e => {
  const btn = e.target.closest('.phase-step[data-t0]');
  if (!btn) return;
  const targetT = parseFloat(btn.dataset.t0);
  if (!Number.isFinite(targetT)) return;
  awaitingResetGen = lastResetGen;
  postCfg({ action: 'seek', target_t_s: targetT });
});
function updatePhaseBadges(d) {
  const bar = document.getElementById('phaseBadgeBar');
  if (!bar || !d || !d.cfg) return;
  const sc = d.cfg.scenario;
  const t = Number(d.t_s || 0);
  if (sc === 'monaco_gp') {
    const lap = Math.min(3, Math.floor(t / 80.0) + 1);
    const inTunnel = Boolean(d.kpi && d.kpi.gnss_denied && !d.cfg.gnss_hold_off && !(d.faults && d.faults.jam_rem_s > 0));
    const key = 'monaco:' + lap + ':' + (inTunnel ? 1 : 0);
    if (key === lastPhaseHtmlKey) return;
    lastPhaseHtmlKey = key;
    bar.style.display = 'flex';
    const lapStart = (lap - 1) * 80.0;
    const steps = [
      { label: 'LAP ' + lap + '/3 · STREET CIRCUIT', active: !inTunnel, tone: 'live', t0: lapStart },
      { label: 'TUNNEL LOUIS II · GNSS BLACKOUT', active: inTunnel, tone: 'warn', t0: lapStart + 37.5 }
    ];
    bar.innerHTML = '<span class="phase-bar-lbl" title="Click any phase chip to jump straight there">Phase (click to jump):</span>' + steps.map((s, idx) =>
      (idx > 0 ? '<span class="phase-arr">⇄</span>' : '')
      + '<button type="button" class="phase-step ' + (s.active ? ('now ' + s.tone) : '') + '" data-t0="' + s.t0 + '" title="Jump to ' + s.label + ' (t=' + s.t0.toFixed(0) + 's)">'
      + (s.active ? '<span class="phase-dot"></span>' : '') + s.label + '</button>'
    ).join('');
    return;
  }
  const defs = MISSION_PHASES[sc];
  if (!defs) {
    if (lastPhaseHtmlKey !== 'none') {
      bar.style.display = 'none';
      bar.innerHTML = '';
      lastPhaseHtmlKey = 'none';
    }
    return;
  }
  let activeIdx = defs.length - 1;
  for (let i = 0; i < defs.length; i++) {
    if (t >= defs[i].t0 && t < defs[i].t1) { activeIdx = i; break; }
  }
  const key = sc + ':' + activeIdx;
  if (key === lastPhaseHtmlKey) return;
  lastPhaseHtmlKey = key;
  bar.style.display = 'flex';
  bar.innerHTML = '<span class="phase-bar-lbl" title="Click any phase chip to jump straight there">Phase (click to jump):</span>' + defs.map((p, i) => {
    const cls = i === activeIdx ? ('now ' + (p.tone || '')) : (i < activeIdx ? 'done' : '');
    return (i > 0 ? '<span class="phase-arr">→</span>' : '')
      + '<button type="button" class="phase-step ' + cls + '" data-t0="' + p.t0 + '" title="Jump straight to ' + p.label + ' (t=' + p.t0 + 's)">'
      + (i === activeIdx ? '<span class="phase-dot"></span>' : '') + p.label + '</button>';
  }).join('');
}
document.getElementById('selTier').addEventListener('change', e => postCfg({ tier: e.target.value }));
document.getElementById('selTempco').addEventListener('change', e => postCfg({ tempco: e.target.value === 'true' }));
document.getElementById('selSlew').addEventListener('change', e => postCfg({ slew_freeze: e.target.value === 'true' }));
document.getElementById('selNotch').addEventListener('change', e => postCfg({ notch_2f0: e.target.value === 'true' }));
document.getElementById('selBoxcar').addEventListener('change', e => postCfg({ boxcar_log2: parseInt(e.target.value, 10) }));
document.getElementById('selTcn').addEventListener('change', e => postCfg({ tcn_comp: e.target.value === 'true' }));
document.getElementById('selFilter').addEventListener('change', e => postCfg({ filter_mode: e.target.value }));
document.getElementById('selBaseline').addEventListener('change', e => postCfg({ baseline_mode: e.target.value }));
const elFsHil = document.getElementById('selFsHil');
if (elFsHil) elFsHil.addEventListener('change', e => postCfg({ fs_hil_hz: parseFloat(e.target.value) }));
document.getElementById('selWarp').addEventListener('change', e => postCfg({ time_warp: parseInt(e.target.value, 10) }));
document.getElementById('btnToggleKnobs').addEventListener('click', () => {
  const bar = document.getElementById('knobBar');
  const collapsed = bar.classList.toggle('collapsed');
  document.getElementById('btnToggleKnobs').textContent = collapsed ? 'Show Sliders' : 'Hide Sliders';
});
document.getElementById('btnResetKnobs').addEventListener('click', async () => {
  if (knobPendingTimer) {
    clearTimeout(knobPendingTimer);
    knobPendingTimer = null;
  }
  knobDragging = false;
  const res = await postCfg({ action: 'reset_gyro_params' });
  if (res && res.cfg && res.cfg.gyro_params) {
    localGyroParams = Object.assign({}, res.cfg.gyro_params);
    syncKnobsFromParams(localGyroParams, res.cfg.tier, true);
    if (lastState) {
      lastState.cfg.gyro_params = Object.assign({}, localGyroParams);
      renderAdevAndSpec(lastState);
    }
  }
});

function updateKnobLabelsAndBadge(gp, tierKey) {
  document.getElementById('valKnobBias').textContent = fmtDph(Number(gp.bias_dph || 0));
  document.getElementById('valKnobArw').textContent = fmtArw(Number(gp.arw_deg_rt_hr || 0.0342));
  document.getElementById('valKnobBi').textContent = fmtDph(Number(gp.bi_dph || 0.0335));
  document.getElementById('valKnobRrw').textContent = fmtRrw(Number(gp.rrw_deg_hr32 || 0.162));
  document.getElementById('valKnobSy').textContent = Number(gp.sy_setpoint_pct || 0).toFixed(2) + '%';
  const tierNames = {
    stage1_v4_selfcal: 'Self-Calibrating Tactical Gyro',
    tactical_uncal_130: 'Uncalibrated Tactical Gyro',
    consumer_mems: 'Consumer MEMS Gyro'
  };
  const baseName = tierNames[tierKey] || tierKey || 'Preset';
  const pill = document.getElementById('pillKnobState');
  if (gp.is_custom) {
    pill.textContent = 'Custom (from ' + baseName + ')';
    pill.className = 'pill mock';
  } else {
    pill.textContent = 'Preset: ' + baseName;
    pill.className = 'pill live';
  }
}

function syncKnobsFromParams(gp, tierKey, force = false) {
  if (!gp) return;
  if (!force && (knobDragging || knobPendingTimer !== null || cfgInFlight > 0)) return;
  localGyroParams = Object.assign({}, gp);
  document.getElementById('knobBias').value = String(biasToSlider(Number(gp.bias_dph || 0)));
  document.getElementById('knobArw').value = String(logToSlider(Number(gp.arw_deg_rt_hr || 0.0342), 0.005, 5.0));
  document.getElementById('knobBi').value = String(logToSlider(Number(gp.bi_dph || 0.0335), 0.01, 200.0));
  document.getElementById('knobRrw').value = String(logToSlider(Number(gp.rrw_deg_hr32 || 0.162), 0.05, 3000.0));
  document.getElementById('knobSy').value = String(Math.round(Number(gp.sy_setpoint_pct || 0) * 1000));
  updateKnobLabelsAndBadge(localGyroParams, tierKey);
}

function onKnobInput() {
  knobDragging = true;
  const tierKey = document.getElementById('selTier').value;
  localGyroParams = {
    bias_dph: sliderToBias(Number(document.getElementById('knobBias').value)),
    arw_deg_rt_hr: sliderToLog(Number(document.getElementById('knobArw').value), 0.005, 5.0),
    bi_dph: sliderToLog(Number(document.getElementById('knobBi').value), 0.01, 200.0),
    rrw_deg_hr32: sliderToLog(Number(document.getElementById('knobRrw').value), 0.05, 3000.0),
    sy_setpoint_pct: Number((Number(document.getElementById('knobSy').value) / 1000.0).toFixed(3)),
    is_custom: true
  };
  updateKnobLabelsAndBadge(localGyroParams, tierKey);
  if (lastState) {
    renderAdevAndSpec(lastState);
    renderIrPerfAndSpec(lastState);
  }

  if (knobPendingTimer) clearTimeout(knobPendingTimer);
  knobPendingTimer = setTimeout(async () => {
    const payload = Object.assign({}, localGyroParams);
    knobPendingTimer = null;
    knobDragging = false;
    await postCfg({ gyro_params: payload });
  }, 150);
}

['knobBias', 'knobArw', 'knobBi', 'knobRrw', 'knobSy'].forEach(id => {
  const el = document.getElementById(id);
  el.addEventListener('input', onKnobInput);
  el.addEventListener('change', () => { knobDragging = false; });
});

function renderAdevAndSpec(d) {
  if (!d || !d.cfg) return;
  const tierKey = d.cfg.tier || 'stage1_v4_selfcal';
  const gp = (knobDragging || knobPendingTimer !== null) && localGyroParams
    ? localGyroParams
    : (d.cfg.gyro_params || localGyroParams || {});
  const notchOn = d.cfg.notch_2f0 !== false;
  const bk = Number(d.cfg.boxcar_log2 ?? 13);
  const plotCfg = { responsive: true, displaylogo: false, scrollZoom: true };

  let adev1 = NaN, adev100 = NaN, adev3600 = NaN;
  if (adevPresetsData && adevPresetsData[tierKey]) {
    const activePreset = adevPresetsData[tierKey];
    const adjDph = computeAdjustedAdev(activePreset, gp, notchOn, bk);
    adev1 = interpLogLog(activePreset.taus_s, adjDph, 1.0);
    adev100 = interpLogLog(activePreset.taus_s, adjDph, 100.0);
    adev3600 = interpLogLog(activePreset.taus_s, adjDph, 3600.0);

    const srcPill = document.getElementById('lblAdevSource');
    srcPill.textContent = (gp.is_custom || !notchOn || bk !== 13)
      ? ('Adjusted from ' + activePreset.label)
      : activePreset.source;
    srcPill.className = 'pill ' + ((gp.is_custom || !notchOn || bk !== 13) ? 'mock' : 'live');

    const traces = [];
    const presetStyles = [
      { key: 'stage1_v4_selfcal', color: C.green, name: 'Self-Calibrating Tactical Gyro (4-Hr Silicon)' },
      { key: 'tactical_uncal_130', color: C.amber, name: 'Uncalibrated Tactical Gyro 130 dph (600 s Silicon)' },
      { key: 'consumer_mems', color: C.coral, name: 'Consumer MEMS Gyro 450 dph (600 s Silicon)' }
    ];
    for (const ps of presetStyles) {
      const pr = adevPresetsData[ps.key];
      if (!pr) continue;
      traces.push({
        x: pr.taus_s,
        y: pr.saved_dph,
        mode: 'lines',
        name: ps.name,
        line: { color: ps.color, width: ps.key === tierKey ? 1.8 : 1.4, dash: 'dash' },
        opacity: ps.key === tierKey ? 0.85 : 0.55,
        hovertemplate: ps.name + '<br>τ = %{x:.2f} s<br>OADEV = %{y:.4g} dph<extra></extra>'
      });
    }
    const suffixParts = [];
    if (!notchOn) suffixParts.push('Notch OFF');
    if (bk !== 13) suffixParts.push(bk > 0 ? ('Box N=' + (1 << bk)) : 'Box OFF');
    const activeName = 'Active: ' + (gp.is_custom ? ('Custom (' + activePreset.label + ')') : activePreset.label)
      + (suffixParts.length ? (' · ' + suffixParts.join(', ')) : '');
    traces.push({
      x: activePreset.taus_s,
      y: adjDph,
      mode: 'lines',
      name: activeName,
      line: { color: C.blue, width: 3.2 },
      hovertemplate: '<b>' + activeName + '</b><br>τ = %{x:.2f} s<br>OADEV = %{y:.4g} dph<extra></extra>'
    });

    const tHorizon = Math.max(0.01, Math.min(4800.0, Number(d.t_s || 0.01)));
    const shapes = [
      { type: 'line', xref: 'paper', x0: 0, x1: 1, yref: 'y', y0: 0.14, y1: 0.14, line: { color: C.green, width: 1.1, dash: 'dot' } },
      { type: 'line', xref: 'paper', x0: 0, x1: 1, yref: 'y', y0: 10.0, y1: 10.0, line: { color: C.amber, width: 1.1, dash: 'dot' } },
      { type: 'line', xref: 'x', x0: tHorizon, x1: tHorizon, yref: 'paper', y0: 0, y1: 1, line: { color: C.purple, width: 1.3, dash: 'dashdot' } }
    ];
    const annotations = [
      { xref: 'paper', x: 0.99, xanchor: 'right', yref: 'y', y: Math.log10(0.14), yshift: 9, text: 'Nav-Grade Target (0.14 dph)', showarrow: false, font: { size: 9.5, color: C.green } },
      { xref: 'paper', x: 0.99, xanchor: 'right', yref: 'y', y: Math.log10(10.0), yshift: 9, text: 'Tactical Threshold (10 dph)', showarrow: false, font: { size: 9.5, color: C.amber } },
      { xref: 'x', x: Math.log10(tHorizon), yref: 'paper', y: 0.98, yanchor: 'top', xanchor: 'left', xshift: 4, text: 'Mission τ = ' + tHorizon.toFixed(1) + ' s', showarrow: false, font: { size: 9.5, color: C.purple } }
    ];

    Plotly.react('plotAdev', traces, {
      uirevision: 'adev:' + themeMode,
      paper_bgcolor: C.paper,
      plot_bgcolor: C.plot,
      font: { color: C.ink },
      margin: { l: 58, r: 16, t: 46, b: 44 },
      xaxis: {
        title: 'Averaging Time τ (s)',
        type: 'log',
        range: [-2.0, 3.7],
        gridcolor: C.grid,
        zerolinecolor: C.zero
      },
      yaxis: {
        title: 'Overlapping ADEV (deg/hr)',
        type: 'log',
        range: [-2.0, 4.3],
        gridcolor: C.grid,
        zerolinecolor: C.zero
      },
      shapes,
      annotations,
      legend: { orientation: 'h', y: 1.03, yanchor: 'bottom', x: 0.0, xanchor: 'left', font: { size: 10.2 } }
    }, plotCfg);
  }

  // Update Spec & PL Register Readout Card
  const regs = d.hw_regs || {};
  const badge = document.getElementById('lblSpecBadge');
  badge.textContent = gp.is_custom ? 'Custom Knobs' : 'Calibrated Preset';
  badge.className = 'pill ' + (gp.is_custom ? 'mock' : 'live');
  document.getElementById('spTrack').textContent = d.active_track_label || '—';
  document.getElementById('spBaseline').textContent = d.baseline_label || '—';
  const axes = regs.bias_dph_axes ? (' [' + regs.bias_dph_axes.join(', ') + ']') : '';
  document.getElementById('spBias').textContent = fmtDph(Number(gp.bias_dph || 0));
  document.getElementById('spBiasReg').textContent = '0x8C/90' + axes;
  document.getElementById('spArw').textContent = fmtArw(Number(gp.arw_deg_rt_hr || 0));
  document.getElementById('spArwReg').textContent = '0xA4 ' + (regs.reg_noise_amp_hex || '—');
  document.getElementById('spBi').textContent = fmtDph(Number(gp.bi_dph || 0));
  document.getElementById('spRrw').textContent = fmtRrw(Number(gp.rrw_deg_hr32 || 0));
  document.getElementById('spRrwReg').textContent = '0xA8 step=' + (regs.reg_rrw_step ?? '—');
  document.getElementById('spSy').textContent = Number(gp.sy_setpoint_pct || 0).toFixed(2) + '%';
  document.getElementById('spSyReg').textContent = '0xA0 ' + (regs.reg_sy_setpoint_hex || '—');
  document.getElementById('spFe').textContent = (notchOn ? '2f0 Notch ON' : '2f0 Notch OFF') + ' · ' + (bk > 0 ? ('Boxcar N=' + (1 << bk)) : 'Boxcar OFF');
  document.getElementById('spFeReg').textContent = 'CTRL[10]=' + (notchOn ? '1' : '0') + ' · [23:20]=' + bk;
  document.getElementById('spAdev1').textContent = fmtAdevShort(adev1);
  document.getElementById('spAdev100').textContent = fmtAdevShort(adev100);
  document.getElementById('spAdev3600').textContent = fmtAdevShort(adev3600);
}
document.getElementById('btnThermal').addEventListener('click', () => postCfg({ action: 'thermal_shock' }));
document.getElementById('btnVib').addEventListener('click', () => postCfg({ action: 'vib_burst' }));
document.getElementById('btnJam').addEventListener('click', () => postCfg({ action: 'jam_gnss' }));
let gnssHoldOffLocal = false;
document.getElementById('btnGnssHold').addEventListener('click', () => {
  gnssHoldOffLocal = !gnssHoldOffLocal;
  postCfg({ gnss_hold_off: gnssHoldOffLocal });
});
let dvlHoldOffLocal = false;
document.getElementById('btnDvlHold').addEventListener('click', () => {
  dvlHoldOffLocal = !dvlHoldOffLocal;
  postCfg({ dvl_hold_off: dvlHoldOffLocal });
});
let trnHoldOffLocal = false;
let gncClosedLoopLocal = false;
let celestialAidingLocal = false;
document.getElementById('btnTrnHold').addEventListener('click', () => {
  trnHoldOffLocal = !trnHoldOffLocal;
  postCfg({ trn_hold_off: trnHoldOffLocal });
});
document.getElementById('btnGncToggle').addEventListener('click', () => {
  gncClosedLoopLocal = !gncClosedLoopLocal;
  awaitingResetGen = lastResetGen;
  postCfg({ gnc_closed_loop: gncClosedLoopLocal });
});

function enuAzToCardinal(azDeg) {
  const dirs = ['E', 'ENE', 'NE', 'NNE', 'N', 'NNW', 'NW', 'WNW', 'W', 'WSW', 'SW', 'SSW', 'S', 'SSE', 'SE', 'ESE'];
  const norm = ((Number(azDeg) % 360) + 360) % 360;
  const idx = Math.round(norm / 22.5) % 16;
  return dirs[idx];
}

let povAzDragging = false;
let povAzPendingTimer = null;

function updatePovDialGeometry(azDeg, windNowVec = null, gimXyDeg = null, windRefMps = null) {
  const norm = ((Number(azDeg) % 360) + 360) % 360;
  const rad = (norm * Math.PI) / 180.0;
  const rKnob = 18.5;
  const kx = rKnob * Math.cos(rad);
  const ky = -rKnob * Math.sin(rad);
  const refLine = document.getElementById('dialWindRefLine');
  const knobEl = document.getElementById('dialWindKnob');
  const dialSvg = document.getElementById('svgPovWindDial');
  if (refLine) {
    refLine.setAttribute('x2', kx.toFixed(2));
    refLine.setAttribute('y2', ky.toFixed(2));
  }
  if (knobEl) {
    knobEl.setAttribute('cx', kx.toFixed(2));
    knobEl.setAttribute('cy', ky.toFixed(2));
  }
  if (dialSvg) {
    dialSvg.setAttribute('aria-valuenow', String(Math.round(norm)));
  }
  const nowLine = document.getElementById('dialWindNowLine');
  if (nowLine) {
    let wx = 0, wy = 0;
    if (Array.isArray(windNowVec) && windNowVec.length >= 2) {
      wx = Number(windNowVec[0] || 0);
      wy = Number(windNowVec[1] || 0);
    } else if (windRefMps != null && Number(windRefMps) > 0.1) {
      wx = Number(windRefMps) * Math.cos(rad);
      wy = Number(windRefMps) * Math.sin(rad);
    }
    const wMag = Math.hypot(wx, wy);
    if (wMag > 0.15) {
      const rNow = Math.min(21.0, 5.5 + (wMag / 35.0) * 15.5);
      nowLine.setAttribute('x2', ((wx / wMag) * rNow).toFixed(2));
      nowLine.setAttribute('y2', ((-wy / wMag) * rNow).toFixed(2));
      nowLine.style.opacity = '1';
    } else {
      nowLine.setAttribute('x2', '0');
      nowLine.setAttribute('y2', '0');
      nowLine.style.opacity = '0.25';
    }
  }
  const tvcLine = document.getElementById('dialTvcNowLine');
  if (tvcLine) {
    if (Array.isArray(gimXyDeg) && gimXyDeg.length >= 2) {
      const gx = Number(gimXyDeg[0] || 0);
      const gy = Number(gimXyDeg[1] || 0);
      const gMag = Math.hypot(gx, gy);
      if (gMag > 0.08) {
        const rTvc = Math.min(20.0, 4.0 + (gMag / 10.0) * 16.0);
        tvcLine.setAttribute('x2', ((gx / gMag) * rTvc).toFixed(2));
        tvcLine.setAttribute('y2', ((-gy / gMag) * rTvc).toFixed(2));
        tvcLine.style.opacity = '1';
      } else {
        tvcLine.setAttribute('x2', '0');
        tvcLine.setAttribute('y2', '0');
        tvcLine.style.opacity = '0.2';
      }
    }
  }
}

function syncPovPertLabels(wVal, tVal, azVal = null) {
  const wLbl = document.getElementById('valPovWind');
  const tLbl = document.getElementById('valPovThrust');
  const azLbl = document.getElementById('valPovWindAz');
  if (wLbl) wLbl.textContent = `${Number(wVal).toFixed(0)} m/s`;
  if (tLbl) {
    const tv = Number(tVal);
    tLbl.textContent = `${tv > 0 ? '+' : ''}${tv.toFixed(0)}%`;
  }
  const azUse = azVal != null ? Number(azVal) : Number(document.getElementById('rngPovWindAz')?.value ?? 215);
  const azNorm = ((Math.round(azUse) % 360) + 360) % 360;
  if (azLbl) azLbl.textContent = `${azNorm}° ${enuAzToCardinal(azNorm)}`;
  const pv = lastState && lastState.pov_state;
  updatePovDialGeometry(azNorm, pv ? pv.wind_vec_w : null, pv ? pv.gimbal_xy_deg : null, Number(wVal));
}

function commitPovWindAz(azDeg, immediate = false) {
  const azNorm = ((Math.round(Number(azDeg)) % 360) + 360) % 360;
  const rngAz = document.getElementById('rngPovWindAz');
  if (rngAz) rngAz.value = String(azNorm);
  const w = Number(document.getElementById('rngPovWind')?.value || 0);
  const t = Number(document.getElementById('rngPovThrust')?.value || 0);
  syncPovPertLabels(w, t, azNorm);
  if (povAzPendingTimer) clearTimeout(povAzPendingTimer);
  if (immediate) {
    povAzPendingTimer = null;
    postCfg({ gnc_wind_az_deg: azNorm });
  } else {
    povAzPendingTimer = setTimeout(() => {
      povAzPendingTimer = null;
      postCfg({ gnc_wind_az_deg: azNorm });
    }, 65);
  }
}

document.getElementById('rngPovWind')?.addEventListener('input', e => {
  const w = Number(e.target.value || 0);
  const t = Number(document.getElementById('rngPovThrust')?.value || 0);
  syncPovPertLabels(w, t);
  postCfg({ gnc_wind_mps: w });
});
document.getElementById('rngPovWindAz')?.addEventListener('input', e => {
  commitPovWindAz(Number(e.target.value || 0), false);
});
document.getElementById('rngPovThrust')?.addEventListener('input', e => {
  const t = Number(e.target.value || 0);
  const w = Number(document.getElementById('rngPovWind')?.value || 0);
  syncPovPertLabels(w, t);
  postCfg({ gnc_thrust_pct: t, gnc_isp_pct: t });
});

(() => {
  const dial = document.getElementById('svgPovWindDial');
  if (!dial) return;
  const pointerToAz = ev => {
    const rect = dial.getBoundingClientRect();
    const dx = ev.clientX - (rect.left + rect.width * 0.5);
    const dy = ev.clientY - (rect.top + rect.height * 0.5);
    if (Math.hypot(dx, dy) < 2.0) return null;
    const deg = (Math.atan2(-dy, dx) * 180.0) / Math.PI;
    return ((Math.round(deg) % 360) + 360) % 360;
  };
  dial.addEventListener('pointerdown', ev => {
    povAzDragging = true;
    try { dial.setPointerCapture(ev.pointerId); } catch (e) {}
    const az = pointerToAz(ev);
    if (az !== null) commitPovWindAz(az, false);
  });
  dial.addEventListener('pointermove', ev => {
    if (!povAzDragging) return;
    const az = pointerToAz(ev);
    if (az !== null) commitPovWindAz(az, false);
  });
  const endDrag = ev => {
    if (!povAzDragging) return;
    povAzDragging = false;
    try { dial.releasePointerCapture(ev.pointerId); } catch (e) {}
    const az = pointerToAz(ev);
    if (az !== null) commitPovWindAz(az, true);
  };
  dial.addEventListener('pointerup', endDrag);
  dial.addEventListener('pointercancel', () => { povAzDragging = false; });
  dial.addEventListener('keydown', ev => {
    const cur = Number(document.getElementById('rngPovWindAz')?.value ?? 215);
    if (ev.key === 'ArrowRight' || ev.key === 'ArrowUp') {
      ev.preventDefault();
      commitPovWindAz(cur + 15, true);
    } else if (ev.key === 'ArrowLeft' || ev.key === 'ArrowDown') {
      ev.preventDefault();
      commitPovWindAz(cur - 15, true);
    }
  });
})();

document.getElementById('btnPovJumpTerminal')?.addEventListener('click', () => {
  awaitingResetGen = lastResetGen;
  gncClosedLoopLocal = true;
  postCfg({ gnc_closed_loop: true, action: 'seek', target_t_s: 245.0, paused: false });
});
document.getElementById('btnPovSquallPreset')?.addEventListener('click', () => {
  const wEl = document.getElementById('rngPovWind');
  const tEl = document.getElementById('rngPovThrust');
  if (wEl) wEl.value = '24';
  if (tEl) tEl.value = '-8';
  syncPovPertLabels(24, -8);
  postCfg({ gnc_wind_mps: 24, gnc_thrust_pct: -8, gnc_isp_pct: -8 });
});
document.getElementById('btnPovCalmReset')?.addEventListener('click', () => {
  const wEl = document.getElementById('rngPovWind');
  const tEl = document.getElementById('rngPovThrust');
  const cellPill = document.getElementById('pillPovActiveCell');
  if (wEl) wEl.value = '0';
  if (tEl) tEl.value = '0';
  if (cellPill) cellPill.style.display = 'none';
  activeBridgeCellKey = '';
  if (typeof window.renderPovEnvBridgeMatrix === 'function') window.renderPovEnvBridgeMatrix();
  syncPovPertLabels(0, 0);
  postCfg({ gnc_wind_mps: 0, gnc_thrust_pct: 0, gnc_isp_pct: 0, gnss_hold_off: false });
});

// Clickable Silicon 2D Envelope Cell-to-Cockpit Preset Bridge
const PARULA_BRIDGE_STOPS = [
  [0.00, [53, 42, 135]],
  [0.14, [28, 82, 184]],
  [0.28, [15, 108, 214]],
  [0.45, [26, 160, 178]],
  [0.64, [110, 190, 116]],
  [0.82, [246, 196, 55]],
  [1.00, [249, 251, 14]]
];
function parulaRgbCss(norm) {
  const u = Math.max(0.0, Math.min(1.0, Number(norm) || 0.0));
  for (let i = 0; i < PARULA_BRIDGE_STOPS.length - 1; i++) {
    const [p0, c0] = PARULA_BRIDGE_STOPS[i];
    const [p1, c1] = PARULA_BRIDGE_STOPS[i + 1];
    if (u <= p1 || i === PARULA_BRIDGE_STOPS.length - 2) {
      const f = (u - p0) / Math.max(p1 - p0, 1e-6);
      const r = Math.round(c0[0] + f * (c1[0] - c0[0]));
      const g = Math.round(c0[1] + f * (c1[1] - c0[1]));
      const b = Math.round(c0[2] + f * (c1[2] - c0[2]));
      return { css: `rgb(${r},${g},${b})`, darkInk: u >= 0.48 };
    }
  }
  return { css: 'rgb(53,42,135)', darkInk: false };
}

let bridgeEpochKey = 'ep2';
let bridgeBranchKey = 'nominal_recovery';
let activeBridgeCellKey = '';

window.applyEnvelopeCellToPov = async function applyEnvelopeCellToPov(opts) {
  const windMps = Math.max(0, Math.min(45, Number(opts.windMps ?? 0)));
  const tiMag = Math.abs(Number(opts.thrustIspPct ?? 0));
  const signedThr = opts.signedThrustPct != null ? Number(opts.signedThrustPct) : -Math.round(tiMag);
  const epochS = Number(opts.epochS ?? (bridgeEpochKey === 'ep3' ? 252.0 : 225.0));
  const branchKey = String(opts.branchKey || bridgeBranchKey || 'nominal_recovery');
  const windAz = opts.windAzDeg != null ? Number(opts.windAzDeg) : Number(document.getElementById('rngPovWindAz')?.value ?? 215);
  const seekGate = opts.seekGate !== undefined ? Boolean(opts.seekGate) : Boolean(document.getElementById('chkBridgeSeekGate')?.checked ?? true);

  const wEl = document.getElementById('rngPovWind');
  const tEl = document.getElementById('rngPovThrust');
  const azEl = document.getElementById('rngPovWindAz');
  if (wEl) wEl.value = String(Math.round(windMps));
  if (tEl) tEl.value = String(Math.round(signedThr));
  if (azEl) azEl.value = String(((Math.round(windAz) % 360) + 360) % 360);
  syncPovPertLabels(windMps, signedThr, windAz);

  activeBridgeCellKey = `${epochS >= 240 ? 'ep3' : 'ep2'}:${branchKey}:${Math.round(windMps)}:${Math.round(Math.abs(signedThr))}`;
  const cellPill = document.getElementById('pillPovActiveCell');
  if (cellPill) {
    const verdictTag = opts.verdict ? ` · ${opts.verdict}` : '';
    const c95Tag = opts.cep95M != null ? ` (${Number(opts.cep95M).toFixed(1)}m)` : '';
    cellPill.style.display = '';
    cellPill.textContent = `CELL T=${epochS.toFixed(0)}s · W=${windMps.toFixed(0)}m/s · ΔT=${signedThr > 0 ? '+' : ''}${signedThr.toFixed(0)}%${verdictTag}${c95Tag}`;
    cellPill.className = 'pill ' + (opts.verdict === 'DIVERT' ? 'warn' : 'live');
  }
  if (typeof window.renderPovEnvBridgeMatrix === 'function') window.renderPovEnvBridgeMatrix();
  if (typeof setWorkspaceTab === 'function' && activeWorkspaceTab !== 'flight' && !workspaceAllMode) {
    setWorkspaceTab('flight');
  }

  gncClosedLoopLocal = true;
  gnssHoldOffLocal = (branchKey === 'extended_blackout_plume');
  awaitingResetGen = lastResetGen;
  const payload = {
    scenario: 'booster_rtls',
    gnc_closed_loop: true,
    gnss_hold_off: gnssHoldOffLocal,
    gnc_wind_mps: windMps,
    gnc_wind_az_deg: ((Math.round(windAz) % 360) + 360) % 360,
    gnc_thrust_pct: signedThr,
    gnc_isp_pct: signedThr,
    paused: false
  };
  if (seekGate) {
    payload.action = 'seek';
    payload.target_t_s = epochS;
  }
  await postCfg(payload);
};

window.renderPovEnvBridgeMatrix = function renderPovEnvBridgeMatrix() {
  const hostEl = document.getElementById('povEnvCellMatrix');
  if (!hostEl) return;
  const envBundle = (typeof window.getFtrtEnvelopeReceipts === 'function') ? window.getFtrtEnvelopeReceipts() : null;
  const envObj = envBundle ? (envBundle[bridgeEpochKey] || envBundle.ep2) : null;
  document.getElementById('btnBridgeEp2')?.classList.toggle('primary', bridgeEpochKey === 'ep2');
  document.getElementById('btnBridgeEp3')?.classList.toggle('primary', bridgeEpochKey === 'ep3');
  const btnEp3 = document.getElementById('btnBridgeEp3');
  if (btnEp3) btnEp3.disabled = !(envBundle && envBundle.ep3);
  document.getElementById('btnBridgeNom')?.classList.toggle('primary', bridgeBranchKey === 'nominal_recovery');
  document.getElementById('btnBridgeExt')?.classList.toggle('primary', bridgeBranchKey === 'extended_blackout_plume');

  if (!envObj || !envObj.branches) {
    hostEl.innerHTML = '<div class="lunar-meta" style="grid-column:1/-1;padding:6px">Loading live-silicon 2D COMMIT envelope receipt…</div>';
    return;
  }
  const br = envObj.branches[bridgeBranchKey] || envObj.branches.nominal_recovery;
  if (!br) return;
  const xs = envObj.wind_grid_mps || [];
  const ys = envObj.thrust_isp_grid_pct || [];
  const epS = Number(envObj.t_epoch_s || (bridgeEpochKey === 'ep3' ? 252.0 : 225.0));
  const sumLbl = document.getElementById('lblBridgeSummary');
  if (sumLbl) {
    sumLbl.textContent = `${bridgeEpochKey.toUpperCase()} (t=${epS.toFixed(0)}s, ${(Number(envObj.alt_epoch_m || 8200) / 1000).toFixed(1)} km) · ${br.commit_cells}/${br.total_cells} GO (${(Number(br.commit_fraction || 0) * 100).toFixed(1)}%) — click any cell`;
  }

  const zMin = Math.log10(0.24);
  const zMax = Math.log10(210.0);
  const ny = ys.length;
  const nx = xs.length;
  const isGo = (r, c) => (r >= 0 && r < ny && c >= 0 && c < nx) ? (Number(br.commit_grid[r][c]) === 1) : null;

  let html = '';
  for (let r = ny - 1; r >= 0; r--) {
    const ti = Number(ys[r]);
    html += `<div class="pov-env-axis-lbl">-${ti.toFixed(0)}% T/I<sub>sp</sub></div>`;
    for (let c = 0; c < nx; c++) {
      const w = Number(xs[c]);
      const go = isGo(r, c);
      const c95 = Number(br.cep95_m[r][c] || 0);
      const v95 = Number(br.p95_impact_speed_mps[r][c] || 0);
      const eff = Number(br.effective_miss_m[r][c] || c95 || 0.3);
      const norm = (Math.log10(Math.max(0.24, eff)) - zMin) / (zMax - zMin);
      const col = parulaRgbCss(norm);
      const bCls = [];
      if (c + 1 < nx && go !== isGo(r, c + 1)) bCls.push('b-right');
      if (r + 1 < ny && go !== isGo(r + 1, c)) bCls.push('b-top');
      const cellKey = `${epS >= 240 ? 'ep3' : 'ep2'}:${bridgeBranchKey}:${Math.round(w)}:${Math.round(ti)}`;
      if (cellKey === activeBridgeCellKey) bCls.push('active-cell');
      const subTxt = (!go && v95 > 4.5 && c95 <= 25.0)
        ? `${v95 < 4.55 ? v95.toFixed(2) : v95.toFixed(1)}m/s`
        : ((!go && c95 <= 25.0) ? '1/4>25m' : (c95 < 10 ? `${c95.toFixed(1)}m` : `${Math.round(c95)}m`));
      const tip = `${br.label} @ t=${epS.toFixed(0)}s | Wind ${w} m/s, Thrust/Isp -${ti}% | CEP95 ${c95.toFixed(2)} m, v_imp P95 ${v95.toFixed(2)} m/s -> ${go ? 'COMMIT_TO_PAD' : 'DIVERT_OFFSHORE'} (click to fly in 3D POV)`;
      html += `<button type="button" class="pov-env-cell ${bCls.join(' ')}" style="background:${col.css};color:${col.darkInk ? '#111316' : '#F4F6FA'}" data-w="${w}" data-ti="${ti}" data-ep="${epS}" data-go="${go ? 1 : 0}" data-c95="${c95}" title="${tip}"><span>${go ? 'GO' : 'NO'}</span><span>${subTxt}</span></button>`;
    }
  }
  html += '<div class="pov-env-axis-lbl">Wind →</div>';
  for (let c = 0; c < nx; c++) {
    html += `<div class="pov-env-col-lbl">${Number(xs[c]).toFixed(0)} m/s</div>`;
  }
  hostEl.innerHTML = html;
};

document.getElementById('btnTogglePovEnvBridge')?.addEventListener('click', () => {
  const p = document.getElementById('povEnvBridgePanel');
  if (!p) return;
  const openNow = p.style.display === 'none';
  p.style.display = openNow ? 'block' : 'none';
  document.getElementById('btnTogglePovEnvBridge')?.classList.toggle('active', openNow);
  if (openNow) window.renderPovEnvBridgeMatrix();
});
document.getElementById('btnBridgeEp2')?.addEventListener('click', () => {
  bridgeEpochKey = 'ep2';
  window.renderPovEnvBridgeMatrix();
});
document.getElementById('btnBridgeEp3')?.addEventListener('click', () => {
  bridgeEpochKey = 'ep3';
  window.renderPovEnvBridgeMatrix();
});
document.getElementById('btnBridgeNom')?.addEventListener('click', () => {
  bridgeBranchKey = 'nominal_recovery';
  window.renderPovEnvBridgeMatrix();
});
document.getElementById('btnBridgeExt')?.addEventListener('click', () => {
  bridgeBranchKey = 'extended_blackout_plume';
  window.renderPovEnvBridgeMatrix();
});
document.getElementById('povEnvCellMatrix')?.addEventListener('click', ev => {
  const btn = ev.target.closest('.pov-env-cell');
  if (!btn) return;
  window.applyEnvelopeCellToPov({
    windMps: Number(btn.dataset.w || 0),
    thrustIspPct: Number(btn.dataset.ti || 0),
    epochS: Number(btn.dataset.ep || 225.0),
    branchKey: bridgeBranchKey,
    verdict: Number(btn.dataset.go) === 1 ? 'GO' : 'DIVERT',
    cep95M: Number(btn.dataset.c95 || 0)
  });
});

// Auto-apply deep-linked envelope cell query parameters (?pov_cell=1&epoch_s=252&wind_mps=19&thrust_pct=-8&wind_az_deg=215)
(() => {
  try {
    const q = new URLSearchParams(window.location.search);
    if (q.get('pov_cell') === '1') {
      const w = Number(q.get('wind_mps') ?? 0);
      const t = Number(q.get('thrust_pct') ?? 0);
      const ep = Number(q.get('epoch_s') ?? 225.0);
      const az = Number(q.get('wind_az_deg') ?? 215.0);
      const br = q.get('branch') || 'nominal_recovery';
      bridgeEpochKey = ep >= 240 ? 'ep3' : 'ep2';
      bridgeBranchKey = br;
      setTimeout(() => {
        window.applyEnvelopeCellToPov({
          windMps: w,
          signedThrustPct: t,
          epochS: ep,
          windAzDeg: az,
          branchKey: br,
          seekGate: true
        });
      }, 350);
    }
  } catch (e) {}
})();
document.getElementById('btnCelestialToggle').addEventListener('click', () => {
  celestialAidingLocal = !celestialAidingLocal;
  postCfg({ celestial_aiding: celestialAidingLocal });
});
document.getElementById('btnLunarShadowQuick').addEventListener('click', () => {
  trnHoldOffLocal = !trnHoldOffLocal;
  postCfg({ trn_hold_off: trnHoldOffLocal });
});
document.getElementById('btnLunarTouchdown').addEventListener('click', () => {
  awaitingResetGen = lastResetGen;
  postCfg({ action: 'seek', target_t_s: 236.0 });
});
function fmtMetersCompact(m) {
  const v = Number(m ?? 0);
  return Math.abs(v) >= 1000 ? (v / 1000).toFixed(2) + ' km' : v.toFixed(2) + ' m';
}
function updateLunarEllipsePanel(d) {
  const panel = document.getElementById('lunarEllipsePanel');
  if (!panel) return;
  const le = d && d.lunar_ellipse;
  if (!le || !d.cfg || d.cfg.scenario !== 'lunar_lander') {
    panel.style.display = 'none';
    const pAgl = document.getElementById('pillLunarAgl');
    if (pAgl) pAgl.textContent = 'AGL —';
    const pGain = document.getElementById('pillLunarGain');
    if (pGain) pGain.textContent = 'TRN Tightening —';
    return;
  }
  panel.style.display = 'block';
  const isSh = le.active_mode === 'crater_shadow';
  const pillAgl = document.getElementById('pillLunarAgl');
  if (pillAgl) {
    pillAgl.textContent = le.at_touchdown
      ? ('SHACKLETON RIM TOUCHDOWN · AGL ' + Number(le.agl_m).toFixed(1) + ' m · ' + Number(le.speed_mps).toFixed(2) + ' m/s')
      : ('AGL ' + fmtMetersCompact(le.agl_m) + ' · ' + Number(le.speed_mps).toFixed(1) + ' m/s');
    pillAgl.className = 'pill ' + (le.at_touchdown ? 'live' : 'mock');
  }
  const pillGain = document.getElementById('pillLunarGain');
  if (pillGain) {
    pillGain.textContent = 'TRN Tightening: ' + Number(le.trn_gain_x || 1).toFixed(1) + '× smaller 3σ';
    pillGain.className = 'pill ' + (le.trn_gain_x >= 10 ? 'live' : '');
  }
  const btnQuick = document.getElementById('btnLunarShadowQuick');
  if (btnQuick) {
    btnQuick.classList.toggle('active', isSh);
    btnQuick.textContent = isSh ? 'Crater Shadow: ON (Restore TRN)' : 'Simulate Crater Shadow';
  }
  const cTrn = document.getElementById('lunarCardTrn');
  const cSh = document.getElementById('lunarCardShadow');
  if (cTrn) cTrn.classList.toggle('active-trn', !isSh);
  if (cSh) cSh.classList.toggle('active-shadow', isSh);

  const setVerdict = (id, v) => {
    const el = document.getElementById(id);
    if (!el) return;
    el.textContent = v;
    el.className = 'pill ' + (v === 'SAFE RIM PAD' ? 'live' : (v === 'MARGINAL RIM' ? 'mock' : 'warn'));
  };
  setVerdict('lunarVerdictTrn', le.trn_on.verdict);
  setVerdict('lunarVerdictShadow', le.crater_shadow.verdict);
  document.getElementById('lunarSig3Trn').textContent = '3σ CEP ' + fmtMetersCompact(le.trn_on.sig3_horiz_m);
  document.getElementById('lunarMetaTrn').textContent =
    '50% CEP ' + fmtMetersCompact(le.trn_on.cep50_m)
    + ' · Horiz Err ' + fmtMetersCompact(le.trn_on.horiz_err_m)
    + ' · Vert Err ' + fmtMetersCompact(le.trn_on.vert_err_m) + ' (±' + fmtMetersCompact(le.trn_on.sig3_vert_m) + ')';
  document.getElementById('lunarSig3Shadow').textContent = '3σ CEP ' + fmtMetersCompact(le.crater_shadow.sig3_horiz_m);
  document.getElementById('lunarMetaShadow').textContent =
    '50% CEP ' + fmtMetersCompact(le.crater_shadow.cep50_m)
    + ' · Horiz Err ' + fmtMetersCompact(le.crater_shadow.horiz_err_m)
    + ' · Vert Err ' + fmtMetersCompact(le.crater_shadow.vert_err_m) + ' (±' + fmtMetersCompact(le.crater_shadow.sig3_vert_m) + ')';

  const actPill = document.getElementById('lunarActiveModePill');
  if (actPill) {
    actPill.textContent = isSh ? 'ACTIVE: CRATER SHADOW' : 'ACTIVE: OPTICAL TRN';
    actPill.className = 'pill ' + (isSh ? 'warn' : 'live');
  }
  document.getElementById('lunarActiveErr').textContent =
    fmtMetersCompact(le.active.horiz_err_m) + ' H / ' + fmtMetersCompact(le.active.vert_err_m) + ' V';
  document.getElementById('lunarBaseMeta').textContent =
    'Active 3σ ' + fmtMetersCompact(le.active.sig3_horiz_m)
    + ' · Consumer MEMS Base: ' + fmtMetersCompact(le.ghost_horiz_err_m) + ' H / ' + fmtMetersCompact(le.ghost_vert_err_m) + ' V';
  const hda = d && d.lunar_hda;
  if (hda) {
    const bOn = hda.dark_lidar_on !== false;
    const btnLidar = document.getElementById('btnLunarDarkLidar');
    if (btnLidar) {
      btnLidar.textContent = bOn ? '3-Beam Doppler LiDAR + HDA: ON' : '3-Beam Doppler LiDAR + HDA: OFF';
      btnLidar.className = 'mini ' + (bOn ? '' : 'fault');
    }
    const lb = document.getElementById('lblHdaBeams');
    if (lb) lb.textContent = String(hda.lidar_beams_active) + '/3';
    const ld = document.getElementById('lblHdaDivert');
    if (ld) ld.textContent = hda.hda_divert_active ? 'DIVERT ACTIVE' : (bOn ? 'STANDBY' : 'DISABLED');
    const lh = document.getElementById('lblHdaHaz');
    if (lh) lh.textContent = Number(hda.nominal_hazard_slope_deg || 19.4).toFixed(1) + '°';
    const lp = document.getElementById('lblHdaPad');
    if (lp && Array.isArray(hda.selected_pad_xy)) lp.textContent = '[' + hda.selected_pad_xy[0] + ', ' + hda.selected_pad_xy[1] + '] m';
    const lc = document.getElementById('lblHdaCep');
    if (lc) lc.textContent = Number(hda.divert_cep50_m || 0.88).toFixed(2) + ' m';
  }
}
const btnLunarDarkLidar = document.getElementById('btnLunarDarkLidar');
if (btnLunarDarkLidar) {
  btnLunarDarkLidar.addEventListener('click', () => {
    const isOn = btnLunarDarkLidar.textContent.includes(': ON');
    postCfg({ dark_lidar_on: !isOn });
  });
}
document.querySelectorAll('[data-kill-axis]').forEach(btn => {
  btn.addEventListener('click', () => {
    const ax = Number(btn.getAttribute('data-kill-axis'));
    postCfg({ kill_gyro_axis: ax });
  });
});
const selFdiArch = document.getElementById('selFdiArch');
if (selFdiArch) {
  selFdiArch.addEventListener('change', e => {
    postCfg({ fdi_arch: e.target.value });
  });
}
const btnFdiSlowRamp = document.getElementById('btnFdiSlowRamp');
if (btnFdiSlowRamp) {
  btnFdiSlowRamp.addEventListener('click', () => {
    const curMode = String((lastState && lastState.cfg && lastState.cfg.fdi_fault_mode) || 'step');
    const curKill = Number((lastState && lastState.cfg && lastState.cfg.kill_gyro_axis) ?? -1);
    if (curMode === 'ramp') {
      postCfg({ fdi_fault_mode: 'step', kill_gyro_axis: -1 });
    } else {
      postCfg({ fdi_fault_mode: 'ramp', kill_gyro_axis: curKill >= 0 ? curKill : 2 });
    }
  });
}
const btnFdiBoxOutage = document.getElementById('btnFdiBoxOutage');
if (btnFdiBoxOutage) {
  btnFdiBoxOutage.addEventListener('click', () => {
    const curMode = String((lastState && lastState.cfg && lastState.cfg.fdi_fault_mode) || 'step');
    postCfg({ fdi_fault_mode: curMode === 'box_a' ? 'step' : 'box_a', kill_gyro_axis: -1 });
  });
}
function updateTetradFdiBar(d) {
  const fdi = d && d.tetrad_fdi;
  if (fdi) {
    const arch = String(fdi.arch || 'tetrad_4');
    const nG = Number(fdi.n_gyros || 4);
    const fMode = String(fdi.fault_mode || 'step');
    const isAmbig = Boolean(fdi.ambiguous);
    const pm = document.getElementById('pillTetradMode');
    if (pm) {
      if (isAmbig) {
        pm.textContent = 'DETECTED_1D_AMBIGUOUS (4 AXES TIED)';
        pm.className = 'pill warn';
      } else if (fMode === 'box_a') {
        pm.textContent = 'BOX_B_ACTIVE_3GYRO (BOX A LOST)';
        pm.className = 'pill mock';
      } else if (fdi.fault_isolated) {
        pm.textContent = String(fdi.mode || ('RECONFIGURED_' + (nG - 1) + 'GYRO')) + ' (ISO G' + fdi.isolated_axis + ')';
        pm.className = 'pill warn';
      } else {
        pm.textContent = String(fdi.mode || ('NOMINAL_' + nG + 'GYRO'));
        pm.className = 'pill live';
      }
    }
    const pg = document.getElementById('pillTetradGdop');
    if (pg) pg.textContent = 'GDOP ' + Number(fdi.gdop_active || 1.5).toFixed(2);
    const pp = document.getElementById('pillTetradParity');
    if (pp) pp.textContent = '|z| ' + Math.abs(Number(fdi.parity_z || 0)).toFixed(2);
    const pc = document.getElementById('pillTetradCusum');
    if (pc) pc.textContent = 'CUSUM ' + Number(fdi.cusum_stat || 0).toFixed(2);
    const title3d = document.getElementById('lblTetrad3dTitle');
    if (title3d) {
      title3d.textContent = arch === 'pentad_5'
        ? '3D 5-Gyro Sturza Pentad (2D Parity FDI)'
        : (arch === 'dual_box_6'
          ? '3D 6-Gyro Dual-Box Hexad (3D Parity FDI)'
          : '3D 4-Gyro Skewed Tetrad (1D Parity FDI)');
    }
    const ka = Number(fdi.kill_axis);
    document.querySelectorAll('[data-kill-axis]').forEach(btn => {
      const bax = Number(btn.getAttribute('data-kill-axis'));
      if (bax >= 4) btn.style.display = bax < nG ? '' : 'none';
      btn.classList.toggle('active', bax === ka && ka >= 0 && fMode !== 'box_a');
    });
    if (btnFdiSlowRamp) {
      btnFdiSlowRamp.classList.toggle('active', fMode === 'ramp');
      const rDps = Number(fdi.ramp_dps || 0);
      btnFdiSlowRamp.textContent = fMode === 'ramp'
        ? ('Slow Ramp: +' + rDps.toFixed(2) + ' dps')
        : 'Slow Ramp (+0.08 dps/s)';
    }
    if (btnFdiBoxOutage) {
      btnFdiBoxOutage.style.display = arch === 'dual_box_6' ? '' : 'none';
      btnFdiBoxOutage.classList.toggle('active', fMode === 'box_a');
    }
  }
  const r5 = d && d.r5f_fc;
  if (r5) {
    const rb = document.getElementById('pillR5fFcBadge');
    if (rb) {
      const r5Timing = (r5.r5f_wcet_us != null)
        ? ('R5F ' + Number(r5.r5f_mean_us || 52.3).toFixed(1) + ' µs · WCET ' + Number(r5.r5f_wcet_us).toFixed(1) + ' µs')
        : (Number(r5.host_step_us).toFixed(1) + ' µs');
      rb.textContent = 'R5F FC ' + r5.magic
        + ' · ' + (Number(r5.armr5_text_bytes) / 1000).toFixed(1) + ' KB'
        + ' · ' + (r5.zero_heap ? '0 B Heap' : 'Heap')
        + ' · ' + r5.abi_bytes
        + ' · ' + Number(r5.parity_gimbal_deg).toFixed(4) + '°'
        + ' · ' + r5Timing;
    }
  }
}
function updateHgvPanel(d) {
  const panel = document.getElementById('hgvTelemetryPanel');
  if (!panel) return;
  const hgv = d && d.hgv_telemetry;
  if (!hgv || !d.cfg || d.cfg.scenario !== 'hypersonic_hgv') {
    panel.style.display = 'none';
    return;
  }
  panel.style.display = 'block';
  const pm = document.getElementById('pillHgvMach');
  if (pm) pm.textContent = 'Mach ' + Number(hgv.mach).toFixed(2);
  const pb = document.getElementById('pillHgvBlackout');
  if (pb) {
    pb.textContent = hgv.plasma_blackout ? 'PLASMA BLACKOUT' : 'POST-BO GNSS LOCK';
    pb.className = 'pill ' + (hgv.plasma_blackout ? 'warn' : 'live');
  }
  const pe = document.getElementById('pillHgvEdwards');
  if (pe) {
    pe.textContent = hgv.edwards_inside ? 'EDWARDS 22L IN FOOTPRINT' : 'OUTSIDE FOOTPRINT';
    pe.className = 'pill ' + (hgv.edwards_inside ? 'live' : 'warn');
  }
  const ls = document.getElementById('lblHgvStats');
  if (ls) {
    ls.textContent =
      'q\u0307 ' + Number(hgv.q_dot_w_cm2).toFixed(1) + ' W/cm²'
      + ' · T_TPS ' + Number(hgv.T_tps_c).toFixed(0) + ' °C'
      + ' · T_IMU ' + Number(hgv.T_imu_c).toFixed(1) + ' °C'
      + ' · Footprint ' + Number(hgv.footprint_area_km2).toLocaleString() + ' km²';
  }
}
let marsEclipseBlackoutLocal = true;
let marsAeroViewMode = false;
const btnMarsEclipse = document.getElementById('btnMarsEclipse');
if (btnMarsEclipse) {
  btnMarsEclipse.addEventListener('click', () => {
    marsEclipseBlackoutLocal = !marsEclipseBlackoutLocal;
    postCfg({ mars_eclipse_blackout: marsEclipseBlackoutLocal });
  });
}
const btnMarsBurnJump = document.getElementById('btnMarsBurnJump');
if (btnMarsBurnJump) {
  btnMarsBurnJump.addEventListener('click', () => {
    awaitingResetGen = lastResetGen;
    postCfg({ action: 'seek', target_t_s: 480.0 });
  });
}
const btnMarsAeroView = document.getElementById('btnMarsAeroView');
if (btnMarsAeroView) {
  btnMarsAeroView.addEventListener('click', () => {
    marsAeroViewMode = !marsAeroViewMode;
    btnMarsAeroView.classList.toggle('primary', marsAeroViewMode);
    btnMarsAeroView.textContent = marsAeroViewMode ? 'Viewing: Aerobraking (Back to MOI)' : 'Aerobraking (e: 0.82→0.05)';
    if (marsAeroViewMode && typeof setWorkspaceTab === 'function' && !workspaceAllMode && activeWorkspaceTab === 'flight') {
      setWorkspaceTab('telemetry');
    }
    if (lastState) {
      const baseMode = lastState.cfg.baseline_mode || 'consumer_openloop';
      const showBaseline = (baseMode !== 'off');
      const activeSensorLbl = lastState.active_sensor_label || lastState.tier_label || 'Active Sensor';
      const activeTrackLbl = lastState.active_track_label || (activeSensorLbl + ' + ' + lastState.filter_label.split(' ')[0]);
      const baselineLbl = lastState.baseline_label || 'Baseline: Consumer MEMS (Open-Loop)';
      renderFlightTestPanel(lastState, lastState.cfg.scenario + ':' + lastResetGen, showBaseline, activeTrackLbl, baselineLbl, { responsive: true, displaylogo: false, scrollZoom: true });
    }
  });
}
function updateMarsMoiPanel(d) {
  const panel = document.getElementById('marsMoiPanel');
  if (!panel) return;
  const mm = d && d.mars_moi;
  if (!mm || !d.cfg || d.cfg.scenario !== 'mars_moi_fleet') {
    panel.style.display = 'none';
    return;
  }
  panel.style.display = 'block';
  marsEclipseBlackoutLocal = Boolean(mm.eclipse_blackout);
  const pEcc = document.getElementById('pillMarsEcc');
  if (pEcc) {
    const eVal = Number(mm.e_now || 0);
    pEcc.textContent = (mm.captured ? 'CAPTURED · e=' : 'HYPERBOLIC · e=') + eVal.toFixed(3);
    pEcc.className = 'pill ' + (mm.captured ? 'live' : 'mock');
  }
  const pFl = document.getElementById('pillMarsFleet');
  if (pFl) {
    pFl.textContent = 'Fleet ' + Number(mm.fleet_captured_count || 0) + '/' + Number(mm.fleet_total || 8) + ' Captured';
    pFl.className = 'pill ' + (Number(mm.fleet_captured_count || 0) >= Number(mm.fleet_total || 8) ? 'live' : 'mock');
  }
  const pGh = document.getElementById('pillMarsGhost');
  if (pGh) {
    const go = String(mm.ghost_outcome || 'ESCAPED');
    pGh.textContent = 'MEMS Ghost: ' + go + ' (e=' + Number(mm.ghost_e || 0).toFixed(2) + ')';
    pGh.className = 'pill ' + (go === 'CAPTURED' ? 'live' : 'warn');
  }
  const pSt = document.getElementById('pillMarsStar');
  if (pSt) {
    pSt.textContent = mm.star_tracker_active ? 'STAR TRACKER LOCKED' : 'ECLIPSE / PLUME BLACKOUT';
    pSt.className = 'pill ' + (mm.star_tracker_active ? 'live' : 'warn');
  }
  const bEc = document.getElementById('btnMarsEclipse');
  if (bEc) {
    bEc.textContent = mm.eclipse_blackout ? 'Eclipse Blackout: ON' : 'Eclipse Blackout: OFF';
    bEc.className = 'mini ' + (mm.eclipse_blackout ? 'fault' : '');
  }
  const ls = document.getElementById('lblMarsStats');
  if (ls) {
    ls.textContent =
      'h_p ' + Number(mm.hp_km || 0).toFixed(0) + ' km'
      + ' · Alt ' + Number(mm.alt_km || 0).toFixed(0) + ' km'
      + ' · v ' + Number(mm.v_km_s || 0).toFixed(2) + ' km/s'
      + ' · ' + Number(mm.light_time_min || 11.8).toFixed(1) + ' min Light-Time';
  }
}
const btnBoosterTd = document.getElementById('btnBoosterTouchdown');
if (btnBoosterTd) {
  btnBoosterTd.addEventListener('click', () => {
    awaitingResetGen = lastResetGen;
    postCfg({ action: 'seek', target_t_s: 295.0 });
  });
}
let curBoosterFlexNotch = true;
const btnBoosterFlexNotch = document.getElementById('btnBoosterFlexNotch');
if (btnBoosterFlexNotch) {
  btnBoosterFlexNotch.addEventListener('click', () => {
    curBoosterFlexNotch = !curBoosterFlexNotch;
    postCfg({ flex_notch: curBoosterFlexNotch });
  });
}
function updateBoosterEllipsePanel(d) {
  const panel = document.getElementById('boosterEllipsePanel');
  if (!panel) return;
  const be = d && d.booster_ellipse;
  if (!be || !d.cfg || d.cfg.scenario !== 'booster_rtls') {
    panel.style.display = 'none';
    const pAgl = document.getElementById('pillBoosterAgl');
    if (pAgl) pAgl.textContent = 'AGL —';
    const pPl = document.getElementById('pillBoosterPlasma');
    if (pPl) pPl.textContent = 'GNSS —';
    return;
  }
  panel.style.display = 'block';
  curBoosterFlexNotch = be.flex_notch_on !== false;
  if (btnBoosterFlexNotch) {
    btnBoosterFlexNotch.textContent = curBoosterFlexNotch
      ? 'Bending Notch 14.2/23.8 Hz: ON'
      : 'Bending Notch 14.2/23.8 Hz: OFF';
    btnBoosterFlexNotch.className = 'mini ' + (curBoosterFlexNotch ? '' : 'fault');
  }
  const pillAgl = document.getElementById('pillBoosterAgl');
  if (pillAgl) {
    pillAgl.textContent = be.at_touchdown
      ? ('LZ-1 TOUCHDOWN · AGL ' + Number(be.agl_m).toFixed(1) + ' m · ' + Number(be.speed_mps).toFixed(2) + ' m/s')
      : ('AGL ' + fmtMetersCompact(be.agl_m) + ' · ' + Number(be.speed_mps).toFixed(1) + ' m/s');
    pillAgl.className = 'pill ' + (be.at_touchdown ? 'live' : 'mock');
  }
  const pillPl = document.getElementById('pillBoosterPlasma');
  if (pillPl) {
    pillPl.textContent = be.in_plasma_blackout ? 'PLASMA GNSS BLACKOUT' : 'GNSS / RADALT LOCK';
    pillPl.className = 'pill ' + (be.in_plasma_blackout ? 'warn' : 'live');
  }
  const vd = document.getElementById('boosterVerdict');
  if (vd) {
    vd.textContent = be.verdict;
    vd.className = 'pill ' + (be.verdict === 'SAFE LZ-1 PAD' ? 'live' : (be.verdict === 'MARGINAL LZ-1' ? 'mock' : 'warn'));
  }
  document.getElementById('boosterSig3').textContent = '3σ CEP ' + fmtMetersCompact(be.sig3_horiz_m);
  document.getElementById('boosterMetaEll').textContent =
    '50% CEP ' + fmtMetersCompact(be.cep50_m)
    + ' · Horiz Err ' + fmtMetersCompact(be.horiz_err_m)
    + ' · Vert Err ' + fmtMetersCompact(be.vert_err_m) + ' (±' + fmtMetersCompact(be.sig3_vert_m) + ')';
  document.getElementById('boosterVibPill').textContent = Number(be.vib_g_rms).toFixed(2) + ' g RMS';
  document.getElementById('boosterVreBias').textContent = Number(be.vre_bias_dph).toFixed(2) + ' °/hr';
  document.getElementById('boosterMetaVre').textContent =
    'k_VRE ' + Number(be.vre_k_dph_g2).toFixed(2) + ' dph/g² · Consumer MEMS VRE: ' + Number(be.vre_mems_dph).toFixed(1) + ' °/hr';
  const np = document.getElementById('boosterNotchPill');
  if (np) {
    np.textContent = curBoosterFlexNotch ? (Number(be.notch_rej_db).toFixed(1) + ' dB') : '0.0 dB · OFF';
    np.className = 'pill ' + (curBoosterFlexNotch ? 'live' : 'warn');
  }
  const cv = document.getElementById('boosterChatterVal');
  if (cv) {
    cv.textContent = 'Chatter ' + Number(be.tvc_chatter_rms_deg_s).toFixed(1) + ' °/s';
  }
  const fm = document.getElementById('boosterFlexMeta');
  if (fm) {
    fm.textContent =
      'Flex Rate ' + Number(be.flex_rate_rms_dps).toFixed(2) + ' °/s · Unnotched Ref: '
      + Number(be.tvc_chatter_raw_deg_s).toFixed(1) + ' °/s';
  }
  document.getElementById('boosterSpeedPill').textContent = 'Speed ' + Number(be.speed_mps).toFixed(1) + ' m/s';
  document.getElementById('boosterActiveErr').textContent =
    fmtMetersCompact(be.horiz_err_m) + ' H / ' + fmtMetersCompact(be.vert_err_m) + ' V';
  document.getElementById('boosterBaseMeta').textContent =
    'Consumer MEMS Base: ' + fmtMetersCompact(be.ghost_horiz_err_m) + ' H';
}
let guidedDemoActive = false;
let guidedDemoMode = 'thermal_gnss';
const lastRegBadgeTxt = {};
document.getElementById('btnGuidedDemo').addEventListener('click', async () => {
  if (guidedDemoActive && guidedDemoMode === 'thermal_gnss') {
    await postCfg({ action: 'stop_guided_demo' });
  } else {
    awaitingResetGen = lastResetGen;
    mapZoomRev += 1;
    await postCfg({ action: 'guided_fault_demo' });
  }
});
document.getElementById('btnGuidedSlewDemo').addEventListener('click', async () => {
  if (guidedDemoActive && guidedDemoMode === 'vib_slew') {
    await postCfg({ action: 'stop_guided_demo' });
  } else {
    awaitingResetGen = lastResetGen;
    mapZoomRev += 1;
    await postCfg({ action: 'guided_slew_demo' });
  }
});
function setRegHexBadge(id, text, stateCls, tooltip) {
  const el = document.getElementById(id);
  if (!el) return;
  const prev = lastRegBadgeTxt[id];
  el.textContent = text;
  el.title = tooltip;
  el.classList.remove('on', 'off');
  if (stateCls) el.classList.add(stateCls);
  if (prev !== undefined && prev !== text) {
    el.classList.add('flash');
    setTimeout(() => el.classList.remove('flash'), 650);
  }
  lastRegBadgeTxt[id] = text;
}
function updatePlRegBadges(pr) {
  if (!pr) return;
  const src = pr.source === 'live_axil_readback' ? 'Live ZUBoard 1CG AXI-Lite readback' : 'Mock PL register model';
  setRegHexBadge(
    'regHexTier',
    '0xA4 ' + (pr.noise_amp_hex || '—'),
    '',
    'REG_NOISE_AMP (0xA4) = ' + pr.noise_amp_hex + ' (' + src + ')'
  );
  const tempcoOn = Number(pr.tempco_u32 || 0) !== 0;
  setRegHexBadge(
    'regHexTempco',
    '0xB4 ' + (pr.tempco_hex || '—'),
    tempcoOn ? 'on' : 'off',
    'REG_DRIVE_PHI_FREQCO (0xB4) = ' + pr.tempco_hex + ' · ' + (tempcoOn ? 'Active' : 'Disabled') + ' (' + src + ')'
  );
  const b11 = Number(pr.ctrl_b11 || 0);
  setRegHexBadge(
    'regHexSlew',
    '0x00 ' + (pr.ctrl_hex || '—') + ' [' + b11 + ']',
    b11 ? 'on' : 'off',
    'REG_CTRL (0x00) = ' + pr.ctrl_hex + ' · CTRL[11] SlewFreeze=' + b11 + ' (' + src + ')'
  );
  const b10 = Number(pr.ctrl_b10 || 0);
  setRegHexBadge(
    'regHexNotch',
    '0x00 ' + (pr.ctrl_hex || '—') + ' [' + b10 + ']',
    b10 ? 'on' : 'off',
    'REG_CTRL (0x00) = ' + pr.ctrl_hex + ' · CTRL[10] 2f0 Notch=' + b10 + ' (' + src + ')'
  );
  const bkNib = Number(pr.boxcar_nibble || 0);
  setRegHexBadge(
    'regHexBoxcar',
    '0x04 ' + (pr.decim_hex || '—'),
    bkNib > 0 ? 'on' : 'off',
    'REG_DECIM (0x04) = ' + pr.decim_hex + ' · [23:20]=0x' + bkNib.toString(16).toUpperCase() + ' (' + src + ')'
  );
  const b15 = Number(pr.ctrl_b15 || 0);
  const hasPlTcn = Boolean(pr.has_pl_tcn);
  setRegHexBadge(
    'regHexTcn',
    hasPlTcn ? ('PL 0xF0 [' + b15 + ']') : ('CTRL[15]=' + b15),
    b15 ? 'on' : 'off',
    (hasPlTcn ? 'On-Chip PL INT8 TCN (0xF0=' + pr.tcn_bias_hex + ', 0xF4=' + pr.tcn_status_hex + ')' : 'Host TCN Twin (CTRL[15]=' + b15 + ')') + ' (' + src + ')'
  );
  const pTcn = document.getElementById('pillPlTcn');
  if (pTcn) {
    pTcn.style.display = hasPlTcn ? '' : 'none';
    if (hasPlTcn) {
      pTcn.textContent = b15 ? ('PL INT8 TCN ON · ' + (Number(pr.tcn_bias_mdph || 0) / 1000).toFixed(1) + ' °/hr') : 'PL INT8 TCN OFF (0xF0=0)';
      pTcn.className = 'pill ' + (b15 ? 'live' : 'warn');
    }
  }
  const sumPl = document.getElementById('sumPlRegs');
  if (sumPl) {
    sumPl.textContent = (pr.ctrl_hex || '0x00') + ' · ' + (tempcoOn ? '0xB4 ON' : '0xB4 OFF');
  }
}
function updateGuidedDemoUi(gd) {
  const btnTh = document.getElementById('btnGuidedDemo');
  const btnSl = document.getElementById('btnGuidedSlewDemo');
  const box = document.getElementById('demoBox');
  const titleEl = document.getElementById('demoPhaseTitle');
  const timerEl = document.getElementById('demoTimer');
  const barWrap = document.getElementById('demoBarWrap');
  const barFill = document.getElementById('demoBarFill');
  const detEl = document.getElementById('demoPhaseDetail');
  if (!btnTh || !box) return;
  if (!gd) {
    guidedDemoActive = false;
    btnTh.classList.remove('running');
    btnTh.textContent = 'Thermal + GNSS Demo (24 s)';
    if (btnSl) { btnSl.classList.remove('running'); btnSl.textContent = 'SlewFreeze Shock Demo (20 s)'; }
    box.style.display = 'none';
    return;
  }
  guidedDemoActive = Boolean(gd.active);
  guidedDemoMode = gd.mode || 'thermal_gnss';
  const thRun = guidedDemoActive && guidedDemoMode === 'thermal_gnss';
  const slRun = guidedDemoActive && guidedDemoMode === 'vib_slew';
  btnTh.classList.toggle('running', thRun);
  if (btnSl) btnSl.classList.toggle('running', slRun);
  if (guidedDemoActive) {
    const stgLbl = ' (' + (Number(gd.stage ?? 0) + 1) + '/' + (gd.total_stages || 4) + ')';
    btnTh.textContent = thRun ? ('Stop Thermal Demo' + stgLbl) : 'Thermal + GNSS Demo (24 s)';
    if (btnSl) btnSl.textContent = slRun ? ('Stop SlewFreeze Demo' + stgLbl) : 'SlewFreeze Shock Demo (20 s)';
    box.style.display = 'flex';
    box.classList.add('active');
    titleEl.textContent = gd.phase_title || 'Running Guided Demo…';
    timerEl.textContent = Number(gd.elapsed_s || 0).toFixed(1) + 's / ' + Number(gd.total_s || 24).toFixed(0) + 's';
    barWrap.style.display = '';
    barFill.style.width = Math.max(0, Math.min(100, Number(gd.progress_pct || 0))).toFixed(1) + '%';
    detEl.textContent = gd.phase_detail || '';
  } else {
    btnTh.textContent = 'Thermal + GNSS Demo (24 s)';
    if (btnSl) btnSl.textContent = 'SlewFreeze Shock Demo (20 s)';
    box.classList.remove('active');
    if (gd.summary) {
      box.style.display = 'flex';
      titleEl.textContent = guidedDemoMode === 'vib_slew' ? 'Last SlewFreeze A/B Result' : 'Last Thermal + GNSS A/B Result';
      timerEl.textContent = 'Done';
      barWrap.style.display = 'none';
      detEl.textContent = gd.summary;
    } else {
      box.style.display = 'none';
    }
  }
}
document.getElementById('btnRewind').addEventListener('click', async () => {
  const btn = document.getElementById('btnRewind');
  btn.disabled = true;
  await postCfg({ action: 'rewind' });
  setTimeout(() => { btn.disabled = false; }, 220);
});
document.getElementById('btnReset').addEventListener('click', async () => {
  const btn = document.getElementById('btnReset');
  btn.disabled = true;
  btn.textContent = 'Resetting…';
  awaitingResetGen = lastResetGen;
  mapZoomRev += 1;
  await postCfg({ action: 'reset' });
  setTimeout(() => {
    btn.disabled = false;
    btn.textContent = 'Reset';
  }, 1500);
});
let hudVisible = true;
document.getElementById('btnToggleHud').addEventListener('click', () => {
  hudVisible = !hudVisible;
  document.getElementById('btnToggleHud').textContent = hudVisible ? 'Hide HUD' : 'Show HUD';
  if (lastState) updateAttitudeHud(lastState);
});
function updateAttitudeHud(d) {
  const box = document.getElementById('hudOverlay');
  if (!box || !d || !d.kpi || !d.cfg) return;
  const sc = d.cfg.scenario;
  if (!hudVisible || sc === 'startracker') {
    box.style.display = 'none';
    return;
  }
  box.style.display = 'flex';
  const curStyle = (document.getElementById('selMapStyle')?.value) || '';
  box.classList.toggle('enu-pad', curStyle === 'enu');
  const roll = Number(d.kpi.roll_deg ?? 0);
  const pitch = Number(d.kpi.pitch_deg ?? 0);
  const hdg = Number(d.kpi.heading_deg ?? 0);
  const estRoll = Number(d.kpi.est_roll_deg ?? roll);
  const estPitch = Number(d.kpi.est_pitch_deg ?? pitch);
  const ghostRoll = Number(d.kpi.ghost_roll_deg ?? roll);
  const ghostPitch = Number(d.kpi.ghost_pitch_deg ?? pitch);
  const attErr = Number(d.kpi.att_err_deg ?? 0);
  const ghostAttErr = Number(d.kpi.ghost_att_err_deg ?? 0);
  const inv = Boolean(d.kpi.inverted);
  const gLoad = Number(d.kpi.g_load ?? 1.0);
  const spd = Number(d.kpi.speed_mps ?? 0);
  const alt = Number(d.kpi.alt_display ?? 0);
  const altU = d.kpi.alt_unit || 'm';

  box.classList.toggle('inverted', inv);
  const horizon = document.getElementById('hudHorizon');
  if (horizon) {
    const pitchPx = Math.max(-52, Math.min(52, pitch * 1.1));
    horizon.setAttribute('transform', 'translate(46,46) rotate(' + (-roll).toFixed(1) + ') translate(0,' + pitchPx.toFixed(1) + ')');
  }
  const estHor = document.getElementById('hudEstHorizon');
  if (estHor) {
    const showEst = (hudDualMode === 'both' || hudDualMode === 'est');
    estHor.style.display = showEst ? '' : 'none';
    if (showEst) {
      const epPx = Math.max(-52, Math.min(52, estPitch * 1.1));
      estHor.setAttribute('transform', 'translate(46,46) rotate(' + (-estRoll).toFixed(1) + ') translate(0,' + epPx.toFixed(1) + ')');
    }
  }
  const ghostHor = document.getElementById('hudGhostHorizon');
  if (ghostHor) {
    const showGh = (hudDualMode === 'both' || hudDualMode === 'ghost') && (d.cfg.baseline_mode !== 'off');
    ghostHor.style.display = showGh ? '' : 'none';
    if (showGh) {
      const gpPx = Math.max(-52, Math.min(52, ghostPitch * 1.1));
      ghostHor.setAttribute('transform', 'translate(46,46) rotate(' + (-ghostRoll).toFixed(1) + ') translate(0,' + gpPx.toFixed(1) + ')');
    }
  }
  const legEl = document.getElementById('hudDualLeg');
  if (legEl) legEl.style.display = hudDualMode === 'off' ? 'none' : 'flex';
  const estErrEl = document.getElementById('hudEstErr');
  if (estErrEl) {
    estErrEl.textContent = attErr.toFixed(2) + '°';
    estErrEl.style.color = attErr > 2.0 ? '#F06A50' : (attErr > 0.5 ? '#E8B339' : '#2EC492');
  }
  const ghErrEl = document.getElementById('hudGhostErr');
  if (ghErrEl) {
    ghErrEl.textContent = ghostAttErr.toFixed(1) + '°';
    ghErrEl.style.color = ghostAttErr > 5.0 ? '#F06A50' : '#E8B339';
  }
  const skyEl = document.getElementById('hudSky');
  const gndEl = document.getElementById('hudGround');
  if (skyEl && gndEl) {
    if (sc === 'mars_moi_fleet') {
      skyEl.setAttribute('fill', '#070A12');
      gndEl.setAttribute('fill', '#8A3B22');
    } else if (sc === 'lunar_lander' || sc === 'satellite') {
      skyEl.setAttribute('fill', '#090D16');
      gndEl.setAttribute('fill', sc === 'lunar_lander' ? '#4F545E' : '#184A7A');
    } else if (sc === 'submarine') {
      skyEl.setAttribute('fill', '#0D3B5E');
      gndEl.setAttribute('fill', '#092238');
    } else {
      skyEl.setAttribute('fill', '#1D63B8');
      gndEl.setAttribute('fill', '#6B4226');
    }
  }
  document.getElementById('hudRoll').textContent = (roll >= 0 ? '+' : '') + roll.toFixed(1) + '°';
  document.getElementById('hudPitch').textContent = (pitch >= 0 ? '+' : '') + pitch.toFixed(1) + '°';
  document.getElementById('hudHdg').textContent = String(Math.round(hdg) % 360).padStart(3, '0') + '°';
  document.getElementById('hudSpd').textContent = spd.toFixed(1) + ' m/s';
  document.getElementById('hudAlt').textContent = (Math.abs(alt) >= 100 ? alt.toFixed(0) : alt.toFixed(2)) + ' ' + altU.replace(' MSL', '');
  const gLbl = document.getElementById('hudGLbl');
  const gVal = document.getElementById('hudGVal');
  const gFill = document.getElementById('hudGFill');
  if (gLbl) gLbl.textContent = sc === 'lunar_lander' ? 'LOAD (1/6 g)' : (sc === 'mars_moi_fleet' ? 'THRUST (0.38g)' : 'G-LOAD');
  if (gVal) {
    gVal.textContent = gLoad.toFixed(2) + ' g';
    gVal.style.color = gLoad >= 5.2 ? '#F06A50' : (gLoad >= 3.0 ? '#E8B339' : (sc === 'lunar_lander' ? '#4DA3FF' : '#2EC492'));
  }
  if (gFill) {
    gFill.style.width = Math.max(4, Math.min(100, (gLoad / 7.5) * 100)).toFixed(1) + '%';
    gFill.style.backgroundColor = gLoad >= 5.2 ? '#F06A50' : (gLoad >= 3.0 ? '#E8B339' : (sc === 'lunar_lander' ? '#4DA3FF' : '#2EC492'));
  }
}

document.getElementById('btnResetZoom').addEventListener('click', () => {
  mapZoomRev += 1;
  terrain3dInitKey = null;
  terrain3dDynIdx = null;
  povOrbitOff = { az: 0.0, el: 0.0 };
  if (lastState) renderState(lastState);
});
document.getElementById('selTerrainExag').addEventListener('change', e => {
  terrainExag = parseInt(e.target.value, 10) || 3;
  if (mapStyle === 'terrain3d' && terrain3dInitKey !== null) {
    Plotly.relayout('plotMap', { 'scene.aspectratio.z': exagToAspectZ(terrainExag) });
  } else if (lastState) {
    renderState(lastState);
  }
});
function sync3dToggleBtn() {
  const btn = document.getElementById('btnToggle3d');
  const bChase = document.getElementById('btnPovChase');
  const bCockpit = document.getElementById('btnPovCockpit');
  const bSplit = document.getElementById('btnTogglePovPane');
  const bExp = document.getElementById('btnPovExpand');
  const is3d = (mapStyle === 'terrain3d');
  if (btn) {
    btn.textContent = is3d ? '2D Map' : '3D Terrain';
    btn.classList.toggle('primary', is3d);
  }
  if (bChase) bChase.classList.toggle('primary', povMode === 'pov_chase');
  if (bCockpit) bCockpit.classList.toggle('primary', povMode === 'pov_cockpit');
  if (bSplit) {
    bSplit.textContent = showPovPane ? '3D POV Split: ON' : '3D POV Split: OFF';
    bSplit.classList.toggle('primary', showPovPane);
  }
  if (bExp) {
    bExp.textContent = povExpanded ? 'Split View' : 'Expand';
    bExp.classList.toggle('primary', povExpanded);
  }
}
sync3dToggleBtn();

document.getElementById('selMapStyle').addEventListener('change', e => {
  mapStyle = e.target.value;
  if (mapStyle !== 'terrain3d') last2dMapStyle = mapStyle;
  sync3dToggleBtn();
  mapZoomRev += 1;
  if (lastState) renderState(lastState);
});
document.getElementById('btnToggle3d').addEventListener('click', () => {
  if (mapStyle === 'terrain3d') {
    mapStyle = last2dMapStyle || (themeMode === 'dark' ? 'carto-darkmatter' : 'open-street-map');
  } else {
    last2dMapStyle = mapStyle;
    mapStyle = 'terrain3d';
  }
  document.getElementById('selMapStyle').value = mapStyle;
  sync3dToggleBtn();
  mapZoomRev += 1;
  if (lastState) renderState(lastState);
});
document.getElementById('btnPovChase').addEventListener('click', () => {
  povMode = 'pov_chase';
  showPovPane = true;
  povOrbitOff = { az: 0.0, el: 0.0 };
  sync3dToggleBtn();
  if (lastState) renderState(lastState);
});
document.getElementById('btnPovCockpit').addEventListener('click', () => {
  povMode = 'pov_cockpit';
  showPovPane = true;
  povOrbitOff = { az: 0.0, el: 0.0 };
  sync3dToggleBtn();
  if (lastState) renderState(lastState);
});
const btnTogglePovPaneEl = document.getElementById('btnTogglePovPane');
if (btnTogglePovPaneEl) {
  btnTogglePovPaneEl.addEventListener('click', () => {
    showPovPane = !showPovPane;
    if (!showPovPane) povExpanded = false;
    sync3dToggleBtn();
    if (lastState) renderState(lastState);
    setTimeout(() => {
      try { Plotly.Plots.resize('plotMap'); } catch (e) {}
      try { if (showPovPane) Plotly.Plots.resize('plotPov'); } catch (e) {}
    }, 60);
  });
}
const btnPovExpandEl = document.getElementById('btnPovExpand');
if (btnPovExpandEl) {
  btnPovExpandEl.addEventListener('click', () => {
    povExpanded = !povExpanded;
    if (povExpanded) showPovPane = true;
    sync3dToggleBtn();
    if (lastState) renderState(lastState);
    setTimeout(() => {
      try { Plotly.Plots.resize('plotPov'); } catch (e) {}
      try { if (!povExpanded) Plotly.Plots.resize('plotMap'); } catch (e) {}
    }, 60);
  });
}
const btnHudDualEl = document.getElementById('btnHudDual');
if (btnHudDualEl) {
  const dualCycle = ['both', 'est', 'ghost', 'off'];
  const dualLabels = { both: 'HUD: Both', est: 'HUD: ESKF', ghost: 'HUD: Ghost', off: 'HUD: Off' };
  btnHudDualEl.addEventListener('click', () => {
    const idx = dualCycle.indexOf(hudDualMode);
    hudDualMode = dualCycle[(idx + 1) % dualCycle.length];
    btnHudDualEl.textContent = dualLabels[hudDualMode];
    if (lastState) updateAttitudeHud(lastState);
  });
}
const btnCovTubeEl = document.getElementById('btnCovTube');
if (btnCovTubeEl) {
  btnCovTubeEl.addEventListener('click', () => {
    showCovTube = !showCovTube;
    btnCovTubeEl.textContent = showCovTube ? '3σ Tube' : '3σ Tube: OFF';
    btnCovTubeEl.classList.toggle('primary', showCovTube);
    terrain3dInitKey = null;
    if (lastState) renderState(lastState);
  });
}
const btnFlexNotchQuickEl = document.getElementById('btnFlexNotchQuick');
if (btnFlexNotchQuickEl) {
  btnFlexNotchQuickEl.addEventListener('click', () => {
    curBoosterFlexNotch = !curBoosterFlexNotch;
    postCfg({ flex_notch: curBoosterFlexNotch });
  });
}
document.getElementById('selStarView').addEventListener('change', e => {
  starViewMode = e.target.value;
  if (lastState) renderState(lastState);
});
document.getElementById('selStarCmap').addEventListener('change', e => {
  starCmapMode = e.target.value;
  if (lastState) renderState(lastState);
});
document.getElementById('selPosAxis').addEventListener('change', e => {
  posAxisMode = e.target.value;
  if (lastState) renderState(lastState);
});
let biasUnit = 'dph';
let lastNonHystOverlay = 'temp';
let pinnedHystLoop = null;
function syncPlModeButtons() {
  const sel = document.getElementById('selPlOverlay');
  const btnHyst = document.getElementById('btnHystToggle');
  const btnUnit = document.getElementById('btnBiasUnit');
  const btnPin = document.getElementById('btnPinGhostLoop');
  const btnClear = document.getElementById('btnClearHyst');
  const isHyst = sel && sel.value === 'hyst';
  if (btnUnit) btnUnit.textContent = biasUnit === 'dph' ? 'Units: °/hr' : 'Units: dps';
  if (btnHyst) {
    btnHyst.textContent = isHyst ? 'Time Series' : 'Hysteresis Loop';
    btnHyst.classList.toggle('primary', Boolean(isHyst));
  }
  if (btnPin) {
    btnPin.style.display = isHyst ? 'inline-flex' : 'none';
    btnPin.textContent = pinnedHystLoop ? 'Unpin Ghost' : 'Pin Ghost Loop';
    btnPin.classList.toggle('fault', Boolean(pinnedHystLoop));
    btnPin.classList.toggle('active', Boolean(pinnedHystLoop));
  }
  if (btnClear) {
    btnClear.style.display = isHyst ? 'inline-flex' : 'none';
  }
}
document.getElementById('btnPinGhostLoop').addEventListener('click', () => {
  if (pinnedHystLoop) {
    pinnedHystLoop = null;
  } else if (lastState && Array.isArray(lastState.hist_pl) && lastState.hist_pl.length > 0) {
    const pts = lastState.hist_pl.map(p => ({
      temp_c: Number(p.temp_c ?? 25.0),
      wz_err: Number(p.wz_err ?? 0.0)
    }));
    const wzArr = pts.map(p => p.wz_err);
    const spanDps = Math.max(...wzArr) - Math.min(...wzArr);
    const tcnOffCnt = lastState.hist_pl.filter(p => p.tcn_on === 0).length;
    const tcnLabel = (tcnOffCnt >= lastState.hist_pl.length / 2) ? 'TCN OFF' : 'TCN ON';
    pinnedHystLoop = { pts, tcnLabel, spanDps };
  }
  syncPlModeButtons();
  if (lastState) renderState(lastState);
});
document.getElementById('btnThermalCycle').addEventListener('click', () => {
  pausedLocal = false;
  document.getElementById('btnPause').textContent = 'Pause';
  postCfg({ action: 'thermal_cycle' });
});
document.getElementById('btnClearHyst').addEventListener('click', () => {
  postCfg({ action: 'clear_pl_hist' });
  if (lastState) {
    lastState.hist_pl = [];
    renderState(lastState);
  }
});
document.getElementById('btnBiasUnit').addEventListener('click', () => {
  biasUnit = biasUnit === 'dph' ? 'dps' : 'dph';
  syncPlModeButtons();
  if (lastState) renderState(lastState);
});
document.getElementById('btnHystToggle').addEventListener('click', () => {
  const sel = document.getElementById('selPlOverlay');
  if (!sel) return;
  if (sel.value === 'hyst') {
    sel.value = lastNonHystOverlay || 'temp';
  } else {
    lastNonHystOverlay = sel.value;
    sel.value = 'hyst';
  }
  syncPlModeButtons();
  if (lastState) renderState(lastState);
});
document.getElementById('selPlOverlay').addEventListener('change', e => {
  if (e.target.value !== 'hyst') lastNonHystOverlay = e.target.value;
  syncPlModeButtons();
  if (lastState) renderState(lastState);
});
document.getElementById('btnPause').addEventListener('click', () => {
  pausedLocal = !pausedLocal;
  document.getElementById('btnPause').textContent = pausedLocal ? 'Resume' : 'Pause';
  const kLbl = document.getElementById('kbdSpaceLbl');
  if (kLbl) kLbl.textContent = pausedLocal ? 'Resume' : 'Pause';
  postCfg({ paused: pausedLocal });
});

function setSelectSafe(id, val, force) {
  const el = document.getElementById(id);
  if (!el) return;
  if (!force && (cfgInFlight > 0 || document.activeElement === el)) return;
  if (el.value !== val) el.value = val;
}

function syncDropdowns(cfg, force = false) {
  setSelectSafe('selScenario', cfg.scenario, force);
  setSelectSafe('selEndurance', String(Boolean(cfg.endurance_mode)), force);
  setSelectSafe('selFdiArch', cfg.fdi_arch || 'tetrad_4', force);
  setSelectSafe('selTier', cfg.tier, force);
  setSelectSafe('selTempco', String(cfg.tempco), force);
  setSelectSafe('selSlew', String(cfg.slew_freeze), force);
  setSelectSafe('selNotch', String(cfg.notch_2f0), force);
  setSelectSafe('selBoxcar', String(cfg.boxcar_log2 ?? 13), force);
  setSelectSafe('selTcn', String(cfg.tcn_comp), force);
  setSelectSafe('selFilter', cfg.filter_mode, force);
  setSelectSafe('selBaseline', cfg.baseline_mode || 'consumer_openloop', force);
  setSelectSafe('selFsHil', String(Math.round(cfg.fs_hil_hz || 1000000)), force);
  setSelectSafe('selWarp', String(cfg.time_warp), force);
  if (cfg.gyro_params) {
    syncKnobsFromParams(cfg.gyro_params, cfg.tier, force);
  }
  if (force || cfgInFlight === 0) {
    pausedLocal = !!cfg.paused;
    document.getElementById('btnPause').textContent = pausedLocal ? 'Resume' : 'Pause';
  }
}

