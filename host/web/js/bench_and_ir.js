// IMU HOOTL — Palettes, Gyro ADEV Presets & Goldeye SWIR IR Camera Model
const PALETTES = {
  light: {
    paper: '#FFFFFF',
    plot: '#FFFFFF',
    blue: '#1E4D8C',
    coral: '#C84B28',
    green: '#157F5B',
    amber: '#C48A14',
    purple: '#7A4B94',
    muted: '#5C6778',
    grid: '#E8E5DD',
    zero: '#D7D4CB',
    coast: '#C8C3B4',
    planEnu: '#D3D7DF',
    ink: '#161B22',
    markerRing: '#FFFFFF'
  },
  dark: {
    paper: '#15171A',
    plot: '#111316',
    blue: '#4DA3FF',
    coral: '#F06A50',
    green: '#2EC492',
    amber: '#E8B339',
    purple: '#B084F5',
    muted: '#8F97A3',
    grid: '#20242A',
    zero: '#363C45',
    coast: '#474F5B',
    planEnu: '#4A5260',
    ink: '#ECEEF2',
    markerRing: '#15171A'
  }
};

let themeMode = 'light';
try {
  const savedTheme = localStorage.getItem('imu_cockpit_theme');
  if (savedTheme === 'dark' || savedTheme === 'light') themeMode = savedTheme;
} catch (e) {}
let C = PALETTES[themeMode];

let cfgInFlight = 0;
let pausedLocal = false;
let lastResetGen = -1;
let awaitingResetGen = null;
let mapZoomRev = 0;
let mapStyle = themeMode === 'dark' ? 'carto-darkmatter' : 'open-street-map';
let starViewMode = 'mci_fpga';
let starCmapMode = 'parula';
let lastMapRenderKind = null;
let posAxisMode = 'en';
let lastState = null;
let adevPresetsData = null;
let terrainDemData = null;
let last2dMapStyle = mapStyle;
let terrainExag = 3;
let terrain3dInitKey = null;
let terrain3dDynIdx = null;
let povMode = 'pov_chase';
let showPovPane = true;
let povExpanded = false;
let povOrbitOff = { az: 0.0, el: 0.0 };
let povDragLast = null;
let hudDualMode = 'both';
let showCovTube = true;
let isMapInteracting = false;
let isFlexInteracting = false;
let isTetradInteracting = false;
let mapWheelTimer = null;
let localGyroParams = null;

function exagToAspectZ(exag) {
  const e = Number(exag || 3);
  if (e <= 1) return 0.24;
  if (e >= 5) return 0.92;
  return 0.55;
}

let flexOrbit = { az: 0.68, el: 0.42 };
let tetradOrbit = { az: 0.72, el: 0.45 };
let flexDragLast = null;
let tetradDragLast = null;
// Guard WebGL 3D orbit/pan/zoom on plotMap + smooth pointer-drag 3D orbit on mini-models
(() => {
  const el = document.getElementById('plotMap');
  if (el) {
    el.addEventListener('pointerdown', () => {
      isMapInteracting = true;
    }, { passive: true });
    el.addEventListener('wheel', () => {
      isMapInteracting = true;
      if (mapWheelTimer) clearTimeout(mapWheelTimer);
      mapWheelTimer = setTimeout(() => { isMapInteracting = false; }, 180);
    }, { passive: true });
  }
  const povEl = document.getElementById('plotPov');
  if (povEl) {
    povEl.style.cursor = 'grab';
    povEl.addEventListener('pointerdown', e => {
      povDragLast = [e.clientX, e.clientY];
      povEl.style.cursor = 'grabbing';
    }, { passive: true });
    povEl.addEventListener('dblclick', () => {
      povOrbitOff = { az: 0.0, el: 0.0 };
      if (lastState) renderState(lastState);
    });
  }
  const flEl = document.getElementById('plotFlexModel');
  if (flEl) {
    flEl.style.cursor = 'grab';
    flEl.addEventListener('pointerdown', e => {
      isFlexInteracting = true;
      flexDragLast = [e.clientX, e.clientY];
      flEl.style.cursor = 'grabbing';
    }, { passive: true });
    flEl.addEventListener('dblclick', () => {
      flexOrbit = { az: 0.68, el: 0.42 };
      if (lastState) renderState(lastState);
    });
  }
  const tdEl = document.getElementById('plotTetrad3d');
  if (tdEl) {
    tdEl.style.cursor = 'grab';
    tdEl.addEventListener('pointerdown', e => {
      isTetradInteracting = true;
      tetradDragLast = [e.clientX, e.clientY];
      tdEl.style.cursor = 'grabbing';
    }, { passive: true });
    tdEl.addEventListener('dblclick', () => {
      tetradOrbit = { az: 0.72, el: 0.45 };
      if (lastState) renderState(lastState);
    });
  }
  window.addEventListener('pointermove', e => {
    if (povDragLast) {
      povOrbitOff.az += (e.clientX - povDragLast[0]) * 0.010;
      povOrbitOff.el = Math.max(-0.55, Math.min(0.85, povOrbitOff.el + (e.clientY - povDragLast[1]) * 0.008));
      povDragLast = [e.clientX, e.clientY];
      if (lastState) renderState(lastState);
    }
    if (flexDragLast) {
      flexOrbit.az += (e.clientX - flexDragLast[0]) * 0.012;
      flexOrbit.el = Math.max(-1.25, Math.min(1.25, flexOrbit.el + (e.clientY - flexDragLast[1]) * 0.010));
      flexDragLast = [e.clientX, e.clientY];
      if (lastState) renderDynamics3dPanel(lastState, 'drag', { responsive: true, displaylogo: false });
    }
    if (tetradDragLast) {
      tetradOrbit.az += (e.clientX - tetradDragLast[0]) * 0.012;
      tetradOrbit.el = Math.max(-1.25, Math.min(1.25, tetradOrbit.el + (e.clientY - tetradDragLast[1]) * 0.010));
      tetradDragLast = [e.clientX, e.clientY];
      if (lastState) renderDynamics3dPanel(lastState, 'drag', { responsive: true, displaylogo: false });
    }
  }, { passive: true });
  const endDrag = () => {
    isMapInteracting = false;
    isFlexInteracting = false;
    isTetradInteracting = false;
    povDragLast = null;
    flexDragLast = null;
    tetradDragLast = null;
    if (povEl) povEl.style.cursor = 'grab';
    if (flEl) flEl.style.cursor = 'grab';
    if (tdEl) tdEl.style.cursor = 'grab';
  };
  window.addEventListener('pointerup', endDrag, { passive: true });
  window.addEventListener('pointercancel', endDrag, { passive: true });
})();
let knobDragging = false;
let knobPendingTimer = null;

// Log/linear slider helpers so Bias/ARW/BI/RRW have smooth precision across 4+ orders of magnitude
function biasToSlider(v) {
  if (v <= 0.005) return 0;
  const clamped = Math.max(0.02, Math.min(1000.0, v));
  const t = Math.log(clamped / 0.02) / Math.log(1000.0 / 0.02);
  return Math.round(20 + t * 980);
}
function sliderToBias(s) {
  if (s <= 10) return 0.0;
  const t = (Math.max(20, Math.min(1000, s)) - 20) / 980.0;
  return Number((0.02 * Math.pow(1000.0 / 0.02, t)).toPrecision(3));
}
function logToSlider(v, vmin, vmax) {
  const clamped = Math.max(vmin, Math.min(vmax, v));
  return Math.round((Math.log(clamped / vmin) / Math.log(vmax / vmin)) * 1000);
}
function sliderToLog(s, vmin, vmax) {
  const t = Math.max(0, Math.min(1000, s)) / 1000.0;
  return Number((vmin * Math.pow(vmax / vmin, t)).toPrecision(3));
}
function fmtDph(v) {
  if (v === 0) return '0.00 dph';
  if (v < 0.1) return v.toFixed(3) + ' dph';
  if (v < 10) return v.toFixed(2) + ' dph';
  if (v < 100) return v.toFixed(1) + ' dph';
  return Math.round(v) + ' dph';
}
function fmtArw(v) {
  if (v < 0.1) return v.toFixed(4) + ' °/√hr';
  if (v < 1) return v.toFixed(3) + ' °/√hr';
  return v.toFixed(2) + ' °/√hr';
}
function fmtRrw(v) {
  if (v < 1) return v.toFixed(3) + ' °/hr¹·⁵';
  if (v < 100) return v.toFixed(1) + ' °/hr¹·⁵';
  return Math.round(v) + ' °/hr¹·⁵';
}
function fmtAdevShort(v) {
  if (!Number.isFinite(v)) return '—';
  if (v < 0.1) return v.toFixed(4) + ' dph';
  if (v < 10) return v.toFixed(3) + ' dph';
  if (v < 100) return v.toFixed(1) + ' dph';
  return Math.round(v) + ' dph';
}

function computeAdjustedAdev(preset, gp, notchOn, boxcarLog2) {
  const taus = preset.taus_s || [];
  const saved = preset.saved_dph || [];
  const def = preset.defaults || {};
  const N0 = Math.max(Number(def.arw_deg_rt_hr || 0.0342), 1e-6);
  const B0 = Math.max(Number(def.bi_dph || 0.0335), 1e-6);
  const K0 = Math.max(Number(def.rrw_deg_hr32 || 0.162), 1e-6);

  const bk = Number(boxcarLog2 ?? 13);
  const boxMult = bk >= 13 ? 1.0 : (bk >= 11 ? 1.8 : (bk >= 9 ? 3.5 : 6.1));
  const N_eff = Math.max(Number(gp.arw_deg_rt_hr ?? N0), 1e-6) * boxMult;
  const B_adj = Math.max(Number(gp.bi_dph ?? B0), 1e-6);
  const K_adj = Math.max(Number(gp.rrw_deg_hr32 ?? K0), 1e-6);

  const out = new Array(taus.length);
  for (let i = 0; i < taus.length; i++) {
    const tau = taus[i];
    const varBase = (3600.0 * N0 * N0) / tau + B0 * B0 + (K0 * K0 * tau) / 10800.0;
    let varAlias = 0.0;
    if (!notchOn) {
      const z = Math.log(tau / 45.0) / 1.1;
      const a = 2.525 * Math.exp(-0.5 * z * z);
      varAlias = a * a;
    }
    const varAdj = (3600.0 * N_eff * N_eff) / tau + B_adj * B_adj + (K_adj * K_adj * tau) / 10800.0 + varAlias;
    out[i] = saved[i] * Math.sqrt(varAdj / Math.max(varBase, 1e-12));
  }
  return out;
}

function interpLogLog(taus, vals, targetTau) {
  if (!taus || !vals || taus.length === 0) return NaN;
  if (targetTau <= taus[0]) return vals[0];
  if (targetTau >= taus[taus.length - 1]) return vals[vals.length - 1];
  const lt = Math.log(targetTau);
  for (let i = 0; i < taus.length - 1; i++) {
    if (targetTau >= taus[i] && targetTau <= taus[i + 1]) {
      const l0 = Math.log(taus[i]), l1 = Math.log(taus[i + 1]);
      const frac = (lt - l0) / Math.max(l1 - l0, 1e-9);
      return Math.exp(Math.log(Math.max(vals[i], 1e-9)) * (1 - frac) + Math.log(Math.max(vals[i + 1], 1e-9)) * frac);
    }
  }
  return vals[vals.length - 1];
}

async function fetchAdevPresets() {
  try {
    const r = await fetch('/api/adev_presets', { cache: 'no-store' });
    if (r.ok) {
      const data = await r.json();
      if (data && data.presets) {
        adevPresetsData = data.presets;
        if (lastState) renderAdevAndSpec(lastState);
        return;
      }
    }
  } catch (e) {
    if (e && e.name !== 'AbortError') console.error('[IMU HOOTL poll]', e);
  }
  setTimeout(fetchAdevPresets, 1500);
}
fetchAdevPresets();

async function fetchTerrainDem() {
  try {
    const r = await fetch('/api/terrain', { cache: 'no-store' });
    if (r.ok) {
      const data = await r.json();
      if (data && (data.auto || data.bqm)) {
        terrainDemData = data;
        if (lastState && mapStyle === 'terrain3d') renderState(lastState);
        return;
      }
    }
  } catch (e) {
    if (e && e.name !== 'AbortError') console.error('[IMU HOOTL poll]', e);
  }
  setTimeout(fetchTerrainDem, 2000);
}
fetchTerrainDem();

// COTS Allied Vision Goldeye G-034 SWIR InGaAs ROI (160x160 native crisp pixels, 15 um pitch, 52"/px)
// Modeled directly on Lost Hills night captures (ST_Update_062625): crisp 1-3 px linear pinpoint stars
// above granular InGaAs read/dark noise + subtle horizontal ROIC row banding + cold/dead pixel marker.
const STAR_GRID_N = 160;
const STAR_SCALE = STAR_GRID_N / 64.0;
const STAR_XY_AXIS = Array.from({ length: STAR_GRID_N }, (_, i) => i);
const STAR_FIELD_BG = (() => {
  let seed = 0x5A550034;
  const rand = () => {
    seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
    return seed / 4294967296;
  };
  const gauss = () => Math.sqrt(-2 * Math.log(Math.max(rand(), 1e-7))) * Math.cos(2 * Math.PI * rand());
  // 18 sparse faint SWIR J/H-band field stars (pinpoint dots just above noise)
  const faintStars = [];
  for (let i = 0; i < 18; i++) {
    const x = 10.0 + rand() * (STAR_GRID_N - 20.0);
    const y = 10.0 + rand() * (STAR_GRID_N - 20.0);
    const flux = 0.14 + Math.pow(rand(), 1.8) * 0.28;
    faintStars.push({ x, y, flux });
  }
  // Authentic InGaAs dead/cold pixel positions (stationary in raw stack, smeared inversely in MCI!)
  const deadPixels = [
    { x: 74.0, y: 132.0, depth: -32.0 },
    { x: 138.0, y: 54.0, depth: -22.0 }
  ];
  // Unit-variance pixel read noise + subtle Goldeye InGaAs horizontal ROIC row-banding
  const pixNoise = new Float32Array(STAR_GRID_N * STAR_GRID_N);
  const rowBand = new Float32Array(STAR_GRID_N);
  for (let iy = 0; iy < STAR_GRID_N; iy++) {
    rowBand[iy] = 1.65 * gauss();
    for (let ix = 0; ix < STAR_GRID_N; ix++) {
      pixNoise[iy * STAR_GRID_N + ix] = gauss();
    }
  }
  return { faintStars, deadPixels, pixNoise, rowBand };
})();

const IR_CAMERA_PRESET = {
  frames: 64,
  flux_gain: 1.00,
  psf_fwhm_px: 1.32,
  read_noise_adu: 11.5,
  banding_gain: 1.00
};
let irParams = Object.assign({}, IR_CAMERA_PRESET);

function isIrCustom() {
  return (
    irParams.frames !== IR_CAMERA_PRESET.frames ||
    Math.abs(irParams.flux_gain - IR_CAMERA_PRESET.flux_gain) > 0.01 ||
    Math.abs(irParams.psf_fwhm_px - IR_CAMERA_PRESET.psf_fwhm_px) > 0.01 ||
    Math.abs(irParams.read_noise_adu - IR_CAMERA_PRESET.read_noise_adu) > 0.1 ||
    Math.abs(irParams.banding_gain - IR_CAMERA_PRESET.banding_gain) > 0.01
  );
}

function syncIrKnobUi() {
  document.getElementById('irFrames').value = String(irParams.frames);
  document.getElementById('irFlux').value = String(Math.round(irParams.flux_gain * 100));
  document.getElementById('irPsf').value = String(Math.round(irParams.psf_fwhm_px * 100));
  document.getElementById('irRead').value = String(Math.round(irParams.read_noise_adu * 10));
  document.getElementById('irBanding').value = String(Math.round(irParams.banding_gain * 100));
  const expS = (irParams.frames / 32.0).toFixed(2);
  document.getElementById('valIrFrames').textContent = irParams.frames + ' fr (' + expS + ' s)';
  document.getElementById('valIrFlux').textContent = irParams.flux_gain.toFixed(2) + '×';
  document.getElementById('valIrPsf').textContent = irParams.psf_fwhm_px.toFixed(2) + ' px';
  document.getElementById('valIrRead').textContent = irParams.read_noise_adu.toFixed(1) + ' ADU';
  document.getElementById('valIrBanding').textContent = irParams.banding_gain.toFixed(2) + '×';
  const custom = isIrCustom();
  const pill = document.getElementById('pillIrState');
  if (pill) {
    pill.textContent = custom ? 'Custom IR Camera' : 'Preset: Goldeye G-034';
    pill.className = 'pill ' + (custom ? 'mock' : 'live');
  }
}

const STAR_COLORSCALES = {
  parula: [
    [0.00, '#352A87'],
    [0.20, '#0F6CD6'],
    [0.42, '#1AA0B2'],
    [0.64, '#6EBE74'],
    [0.84, '#F6C437'],
    [1.00, '#F9FB0E']
  ],
  bw_black: [
    [0.00, '#000000'],
    [0.18, '#000000'],
    [0.32, '#1A1A1A'],
    [0.58, '#888888'],
    [0.84, '#E8E8E8'],
    [1.00, '#FFFFFF']
  ],
  gray: [
    [0.00, '#05070B'],
    [0.18, '#10141C'],
    [0.45, '#4A5568'],
    [0.75, '#CBD5E1'],
    [1.00, '#FFFFFF']
  ],
  dss: [
    [0.00, '#FAF9F6'],
    [0.20, '#EDEBE4'],
    [0.45, '#9BA2AE'],
    [0.75, '#2C3442'],
    [1.00, '#000000']
  ]
};

function synthesizeGoldeyeIrFrame(st, mode, cmapMode, ir) {
  const N = STAR_GRID_N;
  const img = new Float32Array(N * N);
  const isSingle = (mode === 'single_frame');
  const nEff = isSingle ? 1 : Math.max(1, Number(ir.frames || 64));
  const readAdu = Number(ir.read_noise_adu || 11.5);
  const bandMult = Number(ir.banding_gain ?? 1.0);
  // N-frame stack reduces random read/dark noise by sqrt(N) while retaining InGaAs ROIC row banding
  const sigmaPix = readAdu / Math.sqrt(nEff);
  const bandGain = (isSingle ? 1.8 : 0.95) * bandMult;
  for (let iy = 0; iy < N; iy++) {
    const rb = STAR_FIELD_BG.rowBand[iy] * bandGain;
    const off = iy * N;
    for (let ix = 0; ix < N; ix++) {
      img[off + ix] = rb + sigmaPix * STAR_FIELD_BG.pixNoise[off + ix];
    }
  }

  const allStars = [];
  for (const s of st.stars) {
    allStars.push({ x: s.x * STAR_SCALE, y: s.y * STAR_SCALE, flux: 0.45 + 0.75 * s.mag });
  }
  for (const f of STAR_FIELD_BG.faintStars) allStars.push({ x: f.x, y: f.y, flux: f.flux });

  const dwellScale = isSingle ? 0.0 : Math.sqrt(nEff / 64.0);
  const sampleTrail = (dxArr, dyArr) => {
    const n = Math.min(dxArr.length, dyArr.length);
    if (n === 0) return [[0, 0]];
    const step = Math.max(1, Math.floor(n / 28));
    const pts = [];
    for (let i = 0; i < n; i += step) {
      pts.push([dxArr[i] * dwellScale, dyArr[i] * dwellScale]);
    }
    return pts;
  };
  const fpgaPts = sampleTrail(st.fpga_dx || [], st.fpga_dy || []);
  const ghostPts = sampleTrail(st.ghost_dx || [], st.ghost_dy || []);
  const sigPsf = Math.max(0.28, Number(ir.psf_fwhm_px || 1.32) / 2.355);
  const inv2Sig2 = 1.0 / (2.0 * sigPsf * sigPsf);
  const stampRad = Math.max(3, Math.ceil(3.5 * sigPsf));

  const stampDot = (cx, cy, amp, xMin, xMax) => {
    const ix0 = Math.max(xMin, Math.floor(cx - stampRad));
    const ix1 = Math.min(xMax, Math.ceil(cx + stampRad));
    const iy0 = Math.max(0, Math.floor(cy - stampRad));
    const iy1 = Math.min(N - 1, Math.ceil(cy + stampRad));
    for (let iy = iy0; iy <= iy1; iy++) {
      const dy = iy - cy;
      const dy2 = dy * dy;
      const off = iy * N;
      for (let ix = ix0; ix <= ix1; ix++) {
        const dx = ix - cx;
        img[off + ix] += amp * Math.exp(-(dx * dx + dy2) * inv2Sig2);
      }
    }
  };

  // Preserve total flux integral as PSF broadens (peak scales ~ 1 / fwhm^2 relative to baseline 1.32 px)
  const psfPeakFactor = Math.pow(1.32 / Math.max(Number(ir.psf_fwhm_px || 1.32), 0.7), 1.4);
  const peakAdu = 115.0 * Number(ir.flux_gain || 1.0) * psfPeakFactor;
  for (const star of allStars) {
    const ampTot = peakAdu * star.flux;
    if (isSingle) {
      const [dx, dy] = fpgaPts[fpgaPts.length - 1];
      stampDot(star.x + dx, star.y + dy, ampTot * 0.65, 0, N - 1);
    } else if (mode === 'mci_fpga' || mode === 'trails') {
      const w = ampTot / fpgaPts.length;
      for (const [dx, dy] of fpgaPts) stampDot(star.x + dx, star.y + dy, w, 0, N - 1);
    } else if (mode === 'smear_ghost') {
      const w = ampTot / ghostPts.length;
      for (const [dx, dy] of ghostPts) stampDot(star.x + dx, star.y + dy, w, 0, N - 1);
    } else if (mode === 'split_ab') {
      const wg = ampTot / ghostPts.length;
      for (const [dx, dy] of ghostPts) stampDot(star.x + dx, star.y + dy, wg, 0, 79);
      const wf = ampTot / fpgaPts.length;
      for (const [dx, dy] of fpgaPts) stampDot(star.x + dx, star.y + dy, wf, 80, N - 1);
    }
  }

  // Stamp Goldeye InGaAs dead/cold pixels: stationary in raw/single frame, inverse motion trail in MCI!
  for (const dp of STAR_FIELD_BG.deadPixels) {
    if (isSingle || mode === 'smear_ghost') {
      stampDot(dp.x, dp.y, dp.depth, 0, N - 1);
    } else if (mode === 'mci_fpga' || mode === 'trails') {
      const w = dp.depth / Math.max(ghostPts.length, 1);
      for (const [dx, dy] of ghostPts) stampDot(dp.x - dx * 0.55, dp.y - dy * 0.55, w * 1.4, 0, N - 1);
    } else if (mode === 'split_ab') {
      if (dp.x < 80) {
        stampDot(dp.x, dp.y, dp.depth, 0, 79);
      } else {
        const w = dp.depth / Math.max(ghostPts.length, 1);
        for (const [dx, dy] of ghostPts) stampDot(dp.x - dx * 0.55, dp.y - dy * 0.55, w * 1.4, 80, N - 1);
      }
    }
  }

  const z = [];
  for (let iy = 0; iy < N; iy++) {
    const row = new Array(N);
    const off = iy * N;
    for (let ix = 0; ix < N; ix++) row[ix] = img[off + ix];
    z.push(row);
  }
  const noiseFloor = Math.hypot(sigmaPix, 1.4 * bandGain);
  if (cmapMode === 'bw_black') {
    // Pure-black background stretch: noise floor sits right at black toe, pinpoint stars pop crisp white
    return { z, zmin: -1.5 * noiseFloor, zmax: Math.max(55.0, 0.80 * peakAdu) };
  }
  return {
    z,
    zmin: -Math.max(isSingle ? 28.0 : 12.0, 3.2 * noiseFloor),
    zmax: Math.max(isSingle ? 78.0 : 92.0, 0.82 * peakAdu)
  };
}

// Star-Tracker Centroiding Noise Equivalent Angle (NEA, 1-sigma arcsec) vs. SWIR Magnitude m_H
// Optical equivalent of IEEE Std 952 ADEV: shot-noise slope -> read/dark/ROIC wall + gyro smear floor
function computeIrNeaCurve(ir, jitterPx) {
  const plateScale = 52.0; // arcsec / pixel (Goldeye G-034 15 um pitch, ~59 mm EFL)
  const nFr = Math.max(1, Number(ir.frames || 64));
  const fluxGain = Math.max(0.1, Number(ir.flux_gain || 1.0));
  const fwhm0 = Math.max(0.5, Number(ir.psf_fwhm_px || 1.32));
  const readAdu = Math.max(0.5, Number(ir.read_noise_adu || 11.5));
  const bandGain = Math.max(0.0, Number(ir.banding_gain ?? 1.0));

  const sig0 = fwhm0 / 2.355;
  const sigEff = Math.hypot(sig0, Math.max(0.0, jitterPx));
  const fwhmEff = 2.355 * sigEff;
  const nPix = 4.0 * Math.PI * sigEff * sigEff; // optimal Gaussian PSF noise-equivalent pixels

  // Calibrated to Goldeye G-034 SWIR conversion gain (~18 e-/ADU, H=3.0 Alcyone ~ 55k e- in 2.0 s)
  const gainEPerAdu = 18.0;
  const sRef3 = 55000.0 * fluxGain * (nFr / 64.0);
  const sigReadE = readAdu * gainEPerAdu;
  const sigSkyBandE = (1.65 * bandGain * 0.95) * gainEPerAdu;
  const varBgPerPix = (sigReadE * sigReadE) / nFr + sigSkyBandE * sigSkyBandE + 38.0 * (nFr / 64.0) * (1.0 + 0.8 * bandGain);

  const mags = [];
  const neaArcsec = [];
  const snrArr = [];
  let mLim5 = 1.0;
  for (let i = 0; i <= 44; i++) {
    const m = 1.0 + (8.5 * i) / 44.0;
    const S = sRef3 * Math.pow(10.0, -0.4 * (m - 3.0));
    const snr = S / Math.sqrt(Math.max(S + nPix * varBgPerPix, 1e-6));
    const nea = plateScale * (sigEff / Math.max(snr, 1e-4)) * Math.sqrt(1.0 + 1.0 / (12.0 * sigEff * sigEff));
    mags.push(Number(m.toFixed(3)));
    neaArcsec.push(Number(Math.min(nea, 3000.0).toFixed(3)));
    snrArr.push(snr);
  }
  // Exact 5-sigma limiting magnitude via linear interpolation in log(SNR)
  for (let i = 0; i < mags.length - 1; i++) {
    if (snrArr[i] >= 5.0 && snrArr[i + 1] < 5.0) {
      const f = (Math.log(snrArr[i]) - Math.log(5.0)) / Math.max(Math.log(snrArr[i]) - Math.log(snrArr[i + 1]), 1e-9);
      mLim5 = mags[i] + f * (mags[i + 1] - mags[i]);
      break;
    }
    if (i === mags.length - 2 && snrArr[i + 1] >= 5.0) mLim5 = mags[mags.length - 1];
  }
  const s5 = sRef3 * Math.pow(10.0, -0.4 * (5.0 - 3.0));
  const snr5 = s5 / Math.sqrt(Math.max(s5 + nPix * varBgPerPix, 1e-6));
  const nea5 = plateScale * (sigEff / Math.max(snr5, 1e-4)) * Math.sqrt(1.0 + 1.0 / (12.0 * sigEff * sigEff));
  return { mags, neaArcsec, snrArr, mLim5, snr5, nea5, fwhmEff };
}

function renderIrPerfAndSpec(d) {
  if (!d || !d.cfg) return;
  const plotCfg = { responsive: true, displaylogo: false, scrollZoom: true };
  const nFr = Math.max(1, Number(irParams.frames || 64));
  const dwellS = nFr / 32.0;

  // Estimate live gyro attitude jitter (1-sigma pixels over exposure dwell)
  let activeJitterPx = 0.25;
  let consumerJitterPx = 1.55;
  if (d.cfg.scenario === 'startracker' && d.startracker) {
    const fFpga = Math.max(1.32, Number(d.startracker.fwhm_fpga_px || 1.45));
    const fGhost = Math.max(1.32, Number(d.startracker.fwhm_ghost_px || 3.82));
    activeJitterPx = (Math.sqrt(Math.max(fFpga * fFpga - 1.32 * 1.32, 0.0)) / 2.355) * Math.sqrt(nFr / 64.0);
    consumerJitterPx = (Math.sqrt(Math.max(fGhost * fGhost - 1.32 * 1.32, 0.0)) / 2.355) * Math.sqrt(nFr / 64.0);
  } else {
    // Derive from active gyro ARW + Bias over dwellS so switching Sensor Tier or Gyro Knobs updates IR NEA live!
    const gp = (knobDragging || knobPendingTimer !== null) && localGyroParams
      ? localGyroParams
      : (d.cfg.gyro_params || {});
    const arw = Number(gp.arw_deg_rt_hr || 0.0342);
    const bias = Number(gp.bias_dph || 0.08);
    // Angle drift over dwellS (arcsec): ARW * sqrt(dwell/3600) * 3600 + residual bias * (dwell/3600) * 3600
    const driftArcsec = Math.hypot(arw * 60.0 * Math.sqrt(dwellS), (bias / 3600.0) * dwellS * 0.25 * 3600.0);
    activeJitterPx = Math.max(0.18, driftArcsec / 52.0);
    const consArcsec = Math.hypot(2.30 * 60.0 * Math.sqrt(dwellS), 450.0 * (dwellS / 3600.0) * 0.25 * 3600.0);
    consumerJitterPx = Math.max(1.45, consArcsec / 52.0);
  }

  const refStatic = computeIrNeaCurve(IR_CAMERA_PRESET, 0.0);
  const refConsumer = computeIrNeaCurve(irParams, consumerJitterPx);
  const activeIr = computeIrNeaCurve(irParams, activeJitterPx);
  const activeSensorLbl = d.active_sensor_label || 'Active Gyro';

  const traces = [
    {
      x: refStatic.mags,
      y: refStatic.neaArcsec,
      mode: 'lines',
      name: 'Static SWIR Camera Limit (Zero Motion)',
      line: { color: C.green, width: 1.7, dash: 'dash' },
      hovertemplate: 'Static Diffraction Limit<br>m_H = %{x:.2f}<br>NEA = %{y:.2f}″ (1σ)<extra></extra>'
    },
    {
      x: refConsumer.mags,
      y: refConsumer.neaArcsec,
      mode: 'lines',
      name: 'Unstabilized Consumer MEMS Blur (' + refConsumer.fwhmEff.toFixed(2) + ' px)',
      line: { color: C.coral, width: 1.8, dash: 'dot' },
      hovertemplate: 'Unstabilized Consumer MEMS Blur<br>m_H = %{x:.2f}<br>NEA = %{y:.2f}″ (1σ)<extra></extra>'
    },
    {
      x: activeIr.mags,
      y: activeIr.neaArcsec,
      mode: 'lines',
      name: 'Gyro-Stabilized IR Stack · ' + activeSensorLbl + ' (' + activeIr.fwhmEff.toFixed(2) + ' px)',
      line: { color: C.blue, width: 3.2 },
      hovertemplate: '<b>Gyro-Stabilized IR Stack · ' + activeSensorLbl + '</b><br>m_H = %{x:.2f}<br>NEA = %{y:.2f}″ (1σ)<extra></extra>'
    }
  ];

  const shapes = [
    { type: 'line', xref: 'paper', x0: 0, x1: 1, yref: 'y', y0: 10.0, y1: 10.0, line: { color: C.green, width: 1.1, dash: 'dot' } },
    { type: 'line', xref: 'paper', x0: 0, x1: 1, yref: 'y', y0: 52.0, y1: 52.0, line: { color: C.amber, width: 1.1, dash: 'dot' } },
    { type: 'line', xref: 'x', x0: activeIr.mLim5, x1: activeIr.mLim5, yref: 'paper', y0: 0, y1: 1, line: { color: C.purple, width: 1.4, dash: 'dashdot' } }
  ];
  const annotations = [
    { xref: 'paper', x: 0.01, xanchor: 'left', yref: 'y', y: Math.log10(10.0), yshift: 9, text: 'Sub-Pixel Goal (10″ · 0.19 px)', showarrow: false, font: { size: 9.5, color: C.green } },
    { xref: 'paper', x: 0.01, xanchor: 'left', yref: 'y', y: Math.log10(52.0), yshift: 9, text: '1 Pixel Pitch (52″)', showarrow: false, font: { size: 9.5, color: C.amber } },
    { xref: 'x', x: activeIr.mLim5, yref: 'paper', y: 0.08, yanchor: 'bottom', xanchor: activeIr.mLim5 > 7.4 ? 'right' : 'left', xshift: activeIr.mLim5 > 7.4 ? -5 : 5, text: '5σ m_lim = ' + activeIr.mLim5.toFixed(2), showarrow: false, font: { size: 9.5, color: C.purple } }
  ];

  Plotly.react('plotIrPerf', traces, {
    uirevision: 'irperf:' + themeMode,
    paper_bgcolor: C.paper,
    plot_bgcolor: C.plot,
    font: { color: C.ink },
    margin: { l: 58, r: 16, t: 46, b: 44 },
    xaxis: {
      title: 'SWIR Apparent Star Magnitude (m_H · Brighter ← → Fainter)',
      range: [1.0, 9.5],
      gridcolor: C.grid,
      zerolinecolor: C.zero
    },
    yaxis: {
      title: 'Centroiding NEA (1σ arcsec)',
      type: 'log',
      range: [-1.0, 2.7],
      gridcolor: C.grid,
      zerolinecolor: C.zero
    },
    shapes,
    annotations,
    legend: { orientation: 'h', y: 1.03, yanchor: 'bottom', x: 0.0, xanchor: 'left', font: { size: 10.2 } }
  }, plotCfg);

  const custom = isIrCustom();
  const perfBadge = document.getElementById('lblIrPerfBadge');
  perfBadge.textContent = (d.cfg.scenario === 'startracker' ? 'Star-Tracker Live · ' : 'Gyro-Coupled · ') + activeSensorLbl;
  perfBadge.className = 'pill ' + (custom ? 'mock' : 'live');
  const specBadge = document.getElementById('lblIrSpecState');
  specBadge.textContent = custom ? 'Custom IR Model' : 'Goldeye G-034 Preset';
  specBadge.className = 'pill ' + (custom ? 'mock' : 'live');

  document.getElementById('spIrFrames').textContent = nFr + ' fr (' + dwellS.toFixed(2) + ' s)';
  document.getElementById('spIrGain').textContent = '32 fps · √N = ' + Math.sqrt(nFr).toFixed(1) + '× noise cut';
  document.getElementById('spIrFlux').textContent = irParams.flux_gain.toFixed(2) + '×';
  document.getElementById('spIrPsf').textContent = irParams.psf_fwhm_px.toFixed(2) + ' px → ' + activeIr.fwhmEff.toFixed(2) + ' px';
  document.getElementById('spIrJit').textContent = 'Jitter σ = ' + activeJitterPx.toFixed(2) + ' px (' + (activeJitterPx * 52.0).toFixed(1) + '″)';
  document.getElementById('spIrRead').textContent = irParams.read_noise_adu.toFixed(1) + ' ADU (1-fr)';
  document.getElementById('spIrStackNoise').textContent = 'Stack σ = ' + (irParams.read_noise_adu / Math.sqrt(nFr)).toFixed(2) + ' ADU';
  document.getElementById('spIrBand').textContent = irParams.banding_gain.toFixed(2) + '×';
  document.getElementById('spIrMlim').textContent = 'm_H ' + activeIr.mLim5.toFixed(2);
  document.getElementById('spIrNea5').textContent = activeIr.nea5 < 10 ? (activeIr.nea5.toFixed(2) + '″') : (activeIr.nea5.toFixed(1) + '″');
  document.getElementById('spIrSnr5').textContent = activeIr.snr5.toFixed(1) + ' σ';
}

function onIrKnobInput() {
  irParams = {
    frames: parseInt(document.getElementById('irFrames').value, 10),
    flux_gain: Number((parseInt(document.getElementById('irFlux').value, 10) / 100.0).toFixed(2)),
    psf_fwhm_px: Number((parseInt(document.getElementById('irPsf').value, 10) / 100.0).toFixed(2)),
    read_noise_adu: Number((parseInt(document.getElementById('irRead').value, 10) / 10.0).toFixed(1)),
    banding_gain: Number((parseInt(document.getElementById('irBanding').value, 10) / 100.0).toFixed(2))
  };
  syncIrKnobUi();
  if (lastState) renderState(lastState);
}
['irFrames', 'irFlux', 'irPsf', 'irRead', 'irBanding'].forEach(id => {
  document.getElementById(id).addEventListener('input', onIrKnobInput);
});
document.getElementById('btnResetIr').addEventListener('click', () => {
  irParams = Object.assign({}, IR_CAMERA_PRESET);
  syncIrKnobUi();
  if (lastState) renderState(lastState);
});
syncIrKnobUi();

