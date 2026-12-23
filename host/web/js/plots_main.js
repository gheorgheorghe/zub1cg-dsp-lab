// IMU HOOTL — Primary Telemetry Loop, GeoMap / 3D Terrain, Star-Tracker & Diagnostics
function renderState(d) {
  if (!d || d.error) {
    if (d && d.error) {
      document.getElementById('pillMode').textContent = 'ERR: ' + d.error;
      document.getElementById('pillMode').className = 'pill warn';
    }
    return;
  }
  if (d.cfg) syncDropdowns(d.cfg);
  if (!d.kpi || !d.plan) return;

  lastState = d;
  const rgen = Number(d.reset_gen ?? 0);
  if (awaitingResetGen !== null && rgen > awaitingResetGen) {
    awaitingResetGen = null;
    const btn = document.getElementById('btnReset');
    btn.disabled = false;
    btn.textContent = 'Reset';
  }
  lastResetGen = rgen;

  const faults = d.faults || { thermal_rem_s: 0, vib_rem_s: 0, jam_rem_s: 0 };
  const btnTh = document.getElementById('btnThermal');
  btnTh.classList.toggle('active', faults.thermal_rem_s > 0);
  btnTh.textContent = faults.thermal_rem_s > 0
    ? ('Thermal (' + Math.ceil(faults.thermal_rem_s) + 's)')
    : '+30 °C Shock';

  const btnVb = document.getElementById('btnVib');
  btnVb.classList.toggle('active', faults.vib_rem_s > 0);
  btnVb.textContent = faults.vib_rem_s > 0
    ? ('Shock (' + Math.ceil(faults.vib_rem_s) + 's)')
    : 'Shock / Vib';

  const btnJm = document.getElementById('btnJam');
  btnJm.classList.toggle('active', faults.jam_rem_s > 0);
  btnJm.textContent = faults.jam_rem_s > 0
    ? ('Jammed (' + Math.ceil(faults.jam_rem_s) + 's)')
    : 'Jam 30s';

  gnssHoldOffLocal = Boolean(d.cfg && d.cfg.gnss_hold_off);
  const btnGh = document.getElementById('btnGnssHold');
  const isSub = Boolean(d.cfg && d.cfg.scenario === 'submarine');
  const isLunar = Boolean(d.cfg && d.cfg.scenario === 'lunar_lander');
  const isMarsSc = Boolean(d.cfg && d.cfg.scenario === 'mars_moi_fleet');
  if (btnGh) {
    const noGnssScenario = isSub || isLunar || isMarsSc;
    btnGh.style.display = (noGnssScenario && !gnssHoldOffLocal) ? 'none' : '';
    btnGh.classList.toggle('active', gnssHoldOffLocal || noGnssScenario);
    if (gnssHoldOffLocal) {
      btnGh.textContent = isSub ? 'GNSS: HELD OFF (Submerged)' : (isLunar ? 'GNSS: HELD OFF (Lunar)' : (isMarsSc ? 'GNSS: HELD OFF (Mars)' : 'GNSS: HELD OFF (Click to Restore)'));
    } else if (isSub) {
      btnGh.textContent = 'Submerged · No GNSS (Hold OFF)';
    } else if (isLunar) {
      btnGh.textContent = 'Lunar · No GNSS (Zero GPS)';
    } else if (isMarsSc) {
      btnGh.textContent = 'Mars · Zero GNSS (11.8 min LT)';
    } else {
      btnGh.textContent = 'GNSS: ON — Hold OFF';
    }
  }
  dvlHoldOffLocal = Boolean(d.cfg && d.cfg.dvl_hold_off);
  trnHoldOffLocal = Boolean(d.cfg && d.cfg.trn_hold_off);
  const btnDvl = document.getElementById('btnDvlHold');
  if (btnDvl) {
    btnDvl.style.display = isSub ? '' : 'none';
    btnDvl.classList.toggle('active', dvlHoldOffLocal);
    btnDvl.textContent = dvlHoldOffLocal
      ? 'DVL: HELD OFF — Pure INS (Click to Restore)'
      : 'DVL: ON — Hold OFF (Pure INS)';
  }
  const btnTrn = document.getElementById('btnTrnHold');
  if (btnTrn) {
    btnTrn.style.display = isLunar ? '' : 'none';
    btnTrn.classList.toggle('active', trnHoldOffLocal);
    btnTrn.textContent = trnHoldOffLocal
      ? 'CRATER SHADOW · TRN FAILED (Click to Restore)'
      : 'Optical TRN: ON — Crater Shadow (Pure 1/6 g INS)';
  }
  gncClosedLoopLocal = Boolean(d.cfg && d.cfg.gnc_closed_loop);
  celestialAidingLocal = Boolean(d.cfg && d.cfg.celestial_aiding);
  const canGnc = (d.cfg.scenario === 'lunar_lander' || d.cfg.scenario === 'booster_rtls');
  const btnGnc = document.getElementById('btnGncToggle');
  if (btnGnc) {
    btnGnc.style.display = canGnc ? '' : 'none';
    btnGnc.classList.toggle('primary', gncClosedLoopLocal);
    btnGnc.textContent = gncClosedLoopLocal
      ? 'CLOSED-LOOP 6-DOF GNC: ON (Live TVC)'
      : 'Closed-Loop 6-DOF GNC: OFF (Replay)';
  }
  const gncBox = document.getElementById('gncBanner');
  if (gncBox) {
    if (d.gnc && canGnc) {
      gncBox.style.display = 'block';
      const oc = d.gnc.outcome || 'GUIDED DESCENT';
      const pOc = document.getElementById('pillGncOutcome');
      if (pOc) {
        pOc.textContent = oc;
        const isCrash = oc.includes('CRASH') || oc.includes('LOSS');
        const isPin = oc.includes('PINPOINT');
        pOc.className = 'pill ' + (isCrash ? 'warn' : (isPin ? 'live' : 'mock'));
      }
      const pSrc = document.getElementById('pillGncLoopSrc');
      if (pSrc) {
        pSrc.textContent = d.gnc.r5f_hil_loop ? '500 MHz R5F HIL' : 'HOST ESKF';
        pSrc.className = 'pill ' + (d.gnc.r5f_hil_loop ? 'live' : 'mock');
      }
      const pertBar = document.getElementById('gncPovPertBar');
      if (pertBar) {
        pertBar.style.display = d.cfg.scenario === 'booster_rtls' ? '' : 'none';
      }
      const rngW = document.getElementById('rngPovWind');
      const rngT = document.getElementById('rngPovThrust');
      const rngAz = document.getElementById('rngPovWindAz');
      if (rngW && document.activeElement !== rngW && d.cfg.gnc_wind_mps != null) {
        rngW.value = String(Math.round(Number(d.cfg.gnc_wind_mps)));
      }
      if (rngT && document.activeElement !== rngT && d.cfg.gnc_thrust_pct != null) {
        rngT.value = String(Math.round(Number(d.cfg.gnc_thrust_pct)));
      }
      if (rngAz && document.activeElement !== rngAz && !povAzDragging && povAzPendingTimer === null && d.cfg.gnc_wind_az_deg != null) {
        rngAz.value = String(((Math.round(Number(d.cfg.gnc_wind_az_deg)) % 360) + 360) % 360);
      }
      if (typeof syncPovPertLabels === 'function' && d.cfg.gnc_wind_mps != null) {
        syncPovPertLabels(d.cfg.gnc_wind_mps, d.cfg.gnc_thrust_pct ?? 0, rngAz ? Number(rngAz.value) : (d.cfg.gnc_wind_az_deg ?? 215));
      }
      const lbl = document.getElementById('lblGncStats');
      if (lbl) {
        const wNow = Number(d.gnc.wind_now_mps || 0);
        const dtPct = Number(d.gnc.thrust_delta_pct || 0);
        const azShow = Number(d.cfg.gnc_wind_az_deg ?? 215);
        const envTxt = (wNow > 0.2 || Math.abs(dtPct) > 0.2)
          ? (' · Wind ' + wNow.toFixed(1) + ' m/s @ ' + Math.round(azShow) + '° (' + enuAzToCardinal(azShow) + ') · ΔT ' + (dtPct > 0 ? '+' : '') + dtPct.toFixed(0) + '%')
          : '';
        lbl.textContent =
          'TVC ' + Number(d.gnc.tvc_gimbal_deg).toFixed(1) + '°'
          + ' · Thr ' + Number(d.gnc.throttle_pct).toFixed(0) + '%'
          + ' · Tilt ' + Number(d.gnc.tilt_true_deg).toFixed(1) + '°'
          + ' · Pad Miss ' + fmtMetersCompact(d.gnc.pad_miss_m)
          + ' · Spd ' + Number(d.gnc.speed_mps).toFixed(1) + ' m/s'
          + ' · Fuel ' + Number(d.gnc.fuel_pct).toFixed(0) + '%'
          + envTxt;
      }
    } else {
      gncBox.style.display = 'none';
    }
  }
  const btnCel = document.getElementById('btnCelestialToggle');
  const pCel = document.getElementById('pillCelestial');
  if (btnCel) {
    btnCel.classList.toggle('primary', celestialAidingLocal);
    if (!celestialAidingLocal) {
      btnCel.textContent = 'Celestial Star-Tracker: OFF';
    } else if (d.celestial && d.celestial.locked) {
      btnCel.textContent = 'CELESTIAL ON · ' + d.celestial.stars_tracked + '★ · NEA ' + Number(d.celestial.nea_cross_arcsec).toFixed(2) + '″';
    } else if (d.celestial) {
      btnCel.textContent = 'CELESTIAL ON · ' + d.celestial.status;
    } else {
      btnCel.textContent = 'CELESTIAL ON · Acquiring…';
    }
  }
  if (pCel) {
    pCel.style.display = celestialAidingLocal ? '' : 'none';
    if (celestialAidingLocal && d.celestial) {
      if (d.celestial.locked) {
        pCel.textContent = 'STAR TRACKER ' + d.celestial.stars_tracked + '★ · ' + Number(d.celestial.nea_cross_arcsec).toFixed(2) + '″ (FWHM ' + Number(d.celestial.fwhm_eff_px).toFixed(2) + ' px)';
        pCel.className = 'pill live';
      } else {
        pCel.textContent = 'STAR TRACKER ' + d.celestial.status + ' (FWHM ' + Number(d.celestial.fwhm_eff_px).toFixed(1) + ' px)';
        pCel.className = 'pill warn';
      }
    }
  }
  const pDvl = document.getElementById('pillDvl');
  if (pDvl) {
    pDvl.style.display = (isSub || isLunar) ? '' : 'none';
    if (isSub) {
      const hab = d.kpi.seafloor_hab_m !== null && d.kpi.seafloor_hab_m !== undefined
        ? (' · ' + Number(d.kpi.seafloor_hab_m).toFixed(0) + ' m HAB')
        : '';
      if (dvlHoldOffLocal) {
        pDvl.textContent = 'DVL HELD OFF (PURE INS)';
        pDvl.className = 'pill warn';
      } else if (d.kpi.dvl_locked) {
        pDvl.textContent = 'DVL BOTTOM-LOCK' + hab;
        pDvl.className = 'pill live';
      } else {
        pDvl.textContent = 'DVL LOST · DEEP TRENCH' + hab;
        pDvl.className = 'pill mock';
      }
    } else if (isLunar) {
      if (trnHoldOffLocal) {
        pDvl.textContent = 'TRN FAILED · CRATER SHADOW (PURE 1/6 g INS)';
        pDvl.className = 'pill warn';
      } else if (d.kpi.trn_locked) {
        pDvl.textContent = 'OPTICAL TRN LOCKED · SHACKLETON RIM';
        pDvl.className = 'pill live';
      } else {
        pDvl.textContent = 'PDI HIGH ALT · AWAITING TRN (<6 km)';
        pDvl.className = 'pill mock';
      }
    }
  }
  const sumNav = document.getElementById('sumNavFusion');
  if (sumNav && d.cfg) {
    const fShort = { r5f_eskf_ai: 'R5F ESKF', eskf_ai: 'AI-ESKF', eskf_fixed: 'Fixed', strapdown: 'Strapdown' }[d.cfg.filter_mode] || d.cfg.filter_mode;
    sumNav.textContent = fShort + ' · ' + (d.cfg.tcn_comp ? 'TCN ON' : 'TCN OFF');
  }

  if (d.pl_regs) updatePlRegBadges(d.pl_regs);
  updateGuidedDemoUi(d.guided_demo || null);
  syncQuickTryChips(d.cfg.scenario);
  updatePhaseBadges(d);
  updateLunarEllipsePanel(d);
  updateBoosterEllipsePanel(d);
  updateTetradFdiBar(d);
  updateHgvPanel(d);
  updateMarsMoiPanel(d);
  updateAttitudeHud(d);

  const isMock = d.mode_label.startsWith('MOCK');
  const pm = document.getElementById('pillMode');
  pm.textContent = d.mode_label;
  pm.className = 'pill ' + (isMock ? 'mock' : 'live');
  document.getElementById('pillVer').textContent = 'VER ' + d.hw_version;

  const pg = document.getElementById('pillGnss');
  if (d.cfg.scenario === 'submarine') {
    pg.textContent = 'SUBMERGED · NO GNSS';
    pg.className = 'pill warn';
  } else if (d.cfg.scenario === 'lunar_lander') {
    pg.textContent = 'LUNAR · NO GNSS (1.62 m/s²)';
    pg.className = 'pill warn';
  } else if (d.cfg.scenario === 'mars_moi_fleet') {
    pg.textContent = 'MARS · ZERO GNSS (11.8 min LT)';
    pg.className = 'pill warn';
  } else if (gnssHoldOffLocal) {
    pg.textContent = 'GNSS HELD OFF';
    pg.className = 'pill warn';
  } else {
    pg.textContent = d.kpi.gnss_denied ? 'GNSS DENIED' : 'GNSS LOCKED';
    pg.className = 'pill ' + (d.kpi.gnss_denied ? 'warn' : 'live');
  }

  const ps = document.getElementById('pillSlew');
  ps.textContent = d.kpi.slew_hold ? 'STATUS[4] SLEW HOLD' : 'CLQ TRACKING';
  ps.className = 'pill ' + (d.kpi.slew_hold ? 'mock' : '');

  const pn = document.getElementById('pillNotch');
  pn.textContent = d.cfg.notch_2f0 ? 'CTRL[10] 2f0 NOTCH ON' : 'CTRL[10] NOTCH OFF';
  pn.className = 'pill ' + (d.cfg.notch_2f0 ? 'live' : 'warn');

  const pb = document.getElementById('pillBoxcar');
  const bk = Number(d.cfg.boxcar_log2 ?? 0);
  pb.textContent = bk > 0 ? ('BOXCAR N=' + (1 << bk) + ' (0 DSP)') : 'BOXCAR OFF (RAW)';
  pb.className = 'pill ' + (bk > 0 ? 'live' : 'warn');

  document.getElementById('lblTime').textContent = d.t_s.toFixed(1) + ' s';
  document.getElementById('lblDur').textContent = d.duration_s.toFixed(0) + ' s';
  document.getElementById('lblPct').textContent = d.progress_pct.toFixed(0) + '%';
  document.getElementById('lblMs').textContent = d.frame_ms.toFixed(1);
  document.getElementById('lblHwMs').textContent = d.hw_ms.toFixed(1);

  const baseMode = d.cfg.baseline_mode || 'consumer_openloop';
  const showBaseline = (baseMode !== 'off');
  const activeSensorLbl = d.active_sensor_label || d.tier_label || 'Active Sensor';
  const activeTrackLbl = d.active_track_label || (activeSensorLbl + ' + ' + d.filter_label.split(' ')[0]);
  const baselineLbl = d.baseline_label || 'Baseline: Consumer MEMS (Open-Loop)';
  const baseShort = baseMode === 'active_openloop' ? 'Open-Loop' : 'Base';

  const fmtDist = (m) => {
    const v = Number(m || 0);
    return Math.abs(v) >= 1000 ? ((v / 1000).toFixed(2) + ' km') : (v.toFixed(1) + ' m');
  };

  // KPIs
  if (d.cfg.scenario === 'startracker' && d.startracker) {
    document.getElementById('kPos').textContent = d.startracker.fwhm_fpga_px.toFixed(2) + ' px';
    document.getElementById('kPosSub').textContent = showBaseline
      ? (baseShort + ' PSF: ' + d.startracker.fwhm_ghost_px.toFixed(2) + ' px')
      : ('Active: ' + activeSensorLbl);
  } else {
    document.getElementById('kPos').textContent = fmtDist(d.kpi.pos_err_m);
    document.getElementById('kPosSub').textContent = showBaseline
      ? (baseShort + ' ' + fmtDist(d.kpi.ghost_err_m) + ' · 3σ ' + fmtDist(d.kpi.sig3_m))
      : ('3σ ' + fmtDist(d.kpi.sig3_m) + ' · ' + activeTrackLbl);
  }
  document.getElementById('kHdg').textContent = d.kpi.hdg_err_deg.toFixed(2) + '°';
  document.getElementById('kHdgSub').textContent = showBaseline
    ? ('3D Att ' + d.kpi.att_err_deg.toFixed(2) + '° · ' + baseShort + ' ' + d.kpi.ghost_att_deg.toFixed(2) + '°')
    : ('3D Att ' + d.kpi.att_err_deg.toFixed(2) + '°');
  document.getElementById('kRate').textContent = d.kpi.rate_rms_dps.toFixed(4) + ' dps';
  document.getElementById('kRateSub').textContent = d.tier_label;
  document.getElementById('kTemp').textContent = d.kpi.temp_c.toFixed(1) + ' °C';
  document.getElementById('kTempSub').textContent = 'PLL ' + d.kpi.pll_df_hz.toFixed(2) + ' Hz · TCN ' + d.kpi.tcn_mdph.toFixed(0) + ' mdph';
  document.getElementById('kClq').textContent = d.kpi.clq_peak.toFixed(4);
  document.getElementById('kClqSub').textContent = 'STATUS ' + d.status_hex;
  const kQrEl = document.getElementById('kQr');
  kQrEl.textContent = d.kpi.q_mult.toFixed(1) + '× / ' + d.kpi.r_mult.toFixed(1) + '×';
  const kbdSpaceLbl = document.getElementById('kbdSpaceLbl');
  if (kbdSpaceLbl) kbdSpaceLbl.textContent = d.cfg.paused ? 'Resume' : 'Pause';
  if (d.cfg.filter_mode === 'r5f_eskf_ai' && d.kpi.r5f_steps > 0) {
    document.getElementById('kQrSub').textContent =
      'R5F WCET ' + d.kpi.r5f_wcet_us + ' µs · ESKF ' + d.kpi.r5f_eskf_us + ' µs · p_ZUPT ' + d.kpi.r5f_p_zupt.toFixed(2);
  } else if (d.cfg.filter_mode === 'eskf_ai') {
    const qa = Number(d.kpi.q_acc_mult ?? d.kpi.q_mult).toFixed(1);
    const qg = Number(d.kpi.q_gyr_mult ?? d.kpi.q_mult).toFixed(1);
    const rn = Number(d.kpi.r_nhc_mult ?? d.kpi.r_mult).toFixed(1);
    const rg = Number(d.kpi.r_grav_mult ?? d.kpi.r_mult).toFixed(1);
    const pz = Number(d.kpi.ai_p_zupt ?? 0).toFixed(2);
    kQrEl.title = 'CausalAIIMUAdapterNet (83.4k params · Pure NumPy): q_acc=' + qa + '×, q_gyr=' + qg + '×, r_nhc=' + rn + '×, r_grav=' + rg + '×, p_ZUPT=' + pz;
    document.getElementById('kQrSub').textContent = d.kpi.vib_active
      ? ('CNN VIB · qa ' + qa + '× · qg ' + qg + '×')
      : ('CNN · NEES ' + d.kpi.nees_3d.toFixed(1) + ' · pZ ' + pz);
  } else {
    document.getElementById('kQrSub').textContent = d.kpi.vib_active ? 'VIB/SHOCK ACTIVE!' : ('3D NEES ' + d.kpi.nees_3d.toFixed(1));
  }

  // Plot 1: Interactive GeoMap Overlay (Lat/Lon) OR Local ENU OR Star-Tracker Patch
  const trk = d.hist_track;
  const plotCfg = { responsive: true, displaylogo: false, scrollZoom: true };
  const mapUiRev = d.cfg.scenario + ':' + rgen + ':' + mapZoomRev + ':' + mapStyle;
  const subUiRev = d.cfg.scenario + ':' + rgen;
  const selMapEl = document.getElementById('selMapStyle');
  const btnToggle3dEl = document.getElementById('btnToggle3d');
  const selTerrainExagEl = document.getElementById('selTerrainExag');
  const selStarViewEl = document.getElementById('selStarView');
  const selStarCmapEl = document.getElementById('selStarCmap');
  const irKnobPanelEl = document.getElementById('irKnobPanel');
  const lblMapEl = document.getElementById('lblMapTitle');
  const isStarMode = (d.cfg.scenario === 'startracker');
  const isLunarMode = (d.cfg.scenario === 'lunar_lander');
  const isMarsMode = (d.cfg.scenario === 'mars_moi_fleet');
  const showPovNow = !isStarMode && showPovPane;
  const heroGridEl = document.getElementById('heroGrid');
  const povCardEl = document.getElementById('povCard');
  if (povCardEl) povCardEl.style.display = showPovNow ? '' : 'none';
  if (heroGridEl) {
    heroGridEl.classList.toggle('split-pov', showPovNow && !povExpanded);
    heroGridEl.classList.toggle('pov-only', showPovNow && povExpanded);
  }
  const btnSplitVis = document.getElementById('btnTogglePovPane');
  if (btnSplitVis) btnSplitVis.style.display = isStarMode ? 'none' : '';

  const useTerrain3d = !isStarMode && (mapStyle === 'terrain3d' || ((isLunarMode || isMarsMode) && mapStyle !== 'enu'));
  const useGeoMap = !isStarMode && !useTerrain3d && !!d.plan.has_geo && mapStyle !== 'enu';
  selMapEl.style.display = (isStarMode || !d.plan.has_geo) ? 'none' : '';
  btnToggle3dEl.style.display = (isStarMode || (!d.plan.has_geo && !isLunarMode && !isMarsMode)) ? 'none' : '';
  selTerrainExagEl.style.display = (useTerrain3d && !isMarsMode) ? '' : 'none';
  selStarViewEl.style.display = isStarMode ? '' : 'none';
  selStarCmapEl.style.display = isStarMode ? '' : 'none';
  irKnobPanelEl.style.display = isStarMode ? '' : 'none';
  const curRenderKind = isStarMode ? 'star' : (useTerrain3d ? 'terrain3d' : (useGeoMap ? 'geo' : 'enu'));
  if (lastMapRenderKind !== null && lastMapRenderKind !== curRenderKind) {
    Plotly.purge('plotMap');
    terrain3dInitKey = null;
    terrain3dDynIdx = null;
  }
  lastMapRenderKind = curRenderKind;

  if (isStarMode && d.startracker) {
    const expSec = (irParams.frames / 32.0).toFixed(2);
    lblMapEl.textContent = 'Goldeye G-034 SWIR Star-Tracker (' + irParams.frames + '-Frame / ' + expSec + ' s · M45 · 160×160 ROI · 52″/px)';
    const st = d.startracker;
    const frame = synthesizeGoldeyeIrFrame(st, starViewMode, starCmapMode, irParams);
    const isLightPlate = (starCmapMode === 'dss');
    const isPureBlack = (starCmapMode === 'bw_black');
    const lblColor = isLightPlate ? '#161B22' : '#ECEEF2';
    const retColor = isLightPlate ? '#157F5B' : (isPureBlack ? '#2EC492' : '#4DE0AE');
    const jitFpga = Math.sqrt(Math.max(st.fwhm_fpga_px * st.fwhm_fpga_px - 1.32 * 1.32, 0.0)) * Math.sqrt(irParams.frames / 64.0);
    const jitGhost = Math.sqrt(Math.max(st.fwhm_ghost_px * st.fwhm_ghost_px - 1.32 * 1.32, 0.0)) * Math.sqrt(irParams.frames / 64.0);
    const effFwhmFpga = Math.hypot(irParams.psf_fwhm_px, jitFpga);
    const effFwhmGhost = Math.hypot(irParams.psf_fwhm_px, jitGhost);
    document.getElementById('kPos').textContent = effFwhmFpga.toFixed(2) + ' px';
    document.getElementById('kPosSub').textContent = showBaseline
      ? (baseShort + ' PSF: ' + effFwhmGhost.toFixed(2) + ' px')
      : ('Active: ' + activeSensorLbl);
    const traces = [
      {
        type: 'heatmap',
        x: STAR_XY_AXIS,
        y: STAR_XY_AXIS,
        z: frame.z,
        colorscale: STAR_COLORSCALES[starCmapMode] || STAR_COLORSCALES.parula,
        zmin: frame.zmin,
        zmax: frame.zmax,
        zsmooth: false,
        hovertemplate: 'Pixel (%{x}, %{y})<br>Signal: %{z:.1f} ADU rel. floor<extra>Goldeye G-034 SWIR</extra>',
        colorbar: {
          title: { text: 'ADU', font: { size: 10.5, color: C.ink } },
          thickness: 12,
          len: 0.82,
          tickfont: { size: 10, color: C.ink }
        }
      }
    ];
    if (starViewMode === 'trails' || starViewMode === 'mci_fpga') {
      const gx = [], gy = [], fx = [], fy = [];
      for (const s of st.stars) {
        const sx = s.x * STAR_SCALE, sy = s.y * STAR_SCALE;
        for (let i = 0; i < st.ghost_dx.length; i++) {
          gx.push(sx + st.ghost_dx[i]);
          gy.push(sy + st.ghost_dy[i]);
        }
        gx.push(null); gy.push(null);
        for (let i = 0; i < st.fpga_dx.length; i++) {
          fx.push(sx + st.fpga_dx[i]);
          fy.push(sy + st.fpga_dy[i]);
        }
        fx.push(null); fy.push(null);
      }
      if (showBaseline) {
        traces.push({
          x: gx, y: gy, mode: 'lines',
          name: baselineLbl + ' (' + st.fwhm_ghost_px + ' px)',
          visible: starViewMode === 'trails' ? true : 'legendonly',
          line: { color: '#F06A50', width: 1.8 }
        });
      }
      traces.push({
        x: fx, y: fy, mode: 'lines',
        name: activeTrackLbl + ' (' + st.fwhm_fpga_px + ' px)',
        visible: starViewMode === 'trails' ? true : 'legendonly',
        line: { color: '#4DA3FF', width: 2.2 }
      });
    }
    traces.push({
      x: st.stars.map(s => s.x * STAR_SCALE), y: st.stars.map(s => s.y * STAR_SCALE),
      text: st.stars.map(s => s.name), textposition: 'top center',
      mode: 'markers+text', name: 'M45 Catalog Reticles',
      visible: starViewMode === 'single_frame' ? 'legendonly' : true,
      marker: { size: 10, color: retColor, symbol: 'circle-open', line: { width: 1.2, color: retColor } },
      textfont: { size: 10, color: lblColor },
      hovertemplate: '<b>%{text}</b><br>ROI Pixel: (%{x:.1f}, %{y:.1f})<extra>Pleiades M45</extra>'
    });
    const shapes = [
      // 15 arcmin (17.3 px @ 52"/px) angular scale bar at bottom-left
      { type: 'line', x0: 10, x1: 27.3, y0: 10, y1: 10, line: { color: lblColor, width: 2.2 } }
    ];
    const annotations = [
      {
        x: 18.6, y: 15.5, text: '15′ (900″)', showarrow: false,
        font: { size: 10, color: lblColor }
      },
      {
        x: 154, y: 11, xanchor: 'right',
        text: activeSensorLbl + ' FWHM ' + effFwhmFpga.toFixed(2) + ' px'
          + (showBaseline ? (' · ' + baseShort + ' ' + effFwhmGhost.toFixed(2) + ' px') : ''),
        showarrow: false,
        font: { size: 10, color: lblColor },
        bgcolor: isLightPlate ? 'rgba(250,249,246,0.82)' : (isPureBlack ? 'rgba(0,0,0,0.78)' : 'rgba(13,18,28,0.72)'),
        borderpad: 3
      }
    ];
    if (starViewMode === 'split_ab') {
      shapes.push({ type: 'line', x0: 80, x1: 80, y0: 0, y1: 160, line: { color: '#E8B339', width: 2, dash: 'dash' } });
      annotations.push(
        { x: 40, y: 152, text: '← ' + baseShort + ' (' + effFwhmGhost.toFixed(2) + ' px)', showarrow: false, font: { size: 10.5, color: '#F06A50' }, bgcolor: 'rgba(0,0,0,0.80)', borderpad: 3 },
        { x: 120, y: 152, text: 'Gyro-Stabilized (' + effFwhmFpga.toFixed(2) + ' px) →', showarrow: false, font: { size: 10.5, color: '#4DE0AE' }, bgcolor: 'rgba(0,0,0,0.80)', borderpad: 3 }
      );
    }
    Plotly.react('plotMap', traces, {
      uirevision: d.cfg.scenario + ':' + rgen + ':' + mapZoomRev,
      paper_bgcolor: C.paper, plot_bgcolor: isLightPlate ? '#FAF9F6' : (isPureBlack ? '#000000' : '#0B1020'),
      font: { color: C.ink },
      margin: { l: 50, r: 16, t: 10, b: 44 },
      xaxis: { title: 'Goldeye ROI X (px · 52″/px)', range: [0, STAR_GRID_N], showgrid: false, zeroline: false },
      yaxis: { title: 'Goldeye ROI Y (px · 52″/px)', range: [0, STAR_GRID_N], scaleanchor: 'x', scaleratio: 1, showgrid: false, zeroline: false },
      shapes,
      annotations,
      legend: { orientation: 'h', y: -0.12, font: { size: 10.5, color: C.ink } }
    }, plotCfg);
  } else if (useTerrain3d) {
    const sc = d.cfg.scenario;
    const u = d.plan.unit;
    const dem = terrainDemData ? terrainDemData[sc] : null;
    lblMapEl.textContent = (sc === 'mars_moi_fleet')
      ? (d.scenario_meta.label + ' — 3D Mars Sphere & 8-Sat Fleet (MCI km)')
      : (d.scenario_meta.label + ' — 3D Terrain & Altitude' + (dem ? ' (Real DEM)' : ' (3D Building)'));
    const zLift = (sc === 'auto') ? 8.0 : 0.0;
    let xMin = Math.min(...d.plan.x), xMax = Math.max(...d.plan.x);
    let yMin = Math.min(...d.plan.y), yMax = Math.max(...d.plan.y);
    let zMaxRef = 10.0;
    if (sc === 'mars_moi_fleet') {
      xMin = Math.min(xMin, -12000.0); xMax = Math.max(xMax, 12000.0);
      yMin = Math.min(yMin, -12000.0); yMax = Math.max(yMax, 12000.0);
      zMaxRef = 12000.0;
    } else if (dem && dem.x && dem.y && dem.z) {
      xMin = Math.min(dem.x[0], dem.x[dem.x.length - 1]);
      xMax = Math.max(dem.x[0], dem.x[dem.x.length - 1]);
      yMin = Math.min(dem.y[0], dem.y[dem.y.length - 1]);
      yMax = Math.max(dem.y[0], dem.y[dem.y.length - 1]);
      const isKmZ = (dem.unit_z === 'km' || dem.unit_z === 'km MSL');
      zMaxRef = isKmZ ? Math.max(Number(dem.z_max_m || 2.0), 1.0) : Math.max(Number(dem.z_max_m || 200), 100);
    } else if (sc === 'walk') {
      zMaxRef = 5.0;
    }

    // Build dynamic 3D trajectory arrays (reused cleanly for zero-camera-reset Plotly.restyle!)
    const xPad = sc === 'mars_moi_fleet' ? 18000.0 : Math.max(0.25 * (xMax - xMin), 1.0);
    const yPad = sc === 'mars_moi_fleet' ? 18000.0 : Math.max(0.25 * (yMax - yMin), 1.0);
    const maxPlanZ = (d.plan.z && d.plan.z.length) ? Math.max(...d.plan.z) : 0.0;
    const minPlanZ = (d.plan.z && d.plan.z.length) ? Math.min(...d.plan.z) : 0.0;
    const zCap = sc === 'mars_moi_fleet' ? Math.max(maxPlanZ + 18000.0, 24000.0) : Math.max(zMaxRef * 2.5, maxPlanZ * 2.2, 600.0);
    const zFloor = sc === 'mars_moi_fleet' ? Math.min(minPlanZ - 18000.0, -24000.0) : Math.min(-100.0, Number(dem ? dem.z_min_m : 0.0) - 200.0);
    const zUnit = d.plan.z_unit || (sc === 'walk' ? 'm' : 'm MSL');
    const gx = [], gy = [], gz = [];
    if (showBaseline && trk.length > 0) {
      for (const p of trk) {
        const vz = (p.gz ?? p.tz ?? 0) + zLift;
        if (p.gx >= xMin - xPad && p.gx <= xMax + xPad && p.gy >= yMin - yPad && p.gy <= yMax + yPad && vz >= zFloor && vz <= zCap) {
          gx.push(p.gx); gy.push(p.gy); gz.push(vz);
        }
      }
    }
    const tx3 = trk.map(p => p.tx), ty3 = trk.map(p => p.ty), tz3 = trk.map(p => (p.tz ?? 0) + zLift);
    const ex3 = trk.map(p => p.ex), ey3 = trk.map(p => p.ey), ez3 = trk.map(p => (p.ez ?? 0) + zLift);
    const hasCur = trk.length > 0;
    const cur = hasCur ? trk[trk.length - 1] : null;
    const curTz = hasCur ? ((cur.tz ?? 0) + zLift) : 0;
    const curEz = hasCur ? ((cur.ez ?? 0) + zLift) : 0;
    const tNowX = hasCur ? [cur.tx] : [], tNowY = hasCur ? [cur.ty] : [], tNowZ = hasCur ? [curTz] : [];
    const eNowX = hasCur ? [cur.ex] : [], eNowY = hasCur ? [cur.ey] : [], eNowZ = hasCur ? [curEz] : [];
    const dropX = (hasCur && sc !== 'mars_moi_fleet') ? [cur.ex, cur.ex] : [];
    const dropY = (hasCur && sc !== 'mars_moi_fleet') ? [cur.ey, cur.ey] : [];
    const dropZ = (hasCur && sc !== 'mars_moi_fleet') ? [0, curEz] : [];

    // 8-Satellite Mars Fleet dynamic trails & live marker arrays (restyle-safe)
    const fp1x = [], fp1y = [], fp1z = [], fp2x = [], fp2y = [], fp2z = [];
    const fsx = [], fsy = [], fsz = [], fsTxt = [];
    if (sc === 'mars_moi_fleet' && d.mars_moi && Array.isArray(d.mars_moi.fleet_sats)) {
      for (const sat of d.mars_moi.fleet_sats) {
        fsx.push(sat.x_km); fsy.push(sat.y_km); fsz.push(sat.z_km);
        fsTxt.push(sat.name + ' (e=' + Number(sat.e).toFixed(2) + ')');
        const dstX = sat.plane === 1 ? fp1x : fp2x;
        const dstY = sat.plane === 1 ? fp1y : fp2y;
        const dstZ = sat.plane === 1 ? fp1z : fp2z;
        if (Array.isArray(sat.tx) && sat.tx.length) {
          for (let j = 0; j < sat.tx.length; j++) {
            dstX.push(sat.tx[j]); dstY.push(sat.ty[j]); dstZ.push(sat.tz[j]);
          }
          dstX.push(null); dstY.push(null); dstZ.push(null);
        }
      }
    }

    // Live Shackleton Rim 3σ Landing Ellipse ring (3D terrain & restyle-safe)
    const ellX = [], ellY = [], ellZ = [];
    const le = d.lunar_ellipse;
    const isLunarEll = (sc === 'lunar_lander' && le && le.active);
    if (isLunarEll) {
      const rKm = Math.min(Math.max(Number(le.active.sig3_horiz_m || 2.0) / 1000.0, 0.14), 16.0);
      const px = Number(le.pad_x_km || 0), py = Number(le.pad_y_km || 0), pz = Number(le.pad_z_km || 1.4265) + zLift + 0.08;
      for (let a = 0; a <= 48; a++) {
        const th = (2 * Math.PI * a) / 48;
        ellX.push(px + rKm * Math.cos(th));
        ellY.push(py + rKm * Math.sin(th));
        ellZ.push(pz);
      }
    }

    // 3D Breathing 3σ Uncertainty Tube (Covariance Ribbon) for 3D Terrain mode
    const isKmXY = (u === 'km');
    const isKmZT = (zUnit === 'km' || zUnit === 'km MSL' || zUnit === 'km MCI');
    const spanXY3 = Math.max(xMax - xMin, yMax - yMin, 1.0);
    const spanZ3 = Math.max(zMaxRef, maxPlanZ, 20.0);
    const covTube3 = (showCovTube && trk.length >= 2)
      ? buildCovTube3d(
          trk,
          isKmXY ? 1000.0 : 1.0,
          isKmZT ? 1000.0 : 1.0,
          zLift,
          spanXY3 * 0.085,
          spanZ3 * 0.14,
          spanXY3 * 0.008,
          spanZ3 * 0.015
        )
      : { x: [], y: [], z: [], color: 'rgba(46,196,146,0.65)', sigNow: 0 };

    const cur3dKey = [sc, rgen, mapZoomRev, themeMode, showBaseline ? 1 : 0, showCovTube ? 1 : 0, dem ? 1 : 0, activeTrackLbl, baselineLbl, isLunarEll ? le.active_mode : ''].join('|');

    if (terrain3dInitKey === cur3dKey && terrain3dDynIdx !== null) {
      // Fast WebGL-safe path: update ONLY moving scatter3d tracks (throttled ~2.6 Hz & skipped when off-screen or interacting!)
      const nowMs3d = performance.now();
      if (!isMapInteracting && !isUiBusy() && isPlotVis('plotMap') && (nowMs3d - last3dRestyleMs >= 380)) {
        last3dRestyleMs = nowMs3d;
        const idxList = [];
        const xs = [], ys = [], zs = [];
        if (terrain3dDynIdx.baseline !== null) {
          idxList.push(terrain3dDynIdx.baseline); xs.push(gx); ys.push(gy); zs.push(gz);
        }
        if (terrain3dDynIdx.covTube !== null && terrain3dDynIdx.covTube !== undefined) {
          idxList.push(terrain3dDynIdx.covTube); xs.push(covTube3.x); ys.push(covTube3.y); zs.push(covTube3.z);
        }
        if (terrain3dDynIdx.ellipse !== null && terrain3dDynIdx.ellipse !== undefined) {
          idxList.push(terrain3dDynIdx.ellipse); xs.push(ellX); ys.push(ellY); zs.push(ellZ);
        }
        if (terrain3dDynIdx.fleetP1 !== null && terrain3dDynIdx.fleetP1 !== undefined) {
          idxList.push(terrain3dDynIdx.fleetP1, terrain3dDynIdx.fleetP2, terrain3dDynIdx.fleetNow);
          xs.push(fp1x, fp2x, fsx);
          ys.push(fp1y, fp2y, fsy);
          zs.push(fp1z, fp2z, fsz);
        }
        idxList.push(terrain3dDynIdx.truth, terrain3dDynIdx.active, terrain3dDynIdx.truthNow, terrain3dDynIdx.estNow, terrain3dDynIdx.drop);
        xs.push(tx3, ex3, tNowX, eNowX, dropX);
        ys.push(ty3, ey3, tNowY, eNowY, dropY);
        zs.push(tz3, ez3, tNowZ, eNowZ, dropZ);
        Plotly.restyle('plotMap', { x: xs, y: ys, z: zs }, idxList);
      }
    } else if (isPlotVis('plotMap')) {
      const traces = [];
      if (sc === 'mars_moi_fleet') {
        const rM = Number((d.mars_moi && d.mars_moi.mars_radius_km) || 3389.5);
        const nLat = 20, nLon = 34;
        const sxM = [], syM = [], szM = [], scM = [];
        for (let i = 0; i <= nLat; i++) {
          const lat = -Math.PI * 0.5 + (Math.PI * i) / nLat;
          const cl = Math.cos(lat), sl = Math.sin(lat);
          const rx = [], ry = [], rz = [], rc = [];
          for (let j = 0; j <= nLon; j++) {
            const lon = (2.0 * Math.PI * j) / nLon;
            rx.push(rM * cl * Math.cos(lon));
            ry.push(rM * cl * Math.sin(lon));
            rz.push(rM * sl);
            const polarIce = Math.abs(lat) > 1.33 ? 0.96 : 0.0;
            const albedo = 0.48 + 0.24 * Math.sin(2.0 * lon + 0.6) * cl + 0.14 * Math.cos(3.0 * lat - lon);
            rc.push(Math.max(0.02, Math.min(1.0, Math.max(polarIce, albedo))));
          }
          sxM.push(rx); syM.push(ry); szM.push(rz); scM.push(rc);
        }
        traces.push({
          type: 'surface',
          name: 'Mars (R = 3,389.5 km)',
          x: sxM, y: syM, z: szM,
          surfacecolor: scM,
          cmin: 0.0, cmax: 1.0,
          colorscale: [[0.0, '#4A180E'], [0.28, '#87331D'], [0.58, '#BE5731'], [0.84, '#DD8354'], [1.0, '#EDE1D6']],
          showscale: false,
          opacity: 0.96,
          lighting: { ambient: 0.62, diffuse: 0.72, specular: 0.14, roughness: 0.85 },
          hovertemplate: 'Mars Surface (R=3,389.5 km)<extra></extra>'
        });
      } else if (dem && dem.x && dem.y && dem.z) {
        traces.push({
          type: 'surface',
          name: dem.label || 'Real DEM Terrain',
          x: dem.x,
          y: dem.y,
          z: dem.z,
          colorscale: STAR_COLORSCALES.parula,
          cmin: Math.min(0.0, Number(dem.z_min_m ?? 0.0)),
          cmax: zMaxRef,
          opacity: 0.88,
          showscale: true,
          colorbar: {
            title: { text: sc === 'lunar_lander' ? 'Lunar Elev (km)' : ((sc === 'satellite' || sc === 'booster_rtls') ? 'Terrain (km)' : (sc === 'submarine' ? 'Depth/Elev (m)' : 'Elev (m)')), font: { size: 10.5, color: C.ink } },
            thickness: 12,
            len: 0.72,
            tickfont: { size: 9.5, color: C.ink }
          },
          contours: {
            z: {
              show: true,
              usecolormap: false,
              color: themeMode === 'dark' ? 'rgba(236,238,242,0.22)' : 'rgba(22,27,34,0.18)',
              highlightcolor: C.ink,
              width: 1
            }
          },
          hovertemplate: 'East: %{x:.2f} ' + u + '<br>North: %{y:.2f} ' + u + '<br>Terrain: %{z:.2f} ' + zUnit + '<extra>' + (dem.source || 'Real DEM') + '</extra>'
        });
        if (sc === 'submarine') {
          traces.push({
            type: 'surface',
            name: 'Sea Surface (0 m MSL)',
            x: [xMin, xMax],
            y: [yMin, yMax],
            z: [[0, 0], [0, 0]],
            colorscale: [[0, '#1AA0B2'], [1, '#4DA3FF']],
            showscale: false,
            opacity: 0.22,
            hoverinfo: 'skip'
          });
        }
      } else if (sc === 'walk') {
        const fx = [xMin - 3.0, xMax + 3.0];
        const fy = [yMin - 3.0, yMax + 3.0];
        traces.push(
          {
            type: 'surface', name: 'Floor 1 Slab (0.0 m)', x: fx, y: fy, z: [[0, 0], [0, 0]],
            colorscale: [[0, '#352A87'], [1, '#1AA0B2']], showscale: false, opacity: 0.25, hoverinfo: 'skip'
          },
          {
            type: 'surface', name: 'Floor 2 Slab (3.6 m)', x: fx, y: fy, z: [[3.6, 3.6], [3.6, 3.6]],
            colorscale: [[0, '#6EBE74'], [1, '#F6C437']], showscale: false, opacity: 0.22, hoverinfo: 'skip'
          }
        );
      }

      const planZ = (d.plan.z && d.plan.z.length === d.plan.x.length)
        ? d.plan.z.map(v => v + zLift)
        : d.plan.x.map(() => zLift);
      traces.push({
        type: 'scatter3d', mode: 'lines', name: 'Planned Route',
        x: d.plan.x, y: d.plan.y, z: planZ,
        line: { color: themeMode === 'dark' ? 'rgba(236,238,242,0.55)' : 'rgba(60,70,84,0.55)', width: 3, dash: 'dash' }
      });
      if (sc === 'satellite' || sc === 'booster_rtls') {
        traces.push({
          type: 'scatter3d', mode: 'lines', name: sc === 'satellite' ? 'Sub-Satellite Ground Track' : 'Booster Ground Projection',
          x: d.plan.x, y: d.plan.y, z: d.plan.x.map(() => sc === 'satellite' ? 3.0 : 0.2),
          line: { color: C.amber, width: 2.5, dash: 'dot' }, hoverinfo: 'skip'
        });
      }

      let baselineIdx = null;
      if (showBaseline) {
        baselineIdx = traces.length;
        traces.push({
          type: 'scatter3d', mode: 'lines', name: baselineLbl,
          x: gx, y: gy, z: gz,
          line: { color: C.coral, width: 3.5 }
        });
      }
      const truthIdx = traces.length;
      traces.push({
        type: 'scatter3d', mode: 'lines', name: 'Ground Truth',
        x: tx3, y: ty3, z: tz3,
        line: { color: C.green, width: 5.0 }
      });
      const activeIdx = traces.length;
      traces.push({
        type: 'scatter3d', mode: 'lines', name: activeTrackLbl,
        x: ex3, y: ey3, z: ez3,
        line: { color: C.blue, width: 6.0 }
      });
      const truthNowIdx = traces.length;
      traces.push({
        type: 'scatter3d', mode: 'markers', name: 'Truth Now',
        x: tNowX, y: tNowY, z: tNowZ,
        marker: { color: C.green, size: 5.5, symbol: 'diamond' }, showlegend: false
      });
      const estNowIdx = traces.length;
      traces.push({
        type: 'scatter3d', mode: 'markers', name: 'Est Now',
        x: eNowX, y: eNowY, z: eNowZ,
        marker: { color: C.blue, size: 6.5, symbol: 'circle', line: { color: C.markerRing, width: 1.5 } }, showlegend: false
      });
      const dropIdx = traces.length;
      traces.push({
        type: 'scatter3d', mode: 'lines', name: 'Altitude Drop',
        x: dropX, y: dropY, z: dropZ,
        line: { color: C.blue, width: 2.0, dash: 'dot' }, showlegend: false, hoverinfo: 'skip'
      });
      let covTubeIdx = null;
      if (showCovTube) {
        covTubeIdx = traces.length;
        traces.push({
          type: 'scatter3d', mode: 'lines',
          name: '3σ Uncertainty Tube (' + covTube3.sigNow.toFixed(1) + ' m)',
          x: covTube3.x, y: covTube3.y, z: covTube3.z,
          line: { color: covTube3.color, width: 2.1 },
          hoverinfo: 'skip'
        });
      }
      let ellipseIdx = null;
      if (isLunarEll) {
        ellipseIdx = traces.length;
        const ellCol = le.active_mode === 'crater_shadow' ? C.coral : C.green;
        traces.push({
          type: 'scatter3d', mode: 'lines',
          name: le.active_mode === 'crater_shadow' ? '3σ Ellipse (Crater Shadow)' : '3σ Ellipse (Optical TRN)',
          x: ellX, y: ellY, z: ellZ,
          line: { color: ellCol, width: 4.5, dash: 'dash' }
        });
      }
      let fleetP1Idx = null, fleetP2Idx = null, fleetNowIdx = null;
      if (sc === 'mars_moi_fleet') {
        fleetP1Idx = traces.length;
        traces.push({
          type: 'scatter3d', mode: 'lines',
          name: 'Fleet Plane 1 (Sat 1–4 · i=72°)',
          x: fp1x, y: fp1y, z: fp1z,
          line: { color: 'rgba(46,196,146,0.72)', width: 2.6 }
        });
        fleetP2Idx = traces.length;
        traces.push({
          type: 'scatter3d', mode: 'lines',
          name: 'Fleet Plane 2 (Sat 5–8 · i=84°)',
          x: fp2x, y: fp2y, z: fp2z,
          line: { color: 'rgba(56,189,248,0.72)', width: 2.6 }
        });
        fleetNowIdx = traces.length;
        traces.push({
          type: 'scatter3d', mode: 'markers',
          name: '8-Sat Fleet Live',
          x: fsx, y: fsy, z: fsz,
          text: fsTxt,
          hovertemplate: '<b>%{text}</b><br>MCI: (%{x:.0f}, %{y:.0f}, %{z:.0f}) km<extra>Mars 8-Sat Fleet</extra>',
          marker: { color: '#F6C437', size: 5.5, symbol: 'diamond', line: { color: '#0D0E10', width: 1.0 } }
        });
      }

      const eyePreset = (sc === 'mars_moi_fleet')
        ? { x: 1.55, y: 1.25, z: 0.72 }
        : (sc === 'bqm'
          ? { x: -1.45, y: -1.55, z: 0.95 }
          : (sc === 'flight737'
            ? { x: -0.25, y: -1.85, z: 0.90 }
            : (sc === 'satellite'
              ? { x: -1.45, y: -1.35, z: 0.92 }
              : (sc === 't38'
                ? { x: 1.50, y: -1.40, z: 0.92 }
                : (sc === 'walk' ? { x: 1.55, y: -1.45, z: 1.05 } : { x: 1.55, y: -1.35, z: 0.95 })))));
      const plotEl = document.getElementById('plotMap');
      const sameScene = (terrain3dInitKey !== null && terrain3dInitKey.startsWith(sc + '|'));
      const liveCam = (sameScene && plotEl && plotEl._fullLayout && plotEl._fullLayout.scene && plotEl._fullLayout.scene.camera)
        ? JSON.parse(JSON.stringify(plotEl._fullLayout.scene.camera))
        : { eye: eyePreset };
      const liveDrag = (sameScene && plotEl && plotEl._fullLayout && plotEl._fullLayout.scene && plotEl._fullLayout.scene.dragmode)
        ? plotEl._fullLayout.scene.dragmode
        : 'turntable';
      const axStyle = {
        gridcolor: C.grid,
        zerolinecolor: C.zero,
        backgroundcolor: sc === 'mars_moi_fleet' ? '#0A0D14' : C.plot,
        showbackground: true,
        color: C.ink
      };
      Plotly.react('plotMap', traces, {
        uirevision: mapUiRev,
        paper_bgcolor: C.paper,
        font: { color: C.ink },
        margin: { l: 4, r: 4, t: 4, b: 42 },
        scene: {
          uirevision: mapUiRev,
          dragmode: liveDrag,
          xaxis: Object.assign({ title: sc === 'mars_moi_fleet' ? 'MCI X (km)' : ('East (' + u + ')') }, axStyle),
          yaxis: Object.assign({ title: sc === 'mars_moi_fleet' ? 'MCI Y (km)' : ('North (' + u + ')') }, axStyle),
          zaxis: Object.assign({ title: sc === 'mars_moi_fleet' ? 'MCI Z (km)' : (sc === 'walk' ? 'Height (m)' : ('Altitude (' + zUnit + ')')) }, axStyle),
          aspectmode: sc === 'mars_moi_fleet' ? 'data' : 'manual',
          aspectratio: sc === 'mars_moi_fleet' ? { x: 1, y: 1, z: 1 } : { x: 1.28, y: 1.15, z: exagToAspectZ(terrainExag) },
          camera: liveCam
        },
        legend: { orientation: 'h', y: -0.02, yanchor: 'top', x: 0.0, font: { size: 10.8, color: C.ink } }
      }, plotCfg);
      terrain3dInitKey = cur3dKey;
      terrain3dDynIdx = {
        baseline: baselineIdx, covTube: covTubeIdx, ellipse: ellipseIdx,
        fleetP1: fleetP1Idx, fleetP2: fleetP2Idx, fleetNow: fleetNowIdx,
        truth: truthIdx, active: activeIdx, truthNow: truthNowIdx, estNow: estNowIdx, drop: dropIdx
      };
    }
  } else if (useGeoMap) {
    lblMapEl.textContent = d.scenario_meta.label;
    const isDarkMap = (mapStyle === 'carto-darkmatter' || mapStyle === 'satellite');
    const planCol = isDarkMap ? 'rgba(236,238,242,0.58)' : 'rgba(72,82,96,0.52)';
    const fpgaCol = isDarkMap ? '#4DA3FF' : '#1E4D8C';
    const truthCol = isDarkMap ? '#2EC492' : '#157F5B';
    const ghostCol = isDarkMap ? '#F06A50' : '#C84B28';
    const traces = [
      {
        type: 'scattermap', mode: 'lines', name: 'Planned Route',
        lat: d.plan.lat, lon: d.plan.lon,
        line: { color: planCol, width: 3.0 }
      }
    ];
    if (showBaseline) {
      traces.push({
        type: 'scattermap', mode: 'lines', name: baselineLbl,
        lat: trk.map(p => p.g_lat), lon: trk.map(p => p.g_lon),
        line: { color: ghostCol, width: 2.4 }
      });
    }
    traces.push(
      {
        type: 'scattermap', mode: 'lines', name: 'Ground Truth',
        lat: trk.map(p => p.t_lat), lon: trk.map(p => p.t_lon),
        line: { color: truthCol, width: 3.6 }
      },
      {
        type: 'scattermap', mode: 'lines', name: activeTrackLbl,
        lat: trk.map(p => p.e_lat), lon: trk.map(p => p.e_lon),
        line: { color: fpgaCol, width: 4.0 }
      }
    );
    if (d.cfg.scenario === 'hypersonic_hgv' && d.hgv_telemetry && Array.isArray(d.hgv_telemetry.footprint_poly_lats)) {
      const hgv = d.hgv_telemetry;
      traces.push({
        type: 'scattermap', mode: 'lines',
        name: 'Reachable Footprint (' + Number(hgv.footprint_area_km2).toLocaleString() + ' km²)',
        lat: hgv.footprint_poly_lats, lon: hgv.footprint_poly_lons,
        fill: 'toself',
        fillcolor: isDarkMap ? 'rgba(46,196,146,0.12)' : 'rgba(21,127,91,0.12)',
        line: { color: hgv.edwards_inside ? '#2EC492' : '#F06A50', width: 2.2 }
      });
    }
    if (trk.length > 0) {
      const cur = trk[trk.length - 1];
      traces.push({
        type: 'scattermap', mode: 'markers', name: 'Truth Now',
        lat: [cur.t_lat], lon: [cur.t_lon],
        marker: { color: truthCol, size: 11 }, showlegend: false
      });
      traces.push({
        type: 'scattermap', mode: 'markers', name: 'Est Now',
        lat: [cur.e_lat], lon: [cur.e_lon],
        marker: { color: fpgaCol, size: 11 }, showlegend: false
      });
    }
    const mapObj = {
      style: mapStyle === 'satellite' ? 'white-bg' : mapStyle,
      center: { lat: d.plan.center_lat, lon: d.plan.center_lon },
      zoom: d.plan.map_zoom
    };
    if (mapStyle === 'satellite') {
      mapObj.layers = [{
        below: 'traces',
        sourcetype: 'raster',
        source: ['https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}'],
        sourceattribution: 'Esri World Imagery'
      }];
    }
    Plotly.react('plotMap', traces, {
      uirevision: mapUiRev,
      paper_bgcolor: C.paper,
      font: { color: C.ink },
      margin: { l: 4, r: 4, t: 4, b: 46 },
      map: mapObj,
      legend: { orientation: 'h', y: -0.02, yanchor: 'top', x: 0.0, font: { size: 11, color: C.ink } }
    }, plotCfg);
  } else {
    lblMapEl.textContent = d.scenario_meta.label;
    const u = d.plan.unit;
    const traces = [];
    if (d.plan.coast_x) {
      traces.push({
        x: d.plan.coast_x, y: d.plan.coast_y, mode: 'lines', name: 'Coastline',
        line: { color: C.coast, width: 1.5, dash: 'dot' }, hoverinfo: 'skip'
      });
    }
    traces.push({
      x: d.plan.x, y: d.plan.y, mode: 'lines', name: 'Planned Route',
      line: { color: C.planEnu, width: 2, dash: 'dash' }
    });
    if (showBaseline) {
      traces.push({
        x: trk.map(p => p.gx), y: trk.map(p => p.gy), mode: 'lines',
        name: baselineLbl,
        line: { color: C.coral, width: 1.8, dash: 'dot' }
      });
    }
    traces.push({
      x: trk.map(p => p.tx), y: trk.map(p => p.ty), mode: 'lines',
      name: 'Ground Truth',
      line: { color: C.green, width: 2.5 }
    });
    traces.push({
      x: trk.map(p => p.ex), y: trk.map(p => p.ey), mode: 'lines',
      name: activeTrackLbl,
      line: { color: C.blue, width: 3.0 }
    });
    if (sc === 'lunar_lander' && d.lunar_ellipse && d.lunar_ellipse.active) {
      const le2 = d.lunar_ellipse;
      const rKm2 = Math.min(Math.max(Number(le2.active.sig3_horiz_m || 2.0) / 1000.0, 0.14), 16.0);
      const px2 = Number(le2.pad_x_km || 0), py2 = Number(le2.pad_y_km || 0);
      const exR = [], eyR = [];
      for (let a = 0; a <= 48; a++) {
        const th = (2 * Math.PI * a) / 48;
        exR.push(px2 + rKm2 * Math.cos(th));
        eyR.push(py2 + rKm2 * Math.sin(th));
      }
      traces.push({
        x: exR, y: eyR, mode: 'lines',
        name: '3σ Landing Ellipse (' + fmtMetersCompact(le2.active.sig3_horiz_m) + ')',
        line: { color: le2.active_mode === 'crater_shadow' ? C.coral : C.green, width: 2.4, dash: 'dash' }
      });
    }
    if (trk.length > 0) {
      const cur = trk[trk.length - 1];
      traces.push({
        x: [cur.tx], y: [cur.ty], mode: 'markers', name: 'Truth Now',
        marker: { color: C.green, size: 10, symbol: 'diamond' }, showlegend: false
      });
      traces.push({
        x: [cur.ex], y: [cur.ey], mode: 'markers', name: 'Est Now',
        marker: { color: C.blue, size: 10, symbol: 'circle', line: { color: C.markerRing, width: 2 } }, showlegend: false
      });
    }
    Plotly.react('plotMap', traces, {
      uirevision: mapUiRev,
      dragmode: 'zoom',
      paper_bgcolor: C.paper, plot_bgcolor: C.plot,
      font: { color: C.ink },
      margin: { l: 54, r: 20, t: 14, b: 48 },
      xaxis: { title: 'East (' + u + ')', gridcolor: C.grid, zerolinecolor: C.zero },
      yaxis: { title: 'North (' + u + ')', scaleanchor: 'x', scaleratio: 1, gridcolor: C.grid, zerolinecolor: C.zero },
      legend: { orientation: 'h', y: -0.12, font: { size: 11.5 } }
    }, plotCfg);
  }

  // Plot 2: Live PL Resonator Gyro Residual & CLQ Quadrature
  const pl = d.hist_pl;
  const tPl = pl.map(p => p.t);
  // Build live Stage 2 (Comp ON) & Stage 3 (Comp OFF) A/B shaded bands when a Guided Demo runs/completes
  const demoBands = (d.guided_demo && Array.isArray(d.guided_demo.bands)) ? d.guided_demo.bands : [];
  const demoShapes = [];
  const demoAnnots = [];
  for (const b of demoBands) {
    if (b.x0 === undefined || b.x1 === undefined || Number(b.x1) <= Number(b.x0)) continue;
    const isWarn = b.tone === 'warn';
    const fill = isWarn
      ? (themeMode === 'dark' ? 'rgba(240,106,80,0.16)' : 'rgba(200,75,40,0.12)')
      : (themeMode === 'dark' ? 'rgba(46,196,146,0.15)' : 'rgba(21,127,91,0.11)');
    const lineCol = isWarn ? C.coral : C.green;
    demoShapes.push({
      type: 'rect', xref: 'x', yref: 'paper',
      x0: b.x0, x1: b.x1, y0: 0, y1: 1,
      fillcolor: fill,
      line: { color: lineCol, width: 1.1, dash: 'dot' },
      layer: 'below'
    });
    demoAnnots.push({
      xref: 'x', yref: 'paper',
      x: 0.5 * (Number(b.x0) + Number(b.x1)),
      y: 0.98,
      yanchor: 'top',
      xanchor: 'center',
      text: b.label || '',
      showarrow: false,
      font: { size: 9.5, color: lineCol },
      bgcolor: themeMode === 'dark' ? 'rgba(21,23,26,0.82)' : 'rgba(255,255,255,0.86)',
      borderpad: 2
    });
  }

  const btnTc = document.getElementById('btnThermalCycle');
  if (btnTc) {
    const tcAct = Boolean(d.faults && d.faults.thermal_cycle_active);
    const tcPct = Number((d.faults && d.faults.thermal_cycle_pct) || 0);
    btnTc.textContent = tcAct ? ('Sweeping ' + tcPct + '%') : 'Thermal Cycle';
    btnTc.classList.toggle('warn', tcAct);
  }
  const plOverlayMode = (document.getElementById('selPlOverlay')?.value) || 'temp';
  const uScale = biasUnit === 'dph' ? 3600.0 : 1.0;
  const uLbl = biasUnit === 'dph' ? '°/hr' : 'dps';
  const uFmt = biasUnit === 'dph' ? '.2f' : '.5f';
  const lblPlTitle = document.getElementById('lblPlTitle');
  if (lblPlTitle) {
    if (plOverlayMode === 'hyst') {
      lblPlTitle.textContent = 'Thermal Hysteresis Loop — ωz Bias (' + uLbl + ') vs. Die Temp (°C)';
    } else if (plOverlayMode === 'clq') {
      lblPlTitle.textContent = 'Estimated Bias (' + uLbl + ') & CLQ Quadrature Loop';
    } else {
      lblPlTitle.textContent = 'Estimated Bias (Rate Error from Truth, ' + uLbl + ') & Die Temp';
    }
  }
  const plUiRev = subUiRev + ':' + plOverlayMode + ':' + biasUnit;

  if (shouldDrawPlot('plotPl') && !isUiBusy()) {
  if (plOverlayMode === 'hyst') {
    const temps = pl.map(p => Number(p.temp_c ?? 25.0));
    const wzVals = pl.map(p => Number(p.wz_err ?? 0.0) * uScale);
    const tMin = temps.length ? Math.min(...temps) : 25.0;
    const tMax = temps.length ? Math.max(...temps) : 25.0;
    const dTempSpan = tMax - tMin;
    const wzMin = wzVals.length ? Math.min(...wzVals) : 0.0;
    const wzMax = wzVals.length ? Math.max(...wzVals) : 0.0;
    const dBiasSpan = wzMax - wzMin;
    const heatX = [], heatY = [], heatTxt = [];
    const coolX = [], coolY = [], coolTxt = [];
    const steadyX = [], steadyY = [], steadyTxt = [];
    for (let i = 0; i < pl.length; i++) {
      const p = pl[i];
      const tc = Number(p.temp_c ?? 25.0);
      const wy = Number(p.wz_err ?? 0.0) * uScale;
      const dtRate = Number(p.dtemp_dt ?? (i > 0 ? tc - Number(pl[i - 1].temp_c ?? tc) : 0.0));
      const tag = 't=' + Number(p.t ?? 0).toFixed(1) + 's · TCN ' + (p.tcn_on === 0 ? 'OFF' : 'ON');
      if (dtRate > 0.08) {
        heatX.push(tc); heatY.push(wy); heatTxt.push(tag + ' · Heating');
      } else if (dtRate < -0.08) {
        coolX.push(tc); coolY.push(wy); coolTxt.push(tag + ' · Cooling');
      } else {
        steadyX.push(tc); steadyY.push(wy); steadyTxt.push(tag + ' · Steady');
      }
    }
    const lastTc = temps.length ? temps[temps.length - 1] : 25.0;
    const lastWz = wzVals.length ? wzVals[wzVals.length - 1] : 0.0;
    const tcnNow = Boolean(d.cfg && d.cfg.tcn_comp);
    const hystTraces = [];
    if (pinnedHystLoop && pinnedHystLoop.pts.length > 0) {
      const gSpan = pinnedHystLoop.spanDps * uScale;
      const gSpanStr = biasUnit === 'dph' ? gSpan.toFixed(1) : gSpan.toFixed(4);
      hystTraces.push({
        x: pinnedHystLoop.pts.map(p => p.temp_c),
        y: pinnedHystLoop.pts.map(p => p.wz_err * uScale),
        mode: 'lines+markers',
        name: 'Ghost (' + pinnedHystLoop.tcnLabel + ' · Δ' + gSpanStr + ' ' + uLbl + ')',
        line: { color: 'rgba(240,106,80,0.46)', width: 2.2, dash: 'dash' },
        marker: { color: 'rgba(240,106,80,0.34)', size: 4.5 },
        hovertemplate: 'GHOST (' + pinnedHystLoop.tcnLabel + ')<br>T=%{x:.2f} °C<br>ωz=%{y:' + uFmt + '} ' + uLbl + '<extra></extra>'
      });
    }
    hystTraces.push(
      {
        x: temps, y: wzVals, mode: 'lines', name: 'Loop Path',
        line: { color: themeMode === 'dark' ? 'rgba(190,196,206,0.45)' : 'rgba(90,100,115,0.42)', width: 1.7 },
        hoverinfo: 'skip'
      },
      {
        x: heatX, y: heatY, text: heatTxt, mode: 'markers', name: 'Heating (dT/dt > 0)',
        marker: { color: C.coral, size: 6.5, symbol: 'triangle-right' },
        hovertemplate: 'T=%{x:.2f} °C<br>ωz Err=%{y:' + uFmt + '} ' + uLbl + '<br>%{text}<extra></extra>'
      },
      {
        x: coolX, y: coolY, text: coolTxt, mode: 'markers', name: 'Cooling (dT/dt < 0)',
        marker: { color: C.blue, size: 6.5, symbol: 'triangle-left' },
        hovertemplate: 'T=%{x:.2f} °C<br>ωz Err=%{y:' + uFmt + '} ' + uLbl + '<br>%{text}<extra></extra>'
      },
      {
        x: steadyX, y: steadyY, text: steadyTxt, mode: 'markers', name: 'Ambient / Steady',
        marker: { color: C.green, size: 5, opacity: 0.75 },
        hovertemplate: 'T=%{x:.2f} °C<br>ωz Err=%{y:' + uFmt + '} ' + uLbl + '<br>%{text}<extra></extra>'
      },
      {
        x: [lastTc], y: [lastWz], mode: 'markers', name: 'Live Now',
        marker: { color: C.amber, size: 11, symbol: 'star', line: { color: themeMode === 'dark' ? '#0D0E10' : '#FFFFFF', width: 1.2 } },
        hovertemplate: 'LIVE: T=%{x:.2f} °C · ωz=%{y:' + uFmt + '} ' + uLbl + '<extra></extra>'
      }
    );
    const statusText = (tcnNow ? 'TCN ON (Collapsed)' : 'TCN OFF (Open Loop)')
      + ' · ΔT ' + dTempSpan.toFixed(1) + ' °C · Δωz ' + (biasUnit === 'dph' ? dBiasSpan.toFixed(1) : dBiasSpan.toFixed(4)) + ' ' + uLbl
      + (dTempSpan < 1.5 ? ' — click Thermal Cycle to trace a 25↔55 °C loop' : '');
    Plotly.react('plotPl', hystTraces, {
      uirevision: plUiRev,
      paper_bgcolor: C.paper, plot_bgcolor: C.plot,
      font: { color: C.ink },
      margin: { l: 62, r: 22, t: 40, b: 42 },
      xaxis: {
        title: 'Die Temperature (°C)',
        gridcolor: C.grid, zerolinecolor: C.zero,
        range: [Math.min(22, tMin - 1.5), Math.max(57, tMax + 1.5)],
        automargin: true
      },
      yaxis: {
        title: 'ωz Bias / Rate Err (' + uLbl + ')',
        gridcolor: C.grid, zerolinecolor: C.zero,
        automargin: true
      },
      annotations: [{
        xref: 'paper', yref: 'paper', x: 0.99, y: 0.98, xanchor: 'right', yanchor: 'top',
        text: statusText,
        showarrow: false,
        font: { size: 10, color: tcnNow ? C.green : C.coral },
        bgcolor: themeMode === 'dark' ? 'rgba(21,23,26,0.88)' : 'rgba(255,255,255,0.9)',
        bordercolor: tcnNow ? C.green : C.coral,
        borderwidth: 1,
        borderpad: 4
      }],
      legend: { orientation: 'h', y: 1.03, yanchor: 'bottom', x: 0.0, xanchor: 'left', font: { size: 10 } }
    }, plotCfg);
  } else {
    const plTraces = [
      {
        x: tPl, y: pl.map(p => Number(p.wx_err ?? 0) * uScale), mode: 'lines', name: 'ωx Err (' + uLbl + ')',
        line: { color: C.blue, width: 1.6 },
        hovertemplate: 't=%{x:.1f}s<br>ωx Err=%{y:' + uFmt + '} ' + uLbl + '<extra></extra>'
      },
      {
        x: tPl, y: pl.map(p => Number(p.wy_err ?? 0) * uScale), mode: 'lines', name: 'ωy Err (' + uLbl + ')',
        line: { color: C.green, width: 1.5 },
        hovertemplate: 't=%{x:.1f}s<br>ωy Err=%{y:' + uFmt + '} ' + uLbl + '<extra></extra>'
      },
      {
        x: tPl, y: pl.map(p => Number(p.wz_err ?? 0) * uScale), mode: 'lines', name: 'ωz Err (' + uLbl + ')',
        line: { color: C.coral, width: 1.8 },
        hovertemplate: 't=%{x:.1f}s<br>ωz Err=%{y:' + uFmt + '} ' + uLbl + '<extra></extra>'
      }
    ];
    let plY2Layout;
    if (plOverlayMode === 'clq') {
      const clqVals = pl.map(p => Number(p.clq_peak ?? 0));
      const clqMax = clqVals.length ? Math.max(...clqVals) : 0.01;
      plTraces.push({
        x: tPl, y: clqVals, mode: 'lines', name: '|CLQ| Peak', yaxis: 'y2',
        line: { color: C.purple, width: 1.8, dash: 'dot' },
        hovertemplate: 't=%{x:.1f}s<br>|CLQ|=%{y:.4f}<extra></extra>'
      });
      plY2Layout = {
        title: { text: '|CLQ| Peak', font: { color: C.purple } },
        overlaying: 'y', side: 'right', showgrid: false,
        tickfont: { color: C.purple },
        range: [0, Math.max(clqMax * 1.22, 0.01)],
        automargin: true
      };
    } else {
      if (plOverlayMode === 'temp_bg') {
        plTraces.push({
          x: tPl, y: pl.map(p => Number(p.bg_z_dps ?? 0) * uScale), mode: 'lines', name: 'ESKF b_z (' + uLbl + ')',
          line: { color: C.purple, width: 1.9, dash: 'dash' },
          hovertemplate: 't=%{x:.1f}s<br>ESKF b_z=%{y:' + uFmt + '} ' + uLbl + '<extra></extra>'
        });
      }
      const temps = pl.map(p => Number(p.temp_c ?? 25.0));
      const tMin = temps.length ? Math.min(...temps) : 25.0;
      const tMax = temps.length ? Math.max(...temps) : 25.0;
      plTraces.push({
        x: tPl, y: temps, mode: 'lines', name: 'Die Temp (°C)', yaxis: 'y2',
        line: { color: C.amber, width: 2.4 },
        hovertemplate: 't=%{x:.1f}s<br>Die Temp=%{y:.2f} °C<extra></extra>'
      });
      plY2Layout = {
        title: { text: 'Die Temp (°C)', font: { color: C.amber } },
        overlaying: 'y', side: 'right', showgrid: false,
        tickfont: { color: C.amber },
        range: [Math.min(20, tMin - 2), Math.max(58, tMax + 2)],
        automargin: true
      };
    }

    Plotly.react('plotPl', plTraces, {
      uirevision: plUiRev,
      paper_bgcolor: C.paper, plot_bgcolor: C.plot,
      font: { color: C.ink },
      margin: { l: 60, r: 64, t: 40, b: 36 },
      xaxis: { title: 'Mission Time (s)', gridcolor: C.grid, zerolinecolor: C.zero },
      yaxis: { title: 'Bias / Rate Err (' + uLbl + ')', gridcolor: C.grid, zerolinecolor: C.zero, automargin: true },
      yaxis2: plY2Layout,
      shapes: demoShapes,
      annotations: demoAnnots,
      legend: { orientation: 'h', y: 1.03, yanchor: 'bottom', x: 0.0, xanchor: 'left', font: { size: 10 } }
    }, plotCfg);
  }
  } // end isPlotVis('plotPl')

  // Plot 3: Navigation Drift & 3-Sigma Covariance Bound
  if (shouldDrawPlot('plotErr') && !isUiBusy()) {
  const er = d.hist_err;
  const tEr = er.map(p => p.t);
  const errTraces = [
    { x: tEr, y: er.map(p => p.pos_err_m), mode: 'lines', name: activeTrackLbl + ' Err (m)', line: { color: C.blue, width: 2.3 } },
    { x: tEr, y: er.map(p => p.sig3_m), mode: 'lines', name: 'ESKF 3σ Bound (m)', line: { color: C.amber, width: 1.6, dash: 'dash' } }
  ];
  if (showBaseline) {
    errTraces.push({ x: tEr, y: er.map(p => p.ghost_err_m), mode: 'lines', name: baselineLbl + ' (m)', line: { color: C.coral, width: 1.6, dash: 'dot' } });
  }
  errTraces.push({ x: tEr, y: er.map(p => p.att_err_deg), mode: 'lines', name: '3D Att Err (°)', yaxis: 'y2', line: { color: C.green, width: 1.6 } });
  Plotly.react('plotErr', errTraces, {
    uirevision: subUiRev,
    paper_bgcolor: C.paper, plot_bgcolor: C.plot,
    font: { color: C.ink },
    margin: { l: 50, r: 54, t: 38, b: 36 },
    xaxis: { title: 'Mission Time (s)', gridcolor: C.grid, zerolinecolor: C.zero },
    yaxis: { title: '3D Pos Error (m)', gridcolor: C.grid, zerolinecolor: C.zero },
    yaxis2: { title: '3D Att Err (°)', overlaying: 'y', side: 'right', showgrid: false },
    shapes: demoShapes,
    annotations: demoAnnots,
    legend: { orientation: 'h', y: 1.03, yanchor: 'bottom', x: 0.0, xanchor: 'left', font: { size: 10.5 } }
  }, plotCfg);
  } // end isPlotVis('plotErr')

  // Plot 4: Position Measurements & Estimate vs. Ground Truth (m)
  if (shouldDrawPlot('plotPosMeas') && !isUiBusy()) {
  const tTrk = trk.map(p => p.t);
  const posTraces = [];
  let posYTitle = 'Position (m)';
  if (posAxisMode === 'en') {
    posTraces.push(
      { x: tTrk, y: trk.map(p => p.tx_m), mode: 'lines', name: 'East Truth (m)', line: { color: C.green, width: 2.0, dash: 'dash' } },
      { x: tTrk, y: trk.map(p => p.ex_m), mode: 'lines', name: 'East Est (' + activeSensorLbl + ')', line: { color: C.blue, width: 2.3 } },
      { x: tTrk, y: trk.map(p => p.gnss_x_m), mode: 'markers', name: 'East GNSS Meas (m)', marker: { color: C.blue, size: 4.5, symbol: 'circle-open' } },
      { x: tTrk, y: trk.map(p => p.ty_m), mode: 'lines', name: 'North Truth (m)', line: { color: C.purple, width: 2.0, dash: 'dash' } },
      { x: tTrk, y: trk.map(p => p.ey_m), mode: 'lines', name: 'North Est (' + activeSensorLbl + ')', line: { color: C.coral, width: 2.3 } },
      { x: tTrk, y: trk.map(p => p.gnss_y_m), mode: 'markers', name: 'North GNSS Meas (m)', marker: { color: C.coral, size: 4.5, symbol: 'circle-open' } }
    );
    posYTitle = 'East / North (m)';
  } else if (posAxisMode === 'e') {
    posTraces.push(
      { x: tTrk, y: trk.map(p => p.tx_m), mode: 'lines', name: 'East Truth (m)', line: { color: C.green, width: 2.2, dash: 'dash' } },
      { x: tTrk, y: trk.map(p => p.ex_m), mode: 'lines', name: 'East Est (' + activeTrackLbl + ')', line: { color: C.blue, width: 2.5 } },
      { x: tTrk, y: trk.map(p => p.gnss_x_m), mode: 'markers', name: 'GNSS Meas (m)', marker: { color: C.amber, size: 5.5, symbol: 'diamond-open' } }
    );
    if (showBaseline) {
      posTraces.push({ x: tTrk, y: trk.map(p => p.gx_m), mode: 'lines', name: baselineLbl, line: { color: C.coral, width: 1.7, dash: 'dot' } });
    }
    posYTitle = 'East Position (m)';
  } else if (posAxisMode === 'n') {
    posTraces.push(
      { x: tTrk, y: trk.map(p => p.ty_m), mode: 'lines', name: 'North Truth (m)', line: { color: C.green, width: 2.2, dash: 'dash' } },
      { x: tTrk, y: trk.map(p => p.ey_m), mode: 'lines', name: 'North Est (' + activeTrackLbl + ')', line: { color: C.blue, width: 2.5 } },
      { x: tTrk, y: trk.map(p => p.gnss_y_m), mode: 'markers', name: 'GNSS Meas (m)', marker: { color: C.amber, size: 5.5, symbol: 'diamond-open' } }
    );
    if (showBaseline) {
      posTraces.push({ x: tTrk, y: trk.map(p => p.gy_m), mode: 'lines', name: baselineLbl, line: { color: C.coral, width: 1.7, dash: 'dot' } });
    }
    posYTitle = 'North Position (m)';
  } else {
    const hasBaro = trk.some(p => p.baro_z_m !== null && p.baro_z_m !== undefined);
    posTraces.push(
      { x: tTrk, y: trk.map(p => p.tz_m), mode: 'lines', name: 'Up / Alt Truth (m)', line: { color: C.green, width: 2.2, dash: 'dash' } },
      { x: tTrk, y: trk.map(p => p.ez_m), mode: 'lines', name: 'Up Est (' + activeTrackLbl + ')', line: { color: C.blue, width: 2.5 } },
      { x: tTrk, y: trk.map(p => (hasBaro ? p.baro_z_m : p.gnss_z_m)), mode: 'markers', name: hasBaro ? 'Baro/RadAlt Meas (m)' : 'GNSS Up Meas (m)', marker: { color: C.amber, size: 5, symbol: 'diamond-open' } }
    );
    if (showBaseline) {
      posTraces.push({ x: tTrk, y: trk.map(p => p.gz_m), mode: 'lines', name: baselineLbl + ' Up', line: { color: C.coral, width: 1.7, dash: 'dot' } });
    }
    posYTitle = 'Up / Altitude (m)';
  }
  Plotly.react('plotPosMeas', posTraces, {
    uirevision: subUiRev + ':' + posAxisMode,
    paper_bgcolor: C.paper, plot_bgcolor: C.plot,
    font: { color: C.ink },
    margin: { l: 64, r: 18, t: 48, b: 38 },
    xaxis: { title: 'Mission Time (s)', gridcolor: C.grid, zerolinecolor: C.zero },
    yaxis: { title: posYTitle, gridcolor: C.grid, zerolinecolor: C.zero },
    legend: { orientation: 'h', y: 1.03, yanchor: 'bottom', x: 0.0, xanchor: 'left', font: { size: 10.5 } }
  }, plotCfg);
  } // end isPlotVis('plotPosMeas')

  // Plot 5: Live PL 3-Axis Gyro Rate Measurement vs. Ground Truth (dps)
  if (shouldDrawPlot('plotRateMeas') && !isUiBusy()) {
  Plotly.react('plotRateMeas', [
    { x: tPl, y: pl.map(p => p.wx_true), mode: 'lines', name: 'ωx Truth (dps)', line: { color: C.blue, width: 1.6, dash: 'dash' } },
    { x: tPl, y: pl.map(p => p.wx_meas), mode: 'lines', name: 'ωx Meas (' + activeSensorLbl + ')', line: { color: C.blue, width: 2.2 } },
    { x: tPl, y: pl.map(p => p.wy_true), mode: 'lines', name: 'ωy Truth (dps)', line: { color: C.green, width: 1.6, dash: 'dash' } },
    { x: tPl, y: pl.map(p => p.wy_meas), mode: 'lines', name: 'ωy Meas (' + activeSensorLbl + ')', line: { color: C.green, width: 2.2 } },
    { x: tPl, y: pl.map(p => p.wz_true), mode: 'lines', name: 'ωz Truth (dps)', line: { color: C.coral, width: 1.6, dash: 'dash' } },
    { x: tPl, y: pl.map(p => p.wz_meas), mode: 'lines', name: 'ωz Meas (' + activeSensorLbl + ')', line: { color: C.coral, width: 2.2 } }
  ], {
    uirevision: subUiRev,
    paper_bgcolor: C.paper, plot_bgcolor: C.plot,
    font: { color: C.ink },
    margin: { l: 54, r: 18, t: 48, b: 38 },
    xaxis: { title: 'Mission Time (s)', gridcolor: C.grid, zerolinecolor: C.zero },
    yaxis: { title: 'Angular Rate (dps)', gridcolor: C.grid, zerolinecolor: C.zero },
    legend: { orientation: 'h', y: 1.03, yanchor: 'bottom', x: 0.0, xanchor: 'left', font: { size: 10.5 } }
  }, plotCfg);
  } // end isPlotVis('plotRateMeas')

  // Row 1b (Side-by-Side Hero Right Pane): Dedicated Live 3D Chase / 1st-Person POV Display (Zero-WebGL True Perspective!)
  if (showPovNow && isPlotVis('plotPov') && !isUiBusy()) {
    renderPov3d(d, trk, showBaseline, activeTrackLbl, baselineLbl, rgen, mapUiRev, plotCfg);
  }

  // Row 2b: Live Flight-Test Phase-Space Corridor & Auto-Zooming Terminal Bullseye (only when scrolled into viewport!)
  if ((shouldDrawPlot('plotFtLeft') || shouldDrawPlot('plotFtRight')) && !isUiBusy()) {
    renderFlightTestPanel(d, subUiRev, showBaseline, activeTrackLbl, baselineLbl, plotCfg);
  }

  // Row 2c: Live 3D Force-Vector & Structural-Flex Vehicle Mini-Model + 3D Skewed-Tetrad Gyro Constellation
  if ((shouldDrawPlot('plotFlexModel') || shouldDrawPlot('plotTetrad3d')) && !isUiBusy()) {
    renderDynamics3dPanel(d, subUiRev, plotCfg);
  }

  // Row 3: Interactive IEEE Std 952 ADEV Bathtub & Live Spec/Register Readout (only when visible)
  if (shouldDrawPlot('plotAdev') && !isUiBusy()) {
    renderAdevAndSpec(d);
  }
  // Row 4: Interactive SWIR IR Camera Performance Curve (NEA vs. Magnitude) & Link Budget (only when visible)
  if (shouldDrawPlot('plotIrPerf') && !isUiBusy()) {
    renderIrPerfAndSpec(d);
  }

  document.getElementById('statusStrip').textContent =
    'Track: ' + activeTrackLbl +
    ' · ' + baselineLbl +
    ' · Aiding: ' + d.scenario_meta.aiding_label +
    ' · PL Tempco: ' + (d.cfg.tempco ? 'ON' : 'OFF') +
    ' · PL SlewFreeze: ' + (d.cfg.slew_freeze ? 'ON' : 'OFF') +
    ' · CTRL[10] Notch: ' + (d.cfg.notch_2f0 ? 'ON' : 'OFF') +
    ' · Boxcar: ' + (bk > 0 ? ('N=' + (1 << bk)) : 'OFF') +
    ' · TCN: ' + (d.cfg.tcn_comp ? 'ON' : 'OFF');
}

