// IMU HOOTL — Live FTRT Silicon Autotuner & Closed-Loop 6-DOF What-If Fan Panel
(() => {
  const BRANCH_COLORS_DARK = {
    nominal_recovery: '#2EC492',
    extended_blackout_plume: '#4DA3FF',
    degraded_radalt_shear: '#E8B339',
    total_gnss_loss_radalt_only: '#F06A50'
  };
  const BRANCH_COLORS_LIGHT = {
    nominal_recovery: '#157F5B',
    extended_blackout_plume: '#1E4D8C',
    degraded_radalt_shear: '#C48A14',
    total_gnss_loss_radalt_only: '#C84B28'
  };
  const BRANCH_SHORT = {
    nominal_recovery: 'Nominal',
    extended_blackout_plume: 'Ext-BO + Plume',
    degraded_radalt_shear: 'Late RadAlt + Shear',
    total_gnss_loss_radalt_only: 'Total GNSS Loss'
  };

  const PARULA_7 = [
    [0.00, '#352A87'],
    [0.14, '#1C52B8'],
    [0.28, '#0F6CD6'],
    [0.45, '#1AA0B2'],
    [0.64, '#6EBE74'],
    [0.82, '#F6C437'],
    [1.00, '#F9FB0E']
  ];

  let ftrtData = null;
  let ftrtView = 'whatif'; // 'whatif' | 'envelope' | 'autotune'
  let ftrtEnvBranchKey = 'nominal_recovery';
  let ftrtPadClip = true;  // true = +-120 m bullseye with perimeter-pinned >112 m outliers
  let ftrtPollTimer = null;
  let lastRenderedSig = '';
  let ftrtClickBoundL = false;
  let ftrtClickBoundR = false;

  window.getFtrtEnvelopeReceipts = function getFtrtEnvelopeReceipts() {
    return ftrtData && ftrtData.envelope ? ftrtData.envelope : null;
  };

  function branchPalette() {
    return (typeof themeMode !== 'undefined' && themeMode === 'light')
      ? BRANCH_COLORS_LIGHT
      : BRANCH_COLORS_DARK;
  }

  function hexToRgba(hex, alpha) {
    const h = String(hex || '#4DA3FF').replace('#', '');
    const r = parseInt(h.slice(0, 2), 16) || 77;
    const g = parseInt(h.slice(2, 4), 16) || 163;
    const b = parseInt(h.slice(4, 6), 16) || 255;
    return `rgba(${r},${g},${b},${alpha})`;
  }

  function setButtonsDisabled(busy) {
    [
      'btnRunCvgAutotune',
      'btnRunEskfAutotune',
      'btnRunWhatIfFan',
      'btnPresetSquallWhatIf',
      'btnResetWhatIfDisp'
    ].forEach(id => {
      const el = document.getElementById(id);
      if (el) el.disabled = Boolean(busy);
    });
  }

  function readWhatIfDispKnobs() {
    const wEl = document.getElementById('rngWhatIfWind');
    const tEl = document.getElementById('rngWhatIfThrustIsp');
    const windMps = wEl ? Math.max(0, Math.min(45, Number(wEl.value || 0))) : 0;
    const thrustIspPct = tEl ? Math.max(0, Math.min(18, Number(tEl.value || 0))) : 0;
    return { windMps, thrustIspPct };
  }

  function syncWhatIfKnobLabels() {
    const { windMps, thrustIspPct } = readWhatIfDispKnobs();
    const wLbl = document.getElementById('valWhatIfWind');
    const tLbl = document.getElementById('valWhatIfThrustIsp');
    if (wLbl) {
      const wDesc = windMps < 0.5 ? 'Calm' : (windMps < 18 ? 'Coastal Breeze' : (windMps < 32 ? 'Squall Shear' : 'Severe Jet/Storm'));
      wLbl.textContent = `${windMps.toFixed(0)} m/s (${wDesc})`;
    }
    if (tLbl) {
      const tDesc = thrustIspPct < 0.5 ? 'Nominal' : (thrustIspPct <= 8 ? '3σ Engine' : (thrustIspPct <= 13 ? 'High Droop' : 'Reserve Limit'));
      tLbl.textContent = `±${thrustIspPct.toFixed(0)}% (${tDesc})`;
    }
  }

  function syncViewButtons() {
    const bWi = document.getElementById('btnFtrtViewWhatIf');
    const bEv = document.getElementById('btnFtrtViewEnvelope');
    const bAt = document.getElementById('btnFtrtViewAutotune');
    const bZm = document.getElementById('btnFtrtPadZoom');
    const bBr = document.getElementById('btnFtrtEnvBranch');
    if (bWi) bWi.classList.toggle('primary', ftrtView === 'whatif');
    if (bEv) bEv.classList.toggle('primary', ftrtView === 'envelope');
    if (bAt) bAt.classList.toggle('primary', ftrtView === 'autotune');
    if (bZm) {
      bZm.style.display = ftrtView === 'whatif' ? '' : 'none';
      bZm.textContent = ftrtPadClip ? 'Bullseye ±120 m' : 'Full Scale';
    }
    if (bBr) {
      bBr.style.display = ftrtView === 'envelope' ? '' : 'none';
      bBr.textContent = ftrtEnvBranchKey === 'nominal_recovery' ? 'Branch: Nominal' : 'Branch: Ext Plume BO';
    }
  }

  function pickEpochObj(wi) {
    if (!wi || !Array.isArray(wi.epochs) || wi.epochs.length === 0) return null;
    const sel = document.getElementById('selWhatIfEpoch');
    const reqVal = sel ? sel.value : '225';
    if (reqVal !== 'all') {
      const tTarget = parseFloat(reqVal);
      const exact = wi.epochs.find(e => Math.abs(Number(e.t_epoch_s) - tTarget) < 1.5);
      if (exact) return exact;
    }
    return wi.epochs[0];
  }

  function updateFtrtBannerAndKpis(st) {
    if (!st) return;
    const pill = document.getElementById('pillFtrtState');
    const msgEl = document.getElementById('ftrtMsgText');
    const fillEl = document.getElementById('ftrtProgFill');
    const isRunning = (st.status === 'running' || st.active);
    setButtonsDisabled(isRunning);

    if (pill) {
      if (isRunning) {
        pill.textContent = `RUNNING · ${Number(st.progress_pct || 0).toFixed(0)}%`;
        pill.className = 'rail-acc-pill ftrt-pill-run';
      } else if (st.status === 'error') {
        pill.textContent = 'ERROR';
        pill.className = 'rail-acc-pill ftrt-pill-err';
      } else if (st.whatif && st.whatif.aggregate) {
        const fx = Number(st.whatif.aggregate.aggregate_r5f_ftrt_x || 150).toFixed(1);
        pill.textContent = `${st.whatif.cached_receipt ? 'READY' : 'LIVE'} · ${fx}× RT 6-DOF`;
        pill.className = 'rail-acc-pill ftrt-pill-ok';
      } else {
        pill.textContent = 'READY · 150× RT';
        pill.className = 'rail-acc-pill';
      }
    }
    if (msgEl) msgEl.textContent = st.message || 'Ready';
    if (fillEl) {
      const pct = isRunning ? Math.max(4, Number(st.progress_pct || 4)) : (st.status === 'done' ? 100 : 0);
      fillEl.style.width = `${Math.min(100, pct).toFixed(1)}%`;
    }

    const wi = st.whatif;
    const at = st.autotune;
    const ep = pickEpochObj(wi);
    const k1 = document.getElementById('ftrtKpiSpeed');
    const k1s = document.getElementById('ftrtKpiSpeedSub');
    const k2 = document.getElementById('ftrtKpiCommit');
    const k2s = document.getElementById('ftrtKpiCommitSub');
    const k3 = document.getElementById('ftrtKpiDivert');
    const k3s = document.getElementById('ftrtKpiDivertSub');
    const k4 = document.getElementById('ftrtKpiTune');
    const k4s = document.getElementById('ftrtKpiTuneSub');

    if (ep && wi && wi.aggregate) {
      if (k1) k1.textContent = `${Number(ep.fan_ftrt_x || wi.aggregate.aggregate_r5f_ftrt_x).toFixed(1)}× RT`;
      if (k1s) k1s.textContent = `${ep.n_rollouts}× 6-DOF (${Number(ep.total_sim_s).toFixed(0)}s sim in ${Number(ep.fan_wall_s).toFixed(2)}s · ${Number(ep.realtime_lead_ratio_x).toFixed(1)}× lead)`;
      const bNom = ep.branches.find(b => b.key === 'nominal_recovery') || ep.branches[0];
      const bExt = ep.branches.find(b => b.key === 'extended_blackout_plume') || bNom;
      const bDeg = ep.branches.find(b => b.key === 'degraded_radalt_shear');
      if (bNom && k2) {
        k2.textContent = `CEP95 ${Number(bNom.cep95_m).toFixed(2)} m · ${bNom.gate_verdict === 'COMMIT_TO_PAD' ? 'COMMIT' : 'DIVERT'}`;
        if (k2s) {
          const wRun = Number(wi.wind_gust_shear_mps || 0);
          const tRun = Number(wi.thrust_isp_disp_pct || 0);
          const dispSuffix = (wRun > 0.05 || tRun > 0.05) ? ` · W=${wRun.toFixed(0)}m/s, T/Isp=±${tRun.toFixed(0)}%` : '';
          k2s.textContent = `Nominal ${Number(bNom.cep50_m).toFixed(2)}m (${Number(bNom.mean_impact_speed_mps || 1.25).toFixed(2)} m/s) · Ext-BO ${Number(bExt.cep50_m).toFixed(2)}m${dispSuffix}`;
        }
      }
      if (bDeg && k3) {
        k3.textContent = `Miss ${Number(bDeg.cep50_m).toFixed(1)} m · ${bDeg.gate_verdict === 'DIVERT_OFFSHORE' ? 'DIVERT' : 'COMMIT'}`;
        if (k3s) {
          const navC = Number(bDeg.nav_cep50_m ?? bDeg.cep50_m).toFixed(2);
          k3s.textContent = `Late RadAlt: True 6-DOF ${Number(bDeg.cep50_m).toFixed(1)}m vs Nav ${navC}m`;
        }
      }
    }
    if (at) {
      const c = at.cvg_pi;
      const r = at.r5f_eskf;
      if (r && r.heldout_autotuned && r.heldout_untuned) {
        const uRmse = Number(r.heldout_untuned.pos_rmse_3d_m).toFixed(2);
        const aRmse = Number(r.heldout_autotuned.pos_rmse_3d_m).toFixed(2);
        if (k4) k4.textContent = `${uRmse} → ${aRmse} m`;
        if (k4s) {
          const cvgTxt = c ? `PL CVG -${Number(c.cost_reduction_pct).toFixed(1)}% (${Number(c.wall_s).toFixed(2)}s) · ` : '';
          k4s.textContent = `${cvgTxt}R5F GP-UCB (${Number(r.wall_s).toFixed(1)}s)`;
        }
      } else if (c) {
        if (k4) k4.textContent = `-${Number(c.cost_reduction_pct).toFixed(1)}% Cost`;
        if (k4s) k4s.textContent = `PL CVG ${Number(c.initial_metrics.rmse_all_dps).toFixed(1)} → ${Number(c.best_metrics.rmse_all_dps).toFixed(2)} dps (${Number(c.wall_s).toFixed(2)}s)`;
      }
    }
  }

  function renderFtrtPlots(force = false) {
    const acc = document.getElementById('accFtrtLab');
    if (!acc || !acc.open || !ftrtData || typeof Plotly === 'undefined') return;

    const sig = JSON.stringify([
      ftrtView,
      ftrtEnvBranchKey,
      ftrtPadClip,
      typeof themeMode !== 'undefined' ? themeMode : 'dark',
      document.getElementById('selWhatIfEpoch')?.value || '225',
      ftrtData.job_seq,
      ftrtData.status,
      Boolean(ftrtData.whatif),
      Boolean(ftrtData.autotune),
      Boolean(ftrtData.envelope?.ep2),
      Boolean(ftrtData.envelope?.ep3)
    ]);
    if (!force && sig === lastRenderedSig) return;
    lastRenderedSig = sig;

    const pal = C;
    const bCols = branchPalette();
    const baseFont = { family: 'Inter, -apple-system, sans-serif', size: 11.5, color: pal.ink };
    const cfgPlot = { responsive: true, displaylogo: false };

    const lTitle = document.getElementById('lblFtrtLeftTitle');
    const rTitle = document.getElementById('lblFtrtRightTitle');
    const lPill = document.getElementById('pillFtrtLeft');
    const rPill = document.getElementById('pillFtrtRight');

    if (ftrtView === 'envelope' && ftrtData.envelope && ftrtData.envelope.ep2) {
      const ep2 = ftrtData.envelope.ep2;
      const ep3 = ftrtData.envelope.ep3 || ep2;
      const isLight = typeof themeMode !== 'undefined' && themeMode === 'light';
      const zMinLog = Math.log10(0.24);
      const zMaxLog = Math.log10(210.0);

      const buildBoundary = grid => {
        const bx = [], by = [];
        const ny = grid.length, nx = (grid[0] || []).length;
        const isGo = (r, c) => (r >= 0 && r < ny && c >= 0 && c < nx) ? (Number(grid[r][c]) === 1) : null;
        for (let r = 0; r < ny; r++) {
          for (let c = 0; c < nx; c++) {
            const gCur = isGo(r, c);
            if (c + 1 < nx && gCur !== isGo(r, c + 1)) {
              bx.push(c + 0.5, c + 0.5, null);
              by.push(r - 0.5, r + 0.5, null);
            }
            if (r + 1 < ny && gCur !== isGo(r + 1, c)) {
              bx.push(c - 0.5, c + 0.5, null);
              by.push(r + 0.5, r + 0.5, null);
            }
          }
        }
        return { bx, by };
      };

      const renderOneEnv = (domId, envObj, refBoundary = null) => {
        const br = envObj.branches[ftrtEnvBranchKey] || envObj.branches.nominal_recovery;
        const xs = envObj.wind_grid_mps || [];
        const ys = envObj.thrust_isp_grid_pct || [];
        const xIdx = xs.map((_, i) => i);
        const yIdx = ys.map((_, i) => i);
        const zLog = br.effective_miss_m.map(row => row.map(v => Math.log10(Math.max(0.24, Number(v) || 0.24))));
        const hTexts = ys.map((ti, iy) => xs.map((w, ix) => {
          const go = Number(br.commit_grid[iy][ix]) === 1;
          const c95 = Number(br.cep95_m[iy][ix] || 0);
          const v95 = Number(br.p95_impact_speed_mps[iy][ix] || 0);
          return `<b>${br.label}</b> (t=${Number(envObj.t_epoch_s).toFixed(0)}s)<br>` +
            `Wind: ${w} m/s · Thrust/Isp: -${ti}%<br>` +
            `Pad CEP95: ${c95.toFixed(2)} m · Speed P95: ${v95.toFixed(2)} m/s<br>` +
            `<b>${go ? 'COMMIT_TO_PAD' : 'DIVERT_OFFSHORE'}</b> — Click tile to fly in 3D POV`;
        }));
        const annots = [];
        ys.forEach((_, iy) => xs.forEach((__, ix) => {
          const go = Number(br.commit_grid[iy][ix]) === 1;
          const c95 = Number(br.cep95_m[iy][ix] || 0);
          const v95 = Number(br.p95_impact_speed_mps[iy][ix] || 0);
          const eff = Number(br.effective_miss_m[iy][ix] || 0.24);
          const norm = (Math.log10(Math.max(0.24, eff)) - zMinLog) / (zMaxLog - zMinLog);
          const subTxt = (!go && v95 > 4.5 && c95 <= 25.0)
            ? `${v95 < 4.55 ? v95.toFixed(2) : v95.toFixed(1)}m/s`
            : ((!go && c95 <= 25.0) ? '1/4>25m' : `${c95 < 10 ? c95.toFixed(1) : Math.round(c95)}m`);
          annots.push({
            x: ix, y: iy, xref: 'x', yref: 'y', showarrow: false,
            text: `${go ? 'GO' : 'NO'}<br>${subTxt}`,
            font: { size: 9.5, color: norm >= 0.48 ? '#111316' : '#F4F6FA', weight: 700 }
          });
        }));
        const bnd = buildBoundary(br.commit_grid);
        const traces = [{
          type: 'heatmap',
          x: xIdx, y: yIdx, z: zLog, zmin: zMinLog, zmax: zMaxLog,
          colorscale: PARULA_7,
          text: hTexts,
          hovertemplate: '%{text}<extra></extra>',
          showscale: domId === 'plotFtrtRight',
          colorbar: {
            title: { text: 'Risk (m)', side: 'right', font: { size: 10, color: pal.ink } },
            tickvals: [0.3, 1, 3, 10, 25, 75, 200].map(v => Math.log10(v)),
            ticktext: ['0.3m', '1m', '3m', '10m', '25m', '75m', '200m'],
            tickfont: { size: 9.5, color: pal.ink },
            thickness: 12
          }
        }];
        if (refBoundary) {
          traces.push({
            type: 'scatter', mode: 'lines', x: refBoundary.bx, y: refBoundary.by,
            name: 'Epoch 2 Boundary (Ref)',
            line: { color: pal.blue, width: 2.0, dash: 'dot' },
            hoverinfo: 'skip'
          });
        }
        traces.push({
          type: 'scatter', mode: 'lines', x: bnd.bx, y: bnd.by,
          line: { color: isLight ? 'rgba(255,255,255,0.9)' : 'rgba(13,14,16,0.88)', width: 4.6 },
          showlegend: false, hoverinfo: 'skip'
        });
        traces.push({
          type: 'scatter', mode: 'lines', x: bnd.bx, y: bnd.by,
          name: '25m COMMIT Boundary',
          line: { color: isLight ? '#161B22' : '#FFFFFF', width: 2.4, dash: 'dash' },
          hoverinfo: 'skip'
        });
        Plotly.react(domId, traces, {
          paper_bgcolor: pal.paper,
          plot_bgcolor: pal.plot,
          font: baseFont,
          margin: { l: 52, r: domId === 'plotFtrtRight' ? 66 : 16, t: 36, b: 42 },
          annotations: annots,
          xaxis: { title: 'Wind Shear Scale (m/s)', tickmode: 'array', tickvals: xIdx, ticktext: xs.map(v => String(Math.round(v))), range: [-0.5, xs.length - 0.5] },
          yaxis: { title: 'Thrust/Isp Droop (%)', tickmode: 'array', tickvals: yIdx, ticktext: ys.map(v => `-${Math.round(v)}%`), range: [-0.5, ys.length - 0.5] },
          legend: { orientation: 'h', x: 0, y: 1.03, yanchor: 'bottom', font: { size: 9.5 } }
        }, cfgPlot);

        const el = document.getElementById(domId);
        const already = domId === 'plotFtrtLeft' ? ftrtClickBoundL : ftrtClickBoundR;
        if (el && typeof el.on === 'function' && !already) {
          if (domId === 'plotFtrtLeft') ftrtClickBoundL = true;
          else ftrtClickBoundR = true;
          el.on('plotly_click', ev => {
            if (ftrtView !== 'envelope' || !ev?.points?.length) return;
            const pt = ev.points[0];
            const curEnv = domId === 'plotFtrtLeft' ? ftrtData?.envelope?.ep2 : (ftrtData?.envelope?.ep3 || ftrtData?.envelope?.ep2);
            if (!curEnv) return;
            const ix = Math.round(Number(pt.x));
            const iy = Math.round(Number(pt.y));
            const curBr = curEnv.branches[ftrtEnvBranchKey] || curEnv.branches.nominal_recovery;
            if (!curBr || iy < 0 || iy >= curEnv.thrust_isp_grid_pct.length || ix < 0 || ix >= curEnv.wind_grid_mps.length) return;
            if (typeof window.applyEnvelopeCellToPov === 'function') {
              window.applyEnvelopeCellToPov({
                windMps: curEnv.wind_grid_mps[ix],
                thrustIspPct: curEnv.thrust_isp_grid_pct[iy],
                epochS: Number(curEnv.t_epoch_s),
                branchKey: ftrtEnvBranchKey,
                verdict: Number(curBr.commit_grid[iy][ix]) === 1 ? 'GO' : 'DIVERT',
                cep95M: Number(curBr.cep95_m[iy][ix] || 0)
              });
            }
          });
        }
        return bnd;
      };

      const br2 = ep2.branches[ftrtEnvBranchKey] || ep2.branches.nominal_recovery;
      const br3 = ep3.branches[ftrtEnvBranchKey] || ep3.branches.nominal_recovery;
      if (lTitle) lTitle.textContent = `Epoch 2 (8.2 km, T-54s) Parula COMMIT Envelope — Click Any Cell → 3D POV`;
      if (lPill) {
        lPill.textContent = `${br2.commit_cells}/${br2.total_cells} GO (${(Number(br2.commit_fraction) * 100).toFixed(1)}%)`;
        lPill.className = 'pill live';
      }
      if (rTitle) rTitle.textContent = ftrtData.envelope.ep3
        ? `Epoch 3 (2.3 km, T-27s) Hover-Slam COMMIT Envelope vs Epoch 2`
        : `Epoch 3 Sweep Pending — Showing Epoch 2 Reference`;
      if (rPill) {
        rPill.textContent = `${br3.commit_cells}/${br3.total_cells} GO (${(Number(br3.commit_fraction) * 100).toFixed(1)}%)`;
        rPill.className = 'pill mock';
      }
      const bnd2 = renderOneEnv('plotFtrtLeft', ep2, null);
      renderOneEnv('plotFtrtRight', ep3, ftrtData.envelope.ep3 ? bnd2 : null);
      return;
    }

    if (ftrtView === 'whatif' && ftrtData.whatif) {
      const wi = ftrtData.whatif;
      const ep = pickEpochObj(wi);
      if (!ep) return;
      const wRun = Number(wi.wind_gust_shear_mps || 0);
      const tRun = Number(wi.thrust_isp_disp_pct || 0);
      const envTag = (wRun > 0.05 || tRun > 0.05)
        ? ` [Wind ${wRun.toFixed(0)} m/s · Thrust/Isp ±${tRun.toFixed(0)}%]`
        : '';
      if (lTitle) lTitle.textContent = `Closed-Loop 6-DOF Vehicle Lateral Dispersion Fan — ${ep.title}${envTag}`;
      if (lPill) {
        lPill.textContent = wi.closed_loop_6dof !== false ? 'TRUE 6-DOF R5F PLANT' : 'OPEN-LOOP REPLAY';
        lPill.className = 'pill live';
      }
      if (rTitle) rTitle.textContent = 'LZ-1 Pad Physical Touchdown Dispersion (25 m Keep-In Bullseye)';
      const nCommit = ep.branches.filter(b => b.gate_verdict === 'COMMIT_TO_PAD').length;
      if (rPill) {
        rPill.textContent = `${nCommit}/${ep.branches.length} COMMIT_TO_PAD`;
        rPill.className = 'pill ' + (nCommit === ep.branches.length ? 'live' : 'mock');
      }

      const tracesL = [];
      ep.branches.forEach(br => {
        const col = bCols[br.key] || pal.blue;
        const f = br.fan || {};
        const ts = f.t_s || [];
        const p10 = f.horiz_p10_m || f.err3d_p10_m || [];
        const p50 = f.horiz_p50_m || f.err3d_p50_m || [];
        const p90 = f.horiz_p90_m || f.err3d_p90_m || [];
        if (ts.length > 1 && p90.length === ts.length) {
          tracesL.push({
            x: ts.concat([...ts].reverse()),
            y: p90.map(v => Math.max(v, 0.03)).concat([...p10].reverse().map(v => Math.max(v, 0.03))),
            fill: 'toself',
            fillcolor: hexToRgba(col, 0.16),
            line: { color: 'rgba(0,0,0,0)', width: 0 },
            hoverinfo: 'skip',
            showlegend: false
          });
          tracesL.push({
            x: ts,
            y: p50.map(v => Math.max(v, 0.03)),
            mode: 'lines',
            name: `${BRANCH_SHORT[br.key] || br.key} (CEP50 ${Number(br.cep50_m).toFixed(1)}m)`,
            line: { color: col, width: 2.2 }
          });
        }
      });
      if (ep.branches[0]?.fan?.t_s?.length) {
        const ts0 = ep.branches[0].fan.t_s;
        tracesL.push({
          x: [ts0[0], ts0[ts0.length - 1]],
          y: [25.0, 25.0],
          mode: 'lines',
          name: '25 m LZ-1 Pad Limit',
          line: { color: pal.green, width: 1.5, dash: 'dash' }
        });
      }

      Plotly.react('plotFtrtLeft', tracesL, {
        paper_bgcolor: pal.paper,
        plot_bgcolor: pal.plot,
        font: baseFont,
        margin: { l: 54, r: 16, t: 48, b: 40 },
        xaxis: { title: 'Mission Time t (s)', gridcolor: pal.grid, zerolinecolor: pal.zero },
        yaxis: {
          title: '6-DOF Lateral Dispersion (m, log)',
          type: 'log',
          gridcolor: pal.grid,
          zerolinecolor: pal.zero
        },
        legend: { orientation: 'h', x: 0, y: 1.04, yanchor: 'bottom', font: { size: 10 } }
      }, cfgPlot);

      // Right plot: LZ-1 Pad Bullseye Touchdown Scatter
      const theta = Array.from({ length: 73 }, (_, i) => (i * 5 * Math.PI) / 180.0);
      const tracesR = [
        {
          x: theta.map(a => 25.0 * Math.cos(a)),
          y: theta.map(a => 25.0 * Math.sin(a)),
          mode: 'lines',
          fill: 'toself',
          fillcolor: hexToRgba(pal.green, 0.09),
          line: { color: pal.green, width: 2.0, dash: 'dash' },
          name: 'LZ-1 Pad (25 m)',
          hoverinfo: 'skip'
        }
      ];
      if (ftrtPadClip) {
        tracesR.push({
          x: theta.map(a => 112.0 * Math.cos(a)),
          y: theta.map(a => 112.0 * Math.sin(a)),
          mode: 'lines',
          line: { color: pal.zero, width: 1.1, dash: 'dot' },
          name: '112 m Pinned Ring',
          showlegend: false,
          hoverinfo: 'skip'
        });
      }

      const clipR = 112.0;
      const byBranch = {};
      (ep.touchdown_scatter || []).forEach(pt => {
        if (!byBranch[pt.branch]) byBranch[pt.branch] = [];
        byBranch[pt.branch].push(pt);
      });
      Object.keys(BRANCH_SHORT).forEach(bKey => {
        const pts = byBranch[bKey];
        if (!pts || !pts.length) return;
        const col = bCols[bKey] || pal.blue;
        const xs = [];
        const ys = [];
        const syms = [];
        const texts = [];
        pts.forEach(p => {
          const de = Number(p.east_err_m || 0);
          const dn = Number(p.north_err_m || 0);
          const r = Math.hypot(de, dn);
          if (ftrtPadClip && r > clipR) {
            const sc = clipR / r;
            xs.push(de * sc);
            ys.push(dn * sc);
            syms.push('triangle-up-open');
          } else {
            xs.push(de);
            ys.push(dn);
            syms.push('circle');
          }
          const vImp = p.impact_speed_mps != null ? ` · v_imp=${Number(p.impact_speed_mps).toFixed(2)} m/s` : '';
          const navH = p.nav_horiz_err_m != null ? ` · nav_err=${Number(p.nav_horiz_err_m).toFixed(2)} m` : '';
          const wInfo = (p.wind_mps != null && Number(p.wind_mps) > 0.05) ? `<br>Wind Shear: ${Number(p.wind_mps).toFixed(1)} m/s` : '';
          const tInfo = (p.thrust_delta_pct != null && (Math.abs(Number(p.thrust_delta_pct)) > 0.05 || Math.abs(Number(p.isp_delta_pct || 0)) > 0.05))
            ? `${wInfo ? ' · ' : '<br>'}Thrust ${Number(p.thrust_delta_pct) >= 0 ? '+' : ''}${Number(p.thrust_delta_pct).toFixed(1)}% / Isp ${Number(p.isp_delta_pct || 0) >= 0 ? '+' : ''}${Number(p.isp_delta_pct || 0).toFixed(1)}%`
            : '';
          const fuelTag = p.prop_depleted ? ' · <b>[PROP DEPLETED]</b>' : '';
          texts.push(
            `${BRANCH_SHORT[bKey]} (seed ${p.seed})${fuelTag}<br>` +
            `True 6-DOF Miss: ${r.toFixed(2)} m (E ${de.toFixed(1)} m, N ${dn.toFixed(1)} m)` +
            `${vImp}${navH}${wInfo}${tInfo}`
          );
        });
        tracesR.push({
          x: xs,
          y: ys,
          mode: 'markers',
          name: BRANCH_SHORT[bKey],
          text: texts,
          hovertemplate: '%{text}<extra></extra>',
          marker: {
            color: col,
            size: 9.5,
            symbol: syms,
            line: { color: pal.ink, width: 1.0 }
          }
        });
      });

      const axisRange = ftrtPadClip ? [-124, 124] : undefined;
      Plotly.react('plotFtrtRight', tracesR, {
        paper_bgcolor: pal.paper,
        plot_bgcolor: pal.plot,
        font: baseFont,
        margin: { l: 54, r: 16, t: 48, b: 40 },
        xaxis: {
          title: 'East Pad Offset (m)',
          range: axisRange,
          gridcolor: pal.grid,
          zerolinecolor: pal.zero
        },
        yaxis: {
          title: 'North Pad Offset (m)',
          range: axisRange,
          scaleanchor: 'x',
          scaleratio: 1,
          gridcolor: pal.grid,
          zerolinecolor: pal.zero
        },
        legend: { orientation: 'h', x: 0, y: 1.04, yanchor: 'bottom', font: { size: 10 } }
      }, cfgPlot);
      return;
    }

    // Autotune View
    const at = ftrtData.autotune;
    if (!at) return;
    const cvg = at.cvg_pi;
    const r5f = at.r5f_eskf;
    if (lTitle) lTitle.textContent = 'Live Silicon Autotuner Convergence (Rank-μ CMA-ES & Matérn-5/2 GP-UCB)';
    if (lPill) {
      lPill.textContent = at.cached_receipt ? 'SAVED SILICON RECEIPT' : 'LIVE SILICON RUN';
      lPill.className = 'pill live';
    }

    const tracesConv = [];
    if (cvg && Array.isArray(cvg.history)) {
      tracesConv.push({
        x: cvg.history.map(h => h.eval_idx),
        y: cvg.history.map(h => h.best_so_far),
        mode: 'lines+markers',
        name: `PL CVG CMA-ES (${Number(cvg.best_cost).toFixed(1)})`,
        marker: { size: 5, color: pal.blue },
        line: { color: pal.blue, width: 2.2 }
      });
    }
    if (r5f && Array.isArray(r5f.history)) {
      tracesConv.push({
        x: r5f.history.map(h => h.eval_idx),
        y: r5f.history.map(h => h.best_so_far),
        yaxis: cvg ? 'y2' : 'y',
        mode: 'lines+markers',
        name: `R5F ESKF GP-UCB (${Number(r5f.best_cost).toFixed(2)})`,
        marker: { size: 6, color: pal.green },
        line: { color: pal.green, width: 2.2 }
      });
    }
    const layoutConv = {
      paper_bgcolor: pal.paper,
      plot_bgcolor: pal.plot,
      font: baseFont,
      margin: { l: 54, r: cvg && r5f ? 54 : 16, t: 12, b: 42 },
      xaxis: { title: 'Hardware Evaluation #', gridcolor: pal.grid, zerolinecolor: pal.zero },
      yaxis: {
        title: cvg ? 'PL CVG Cost' : 'R5F ESKF Cost',
        gridcolor: pal.grid,
        zerolinecolor: pal.zero
      },
      legend: { orientation: 'h', x: 0, y: 1.15, font: { size: 10.5 } }
    };
    if (cvg && r5f) {
      layoutConv.yaxis2 = {
        title: 'R5F ESKF Cost',
        overlaying: 'y',
        side: 'right',
        showgrid: false
      };
    }
    Plotly.react('plotFtrtLeft', tracesConv, layoutConv, cfgPlot);

    // Right plot in Autotune View: Held-Out Blackout Error (if r5f present) else PL CVG Step/Chirp
    if (r5f && r5f.heldout_autotuned?.traces && ftrtData.job !== 'autotune_cvg') {
      if (rTitle) rTitle.textContent = 'Held-Out 3-Seed Booster Terminal Blackout Validation (R5F C99)';
      if (rPill) {
        rPill.textContent = `RMSE ${Number(r5f.heldout_untuned.pos_rmse_3d_m).toFixed(2)} → ${Number(r5f.heldout_autotuned.pos_rmse_3d_m).toFixed(2)} m`;
        rPill.className = 'pill live';
      }
      const tu = r5f.heldout_untuned.traces;
      const th = r5f.heldout_hand_preset?.traces;
      const ta = r5f.heldout_autotuned.traces;
      const trVal = [
        { x: tu.t_s, y: tu.err_3d_m, mode: 'lines', name: 'Untuned Prior', line: { color: pal.coral, width: 2.0, dash: 'dot' } }
      ];
      if (th) {
        trVal.push({ x: th.t_s, y: th.err_3d_m, mode: 'lines', name: 'Hand Preset', line: { color: pal.amber, width: 1.9, dash: 'dash' } });
      }
      trVal.push({ x: ta.t_s, y: ta.err_3d_m, mode: 'lines', name: 'GP-UCB Autotuned', line: { color: pal.green, width: 2.5 } });
      Plotly.react('plotFtrtRight', trVal, {
        paper_bgcolor: pal.paper,
        plot_bgcolor: pal.plot,
        font: baseFont,
        margin: { l: 54, r: 16, t: 12, b: 42 },
        xaxis: { title: 'Flight Time t (s) [Blackout 240–256 s]', gridcolor: pal.grid, zerolinecolor: pal.zero },
        yaxis: { title: '3-Seed RMS 3D Error (m)', gridcolor: pal.grid, zerolinecolor: pal.zero },
        legend: { orientation: 'h', x: 0, y: 1.15, font: { size: 10.5 } }
      }, cfgPlot);
    } else if (cvg && cvg.autotuned_trace_eval?.traces) {
      if (rTitle) rTitle.textContent = '125 kHz PL CVG Step + Multi-Tone Chirp Tracking (X-Axis)';
      if (rPill) {
        rPill.textContent = `RMSE ${Number(cvg.initial_metrics.rmse_all_dps).toFixed(2)} → ${Number(cvg.best_metrics.rmse_all_dps).toFixed(2)} dps`;
        rPill.className = 'pill live';
      }
      const uT = cvg.untuned_trace_eval.traces;
      const aT = cvg.autotuned_trace_eval.traces;
      Plotly.react('plotFtrtRight', [
        { x: aT.t_s, y: aT.w_true_x_dps, mode: 'lines', name: 'Commanded Rate', line: { color: pal.muted, width: 1.6, dash: 'dash' } },
        { x: uT.t_s, y: uT.w_meas_x_dps, mode: 'lines', name: 'Untuned PL PI', line: { color: pal.coral, width: 1.7 } },
        { x: aT.t_s, y: aT.w_meas_x_dps, mode: 'lines', name: 'CMA-ES Autotuned PL', line: { color: pal.green, width: 2.2 } }
      ], {
        paper_bgcolor: pal.paper,
        plot_bgcolor: pal.plot,
        font: baseFont,
        margin: { l: 54, r: 16, t: 12, b: 42 },
        xaxis: { title: 'Stimulus Time (s)', gridcolor: pal.grid, zerolinecolor: pal.zero },
        yaxis: { title: 'Rate ωx (deg/s)', gridcolor: pal.grid, zerolinecolor: pal.zero },
        legend: { orientation: 'h', x: 0, y: 1.15, font: { size: 10.5 } }
      }, cfgPlot);
    }
  }

  async function fetchFtrtStatus(forceRender = false) {
    try {
      const r = await fetch('/api/ftrt_status');
      if (!r.ok) return;
      const d = await r.json();
      ftrtData = d;
      updateFtrtBannerAndKpis(d);
      renderFtrtPlots(forceRender);
      if (typeof window.renderPovEnvBridgeMatrix === 'function') window.renderPovEnvBridgeMatrix();
      if (d.status === 'running' || d.active) {
        if (!ftrtPollTimer) {
          ftrtPollTimer = setInterval(() => fetchFtrtStatus(false), 380);
        }
      } else if (ftrtPollTimer) {
        clearInterval(ftrtPollTimer);
        ftrtPollTimer = null;
        renderFtrtPlots(true);
      }
    } catch (e) {}
  }

  async function triggerFtrtAction(payload, targetView) {
    const acc = document.getElementById('accFtrtLab');
    if (acc && !acc.open) acc.open = true;
    ftrtView = targetView;
    syncViewButtons();
    setButtonsDisabled(true);
    const msgEl = document.getElementById('ftrtMsgText');
    if (msgEl) msgEl.textContent = 'Submitting hardware job to ZUBoard 1CG...';
    try {
      const r = await fetch('/api/ftrt_action', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
      const res = await r.json();
      if (res) updateFtrtBannerAndKpis({ ...(ftrtData || {}), ...res });
      if (!ftrtPollTimer) {
        ftrtPollTimer = setInterval(() => fetchFtrtStatus(false), 350);
      }
    } catch (e) {
      setButtonsDisabled(false);
      if (msgEl) msgEl.textContent = 'Network error starting FTRT job.';
    }
  }

  const accEl = document.getElementById('accFtrtLab');
  if (accEl) {
    accEl.addEventListener('toggle', () => {
      if (accEl.open) {
        syncViewButtons();
        fetchFtrtStatus(true);
        setTimeout(() => {
          try { Plotly.Plots.resize('plotFtrtLeft'); } catch (e) {}
          try { Plotly.Plots.resize('plotFtrtRight'); } catch (e) {}
        }, 70);
      }
    });
  }

  document.getElementById('btnFtrtViewWhatIf')?.addEventListener('click', () => {
    ftrtView = 'whatif';
    syncViewButtons();
    renderFtrtPlots(true);
  });
  document.getElementById('btnFtrtViewEnvelope')?.addEventListener('click', () => {
    ftrtView = 'envelope';
    syncViewButtons();
    renderFtrtPlots(true);
  });
  document.getElementById('btnFtrtEnvBranch')?.addEventListener('click', () => {
    ftrtEnvBranchKey = ftrtEnvBranchKey === 'nominal_recovery' ? 'extended_blackout_plume' : 'nominal_recovery';
    syncViewButtons();
    renderFtrtPlots(true);
  });
  document.getElementById('btnFtrtViewAutotune')?.addEventListener('click', () => {
    ftrtView = 'autotune';
    syncViewButtons();
    renderFtrtPlots(true);
  });
  document.getElementById('btnFtrtPadZoom')?.addEventListener('click', () => {
    ftrtPadClip = !ftrtPadClip;
    syncViewButtons();
    renderFtrtPlots(true);
  });
  document.getElementById('selWhatIfEpoch')?.addEventListener('change', () => {
    if (ftrtData) updateFtrtBannerAndKpis(ftrtData);
    renderFtrtPlots(true);
  });

  function buildWhatIfPayload() {
    const ep = document.getElementById('selWhatIfEpoch')?.value || '225';
    const { windMps, thrustIspPct } = readWhatIfDispKnobs();
    return {
      action: 'whatif_6dof_fan',
      epoch: ep,
      seeds_per_branch: 4,
      closed_loop_6dof: true,
      wind_gust_shear_mps: windMps,
      thrust_isp_disp_pct: thrustIspPct
    };
  }

  document.getElementById('rngWhatIfWind')?.addEventListener('input', syncWhatIfKnobLabels);
  document.getElementById('rngWhatIfThrustIsp')?.addEventListener('input', syncWhatIfKnobLabels);
  document.getElementById('btnResetWhatIfDisp')?.addEventListener('click', () => {
    const wEl = document.getElementById('rngWhatIfWind');
    const tEl = document.getElementById('rngWhatIfThrustIsp');
    if (wEl) wEl.value = '0';
    if (tEl) tEl.value = '0';
    syncWhatIfKnobLabels();
  });
  document.getElementById('btnPresetSquallWhatIf')?.addEventListener('click', () => {
    const wEl = document.getElementById('rngWhatIfWind');
    const tEl = document.getElementById('rngWhatIfThrustIsp');
    if (wEl) wEl.value = '24';
    if (tEl) tEl.value = '8';
    syncWhatIfKnobLabels();
    triggerFtrtAction(buildWhatIfPayload(), 'whatif');
  });
  document.getElementById('btnPushDispToPov')?.addEventListener('click', async () => {
    const { windMps, thrustIspPct } = readWhatIfDispKnobs();
    const dThr = -Math.round(thrustIspPct);
    const pw = document.getElementById('rngPovWind');
    const pt = document.getElementById('rngPovThrust');
    if (pw) pw.value = String(Math.round(windMps));
    if (pt) pt.value = String(dThr);
    if (typeof syncPovPertLabels === 'function') syncPovPertLabels(windMps, dThr);
    try {
      await fetch('/api/config', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          scenario: 'booster_rtls',
          gnc_closed_loop: true,
          gnc_wind_mps: windMps,
          gnc_thrust_pct: dThr,
          gnc_isp_pct: dThr,
          paused: false
        })
      });
      await fetch('/api/config', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ action: 'seek', target_t_s: 245.0 })
      });
    } catch (e) {}
  });

  document.getElementById('btnRunCvgAutotune')?.addEventListener('click', () => {
    triggerFtrtAction({ action: 'autotune_cvg', cvg_evals: 42 }, 'autotune');
  });
  document.getElementById('btnRunEskfAutotune')?.addEventListener('click', () => {
    triggerFtrtAction({ action: 'autotune_eskf', r5f_evals: 15 }, 'autotune');
  });
  document.getElementById('btnRunWhatIfFan')?.addEventListener('click', () => {
    triggerFtrtAction(buildWhatIfPayload(), 'whatif');
  });
  document.getElementById('btnFtrtAutotuneQuick')?.addEventListener('click', () => {
    triggerFtrtAction({ action: 'autotune_cvg', cvg_evals: 42 }, 'autotune');
  });
  document.getElementById('btnFtrtWhatIfQuick')?.addEventListener('click', () => {
    triggerFtrtAction(buildWhatIfPayload(), 'whatif');
  });

  window.onFtrtThemeOrState = function onFtrtThemeOrState(st) {
    if (st && st.ftrt_job && (st.ftrt_job.active || (ftrtData && st.ftrt_job.job_seq !== ftrtData.job_seq))) {
      if (!ftrtPollTimer) fetchFtrtStatus(false);
    }
    if (accEl && accEl.open && ftrtData) {
      renderFtrtPlots(false);
    }
  };

  syncViewButtons();
  syncWhatIfKnobLabels();
  fetchFtrtStatus(false);
})();
