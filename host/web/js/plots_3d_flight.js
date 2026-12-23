// IMU HOOTL — 3D Chase/Seeker POV, Flight-Test Corridors, 3D Flex/FDI & Workspace Tabs
function _mulR3(R, v) {
  return [
    R[0][0] * v[0] + R[0][1] * v[1] + R[0][2] * v[2],
    R[1][0] * v[0] + R[1][1] * v[1] + R[1][2] * v[2],
    R[2][0] * v[0] + R[2][1] * v[1] + R[2][2] * v[2]
  ];
}

function buildCovTube3d(trk, scaleXY, scaleZ, zLift, maxRadXY, maxRadZ, minRadXY, minRadZ) {
  const n = trk.length;
  if (n < 2) return { x: [], y: [], z: [], color: 'rgba(46,196,146,0.65)', sigNow: 0 };
  const tail = trk.slice(Math.max(0, n - 96));
  const step = Math.max(1, Math.floor(tail.length / 16));
  const stations = [];
  for (let i = 0; i < tail.length; i += step) stations.push(tail[i]);
  if (stations[stations.length - 1] !== tail[tail.length - 1]) stations.push(tail[tail.length - 1]);

  const tx = [], ty = [], tz = [];
  const nSeg = 10;
  const rings = [];
  for (const p of stations) {
    const px = Number(p.ex ?? 0), py = Number(p.ey ?? 0), pz = Number(p.ez ?? 0) + zLift;
    const sH = Number(p.sig3_h_m ?? 2.0);
    const sV = Number(p.sig3_v_m ?? sH);
    const rXY = Math.max(minRadXY, Math.min(maxRadXY, sH / scaleXY));
    const rZ = Math.max(minRadZ, Math.min(maxRadZ, sV / scaleZ));
    const ring = [];
    for (let k = 0; k <= nSeg; k++) {
      const th = (2 * Math.PI * k) / nSeg;
      const rx = px + rXY * Math.cos(th);
      const ry = py + rXY * Math.sin(th);
      tx.push(rx); ty.push(ry); tz.push(pz);
      if (k < nSeg) ring.push([rx, ry, pz]);
    }
    tx.push(null); ty.push(null); tz.push(null);
    rings.push({ px, py, pz, rXY, rZ, ring });
  }
  // Longitudinal wireframe ribs connecting consecutive covariance rings (4 cardinal azimuths + top/bottom)
  for (const ribIdx of [0, 2, 5, 7]) {
    for (const st of rings) {
      const pt = st.ring[ribIdx % nSeg];
      tx.push(pt[0]); ty.push(pt[1]); tz.push(pt[2]);
    }
    tx.push(null); ty.push(null); tz.push(null);
  }
  for (const zSign of [1, -1]) {
    for (const st of rings) {
      tx.push(st.px); ty.push(st.py); tz.push(st.pz + zSign * st.rZ);
    }
    tx.push(null); ty.push(null); tz.push(null);
  }
  // 3D breathing ellipsoid wireframe (XZ & YZ meridians) around the live vehicle estimate
  const last = rings[rings.length - 1];
  for (let k = 0; k <= 16; k++) {
    const th = (2 * Math.PI * k) / 16;
    tx.push(last.px + last.rXY * Math.cos(th));
    ty.push(last.py);
    tz.push(last.pz + last.rZ * Math.sin(th));
  }
  tx.push(null); ty.push(null); tz.push(null);
  for (let k = 0; k <= 16; k++) {
    const th = (2 * Math.PI * k) / 16;
    tx.push(last.px);
    ty.push(last.py + last.rXY * Math.cos(th));
    tz.push(last.pz + last.rZ * Math.sin(th));
  }
  tx.push(null); ty.push(null); tz.push(null);

  const sigNow = Number(stations[stations.length - 1].sig3_h_m ?? 2.0);
  const color = sigNow > 80.0
    ? 'rgba(240,106,80,0.74)'
    : (sigNow > 15.0 ? 'rgba(232,179,57,0.72)' : 'rgba(46,196,146,0.68)');
  return { x: tx, y: ty, z: tz, color, sigNow };
}

function buildVehicleRig3d(sc, cx, cy, cz, R, Lxy, Lz, thrPct) {
  const segs = [];
  const addSeg = (a, b) => {
    const wa = _mulR3(R, a);
    const wb = _mulR3(R, b);
    segs.push([cx + wa[0] * Lxy, cy + wa[1] * Lxy, cz + wa[2] * Lz]);
    segs.push([cx + wb[0] * Lxy, cy + wb[1] * Lxy, cz + wb[2] * Lz]);
    segs.push([null, null, null]);
  };
  if (sc === 'booster_rtls') {
    // Tall Falcon-9 first stage along body +Z, 4 landing legs at -Z, 4 grid-fins near +Z
    addSeg([0, 0, -1.1], [0, 0, 1.3]);
    for (let i = 0; i < 4; i++) {
      const a = (i * Math.PI) / 2;
      const ca = Math.cos(a), sa = Math.sin(a);
      addSeg([0, 0, -0.95], [0.55 * ca, 0.55 * sa, -1.35]);
      addSeg([0.12 * ca, 0.12 * sa, 1.05], [0.52 * ca, 0.52 * sa, 1.05]);
    }
  } else if (sc === 'lunar_lander') {
    // Descent stage octagon + 4 wide landing struts
    for (let i = 0; i < 4; i++) {
      const a = (i * Math.PI) / 2 + Math.PI / 4;
      const ca = Math.cos(a), sa = Math.sin(a);
      addSeg([0, 0, 0.45], [0.55 * ca, 0.55 * sa, 0.1]);
      addSeg([0.55 * ca, 0.55 * sa, 0.1], [0.85 * ca, 0.85 * sa, -0.75]);
    }
    addSeg([-0.42, -0.42, 0.15], [0.42, -0.42, 0.15]);
    addSeg([0.42, -0.42, 0.15], [0.42, 0.42, 0.15]);
    addSeg([0.42, 0.42, 0.15], [-0.42, 0.42, 0.15]);
    addSeg([-0.42, 0.42, 0.15], [-0.42, -0.42, 0.15]);
  } else if (sc === 'mars_moi_fleet') {
    // Deep-space Mars Orbiter bus + wide solar arrays (±Y) + HGA dish (+Z) + MOI engine bell (-X)
    addSeg([-0.45, -0.35, -0.32], [0.45, -0.35, -0.32]);
    addSeg([0.45, -0.35, -0.32], [0.45, 0.35, -0.32]);
    addSeg([0.45, 0.35, -0.32], [-0.45, 0.35, -0.32]);
    addSeg([-0.45, 0.35, -0.32], [-0.45, -0.35, -0.32]);
    addSeg([-0.45, -0.35, 0.32], [0.45, -0.35, 0.32]);
    addSeg([0.45, -0.35, 0.32], [0.45, 0.35, 0.32]);
    addSeg([0.45, 0.35, 0.32], [-0.45, 0.35, 0.32]);
    addSeg([-0.45, 0.35, 0.32], [-0.45, -0.35, 0.32]);
    // Dual wide solar wings along ±Y
    addSeg([-0.24, 0.35, 0], [-0.24, 1.55, 0]);
    addSeg([0.24, 0.35, 0], [0.24, 1.55, 0]);
    addSeg([-0.24, 1.55, 0], [0.24, 1.55, 0]);
    addSeg([-0.24, -0.35, 0], [-0.24, -1.55, 0]);
    addSeg([0.24, -0.35, 0], [0.24, -1.55, 0]);
    addSeg([-0.24, -1.55, 0], [0.24, -1.55, 0]);
    // High-gain antenna mast (+Z) & main engine bell (-X)
    addSeg([0, 0, 0.32], [0, 0, 0.72]);
    addSeg([-0.28, 0, 0.72], [0.28, 0, 0.72]);
    addSeg([0, -0.28, 0.72], [0, 0.28, 0.72]);
    addSeg([-0.45, 0, 0], [-0.76, 0.18, 0]);
    addSeg([-0.45, 0, 0], [-0.76, -0.18, 0]);
  } else if (sc === 'hypersonic_hgv') {
    // Sharp lifting-body delta wedge along body +X
    addSeg([1.4, 0, 0], [-0.9, -0.85, -0.05]);
    addSeg([1.4, 0, 0], [-0.9, 0.85, -0.05]);
    addSeg([-0.9, -0.85, -0.05], [-0.9, 0.85, -0.05]);
    addSeg([1.4, 0, 0], [-0.85, 0, 0.32]);
    addSeg([-0.85, 0, 0.32], [-0.9, -0.85, -0.05]);
    addSeg([-0.85, 0, 0.32], [-0.9, 0.85, -0.05]);
  } else if (sc === 't38' || sc === 'bqm' || sc === 'flight737' || sc === 'wingsuit') {
    // Swept aircraft / wingsuit silhouette along body +X
    addSeg([1.3, 0, 0], [-1.1, 0, 0]);
    addSeg([0.25, 0, 0], [-0.45, -1.15, -0.05]);
    addSeg([0.25, 0, 0], [-0.45, 1.15, -0.05]);
    addSeg([-0.85, 0, 0], [-1.1, -0.45, 0]);
    addSeg([-0.85, 0, 0], [-1.1, 0.45, 0]);
    addSeg([-0.8, 0, 0], [-1.1, 0, 0.52]);
  } else {
    // Ground vehicle / submarine / rover arrow along body +X
    addSeg([1.1, 0, 0], [-0.9, 0, 0]);
    addSeg([1.1, 0, 0], [0.45, -0.48, 0]);
    addSeg([1.1, 0, 0], [0.45, 0.48, 0]);
    addSeg([-0.9, -0.42, 0], [-0.9, 0.42, 0]);
    addSeg([0, 0, 0], [0, 0, 0.42]);
  }
  const rx = segs.map(p => p[0]), ry = segs.map(p => p[1]), rz = segs.map(p => p[2]);
  // Engine plume segments (when throttle active on booster / lunar lander / Mars MOI orbiter)
  const px = [], py = [], pz = [];
  if ((sc === 'booster_rtls' || sc === 'lunar_lander') && thrPct > 5.0) {
    const pLen = 0.65 + 1.45 * Math.min(1.0, thrPct / 100.0);
    const z0 = (sc === 'booster_rtls') ? -1.15 : -0.45;
    for (const off of [[0, 0], [0.14, 0], [-0.14, 0], [0, 0.14], [0, -0.14]]) {
      const w0 = _mulR3(R, [off[0] * 0.5, off[1] * 0.5, z0]);
      const w1 = _mulR3(R, [off[0] * 1.4, off[1] * 1.4, z0 - pLen]);
      px.push(cx + w0[0] * Lxy, cx + w1[0] * Lxy, null);
      py.push(cy + w0[1] * Lxy, cy + w1[1] * Lxy, null);
      pz.push(cz + w0[2] * Lz, cz + w1[2] * Lz, null);
    }
  } else if (sc === 'mars_moi_fleet' && thrPct > 5.0) {
    const pLen = 0.85 + 1.45 * Math.min(1.0, thrPct / 100.0);
    for (const off of [[0, 0], [0.16, 0], [-0.16, 0], [0, 0.16], [0, -0.16]]) {
      const w0 = _mulR3(R, [-0.75, off[0] * 0.45, off[1] * 0.45]);
      const w1 = _mulR3(R, [-0.75 - pLen, off[0] * 1.35, off[1] * 1.35]);
      px.push(cx + w0[0] * Lxy, cx + w1[0] * Lxy, null);
      py.push(cy + w0[1] * Lxy, cy + w1[1] * Lxy, null);
      pz.push(cz + w0[2] * Lz, cz + w1[2] * Lz, null);
    }
  }
  return { rx, ry, rz, px, py, pz };
}

function _makeCam3d(eye, target, upHint, fovScale = 1.65) {
  const f = [target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]];
  const fL = Math.hypot(f[0], f[1], f[2]) || 1e-6;
  f[0] /= fL; f[1] /= fL; f[2] /= fL;
  let r = [
    f[1] * upHint[2] - f[2] * upHint[1],
    f[2] * upHint[0] - f[0] * upHint[2],
    f[0] * upHint[1] - f[1] * upHint[0]
  ];
  let rL = Math.hypot(r[0], r[1], r[2]);
  if (rL < 1e-4) {
    r = [1, 0, 0];
    rL = 1.0;
  }
  r[0] /= rL; r[1] /= rL; r[2] /= rL;
  const u = [
    r[1] * f[2] - r[2] * f[1],
    r[2] * f[0] - r[0] * f[2],
    r[0] * f[1] - r[1] * f[0]
  ];
  return { eye, f, r, u, fov: fovScale, near: 0.08 };
}

function _projectPolyline3d(xs, ys, zs, cx, cy, cz, halfXY, halfZ, cam) {
  const outX = [], outY = [];
  const near = cam.near;
  const fov = cam.fov;
  const toCam = (wx, wy, wz) => {
    const dx = (wx - cx) / halfXY - cam.eye[0];
    const dy = (wy - cy) / halfXY - cam.eye[1];
    const dz = (wz - cz) / halfZ - cam.eye[2];
    return [
      dx * cam.r[0] + dy * cam.r[1] + dz * cam.r[2],
      dx * cam.u[0] + dy * cam.u[1] + dz * cam.u[2],
      dx * cam.f[0] + dy * cam.f[1] + dz * cam.f[2]
    ];
  };
  let prev = null;
  for (let i = 0; i < xs.length; i++) {
    const wx = xs[i], wy = ys[i], wz = zs[i];
    if (wx === null || wy === null || wz === null || !Number.isFinite(wx) || !Number.isFinite(wy) || !Number.isFinite(wz)) {
      if (outX.length && outX[outX.length - 1] !== null) { outX.push(null); outY.push(null); }
      prev = null;
      continue;
    }
    const cur = toCam(wx, wy, wz);
    if (prev !== null) {
      let a = prev, b = cur;
      if (a[2] >= near || b[2] >= near) {
        if (a[2] < near) {
          const t = (near - a[2]) / Math.max(b[2] - a[2], 1e-6);
          a = [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), near];
        } else if (b[2] < near) {
          const t = (near - b[2]) / Math.max(a[2] - b[2], 1e-6);
          b = [b[0] + t * (a[0] - b[0]), b[1] + t * (a[1] - b[1]), near];
        }
        const ax = (fov * a[0]) / a[2], ay = (fov * a[1]) / a[2];
        const bx = (fov * b[0]) / b[2], by = (fov * b[1]) / b[2];
        if (Math.abs(ax) < 8 && Math.abs(ay) < 8 && Math.abs(bx) < 8 && Math.abs(by) < 8) {
          if (outX.length && outX[outX.length - 1] !== null && Math.hypot(outX[outX.length - 1] - ax, outY[outY.length - 1] - ay) < 1e-4) {
            outX.push(bx); outY.push(by);
          } else {
            if (outX.length && outX[outX.length - 1] !== null) { outX.push(null); outY.push(null); }
            outX.push(ax, bx); outY.push(ay, by);
          }
        }
      }
    }
    prev = cur;
  }
  return { x: outX, y: outY };
}

function renderPov3d(d, trk, showBaseline, activeTrackLbl, baselineLbl, rgen, mapUiRev, plotCfg) {
  const sc = d.cfg.scenario;
  const u = d.plan.unit || 'km';
  const zUnit = d.plan.z_unit || (sc === 'walk' ? 'm' : 'm MSL');
  const isCockpit = (povMode === 'pov_cockpit');
  const lblPovEl = document.getElementById('lblPovTitle');
  if (lblPovEl) {
    lblPovEl.textContent = isCockpit ? '1st-Person Seeker / Cockpit POV' : 'Live 3D Chase-Cam POV';
  }
  const pov = d.pov_state || {};
  const hasCur = trk.length > 0;
  const cur = hasCur ? trk[trk.length - 1] : { tx: 0, ty: 0, tz: 0, ex: 0, ey: 0, ez: 0, gx: 0, gy: 0, gz: 0 };
  const cx = Number(cur.tx ?? 0), cy = Number(cur.ty ?? 0), cz = Number(cur.tz ?? 0);
  const Rtrue = pov.R_true || [[1,0,0],[0,1,0],[0,0,1]];
  const Rghost = pov.R_ghost || Rtrue;
  const aglM = Number(pov.agl_m ?? 0);
  const thrPct = Number(pov.throttle_pct ?? 0);
  const isKmZ = (zUnit === 'km' || zUnit === 'km MSL' || zUnit === 'km MCI');

  // Local scenario-adaptive 3D camera window centered on the live vehicle (tightens on terminal landing!)
  let halfXY = 1.6;
  let halfZ = isKmZ ? 1.2 : 450.0;
  if (sc === 'walk') { halfXY = 16.0; halfZ = 8.0; }
  else if (sc === 'monaco_gp') { halfXY = 260.0; halfZ = 140.0; }
  else if (sc === 'auto' || sc === 'stelvio' || sc === 'pikes_peak' || sc === 'sf_ggb') { halfXY = 0.85; halfZ = 280.0; }
  else if (sc === 'wingsuit') { halfXY = 0.75; halfZ = 420.0; }
  else if (sc === 'submarine') { halfXY = 2.0; halfZ = 180.0; }
  else if (sc === 't38' || sc === 'bqm') { halfXY = 4.5; halfZ = 1800.0; }
  else if (sc === 'flight737') { halfXY = 18.0; halfZ = 3500.0; }
  else if (sc === 'satellite') { halfXY = 180.0; halfZ = 120.0; }
  else if (sc === 'mars_moi_fleet') { halfXY = 2200.0; halfZ = 2200.0; }
  else if (sc === 'hypersonic_hgv') { halfXY = Math.max(8.0, Math.min(48.0, 6.0 + aglM / 1600.0)); halfZ = Math.max(3.0, Math.min(22.0, 2.5 + aglM / 3200.0)); }
  else if (sc === 'booster_rtls' || sc === 'lunar_lander') {
    const aglKm = Math.max(aglM / 1000.0, 0.05);
    halfXY = Math.max(0.28, Math.min(6.5, 0.22 + aglKm * 0.55));
    halfZ = Math.max(0.22, Math.min(5.0, 0.18 + aglKm * 0.65));
  }

  // Build True Pinhole 3D Camera (Chase-Cam behind vehicle OR 1st-Person Cockpit / Belly-Seeker POV)
  const vd = pov.v_dir || [1, 0, 0];
  let hNorm = Math.hypot(vd[0], vd[1]);
  let fx = hNorm > 0.15 ? (vd[0] / hNorm) : Number(Rtrue[0][0] || 1);
  let fy = hNorm > 0.15 ? (vd[1] / hNorm) : Number(Rtrue[1][0] || 0);
  const fLen = Math.hypot(fx, fy) || 1.0;
  fx /= fLen; fy /= fLen;
  const sx = -fy, sy = fx;

  let cam;
  if (isCockpit) {
    const isVertLander = (sc === 'booster_rtls' || sc === 'lunar_lander');
    const cAz = Math.cos(povOrbitOff.az), sAz = Math.sin(povOrbitOff.az);
    const fxR = fx * cAz - fy * sAz, fyR = fx * sAz + fy * cAz;
    cam = isVertLander
      ? _makeCam3d([-fxR * 0.14, -fyR * 0.14, 0.24], [fxR * 0.32, fyR * 0.32, -1.15 + povOrbitOff.el], [fxR, fyR, 0.25], 1.38)
      : _makeCam3d([fxR * 0.06, fyR * 0.06, 0.09], [fxR * 1.45, fyR * 1.45, Math.max(-0.55, Math.min(0.45, Number(vd[2] || 0) * 0.75 + povOrbitOff.el))], [0, 0, 1], 1.55);
  } else {
    const cAz = Math.cos(povOrbitOff.az), sAz = Math.sin(povOrbitOff.az);
    const fxR = fx * cAz - fy * sAz, fyR = fx * sAz + fy * cAz;
    const sxR = -fyR, syR = fxR;
    cam = _makeCam3d(
      [-fxR * 2.15 + sxR * 0.56, -fyR * 2.15 + syR * 0.56, 0.82 + povOrbitOff.el * 1.35],
      [fx * 0.18, fy * 0.18, -0.08],
      [0, 0, 1],
      1.68
    );
  }
  const proj = (xs, ys, zs) => _projectPolyline3d(xs, ys, zs, cx, cy, cz, halfXY, halfZ, cam);
  const traces = [];

  // 1) Synthetic-Vision Real DEM Terrain Wireframe Mesh (crisp, zero WebGL!)
  const dem = terrainDemData ? terrainDemData[sc] : null;
  const terrCol = (sc === 'lunar_lander')
    ? (themeMode === 'dark' ? 'rgba(184,192,204,0.22)' : 'rgba(90,98,112,0.26)')
    : (themeMode === 'dark' ? 'rgba(46,196,146,0.22)' : 'rgba(21,127,91,0.24)');
  if (dem && dem.x && dem.y && dem.z) {
    const ix = [], iy = [];
    for (let i = 0; i < dem.x.length; i++) {
      if (dem.x[i] >= cx - halfXY * 2.2 && dem.x[i] <= cx + halfXY * 2.2) ix.push(i);
    }
    for (let j = 0; j < dem.y.length; j++) {
      if (dem.y[j] >= cy - halfXY * 2.2 && dem.y[j] <= cy + halfXY * 2.2) iy.push(j);
    }
    const rawX = ix.length >= 2 ? ix : dem.x.map((_, i) => i);
    const rawY = iy.length >= 2 ? iy : dem.y.map((_, j) => j);
    const stepX = Math.max(1, Math.floor(rawX.length / 13));
    const stepY = Math.max(1, Math.floor(rawY.length / 13));
    const useX = rawX.filter((_, k) => k % stepX === 0);
    const useY = rawY.filter((_, k) => k % stepY === 0);
    const mx = [], my = [], mz = [];
    for (const j of useY) {
      for (const i of useX) { mx.push(dem.x[i]); my.push(dem.y[j]); mz.push(dem.z[j][i]); }
      mx.push(null); my.push(null); mz.push(null);
    }
    for (const i of useX) {
      for (const j of useY) { mx.push(dem.x[i]); my.push(dem.y[j]); mz.push(dem.z[j][i]); }
      mx.push(null); my.push(null); mz.push(null);
    }
    const pm = proj(mx, my, mz);
    traces.push({
      type: 'scatter', mode: 'lines', name: 'Synthetic-Vision DEM',
      x: pm.x, y: pm.y,
      line: { color: terrCol, width: 1.1 },
      hoverinfo: 'skip'
    });
  } else if (sc === 'mars_moi_fleet') {
    const rM = Number((d.mars_moi && d.mars_moi.mars_radius_km) || 3389.5);
    const mx = [], my = [], mz = [];
    for (let latDeg = -60; latDeg <= 60; latDeg += 30) {
      const lat = (latDeg * Math.PI) / 180.0;
      const cl = Math.cos(lat), sl = Math.sin(lat);
      for (let lonDeg = 0; lonDeg <= 360; lonDeg += 18) {
        const lon = (lonDeg * Math.PI) / 180.0;
        mx.push(rM * cl * Math.cos(lon)); my.push(rM * cl * Math.sin(lon)); mz.push(rM * sl);
      }
      mx.push(null); my.push(null); mz.push(null);
    }
    for (let lonDeg = 0; lonDeg < 360; lonDeg += 30) {
      const lon = (lonDeg * Math.PI) / 180.0;
      const clo = Math.cos(lon), slo = Math.sin(lon);
      for (let latDeg = -90; latDeg <= 90; latDeg += 15) {
        const lat = (latDeg * Math.PI) / 180.0;
        mx.push(rM * Math.cos(lat) * clo); my.push(rM * Math.cos(lat) * slo); mz.push(rM * Math.sin(lat));
      }
      mx.push(null); my.push(null); mz.push(null);
    }
    const pm = proj(mx, my, mz);
    traces.push({
      type: 'scatter', mode: 'lines', name: 'Mars Limb (R=3,389.5 km)',
      x: pm.x, y: pm.y,
      line: { color: 'rgba(218,108,66,0.34)', width: 1.15 },
      hoverinfo: 'skip'
    });
  } else {
    const gzFloor = (pov.pad_xyz && (sc === 'booster_rtls' || sc === 'lunar_lander' || sc === 'hypersonic_hgv'))
      ? Number(pov.pad_xyz[2] || 0)
      : Math.min(0, cz - halfZ * 0.45);
    const mx = [], my = [], mz = [];
    for (let k = -5; k <= 5; k++) {
      const dxy = (k / 5) * halfXY * 1.6;
      mx.push(cx + dxy, cx + dxy, null); my.push(cy - halfXY * 1.6, cy + halfXY * 1.6, null); mz.push(gzFloor, gzFloor, null);
      mx.push(cx - halfXY * 1.6, cx + halfXY * 1.6, null); my.push(cy + dxy, cy + dxy, null); mz.push(gzFloor, gzFloor, null);
    }
    const pm = proj(mx, my, mz);
    traces.push({
      type: 'scatter', mode: 'lines', name: 'Ground Grid',
      x: pm.x, y: pm.y,
      line: { color: terrCol, width: 1.0 },
      hoverinfo: 'skip'
    });
  }

  // 2) Planned flight corridor ribbon + live ESKF trail
  if (d.plan.x && d.plan.y && d.plan.z) {
    const pp = proj(d.plan.x, d.plan.y, d.plan.z);
    traces.push({
      type: 'scatter', mode: 'lines', name: 'Planned Corridor',
      x: pp.x, y: pp.y,
      line: { color: themeMode === 'dark' ? 'rgba(236,238,242,0.34)' : 'rgba(60,68,80,0.34)', width: 1.6, dash: 'dot' },
      hoverinfo: 'skip'
    });
  }
  const ex3 = trk.map(p => p.ex), ey3 = trk.map(p => p.ey), ez3 = trk.map(p => (p.ez ?? 0));
  const pe = proj(ex3, ey3, ez3);
  traces.push({
    type: 'scatter', mode: 'lines', name: activeTrackLbl,
    x: pe.x, y: pe.y,
    line: { color: '#4DA3FF', width: 3.0 }
  });

  // 2b) 3D Breathing 3σ Uncertainty Tube (Covariance Ribbon) along the live ESKF trajectory
  if (showCovTube && trk.length >= 2) {
    const scaleXY = (u === 'km') ? 1000.0 : 1.0;
    const scaleZ = isKmZ ? 1000.0 : 1.0;
    const tube = buildCovTube3d(
      trk, scaleXY, scaleZ, 0.0,
      halfXY * 0.42, halfZ * 0.42,
      halfXY * 0.032, halfZ * 0.032
    );
    const pt = proj(tube.x, tube.y, tube.z);
    traces.push({
      type: 'scatter', mode: 'lines',
      name: '3σ Tube (' + tube.sigNow.toFixed(1) + ' m)',
      x: pt.x, y: pt.y,
      line: { color: tube.color, width: 1.45 },
      hoverinfo: 'skip'
    });
  }

  // 3) Live 3D Vehicle Rig (oriented by real R_true!) + Gimbal-Deflected TVC Plume & Wind-Shear Gust Streamers
  const rigLxy = halfXY * 0.22;
  const rigLz = halfZ * 0.22;
  const rigTrue = buildVehicleRig3d(sc, cx, cy, cz, Rtrue, rigLxy, rigLz, thrPct);
  const prTrue = proj(rigTrue.rx, rigTrue.ry, rigTrue.rz);
  if (prTrue.x.length > 0) {
    traces.push({
      type: 'scatter', mode: 'lines', name: 'Active Vehicle (6-DOF)',
      x: prTrue.x, y: prTrue.y,
      line: { color: '#2EC492', width: isCockpit ? 2.6 : 4.2 }
    });
  }
  if (rigTrue.px.length > 0) {
    let pxUse = rigTrue.px, pyUse = rigTrue.py, pzUse = rigTrue.pz;
    const gimXY = Array.isArray(pov.gimbal_xy_deg) ? pov.gimbal_xy_deg : [0, 0];
    const gimMag = Math.hypot(Number(gimXY[0] || 0), Number(gimXY[1] || 0));
    if (sc === 'booster_rtls' && thrPct > 2.0 && gimMag > 0.25) {
      // Visually vector the 3D TVC exhaust plume opposite commanded gimbal torque
      const gScale = 0.035;
      const dxPlume = -Number(gimXY[0] || 0) * gScale * rigLxy;
      const dyPlume = -Number(gimXY[1] || 0) * gScale * rigLxy;
      pxUse = rigTrue.px.map((v, idx) => (v === null || idx % 3 === 0) ? v : v + dxPlume);
      pyUse = rigTrue.py.map((v, idx) => (v === null || idx % 3 === 0) ? v : v + dyPlume);
    }
    const prPlume = proj(pxUse, pyUse, pzUse);
    const dtTag = Math.abs(Number(pov.thrust_delta_pct || 0)) > 0.2
      ? ` · ΔT ${Number(pov.thrust_delta_pct) > 0 ? '+' : ''}${Number(pov.thrust_delta_pct).toFixed(0)}%`
      : '';
    traces.push({
      type: 'scatter', mode: 'lines', name: `TVC Plume (${thrPct.toFixed(0)}%${dtTag})`,
      x: prPlume.x, y: prPlume.y,
      line: { color: Number(pov.thrust_delta_pct || 0) < -2.0 ? '#F06A50' : '#F6C437', width: 4.5 }
    });
  }

  // 3b) Live 3D Wind-Shear Crosswind Gust Streamers & Arrowheads
  const wVec = Array.isArray(pov.wind_vec_w) ? pov.wind_vec_w : [0, 0, 0];
  const wMps = Math.hypot(Number(wVec[0] || 0), Number(wVec[1] || 0));
  if (sc === 'booster_rtls' && wMps > 0.5) {
    const ux = Number(wVec[0]) / wMps, uy = Number(wVec[1]) / wMps;
    const pxp = -uy, pyp = ux;
    const sLen = halfXY * Math.min(0.62, 0.20 + (wMps / 45.0) * 0.42);
    const wxArr = [], wyArr = [], wzArr = [];
    const offsets = [[-0.28, 0.16], [0.0, 0.0], [0.28, -0.16]];
    for (const [latOff, zOff] of offsets) {
      const bx0 = cx + pxp * halfXY * latOff - ux * sLen * 0.85;
      const by0 = cy + pyp * halfXY * latOff - uy * sLen * 0.85;
      const bz0 = cz + halfZ * zOff;
      const bx1 = bx0 + ux * sLen;
      const by1 = by0 + uy * sLen;
      const ah = sLen * 0.22;
      wxArr.push(bx0, bx1, null);
      wyArr.push(by0, by1, null);
      wzArr.push(bz0, bz0, null);
      wxArr.push(bx1 - ux * ah + pxp * ah * 0.55, bx1, bx1 - ux * ah - pxp * ah * 0.55, null);
      wyArr.push(by1 - uy * ah + pyp * ah * 0.55, by1, by1 - uy * ah - pyp * ah * 0.55, null);
      wzArr.push(bz0, bz0, bz0, null);
    }
    const prWind = proj(wxArr, wyArr, wzArr);
    if (prWind.x.length > 0) {
      traces.push({
        type: 'scatter', mode: 'lines',
        name: `Wind Shear (${wMps.toFixed(1)} m/s)`,
        x: prWind.x, y: prWind.y,
        line: { color: '#4DA3FF', width: 2.3, dash: 'solid' }
      });
    }
  }

  // 4) Translucent Coral Consumer MEMS Ghost Vehicle Rig (oriented by real R_ghost!) + Drift Tether
  if (showBaseline && hasCur) {
    let gx0 = Number(cur.gx ?? cx), gy0 = Number(cur.gy ?? cy), gz0 = Number(cur.gz ?? cz);
    const dxG = gx0 - cx, dyG = gy0 - cy, dzG = gz0 - cz;
    const clamped = (Math.abs(dxG) > halfXY * 0.92 || Math.abs(dyG) > halfXY * 0.92 || Math.abs(dzG) > halfZ * 0.92);
    if (clamped) {
      const sLim = Math.max(Math.abs(dxG) / (halfXY * 0.88), Math.abs(dyG) / (halfXY * 0.88), Math.abs(dzG) / (halfZ * 0.88), 1.0);
      gx0 = cx + dxG / sLim;
      gy0 = cy + dyG / sLim;
      gz0 = cz + dzG / sLim;
    }
    const rigGh = buildVehicleRig3d(sc, gx0, gy0, gz0, Rghost, rigLxy * 0.92, rigLz * 0.92, 0);
    const prGh = proj(rigGh.rx, rigGh.ry, rigGh.rz);
    if (prGh.x.length > 0) {
      traces.push({
        type: 'scatter', mode: 'lines', name: clamped ? 'Consumer MEMS Ghost (Edge)' : 'Consumer MEMS Ghost',
        x: prGh.x, y: prGh.y,
        line: { color: 'rgba(240,106,80,0.88)', width: 3.0 }
      });
    }
    const prTeth = proj([cx, gx0], [cy, gy0], [cz, gz0]);
    if (prTeth.x.length > 0) {
      traces.push({
        type: 'scatter', mode: 'lines', name: 'Ghost Drift Tether',
        x: prTeth.x, y: prTeth.y,
        line: { color: 'rgba(240,106,80,0.55)', width: 1.8, dash: 'dot' },
        showlegend: false, hoverinfo: 'skip'
      });
    }
  }

  // 5) 3-Beam Lunar Doppler Flash-LiDAR Rays + Shackleton HDA / LZ-1 Pad Rings
  if (sc === 'lunar_lander' && Array.isArray(pov.lidar_rays)) {
    const lxOk = [], lyOk = [], lzOk = [], lxDrop = [], lyDrop = [], lzDrop = [];
    for (const ray of pov.lidar_rays) {
      if (ray.valid) {
        lxOk.push(cx, ray.hit_x, null); lyOk.push(cy, ray.hit_y, null); lzOk.push(cz, ray.hit_z, null);
      } else {
        lxDrop.push(cx, ray.hit_x, null); lyDrop.push(cy, ray.hit_y, null); lzDrop.push(cz, ray.hit_z, null);
      }
    }
    if (lxOk.length) {
      const pOk = proj(lxOk, lyOk, lzOk);
      traces.push({
        type: 'scatter', mode: 'lines+markers', name: '3-Beam LiDAR (Locked)',
        x: pOk.x, y: pOk.y,
        line: { color: '#2EC492', width: 2.6 },
        marker: { size: 5, color: '#2EC492' }
      });
    }
    if (lxDrop.length) {
      const pDr = proj(lxDrop, lyDrop, lzDrop);
      traces.push({
        type: 'scatter', mode: 'lines', name: 'LiDAR Grazing (>45°)',
        x: pDr.x, y: pDr.y,
        line: { color: '#F06A50', width: 2.2, dash: 'dash' }
      });
    }
  }
  if ((sc === 'booster_rtls' || sc === 'lunar_lander') && pov.pad_xyz) {
    const px0 = Number(pov.pad_xyz[0]), py0 = Number(pov.pad_xyz[1]), pz0 = Number(pov.pad_xyz[2]) + (isKmZ ? 0.015 : 2.0);
    const rPad = (sc === 'booster_rtls') ? 0.05 : 0.04;
    const rxP = [], ryP = [], rzP = [];
    for (let a = 0; a <= 32; a++) {
      const th = (2 * Math.PI * a) / 32;
      rxP.push(px0 + rPad * Math.cos(th)); ryP.push(py0 + rPad * Math.sin(th)); rzP.push(pz0);
    }
    const pPad = proj(rxP, ryP, rzP);
    if (pPad.x.length > 0) {
      traces.push({
        type: 'scatter', mode: 'lines',
        name: sc === 'booster_rtls' ? 'LZ-1 Pad' : 'Nominal Pad (19.4° Hazard)',
        x: pPad.x, y: pPad.y,
        line: { color: sc === 'booster_rtls' ? '#2EC492' : '#F06A50', width: 3.0 }
      });
    }
    if (sc === 'lunar_lander') {
      const dxSafe = px0 + 0.063, dySafe = py0 + 0.035;
      const sxP = [], syP = [], szP = [];
      for (let a = 0; a <= 32; a++) {
        const th = (2 * Math.PI * a) / 32;
        sxP.push(dxSafe + 0.035 * Math.cos(th)); syP.push(dySafe + 0.035 * Math.sin(th)); szP.push(pz0);
      }
      const pSafe = proj(sxP, syP, szP);
      if (pSafe.x.length > 0) {
        traces.push({
          type: 'scatter', mode: 'lines', name: 'Safe HDA Bench [63, 35] m',
          x: pSafe.x, y: pSafe.y,
          line: { color: '#2EC492', width: 3.0 }
        });
      }
    }
  }

  // 6) 1st-Person Cyan Velocity-Vector Flight-Path Marker ("HUD Bird")
  if (isCockpit) {
    const vbx = cx + Number(vd[0] || fx) * halfXY * 0.72;
    const vby = cy + Number(vd[1] || fy) * halfXY * 0.72;
    const vbz = cz + Number(vd[2] || 0) * halfZ * 0.72;
    const fpmPt = proj([vbx, vbx], [vby, vby], [vbz, vbz]);
    const bx = fpmPt.x.length ? fpmPt.x[0] : 0.0;
    const by = fpmPt.y.length ? fpmPt.y[0] : 0.0;
    const fxArr = [], fyArr = [];
    for (let k = 0; k <= 16; k++) {
      const th = (2 * Math.PI * k) / 16;
      fxArr.push(bx + 0.075 * Math.cos(th));
      fyArr.push(by + 0.075 * Math.sin(th));
    }
    fxArr.push(null, bx - 0.22, bx - 0.08, null, bx + 0.08, bx + 0.22, null, bx, bx);
    fyArr.push(null, by, by, null, by, by, null, by + 0.08, by + 0.17);
    traces.push({
      type: 'scatter', mode: 'lines', name: 'Velocity-Vector Marker (FPM)',
      x: fxArr, y: fyArr,
      line: { color: '#38BDF8', width: 2.8 },
      hoverinfo: 'skip'
    });
  }

  Plotly.react('plotPov', traces, {
    paper_bgcolor: C.paper,
    plot_bgcolor: themeMode === 'dark' ? '#0C0F14' : '#F4F6FA',
    font: { color: C.ink },
    margin: { l: 8, r: 8, t: 8, b: 48 },
    dragmode: false,
    xaxis: { range: [-1.85, 1.85], visible: false, fixedrange: true },
    yaxis: { range: [-1.45, 1.45], visible: false, scaleanchor: 'x', scaleratio: 1, fixedrange: true },
    annotations: [{
      xref: 'paper', yref: 'paper', x: 0.99, y: 0.02, xanchor: 'right', yanchor: 'bottom',
      text: (isCockpit ? '1st-Person Seeker POV' : 'Chase-Cam POV') + ' · Drag to 3D orbit · Dbl-click lock',
      showarrow: false,
      font: { size: 9.5, color: C.muted }
    }],
    legend: { orientation: 'h', y: -0.02, yanchor: 'top', x: 0.0, font: { size: 9.8, color: C.ink } }
  }, { responsive: true, displaylogo: false, displayModeBar: false });
}

function renderFlightTestPanel(d, subUiRev, showBaseline, activeTrackLbl, baselineLbl, plotCfg) {
  const panel = document.getElementById('flightTestPanel');
  if (!panel) return;
  const sc = d.cfg.scenario;
  if (sc === 'startracker') {
    panel.style.display = 'none';
    return;
  }
  panel.style.display = 'grid';
  const ft = Array.isArray(d.hist_ft) ? d.hist_ft : [];
  const last = ft.length > 0 ? ft[ft.length - 1] : {
    alt_m: 0, agl_m: 0, speed_mps: 0, vz_mps: 0, g_load: 1, yaw_rate_dps: 0,
    err_e_m: 0, err_n_m: 0, g_err_e_m: 0, g_err_n_m: 0, pad_e_m: 0, pad_n_m: 0, g_pad_e_m: 0, g_pad_n_m: 0, sig3_h_m: 5
  };
  const lblL = document.getElementById('lblFtLeftTitle');
  const lblR = document.getElementById('lblFtRightTitle');
  const pillL = document.getElementById('pillFtMode');
  const pillR = document.getElementById('pillFtBullseye');

  // --- LEFT PLOT: Scenario-Specific Flight-Test Phase-Space Corridor ---
  const leftTraces = [];
  let xTitleL = 'Speed (m/s)', yTitleL = 'Altitude (km)';
  let xRangeL = null, yRangeL = null;

  if (sc === 'mars_moi_fleet' && marsAeroViewMode && d.mars_moi && d.mars_moi.aerobraking && d.mars_moi.aerobraking.selfcal) {
    const abS = d.mars_moi.aerobraking.selfcal;
    const abM = d.mars_moi.aerobraking.consumer_mems;
    if (lblL) lblL.textContent = 'Closed-Loop Mars Aerobraking — Eccentricity & Apoapsis Lowering (e ≈ 0.82 → 0.05)';
    if (pillL) {
      pillL.textContent = abS.orbits_completed + ' ORBITS · ΔV SAVED ' + Number(abS.dv_saved_pct).toFixed(1) + '%';
      pillL.className = 'pill live';
    }
    Plotly.react('plotFtLeft', [
      { x: abS.orbits, y: abS.e_hist, mode: 'lines', name: 'e · SelfCal + FDI (' + abS.outcome + ')', line: { color: C.green, width: 2.8 } },
      { x: [0, abS.orbits_completed], y: [0.05, 0.05], mode: 'lines', name: 'Science Orbit Target (e=0.05)', line: { color: C.muted, width: 1.4, dash: 'dot' } },
      { x: abS.orbits, y: abS.ha_hist_km, mode: 'lines', yaxis: 'y2', name: 'Apoapsis h_a (km)', line: { color: C.blue, width: 2.1, dash: 'dash' } }
    ], {
      uirevision: subUiRev + ':ftl_ab',
      paper_bgcolor: C.paper, plot_bgcolor: C.plot, font: { color: C.ink },
      margin: { l: 56, r: 58, t: 36, b: 42 },
      xaxis: { title: 'Aerobraking Orbit # (' + abS.campaign_days + ' days · ' + abS.dv_prop_used_mps + ' vs ' + abS.dv_all_propulsive_ref_mps + ' m/s)', gridcolor: C.grid, zerolinecolor: C.zero },
      yaxis: { title: 'Orbital Eccentricity e', range: [0, 0.90], gridcolor: C.grid, zerolinecolor: C.zero },
      yaxis2: { title: 'Apoapsis h_a (km)', overlaying: 'y', side: 'right', showgrid: false },
      legend: { orientation: 'h', y: 1.03, yanchor: 'bottom', x: 0.0, font: { size: 9.8 } }
    }, plotCfg);

    if (lblR) lblR.textContent = 'Mars CO₂ Aerobraking Thermal Corridor (Dust Storm ~Orb 55–95 · 0.50 W/cm² Wall)';
    if (pillR) {
      pillR.textContent = 'PEAK ' + Number(abS.max_qdot_w_cm2).toFixed(2) + '/0.50 W/cm² · 0 BREACHES';
      pillR.className = 'pill live';
    }
    const abRTraces = [
      { x: [0, abS.orbits_completed], y: [0.50, 0.50], mode: 'lines', name: 'Thermal Wall (0.50 W/cm²)', line: { color: C.coral, width: 2.2, dash: 'dash' } },
      { x: abS.orbits, y: abS.qdot_hist, mode: 'lines', name: 'q̇ · SelfCal + FDI (0 breaches)', line: { color: C.green, width: 2.5 } },
      { x: abS.orbits, y: abS.hp_hist_km, mode: 'lines', yaxis: 'y2', name: 'Corridor Periapsis h_p (km)', line: { color: '#B084F5', width: 1.8, dash: 'dot' } }
    ];
    if (showBaseline && abM) {
      abRTraces.push({ x: abM.orbits, y: abM.qdot_hist, mode: 'lines+markers', name: 'q̇ · Consumer MEMS (' + abM.outcome + ')', line: { color: C.coral, width: 2.6 }, marker: { size: 6 } });
    }
    Plotly.react('plotFtRight', abRTraces, {
      uirevision: subUiRev + ':ftr_ab',
      paper_bgcolor: C.paper, plot_bgcolor: C.plot, font: { color: C.ink },
      margin: { l: 56, r: 58, t: 36, b: 42 },
      xaxis: { title: 'Aerobraking Orbit #', gridcolor: C.grid, zerolinecolor: C.zero },
      yaxis: { title: 'Sutton–Graves Heat Flux (W/cm²)', range: [0, 0.72], gridcolor: C.grid, zerolinecolor: C.zero },
      yaxis2: { title: 'Periapsis h_p (km)', overlaying: 'y', side: 'right', range: [85, 160], showgrid: false },
      legend: { orientation: 'h', y: 1.03, yanchor: 'bottom', x: 0.0, font: { size: 9.6 } }
    }, plotCfg);
    return;
  }

  if (sc === 'mars_moi_fleet') {
    const mm = d.mars_moi || {};
    if (lblL) lblL.textContent = 'Mars Capture Dynamics — Osculating Eccentricity e vs. Mission Time';
    if (pillL) {
      pillL.textContent = mm.captured ? ('CAPTURED (e=' + Number(mm.e_now || 0).toFixed(2) + ')') : 'HYPERBOLIC APPROACH';
      pillL.className = 'pill ' + (mm.captured ? 'live' : 'mock');
    }
    const tArr = ft.map(p => p.t_s);
    const eActive = ft.map(p => Number(p.mars_e ?? mm.e_now ?? 1.4));
    const eGhost = ft.map(p => Number(p.mars_gh_e ?? mm.ghost_e ?? 1.4));
    const tMaxL = Math.max(Number(d.duration_s || 1200), 1200);
    leftTraces.push(
      { x: [0, tMaxL, tMaxL, 0], y: [0, 0, 1.0, 1.0], mode: 'lines', fill: 'toself', fillcolor: 'rgba(46,196,146,0.10)', line: { width: 0 }, name: 'Captured Orbit Zone (e < 1)', hoverinfo: 'skip' },
      { x: [180, 750, 750, 180], y: [0.45, 0.45, 2.05, 2.05], mode: 'lines', fill: 'toself', fillcolor: 'rgba(232,179,57,0.08)', line: { width: 0 }, name: '570 s MOI Burn + Eclipse', hoverinfo: 'skip' },
      { x: [0, tMaxL], y: [1.0, 1.0], mode: 'lines', name: 'Capture Boundary (e = 1.0)', line: { color: C.green, width: 2.0, dash: 'dash' } },
      { x: tArr, y: eActive, mode: 'lines', name: activeTrackLbl, line: { color: C.blue, width: 3.0 } }
    );
    if (showBaseline) {
      leftTraces.push({ x: tArr, y: eGhost, mode: 'lines', name: baselineLbl + ' (' + (mm.ghost_outcome || 'ESCAPED') + ')', line: { color: C.coral, width: 2.2, dash: 'dot' } });
    }
    leftTraces.push({
      x: [Number(d.t_s || 0)], y: [Number(mm.e_now ?? 1.4)], mode: 'markers', name: 'Now',
      marker: { color: C.green, size: 11, line: { color: '#FFFFFF', width: 1.5 } }
    });
    xTitleL = 'Mission Time (s)'; yTitleL = 'Osculating Eccentricity e';
    xRangeL = [0, tMaxL]; yRangeL = [0.45, 2.05];
  } else if (sc === 'hypersonic_hgv') {
    if (lblL) lblL.textContent = 'Hypersonic h–V Re-Entry Corridor (Thermal, Max-g & Equilibrium-Glide Walls)';
    if (pillL) { pillL.textContent = 'H–V ENTRY CORRIDOR'; pillL.className = 'pill warn'; }
    // Analytical 1976 exponential-atm Sutton–Graves Thermal Wall (150 W/cm²), Max-g Dynamic-Pressure Wall (q̄=65 kPa), & Glide Floor
    const vWall = [], hTherm = [], hMaxG = [], hGlide = [];
    for (let v = 300; v <= 2800; v += 80) {
      vWall.push(v);
      const qLim = 150e4;
      const rhoMax = 0.08 * Math.pow(qLim / (1.7415e-4 * Math.pow(v, 3)), 2);
      hTherm.push(Math.max(0, Math.min(82, -7.2 * Math.log(Math.max(rhoMax / 1.225, 1e-9)))));
      // Max-g / Dynamic-Pressure Load Wall (q_bar = 65 kPa -> 8 g structural limit)
      const rhoQ = (2.0 * 65000.0) / (v * v);
      hMaxG.push(Math.max(0, Math.min(82, -7.2 * Math.log(Math.max(rhoQ / 1.225, 1e-9)))));
      // Equilibrium glide floor (L/D=2.2, W/S=3800 Pa): rho_eq = 2*(W/S)/(CL*V^2)
      const rhoEq = (2.0 * 3800.0) / (0.65 * v * v);
      hGlide.push(Math.max(4, Math.min(82, -7.2 * Math.log(Math.max(rhoEq / 1.225, 1e-9)))));
    }
    leftTraces.push(
      { x: vWall, y: hTherm, mode: 'lines', name: 'Thermal Wall (150 W/cm²)', fill: 'tozeroy', fillcolor: 'rgba(240,106,80,0.14)', line: { color: C.coral, width: 2.0, dash: 'dash' } },
      { x: vWall, y: hMaxG, mode: 'lines', name: 'Max-g Load Wall (65 kPa)', line: { color: C.amber, width: 2.0, dash: 'dashdot' } },
      { x: vWall, y: hGlide, mode: 'lines', name: 'Equilibrium-Glide Floor', line: { color: '#38BDF8', width: 1.9, dash: 'dot' } },
      { x: ft.map(p => p.speed_mps), y: ft.map(p => p.alt_m / 1000.0), mode: 'lines', name: 'Live Mach-8.6 Glide', line: { color: C.blue, width: 3.0 } },
      { x: [last.speed_mps], y: [last.alt_m / 1000.0], mode: 'markers', name: 'HGV Now', marker: { color: C.green, size: 11, line: { color: '#FFFFFF', width: 1.5 } } }
    );
    xTitleL = 'Velocity V (m/s)'; yTitleL = 'Altitude h (km)';
    xRangeL = [0, 2850]; yRangeL = [0, 80];
  } else if (sc === 'booster_rtls' || sc === 'lunar_lander') {
    const isLunar = (sc === 'lunar_lander');
    if (lblL) lblL.textContent = isLunar ? 'Lunar Powered Descent Envelope (Descent Rate vs. AGL)' : 'Booster Hover-Slam Envelope (Descent Rate vs. AGL)';
    if (pillL) { pillL.textContent = isLunar ? '1/6 g PDI ENVELOPE' : 'HOVER-SLAM ENVELOPE'; pillL.className = 'pill live'; }
    const aNet = isLunar ? 2.4 : 18.0;
    const maxAgl = isLunar ? 16000 : 85000;
    const aglCurve = [], vBound = [];
    for (let i = 0; i <= 60; i++) {
      const a = Math.pow(i / 60, 2) * maxAgl;
      aglCurve.push(a / 1000.0);
      vBound.push(Math.sqrt(2.0 * aNet * a));
    }
    leftTraces.push(
      { x: vBound, y: aglCurve, mode: 'lines', name: 'Suicide-Burn Boundary (a_net=' + aNet + ' m/s²)', line: { color: C.coral, width: 2.0, dash: 'dash' } },
      { x: ft.map(p => Math.max(0, -p.vz_mps)), y: ft.map(p => p.agl_m / 1000.0), mode: 'lines', name: activeTrackLbl, line: { color: C.blue, width: 3.0 } },
      { x: [Math.max(0, -last.vz_mps)], y: [last.agl_m / 1000.0], mode: 'markers', name: 'Vehicle Now', marker: { color: C.green, size: 11, line: { color: '#FFFFFF', width: 1.5 } } }
    );
    xTitleL = 'Descent Rate -Vz (m/s)'; yTitleL = 'Altitude AGL (km)';
  } else if (sc === 't38' || sc === 'bqm' || sc === 'flight737' || sc === 'wingsuit' || sc === 'satellite') {
    if (lblL) lblL.textContent = 'V–n Structural Load-Factor Envelope (G-Load vs. Speed)';
    if (pillL) { pillL.textContent = 'V–N FLIGHT ENVELOPE'; pillL.className = 'pill blue'; }
    const maxV = sc === 'satellite' ? 8200 : (sc === 't38' ? 380 : (sc === 'bqm' ? 320 : (sc === 'flight737' ? 280 : 90)));
    const gPos = sc === 't38' ? 7.5 : (sc === 'bqm' ? 9.0 : (sc === 'wingsuit' ? 4.5 : 3.5));
    leftTraces.push(
      { x: [0, maxV], y: [gPos, gPos], mode: 'lines', name: 'Max Structural +' + gPos.toFixed(1) + 'g', line: { color: C.coral, width: 1.8, dash: 'dash' } },
      { x: [0, maxV], y: [1.0, 1.0], mode: 'lines', name: '1g Level Flight', line: { color: C.zero, width: 1.2, dash: 'dot' } },
      { x: ft.map(p => p.speed_mps), y: ft.map(p => p.g_load), mode: 'lines', name: 'Live Maneuver Trail', line: { color: C.blue, width: 2.6 } },
      { x: [last.speed_mps], y: [last.g_load], mode: 'markers', name: 'Now (' + last.g_load.toFixed(2) + 'g)', marker: { color: C.green, size: 11, line: { color: '#FFFFFF', width: 1.5 } } }
    );
    xTitleL = 'Airspeed / Speed (m/s)'; yTitleL = 'Load Factor (g)';
  } else {
    if (lblL) lblL.textContent = 'Kinematic Turn Phase Portrait (Yaw Rate vs. Forward Speed)';
    if (pillL) { pillL.textContent = 'KINEMATIC PHASE'; pillL.className = 'pill live'; }
    leftTraces.push(
      { x: ft.map(p => p.speed_mps), y: ft.map(p => p.yaw_rate_dps), mode: 'lines', name: 'Maneuver Phase Trail', line: { color: C.blue, width: 2.4 } },
      { x: [last.speed_mps], y: [last.yaw_rate_dps], mode: 'markers', name: 'Now', marker: { color: C.green, size: 11, line: { color: '#FFFFFF', width: 1.5 } } }
    );
    xTitleL = 'Speed (m/s)'; yTitleL = 'Yaw Rate ωz (dps)';
  }

  Plotly.react('plotFtLeft', leftTraces, {
    uirevision: subUiRev + ':ftl',
    paper_bgcolor: C.paper, plot_bgcolor: C.plot, font: { color: C.ink },
    margin: { l: 56, r: 16, t: 36, b: 42 },
    xaxis: Object.assign({ title: xTitleL, gridcolor: C.grid, zerolinecolor: C.zero }, xRangeL ? { range: xRangeL } : {}),
    yaxis: Object.assign({ title: yTitleL, gridcolor: C.grid, zerolinecolor: C.zero }, yRangeL ? { range: yRangeL } : {}),
    legend: { orientation: 'h', y: 1.03, yanchor: 'bottom', x: 0.0, font: { size: 10.2 } }
  }, plotCfg);

  // --- RIGHT PLOT: Mars B-Plane Bullseye OR Auto-Zooming Terminal Pad / Navigation Error Bullseye ---
  const mkCircle = (x0, y0, rad) => {
    const xs = [], ys = [];
    for (let a = 0; a <= 48; a++) {
      const th = (2 * Math.PI * a) / 48;
      xs.push(x0 + rad * Math.cos(th));
      ys.push(y0 + rad * Math.sin(th));
    }
    return { x: xs, y: ys };
  };

  if (sc === 'mars_moi_fleet' && d.mars_moi && d.mars_moi.bplane) {
    const mm = d.mars_moi;
    const bp = mm.bplane;
    const rMars = Number(mm.mars_radius_km || 3389.5);
    const bImp = Number(bp.b_impact_km || 5050);
    const bEsc = Number(bp.b_escape_km || 8250);
    const spanKm = Math.max(bEsc * 1.24, 9600);
    if (lblR) lblR.textContent = 'Mars B-Plane Capture Bullseye (B·T vs. B·R · 8-Satellite Fleet)';
    if (pillR) {
      pillR.textContent = 'FLEET ' + Number(mm.fleet_captured_count || 0) + '/' + Number(mm.fleet_total || 8) + ' SAFE ANNULUS';
      pillR.className = 'pill live';
    }
    const marsC = mkCircle(0, 0, rMars);
    const impC = mkCircle(0, 0, bImp);
    const escC = mkCircle(0, 0, bEsc);
    const bpTraces = [
      { x: marsC.x, y: marsC.y, mode: 'lines', fill: 'toself', fillcolor: 'rgba(190,87,49,0.42)', line: { color: '#DD8354', width: 2.0 }, name: 'Mars Disk (3,389.5 km)' },
      { x: impC.x, y: impC.y, mode: 'lines', line: { color: C.coral, width: 2.2, dash: 'dash' }, name: 'Atmospheric Impact Wall (' + bImp.toFixed(0) + ' km)' },
      { x: escC.x, y: escC.y, mode: 'lines', line: { color: C.amber, width: 2.0, dash: 'dot' }, name: 'Hyperbolic Escape Ceiling (' + bEsc.toFixed(0) + ' km)' }
    ];
    const p1x = [], p1y = [], p1t = [], p2x = [], p2y = [], p2t = [];
    for (const sat of (mm.fleet_sats || [])) {
      if (sat.plane === 1) { p1x.push(sat.bt_km); p1y.push(sat.br_km); p1t.push(sat.name); }
      else { p2x.push(sat.bt_km); p2y.push(sat.br_km); p2t.push(sat.name); }
    }
    bpTraces.push(
      { x: p1x, y: p1y, text: p1t, mode: 'markers', name: 'Fleet Plane 1 (Sat 1–4)', marker: { color: C.green, size: 10, line: { color: '#FFFFFF', width: 1.2 } }, hovertemplate: '<b>%{text}</b><br>B·T=%{x:.0f} km, B·R=%{y:.0f} km<extra>Plane 1</extra>' },
      { x: p2x, y: p2y, text: p2t, mode: 'markers', name: 'Fleet Plane 2 (Sat 5–8)', marker: { color: '#38BDF8', size: 10, symbol: 'diamond', line: { color: '#FFFFFF', width: 1.2 } }, hovertemplate: '<b>%{text}</b><br>B·T=%{x:.0f} km, B·R=%{y:.0f} km<extra>Plane 2</extra>' }
    );
    if (showBaseline) {
      const ghScale = mm.ghost_outcome === 'ESCAPED' ? 1.55 : 1.05;
      const gBt = Number(bp.bt_km || 5000) * ghScale;
      const gBr = Number(bp.br_km || 2000) * ghScale;
      bpTraces.push({
        x: [Math.max(-spanKm * 0.92, Math.min(spanKm * 0.92, gBt))],
        y: [Math.max(-spanKm * 0.92, Math.min(spanKm * 0.92, gBr))],
        mode: 'markers+text', text: ['MEMS Ghost (' + (mm.ghost_outcome || 'ESCAPED') + ')'],
        textposition: 'top center', textfont: { size: 9.5, color: C.coral },
        name: baselineLbl,
        marker: { color: C.coral, size: 11, symbol: 'x' }
      });
    }
    Plotly.react('plotFtRight', bpTraces, {
      uirevision: subUiRev + ':ftr_mars',
      paper_bgcolor: C.paper, plot_bgcolor: C.plot, font: { color: C.ink },
      margin: { l: 56, r: 16, t: 36, b: 42 },
      xaxis: { title: 'B·T (km)', range: [-spanKm, spanKm], gridcolor: C.grid, zerolinecolor: C.zero },
      yaxis: { title: 'B·R (km)', range: [-spanKm, spanKm], scaleanchor: 'x', scaleratio: 1, gridcolor: C.grid, zerolinecolor: C.zero },
      legend: { orientation: 'h', y: 1.03, yanchor: 'bottom', x: 0.0, font: { size: 9.8 } }
    }, plotCfg);
    return;
  }

  const rightTraces = [];
  const isPadMode = (sc === 'booster_rtls' || sc === 'lunar_lander');
  const cxB = isPadMode ? last.pad_e_m : last.err_e_m;
  const cyB = isPadMode ? last.pad_n_m : last.err_n_m;
  const gxB = isPadMode ? last.g_pad_e_m : last.g_err_e_m;
  const gyB = isPadMode ? last.g_pad_n_m : last.g_err_n_m;
  const r3 = Math.max(Number(last.sig3_h_m || 2.0), 0.5);

  // Compute crisp auto-zoom span (tightens smoothly onto the pad as AGL drops!)
  let spanM = Math.max(r3 * 2.4, Math.hypot(cxB, cyB) * 1.6, 15.0);
  if (sc === 'booster_rtls') {
    spanM = last.agl_m < 400 ? Math.max(40.0, Math.min(250.0, spanM)) : Math.max(60.0, Math.min(2500.0, spanM));
  } else if (sc === 'lunar_lander') {
    spanM = Math.max(120.0, Math.min(1800.0, spanM));
  } else if (sc === 'hypersonic_hgv') {
    spanM = Math.max(650.0, Math.min(25000.0, spanM));
  } else {
    spanM = Math.min(spanM, 4000.0);
  }

  if (sc === 'booster_rtls') {
    if (lblR) lblR.textContent = 'LZ-1 Terminal Landing Bullseye (25 m Pad + Live 3σ Ellipse)';
    if (pillR) { pillR.textContent = 'ZOOM ±' + Math.round(spanM) + ' m'; pillR.className = 'pill live'; }
    const padC = mkCircle(0, 0, 25.0);
    rightTraces.push({ x: padC.x, y: padC.y, mode: 'lines', name: 'LZ-1 Pad (25 m)', fill: 'toself', fillcolor: 'rgba(46,196,146,0.12)', line: { color: C.green, width: 2.2 } });
  } else if (sc === 'lunar_lander') {
    if (lblR) lblR.textContent = 'Shackleton Rim HDA Bullseye (19.4° Hazard vs. Safe Bench)';
    if (pillR) { pillR.textContent = 'ZOOM ±' + Math.round(spanM) + ' m'; pillR.className = 'pill live'; }
    const hazC = mkCircle(0, 0, 30.0);
    const safeC = mkCircle(63.0, 35.0, 22.0);
    rightTraces.push(
      { x: hazC.x, y: hazC.y, mode: 'lines', name: 'Nominal Pad (19.4° Hazard)', fill: 'toself', fillcolor: 'rgba(240,106,80,0.16)', line: { color: C.coral, width: 2.2 } },
      { x: safeC.x, y: safeC.y, mode: 'lines', name: 'Safe HDA Bench [63, 35] m', fill: 'toself', fillcolor: 'rgba(46,196,146,0.16)', line: { color: C.green, width: 2.2 } }
    );
  } else if (sc === 'hypersonic_hgv') {
    if (lblR) lblR.textContent = 'Edwards AFB RWY 22L TAEM Gate Bullseye (500 m Gate)';
    if (pillR) { pillR.textContent = 'TAEM ±' + Math.round(spanM) + ' m'; pillR.className = 'pill live'; }
    const gateC = mkCircle(0, 0, 500.0);
    rightTraces.push({ x: gateC.x, y: gateC.y, mode: 'lines', name: 'Edwards TAEM Gate (500 m)', fill: 'toself', fillcolor: 'rgba(46,196,146,0.10)', line: { color: C.green, width: 2.2 } });
  } else {
    if (lblR) lblR.textContent = 'Horizontal Estimation Error Bullseye (ΔEast vs. ΔNorth · 3σ)';
    if (pillR) { pillR.textContent = '3σ ' + r3.toFixed(1) + ' m'; pillR.className = 'pill mock'; }
    const refC = mkCircle(0, 0, Math.max(spanM * 0.5, 5.0));
    rightTraces.push({ x: refC.x, y: refC.y, mode: 'lines', name: 'Reference Ring', line: { color: C.zero, width: 1.2, dash: 'dot' }, showlegend: false });
  }

  // Live 3σ ESKF uncertainty circle around Active estimate
  const sigC = mkCircle(cxB, cyB, r3);
  rightTraces.push(
    { x: sigC.x, y: sigC.y, mode: 'lines', name: '3σ ESKF (' + r3.toFixed(1) + ' m)', line: { color: C.blue, width: 1.8, dash: 'dash' } },
    { x: ft.slice(-60).map(p => (isPadMode ? p.pad_e_m : p.err_e_m)), y: ft.slice(-60).map(p => (isPadMode ? p.pad_n_m : p.err_n_m)), mode: 'lines', name: 'Active Trail', line: { color: C.blue, width: 2.2 }, showlegend: false },
    { x: [cxB], y: [cyB], mode: 'markers', name: activeTrackLbl, marker: { color: C.blue, size: 11, line: { color: '#FFFFFF', width: 1.5 } } }
  );

  if (showBaseline) {
    const gDist = Math.hypot(gxB, gyB);
    let gxPlot = gxB, gyPlot = gyB;
    const gClamped = (Math.abs(gxB) > spanM * 0.94 || Math.abs(gyB) > spanM * 0.94);
    if (gClamped) {
      const sG = Math.max(Math.abs(gxB), Math.abs(gyB), 1e-6) / (spanM * 0.90);
      gxPlot = gxB / sG; gyPlot = gyB / sG;
    }
    rightTraces.push({
      x: [gxPlot], y: [gyPlot], mode: 'markers',
      name: gClamped ? ('Ghost (' + (gDist >= 1000 ? (gDist / 1000).toFixed(1) + ' km' : gDist.toFixed(0) + ' m') + ' →)') : baselineLbl,
      marker: { color: C.coral, size: 10, symbol: gClamped ? 'triangle-up' : 'x' }
    });
  }

  Plotly.react('plotFtRight', rightTraces, {
    uirevision: subUiRev + ':ftr',
    paper_bgcolor: C.paper, plot_bgcolor: C.plot, font: { color: C.ink },
    margin: { l: 56, r: 16, t: 36, b: 42 },
    xaxis: { title: isPadMode ? 'East from Pad (m)' : 'East Error ΔE (m)', range: [-spanM, spanM], gridcolor: C.grid, zerolinecolor: C.zero },
    yaxis: { title: isPadMode ? 'North from Pad (m)' : 'North Error ΔN (m)', range: [-spanM, spanM], scaleanchor: 'x', scaleratio: 1, gridcolor: C.grid, zerolinecolor: C.zero },
    legend: { orientation: 'h', y: 1.03, yanchor: 'bottom', x: 0.0, font: { size: 10.2 } }
  }, plotCfg);
}

function _proj3d(p, az, el, dist = 5.4) {
  const ca = Math.cos(az), sa = Math.sin(az);
  const ce = Math.cos(el), se = Math.sin(el);
  const x1 = ca * p[0] - sa * p[1];
  const y1 = sa * p[0] + ca * p[1];
  const z1 = p[2];
  const y2 = ce * y1 - se * z1;
  const z2 = se * y1 + ce * z1;
  const k = dist / Math.max(dist - y2, 1.2);
  return [x1 * k, z2 * k, y2];
}

function renderDynamics3dPanel(d, subUiRev, plotCfg) {
  const panel = document.getElementById('dynamics3dPanel');
  if (!panel || !d || !d.cfg) return;
  const sc = d.cfg.scenario;
  const pov = d.pov_state || {};
  const R = pov.R_true || [[1,0,0],[0,1,0],[0,0,1]];
  const fdi = d.tetrad_fdi || { mode: 'NOMINAL_4GYRO', gdop_active: 1.5, parity_z: 0, fault_isolated: false, isolated_axis: -1, kill_axis: -1 };
  const miniPlotCfg = { responsive: true, displaylogo: false, displayModeBar: false, staticPlot: false };

  const buildFloorGrid = (az, el, z0) => {
    const gx = [], gy = [];
    for (let g = -1.5; g <= 1.501; g += 0.5) {
      const a1 = _proj3d([g, -1.5, z0], az, el), b1 = _proj3d([g, 1.5, z0], az, el);
      gx.push(a1[0], b1[0], null); gy.push(a1[1], b1[1], null);
      const a2 = _proj3d([-1.5, g, z0], az, el), b2 = _proj3d([1.5, g, z0], az, el);
      gx.push(a2[0], b2[0], null); gy.push(a2[1], b2[1], null);
    }
    return {
      type: 'scatter', mode: 'lines', name: 'Ref Plane',
      x: gx, y: gy,
      line: { color: themeMode === 'dark' ? 'rgba(236,238,242,0.09)' : 'rgba(22,27,34,0.09)', width: 1.0 },
      showlegend: false, hoverinfo: 'skip'
    };
  };

  // --- LEFT WIDGET (#5): Live 3D Force-Vector & Structural-Flex Vehicle Mini-Model (Zero-WebGL 3D Perspective Plotly) ---
  const notchOn = pov.flex_notch_on !== false;
  curBoosterFlexNotch = notchOn;
  const flexDeg = Number(pov.flex_amp_deg ?? (notchOn ? 0.35 : 1.6));
  const flexPhase = Number(pov.flex_phase_rad ?? 0);
  const thrPct = Number(pov.throttle_pct ?? 0);
  const gimDeg = Number(pov.gimbal_deg ?? 0);
  const finDeg = Number(pov.fin_defl_deg ?? 0);
  const gLoad = Number((d.kpi && d.kpi.g_load) ?? 1.0);
  const fVecB = Array.isArray(pov.force_vec_b) ? pov.force_vec_b : [0, 0, 1];
  const gVecB = Array.isArray(pov.gravity_vec_b) ? pov.gravity_vec_b : [0, 0, -1];

  const pillFlex = document.getElementById('pillFlexState');
  if (pillFlex) {
    pillFlex.textContent = notchOn
      ? ('NOTCH ON · CALM (' + flexDeg.toFixed(2) + '°)')
      : ('NOTCH OFF · 14.2/23.8 Hz FLEX (' + flexDeg.toFixed(2) + '°)');
    pillFlex.className = 'pill ' + (notchOn ? 'live' : 'warn');
  }
  const btnQuickN = document.getElementById('btnFlexNotchQuick');
  if (btnQuickN) {
    btnQuickN.textContent = notchOn ? 'Notch: ON' : 'Notch: OFF';
    btnQuickN.className = 'mini ' + (notchOn ? 'primary' : 'fault');
  }

  {
    const azF = flexOrbit.az, elF = flexOrbit.el;
    const pF = v => _proj3d(v, azF, elF);
    const flexTraces = [buildFloorGrid(azF, elF, -1.45)];
    const isVert = (sc === 'booster_rtls' || sc === 'lunar_lander');
    const bendAmp = Math.min(0.58, (notchOn ? 0.04 : 0.24) + flexDeg * (notchOn ? 0.03 : 0.16));
    const spX = [], spY = [], refX = [], refY = [];
    const nPts = 17;
    for (let i = 0; i < nPts; i++) {
      const s = -1.18 + (2.36 * i) / (nPts - 1);
      const uNorm = (i / (nPts - 1)) * 2 - 1;
      const d1 = bendAmp * Math.cos(Math.PI * 0.5 * uNorm) * Math.sin(flexPhase);
      const d2 = 0.40 * bendAmp * Math.sin(Math.PI * uNorm) * Math.cos(1.68 * flexPhase);
      const bPt = isVert ? [d1 + d2, 0.35 * d1, s] : [s, 0.35 * d1, d1 + d2];
      const rPt = isVert ? [0, 0, s] : [s, 0, 0];
      const qB = pF(_mulR3(R, bPt));
      const qR = pF(_mulR3(R, rPt));
      spX.push(qB[0]); spY.push(qB[1]);
      refX.push(qR[0]); refY.push(qR[1]);
    }
    flexTraces.push({
      type: 'scatter', mode: 'lines', name: 'Rigid Axis',
      x: refX, y: refY,
      line: { color: themeMode === 'dark' ? 'rgba(236,238,242,0.30)' : 'rgba(60,70,84,0.34)', width: 1.8, dash: 'dot' },
      hoverinfo: 'skip'
    });
    flexTraces.push({
      type: 'scatter', mode: 'lines',
      name: notchOn ? 'Airframe (Notch Calm)' : 'Airframe (14.2/23.8 Hz Flex!)',
      x: spX, y: spY,
      line: { color: notchOn ? '#2EC492' : '#F06A50', width: 6.0 }
    });

    // Wings / Grid-Fins / Struts with live control-surface deflection
    const ctrlX = [], ctrlY = [];
    const addCtrlSeg = (a, b) => {
      const qa = pF(_mulR3(R, a)), qb = pF(_mulR3(R, b));
      ctrlX.push(qa[0], qb[0], null); ctrlY.push(qa[1], qb[1], null);
    };
    const finRad = (finDeg * Math.PI) / 180.0;
    const fTilt = Math.sin(finRad) * 0.30;
    if (sc === 'booster_rtls') {
      for (let i = 0; i < 4; i++) {
        const a = (i * Math.PI) / 2;
        const ca = Math.cos(a), sa = Math.sin(a);
        addCtrlSeg([0.08 * ca, 0.08 * sa, 0.96], [0.58 * ca, 0.58 * sa, 0.96 + (i % 2 === 0 ? fTilt : -fTilt)]);
        addCtrlSeg([0, 0, -0.95], [0.58 * ca, 0.58 * sa, -1.32]);
      }
    } else if (sc === 'lunar_lander') {
      for (let i = 0; i < 4; i++) {
        const a = (i * Math.PI) / 2 + Math.PI / 4;
        const ca = Math.cos(a), sa = Math.sin(a);
        addCtrlSeg([0, 0, 0.32], [0.78 * ca, 0.78 * sa, -0.78]);
      }
    } else if (sc === 'hypersonic_hgv') {
      addCtrlSeg([1.22, 0, 0], [-0.92, -0.82, fTilt]);
      addCtrlSeg([1.22, 0, 0], [-0.92, 0.82, -fTilt]);
      addCtrlSeg([-0.92, -0.82, fTilt], [-0.92, 0.82, -fTilt]);
      addCtrlSeg([1.22, 0, 0], [-0.85, 0, 0.36]);
    } else {
      addCtrlSeg([0.28, 0, 0], [-0.45, -1.14, fTilt]);
      addCtrlSeg([0.28, 0, 0], [-0.45, 1.14, -fTilt]);
      addCtrlSeg([-0.82, 0, 0], [-1.08, 0, 0.54]);
    }
    flexTraces.push({
      type: 'scatter', mode: 'lines',
      name: 'Fins / Surfaces (' + finDeg.toFixed(1) + '°)',
      x: ctrlX, y: ctrlY,
      line: { color: '#4DA3FF', width: 3.4 }
    });

    const addProjArrow = (origW, vecW, name, tag, col, width, dash) => {
      const tipW = [origW[0] + vecW[0], origW[1] + vecW[1], origW[2] + vecW[2]];
      const q0 = pF(origW), q1 = pF(tipW);
      const dx = q1[0] - q0[0], dy = q1[1] - q0[1];
      const L2 = Math.hypot(dx, dy) || 1e-6;
      const ux = dx / L2, uy = dy / L2;
      const hL = Math.min(0.20, L2 * 0.28), hW = hL * 0.52;
      const wLx = q1[0] - ux * hL - uy * hW, wLy = q1[1] - uy * hL + ux * hW;
      const wRx = q1[0] - ux * hL + uy * hW, wRy = q1[1] - uy * hL - ux * hW;
      flexTraces.push({
        type: 'scatter', mode: 'lines', name,
        x: [q0[0], q1[0], null, wLx, q1[0], wRx],
        y: [q0[1], q1[1], null, wLy, q1[1], wRy],
        line: { color: col, width, dash: dash || 'solid' }
      });
      flexTraces.push({
        type: 'scatter', mode: 'text', name: tag,
        x: [q1[0] + ux * 0.16], y: [q1[1] + uy * 0.16],
        text: [tag],
        textfont: { size: 10.5, color: col },
        showlegend: false, hoverinfo: 'skip'
      });
    };

    if (isVert || thrPct > 2.0) {
      const tScale = 0.58 + 0.92 * Math.min(1.0, Math.max(thrPct, isVert ? 25 : 0) / 100.0);
      const gRad = (gimDeg * Math.PI) / 180.0;
      const nozB = isVert ? [0, 0, -1.14] : [-1.1, 0, 0];
      const thrB = isVert
        ? [Math.sin(gRad) * tScale, 0.35 * Math.sin(gRad) * tScale, -Math.cos(gRad) * tScale]
        : [-tScale, Math.sin(gRad) * tScale * 0.5, 0];
      addProjArrow(_mulR3(R, nozB), _mulR3(R, thrB), 'Thrust Gimbal (' + gimDeg.toFixed(1) + '° · ' + thrPct.toFixed(0) + '%)', 'TVC', '#F6C437', 4.2);
    }
    const fMag = Math.max(0.62, Math.min(1.48, 0.58 + 0.20 * gLoad));
    addProjArrow([0, 0, 0], _mulR3(R, [fVecB[0] * fMag, fVecB[1] * fMag, fVecB[2] * fMag]), 'Aero / Force (' + gLoad.toFixed(2) + ' g)', 'AERO', '#B084F5', 3.8);
    addProjArrow([0, 0, 0], _mulR3(R, [gVecB[0] * 1.05, gVecB[1] * 1.05, gVecB[2] * 1.05]), 'Gravity (g)', 'g', '#969EA9', 2.4, 'dash');

    Plotly.react('plotFlexModel', flexTraces, {
      paper_bgcolor: C.paper, plot_bgcolor: C.plot, font: { color: C.ink },
      margin: { l: 8, r: 8, t: 6, b: 42 },
      dragmode: false,
      xaxis: { range: [-2.4, 2.4], visible: false, fixedrange: true },
      yaxis: { range: [-2.1, 2.1], visible: false, scaleanchor: 'x', scaleratio: 1, fixedrange: true },
      annotations: [{
        xref: 'paper', yref: 'paper', x: 0.99, y: 0.02, xanchor: 'right', yanchor: 'bottom',
        text: 'Drag to 3D orbit · Dbl-click reset', showarrow: false,
        font: { size: 9.5, color: C.muted }
      }],
      legend: { orientation: 'h', y: -0.02, yanchor: 'top', x: 0.0, font: { size: 9.8, color: C.ink } }
    }, miniPlotCfg);
  }

  // --- RIGHT WIDGET (#6): Live 3D Redundant Gyro Constellation (4-Tetrad / 5-Pentad / 6-Dual-Box Parity FDI) ---
  const fdiArch = String(fdi.arch || 'tetrad_4');
  const nGyros = Number(fdi.n_gyros || 4);
  const pDim = Number(fdi.parity_dim || 1);
  const fdiMode = String(fdi.fault_mode || 'step');
  const isAmbig = Boolean(fdi.ambiguous);
  const killAx = Number(fdi.kill_axis ?? -1);
  const faultAx = fdi.fault_isolated
    ? Number(fdi.isolated_axis)
    : (killAx >= 0 && fdiMode !== 'ramp' ? killAx : -1);
  const faultedSet = new Set(Array.isArray(fdi.faulted_axes) ? fdi.faulted_axes.map(Number) : []);
  if (faultedSet.size === 0 && !isAmbig && faultAx >= 0) faultedSet.add(faultAx);
  const gdopVal = Number(fdi.gdop_active ?? (faultedSet.size > 0 ? 2.12 : 1.50));
  const pZ = Math.abs(Number(fdi.parity_z ?? 0));
  const pillTet = document.getElementById('pillTetrad3dState');
  if (pillTet) {
    if (isAmbig) {
      pillTet.textContent = '1D PARITY AMBIGUOUS · GDOP ' + gdopVal.toFixed(2) + ' · |z| ' + pZ.toFixed(1);
      pillTet.className = 'pill warn';
    } else if (fdiMode === 'box_a') {
      pillTet.textContent = 'BOX B ACTIVE (3G) · BOX A LOST · GDOP ' + gdopVal.toFixed(2);
      pillTet.className = 'pill mock';
    } else if (faultedSet.size > 0) {
      const healthyCnt = Math.max(0, nGyros - faultedSet.size);
      const isoTag = faultAx >= 0 ? ('G' + faultAx) : 'FAULT';
      pillTet.textContent = healthyCnt + '-GYRO ACTIVE · ' + isoTag + ' ISO · GDOP ' + gdopVal.toFixed(2) + ' · |z| ' + pZ.toFixed(1);
      pillTet.className = 'pill warn';
    } else {
      pillTet.textContent = nGyros + '-GYRO (' + pDim + 'D PARITY) · GDOP ' + gdopVal.toFixed(2) + ' · |z| ' + pZ.toFixed(2);
      pillTet.className = 'pill live';
    }
  }

  {
    const azT = tetradOrbit.az, elT = tetradOrbit.el;
    const pT = v => _proj3d(v, azT, elT);
    const s3 = 1.0 / Math.sqrt(3.0);
    const Ltet = 1.38;
    const hBody = (Array.isArray(fdi.axes_h) && fdi.axes_h.length === nGyros)
      ? fdi.axes_h.map(v => [Number(v[0]) * Ltet, Number(v[1]) * Ltet, Number(v[2]) * Ltet])
      : [
          [ s3 * Ltet,  s3 * Ltet,  s3 * Ltet],
          [ s3 * Ltet, -s3 * Ltet, -s3 * Ltet],
          [-s3 * Ltet,  s3 * Ltet, -s3 * Ltet],
          [-s3 * Ltet, -s3 * Ltet,  s3 * Ltet]
        ];
    const vertsW = hBody.map(v => _mulR3(R, v));
    const vertsP = vertsW.map(pT);
    const origP = pT([0, 0, 0]);
    const tetTraces = [buildFloorGrid(azT, elT, -1.45)];

    // 1) Equatorial 3D orientation ring (rotates with body XY plane)
    const eqX = [], eqY = [];
    for (let k = 0; k <= 36; k++) {
      const th = (2 * Math.PI * k) / 36;
      const qp = pT(_mulR3(R, [1.38 * Math.cos(th), 1.38 * Math.sin(th), 0]));
      eqX.push(qp[0]); eqY.push(qp[1]);
    }
    tetTraces.push({
      type: 'scatter', mode: 'lines', name: 'Body XY Ring',
      x: eqX, y: eqY,
      line: { color: themeMode === 'dark' ? 'rgba(77,163,255,0.22)' : 'rgba(30,77,140,0.22)', width: 1.3, dash: 'dot' },
      showlegend: false, hoverinfo: 'skip'
    });

    // 2) Architecture-specific wireframe
    if (fdiArch === 'pentad_5' && vertsP.length === 5) {
      const rx = [], ry = [];
      for (let i = 0; i < 5; i++) {
        const j = (i + 1) % 5;
        rx.push(vertsP[i][0], vertsP[j][0], null);
        ry.push(vertsP[i][1], vertsP[j][1], null);
      }
      tetTraces.push({
        type: 'scatter', mode: 'lines', name: 'Sturza 5-Cone Ring',
        x: rx, y: ry,
        line: { color: themeMode === 'dark' ? 'rgba(176,132,245,0.45)' : 'rgba(105,65,175,0.45)', width: 1.8 },
        hoverinfo: 'skip'
      });
    } else if (fdiArch === 'dual_box_6' && vertsP.length === 6) {
      const axX = [vertsP[0][0], vertsP[1][0], vertsP[2][0], vertsP[0][0]];
      const axY = [vertsP[0][1], vertsP[1][1], vertsP[2][1], vertsP[0][1]];
      const bxX = [vertsP[3][0], vertsP[4][0], vertsP[5][0], vertsP[3][0]];
      const bxY = [vertsP[3][1], vertsP[4][1], vertsP[5][1], vertsP[3][1]];
      tetTraces.push({
        type: 'scatter', mode: 'lines', name: fdiMode === 'box_a' ? 'Box A Frame (LOST)' : 'Box A Triad (G0–G2)',
        x: axX, y: axY,
        line: { color: fdiMode === 'box_a' ? 'rgba(240,106,80,0.55)' : 'rgba(46,196,146,0.42)', width: 1.7, dash: fdiMode === 'box_a' ? 'dot' : 'solid' },
        hoverinfo: 'skip'
      });
      tetTraces.push({
        type: 'scatter', mode: 'lines', name: 'Box B Triad (G3–G5)',
        x: bxX, y: bxY,
        fill: fdiMode === 'box_a' ? 'toself' : 'none',
        fillcolor: 'rgba(56,189,248,0.18)',
        line: { color: 'rgba(77,163,255,0.55)', width: fdiMode === 'box_a' ? 2.6 : 1.7 },
        hoverinfo: 'skip'
      });
    } else {
      const ex = [], ey = [];
      for (let i = 0; i < vertsP.length; i++) {
        for (let j = i + 1; j < vertsP.length; j++) {
          ex.push(vertsP[i][0], vertsP[j][0], null);
          ey.push(vertsP[i][1], vertsP[j][1], null);
        }
      }
      tetTraces.push({
        type: 'scatter', mode: 'lines', name: 'Tetrad Frame',
        x: ex, y: ey,
        line: { color: themeMode === 'dark' ? 'rgba(236,238,242,0.32)' : 'rgba(60,70,84,0.34)', width: 1.6 },
        hoverinfo: 'skip'
      });
    }

    // 3) Healthy / ambiguous / faulted sensing axes
    const okX = [], okY = [], okTipX = [], okTipY = [], okLbl = [];
    const healthyIdx = [];
    for (let i = 0; i < vertsP.length; i++) {
      if (faultedSet.has(i)) continue;
      healthyIdx.push(i);
      okX.push(origP[0], vertsP[i][0], null);
      okY.push(origP[1], vertsP[i][1], null);
      okTipX.push(vertsP[i][0]); okTipY.push(vertsP[i][1]);
      okLbl.push('G' + i);
    }
    if (fdiArch === 'tetrad_4' && faultedSet.size === 1 && healthyIdx.length === 3) {
      const a = vertsP[healthyIdx[0]], b = vertsP[healthyIdx[1]], c = vertsP[healthyIdx[2]];
      tetTraces.push({
        type: 'scatter', mode: 'lines', name: 'Active 3-Gyro Triad Plane',
        x: [a[0], b[0], c[0], a[0]],
        y: [a[1], b[1], c[1], a[1]],
        fill: 'toself',
        fillcolor: 'rgba(56,189,248,0.16)',
        line: { color: '#38BDF8', width: 2.6 }
      });
    } else if (fdiArch === 'pentad_5' && faultedSet.size === 1 && healthyIdx.length === 4) {
      const px = healthyIdx.map(i => vertsP[i][0]).concat([vertsP[healthyIdx[0]][0]]);
      const py = healthyIdx.map(i => vertsP[i][1]).concat([vertsP[healthyIdx[0]][1]]);
      tetTraces.push({
        type: 'scatter', mode: 'lines', name: 'Active 4-Gyro Sub-Cone',
        x: px, y: py,
        fill: 'toself',
        fillcolor: 'rgba(56,189,248,0.14)',
        line: { color: '#38BDF8', width: 2.4 }
      });
    }
    const okColor = isAmbig ? '#E8B339' : '#2EC492';
    const okLegend = isAmbig
      ? '1D Parity Ambiguous (All 4 |v_k|=0.50)'
      : (faultedSet.size > 0
        ? ('Healthy ' + healthyIdx.length + '-Gyro Set (GDOP ' + gdopVal.toFixed(2) + ')')
        : (nGyros + ' Gyros Nominal (GDOP ' + gdopVal.toFixed(2) + ')'));
    tetTraces.push({
      type: 'scatter', mode: 'lines',
      name: okLegend,
      x: okX, y: okY,
      line: { color: okColor, width: 4.4 }
    });
    tetTraces.push({
      type: 'scatter', mode: 'markers+text', name: 'Healthy Axes',
      x: okTipX, y: okTipY, text: okLbl,
      textposition: 'top center',
      textfont: { size: 11.5, color: okColor },
      marker: { size: 10, color: okColor, line: { color: C.markerRing, width: 1.8 } },
      showlegend: false
    });

    if (isAmbig && killAx >= 0 && killAx < vertsP.length) {
      const rv = vertsP[killAx];
      tetTraces.push({
        type: 'scatter', mode: 'markers+text',
        name: 'True Ramp Axis G' + killAx + ' (Unisolated)',
        x: [rv[0]], y: [rv[1]],
        text: ['G' + killAx + ' RAMP?'],
        textposition: 'bottom center',
        textfont: { size: 11.5, color: '#F06A50' },
        marker: { size: 14, color: 'rgba(240,106,80,0.28)', symbol: 'diamond', line: { color: '#F06A50', width: 2.2 } }
      });
    }

    if (faultedSet.size > 0) {
      const fx = [], fy = [], fTipX = [], fTipY = [], fLbl = [];
      faultedSet.forEach(idx => {
        if (idx >= 0 && idx < vertsP.length) {
          fx.push(origP[0], vertsP[idx][0], null);
          fy.push(origP[1], vertsP[idx][1], null);
          fTipX.push(vertsP[idx][0]);
          fTipY.push(vertsP[idx][1]);
          fLbl.push(fdiMode === 'box_a' ? ('G' + idx + ' LOST') : ('G' + idx + ' FAULT'));
        }
      });
      tetTraces.push({
        type: 'scatter', mode: 'lines',
        name: fdiMode === 'box_a' ? 'Box A Lost (G0–G2)' : ('Faulted G' + [...faultedSet].join(',G') + ' (Isolated)'),
        x: fx, y: fy,
        line: { color: '#F06A50', width: 5.2, dash: 'dash' }
      });
      tetTraces.push({
        type: 'scatter', mode: 'markers+text', name: 'Faulted Tips',
        x: fTipX, y: fTipY, text: fLbl,
        textposition: 'top center',
        textfont: { size: 11.5, color: '#F06A50' },
        marker: { size: 13, color: '#F06A50', symbol: 'diamond', line: { color: '#FFFFFF', width: 1.5 } },
        showlegend: false
      });
    }

    // Center hub + Body +X nose indicator
    const noseP = pT(_mulR3(R, [0.82, 0, 0]));
    tetTraces.push({
      type: 'scatter', mode: 'lines+markers', name: 'Body +X',
      x: [origP[0], noseP[0]], y: [origP[1], noseP[1]],
      line: { color: '#4DA3FF', width: 2.6 },
      marker: { size: [7, 6], color: '#4DA3FF' },
      showlegend: false
    });

    Plotly.react('plotTetrad3d', tetTraces, {
      paper_bgcolor: C.paper, plot_bgcolor: C.plot, font: { color: C.ink },
      margin: { l: 8, r: 8, t: 6, b: 42 },
      dragmode: false,
      xaxis: { range: [-2.4, 2.4], visible: false, fixedrange: true },
      yaxis: { range: [-2.1, 2.1], visible: false, scaleanchor: 'x', scaleratio: 1, fixedrange: true },
      annotations: [{
        xref: 'paper', yref: 'paper', x: 0.99, y: 0.02, xanchor: 'right', yanchor: 'bottom',
        text: 'Drag to 3D orbit · Click G0–G' + (nGyros - 1) + ' or Slow Ramp', showarrow: false,
        font: { size: 9.5, color: C.muted }
      }],
      legend: { orientation: 'h', y: -0.02, yanchor: 'top', x: 0.0, font: { size: 9.8, color: C.ink } }
    }, miniPlotCfg);
  }
}

// Viewport-Only Chart Scheduler (IntersectionObserver) + Input-Priority Guard + Slim Poll Cache
const visiblePlots = new Set(['plotMap', 'plotPov']);
const initializedPlots = new Set();
let last3dRestyleMs = 0;
let uiBusyUntil = 0;
let scrollCatchupRaf = 0;
let cachedStaticRgen = -1;
let cachedStaticPlan = null;
let cachedStaticMarsAero = null;
let cachedStaticMarsBplane = null;
let lastRenderedSeq = -1;

function isPlotVis(id) {
  return visiblePlots.size === 0 || visiblePlots.has(id);
}
function shouldDrawPlot(id) {
  if (!initializedPlots.has(id)) {
    initializedPlots.add(id);
    return true;
  }
  return isPlotVis(id);
}
function isUiBusy() {
  return performance.now() < uiBusyUntil;
}
function markUiBusy(ms = 320) {
  uiBusyUntil = Math.max(uiBusyUntil, performance.now() + ms);
}
document.addEventListener('mousedown', e => {
  if (e.target && (e.target.tagName === 'SELECT' || e.target.tagName === 'INPUT')) markUiBusy(420);
}, { passive: true });
document.addEventListener('input', e => {
  if (e.target && e.target.type === 'range') markUiBusy(260);
}, { passive: true });

if (typeof IntersectionObserver !== 'undefined') {
  const plotObs = new IntersectionObserver(entries => {
    let becameVis = false;
    for (const en of entries) {
      const id = en.target.id;
      if (en.isIntersecting) {
        if (!visiblePlots.has(id)) {
          visiblePlots.add(id);
          becameVis = true;
        }
      } else {
        visiblePlots.delete(id);
      }
    }
    if (becameVis && lastState && !scrollCatchupRaf) {
      scrollCatchupRaf = requestAnimationFrame(() => {
        scrollCatchupRaf = 0;
        if (lastState) renderState(lastState);
      });
    }
  }, { rootMargin: '120px 0px' });
  [
    'plotMap', 'plotPov', 'plotFtLeft', 'plotFtRight',
    'plotFlexModel', 'plotTetrad3d', 'plotPl', 'plotErr',
    'plotPosMeas', 'plotRateMeas', 'plotAdev', 'plotIrPerf'
  ].forEach(id => {
    const el = document.getElementById(id);
    if (el) plotObs.observe(el);
  });
}

// === 4-Tab Workspace Switcher + All-Panels Scroll Toggle ===
let activeWorkspaceTab = 'flight';
let workspaceAllMode = false;
const TAB_PLOT_IDS = {
  flight: ['plotMap', 'plotPov'],
  telemetry: ['plotFtLeft', 'plotFtRight', 'plotFlexModel', 'plotTetrad3d', 'plotErr', 'plotPl', 'plotPosMeas', 'plotRateMeas'],
  bench: ['plotAdev', 'plotIrPerf'],
  guide: []
};
function _refreshVisibleTabPlots() {
  const idsToRefresh = workspaceAllMode
    ? Object.values(TAB_PLOT_IDS).flat()
    : (TAB_PLOT_IDS[activeWorkspaceTab] || []);
  idsToRefresh.forEach(id => visiblePlots.add(id));
  requestAnimationFrame(() => {
    if (lastState) renderState(lastState);
    if (typeof Plotly !== 'undefined' && Plotly.Plots && Plotly.Plots.resize) {
      idsToRefresh.forEach(id => {
        const el = document.getElementById(id);
        if (el && el.querySelector('.plot-container')) {
          try { Plotly.Plots.resize(el); } catch (_) {}
        }
      });
    }
  });
}
function setWorkspaceTab(tab) {
  if (!TAB_PLOT_IDS[tab]) tab = 'flight';
  activeWorkspaceTab = tab;
  workspaceAllMode = false;
  const pw = document.querySelector('.page-wrap');
  if (pw) pw.classList.remove('ws-all-mode');
  const btnAll = document.getElementById('btnTabAll');
  if (btnAll) {
    btnAll.classList.remove('active');
    btnAll.textContent = 'All Panels: OFF';
  }
  document.querySelectorAll('.ws-tab[data-ws-tab]').forEach(btn => {
    const isAct = btn.getAttribute('data-ws-tab') === tab;
    btn.classList.toggle('active', isAct);
    btn.setAttribute('aria-selected', isAct ? 'true' : 'false');
  });
  document.querySelectorAll('.ws-pane[data-ws-pane]').forEach(pane => {
    pane.classList.toggle('active', pane.getAttribute('data-ws-pane') === tab);
  });
  _refreshVisibleTabPlots();
}
document.querySelectorAll('.ws-tab[data-ws-tab]').forEach(btn => {
  btn.addEventListener('click', () => setWorkspaceTab(btn.getAttribute('data-ws-tab')));
});
const btnTabAll = document.getElementById('btnTabAll');
if (btnTabAll) {
  btnTabAll.addEventListener('click', () => {
    workspaceAllMode = !workspaceAllMode;
    const pw = document.querySelector('.page-wrap');
    if (pw) pw.classList.toggle('ws-all-mode', workspaceAllMode);
    btnTabAll.classList.toggle('active', workspaceAllMode);
    btnTabAll.textContent = workspaceAllMode ? 'All Panels: ON' : 'All Panels: OFF';
    _refreshVisibleTabPlots();
  });
}

// Live keyboard-shortcut bar (1-4 tabs, Space pause/resume, R rewind, A all panels, D theme)
function _flashKbdHint(id) {
  const el = document.getElementById(id);
  if (!el) return;
  el.classList.remove('kbd-hit');
  void el.offsetWidth;
  el.classList.add('kbd-hit');
  clearTimeout(el._hitTimer);
  el._hitTimer = setTimeout(() => el.classList.remove('kbd-hit'), 260);
}
const _kbdBindings = [
  ['kbdSpace', 'btnPause'],
  ['kbdRewind', 'btnRewind'],
  ['kbdAll', 'btnTabAll'],
  ['kbdTheme', 'btnTheme']
];
_kbdBindings.forEach(([kbdId, btnId]) => {
  const kEl = document.getElementById(kbdId);
  if (kEl) {
    kEl.addEventListener('click', () => {
      const b = document.getElementById(btnId);
      if (b) b.click();
      _flashKbdHint(kbdId);
    });
  }
});
window.addEventListener('keydown', e => {
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  const tgt = e.target;
  const tag = tgt && tgt.tagName ? tgt.tagName.toUpperCase() : '';
  if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA' || (tgt && tgt.isContentEditable)) return;
  const key = e.key;
  if (key === '1') {
    e.preventDefault();
    setWorkspaceTab('flight');
    _flashKbdHint('kbdTabs');
  } else if (key === '2') {
    e.preventDefault();
    setWorkspaceTab('telemetry');
    _flashKbdHint('kbdTabs');
  } else if (key === '3') {
    e.preventDefault();
    setWorkspaceTab('bench');
    _flashKbdHint('kbdTabs');
  } else if (key === '4') {
    e.preventDefault();
    setWorkspaceTab('guide');
    _flashKbdHint('kbdTabs');
  } else if (e.code === 'Space' || key === ' ') {
    if (tag === 'BUTTON') return;
    e.preventDefault();
    const b = document.getElementById('btnPause');
    if (b) b.click();
    _flashKbdHint('kbdSpace');
  } else if (key === 'r' || key === 'R') {
    e.preventDefault();
    const b = document.getElementById('btnRewind');
    if (b) b.click();
    _flashKbdHint('kbdRewind');
  } else if (key === 'a' || key === 'A') {
    e.preventDefault();
    const b = document.getElementById('btnTabAll');
    if (b) b.click();
    _flashKbdHint('kbdAll');
  } else if (key === 'd' || key === 'D') {
    e.preventDefault();
    const b = document.getElementById('btnTheme');
    if (b) b.click();
    _flashKbdHint('kbdTheme');
  }
});

async function poll() {
  try {
    const opts = { cache: 'no-store' };
    if (typeof AbortSignal !== 'undefined' && AbortSignal.timeout) {
      opts.signal = AbortSignal.timeout(3000);
    }
    const qs = '?slim=1&rgen=' + cachedStaticRgen + '&since_seq=' + lastRenderedSeq + '&hist_limit=160';
    const r = await fetch('/api/state' + qs, opts);
    if (r.ok) {
      const d = await r.json();
      if (d && d.unchanged) {
        if (d.cfg) syncDropdowns(d.cfg);
      } else if (d && d.seq !== undefined) {
        const rg = Number(d.reset_gen || 0);
        if (d.plan) {
          cachedStaticRgen = rg;
          cachedStaticPlan = d.plan;
          cachedStaticMarsAero = (d.mars_moi && d.mars_moi.aerobraking) ? d.mars_moi.aerobraking : null;
          cachedStaticMarsBplane = (d.mars_moi && d.mars_moi.bplane) ? d.mars_moi.bplane : null;
        } else if (rg === cachedStaticRgen && cachedStaticPlan) {
          d.plan = cachedStaticPlan;
          if (d.mars_moi) {
            if (!d.mars_moi.aerobraking && cachedStaticMarsAero) d.mars_moi.aerobraking = cachedStaticMarsAero;
            if (!d.mars_moi.bplane && cachedStaticMarsBplane) d.mars_moi.bplane = cachedStaticMarsBplane;
          }
        }
        lastRenderedSeq = Number(d.seq || 0);
        await new Promise(resolve => requestAnimationFrame(() => {
          renderState(d);
          resolve();
        }));
      }
    }
  } catch (e) {
    if (e && e.name !== 'AbortError') console.error('[IMU HOOTL poll]', e);
  }
  setTimeout(poll, 160);
}
poll();
