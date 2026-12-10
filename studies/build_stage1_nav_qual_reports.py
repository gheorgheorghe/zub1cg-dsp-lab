#!/usr/bin/env python3
"""Build Observatory-Light interactive Plotly.js HTML reports for the live
ZUBoard 1CG Stage 1 v4 Navigation-Grade Qualification campaigns:
  1. studies/stage1_gyrocompass_northfinding.html
  2. studies/stage1_dynamics_bode_sf_coning.html
  3. studies/stage1_60min_ieee952_bathtub.html
"""
from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "studies" / "hil_datasets"
OUT_DIR = ROOT / "studies"

CSS_SHARED = """
  :root {
    --bg: #FAF9F6; --surface: #FFFFFF; --border: #E2DFD7;
    --ink: #161B22; --muted: #5C6778;
    --accent: #1E4D8C; --ok: #157F5B; --warn: #C48A14; --err: #C84B28; --purple: #7A4B94;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg); color: var(--ink); line-height: 1.55;
  }
  .wrap { max-width: 1180px; margin: 0 auto; padding: 28px 20px 56px; }
  header { border-bottom: 1px solid var(--border); padding-bottom: 16px; margin-bottom: 22px; }
  h1 { margin: 0 0 8px; font-size: 1.62rem; letter-spacing: -0.02em; }
  .subtitle { color: var(--muted); margin: 0; font-size: 0.95rem; }
  .kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; margin: 20px 0 26px; }
  .kpi { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }
  .kpi .label { font-size: 0.76rem; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); }
  .kpi .val { font-size: 1.42rem; font-weight: 700; margin-top: 4px; color: var(--accent); font-variant-numeric: tabular-nums; }
  .kpi .val.ok { color: var(--ok); }
  .kpi .val.err { color: var(--err); }
  .kpi .note { font-size: 0.82rem; color: var(--muted); margin-top: 3px; }
  .card { background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 20px 22px; margin-bottom: 22px; }
  .card h2 { margin: 0 0 8px; font-size: 1.16rem; }
  .card p { margin: 0 0 12px; color: #2D3643; font-size: 0.95rem; }
  .plot { width: 100%; height: 410px; }
  .plot-tall { width: 100%; height: 470px; }
  table { width: 100%; border-collapse: collapse; font-size: 0.89rem; margin-top: 8px; }
  th, td { border-bottom: 1px solid var(--border); padding: 8px 10px; text-align: left; font-variant-numeric: tabular-nums; }
  th { color: var(--muted); font-weight: 600; background: #F5F3EE; }
  .pill { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 0.78rem; font-weight: 600; background: #E7F4EE; color: #0F6045; }
  .pill.err { background: #FDECE8; color: #9E3014; }
  .two-col { display: grid; grid-template-columns: 1fr 1fr; gap: 18px; }
  @media (max-width: 920px) { .two-col { grid-template-columns: 1fr; } }
"""

JS_BASE = """
const BASE = {
  paper_bgcolor: '#FFFFFF',
  plot_bgcolor: '#FFFFFF',
  font: { color: '#161B22', family: '-apple-system, BlinkMacSystemFont, Segoe UI, sans-serif', size: 12 },
  margin: { l: 64, r: 24, t: 28, b: 48 },
  legend: { orientation: 'h', y: 1.13, x: 0 },
  xaxis: { gridcolor: '#E8E5DD', linecolor: '#C9C4B8', zeroline: false },
  yaxis: { gridcolor: '#E8E5DD', linecolor: '#C9C4B8', zeroline: false }
};
const CFG = { responsive: true, displaylogo: false };
"""


def build_gyrocompass_report() -> Path | None:
    src = DATA_DIR / "stage1_gyrocompass_live.json"
    if not src.is_file():
        return None
    d = json.loads(src.read_text())
    ab = d["ctrl10_off_ab"]
    mean_lat = sum(r["est_lat_deg"] for r in d["static_runs"]) / len(d["static_runs"])
    mean_om = sum(r["est_omega_earth_dph"] for r in d["static_runs"]) / len(d["static_runs"])

    rows_html = []
    for sr, mr in zip(d["static_runs"], d["maytag_runs"]):
        rows_html.append(
            f"<tr>"
            f"<td>{sr['true_az_deg']:.1f}°</td>"
            f"<td>{sr['est_az_deg']:.2f}°</td>"
            f"<td><strong>{sr['hdg_err_deg']:+.3f}°</strong> ({sr['hdg_err_mrad']:+.2f} mrad)</td>"
            f"<td>{mr['est_az_deg']:.2f}°</td>"
            f"<td><span class=\"pill\">{mr['hdg_err_deg']:+.3f}° ({mr['hdg_err_mrad']:+.2f} mrad)</span></td>"
            f"<td>[{mr['est_horiz_bias_dph'][0]:+.3f}, {mr['est_horiz_bias_dph'][1]:+.3f}] dph</td>"
            f"<td>{sr['est_lat_deg']:.2f}° N</td>"
            f"</tr>"
        )
    rows_html.append(
        f"<tr>"
        f"<td>{ab['true_az_deg']:.1f}° (CTRL[10]=0)</td>"
        f"<td>{ab['est_az_deg']:.2f}°</td>"
        f"<td><span class=\"pill err\">{ab['hdg_err_deg']:+.2f}° ({ab['hdg_err_mrad']:+.0f} mrad)</span></td>"
        f"<td>—</td><td>Aliased -9.8 dph wave</td>"
        f"<td>mean=[{ab['meas_mean_dph'][0]:+.2f}, {ab['meas_mean_dph'][1]:+.2f}] dph</td>"
        f"<td>Invalid</td>"
        f"</tr>"
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Stage 1 v4 Live Silicon Earth-Rate Gyrocompassing (True North-Finding)</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>{CSS_SHARED}</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>Live ZUBoard 1CG Earth-Rate Gyrocompassing (True North-Finding)</h1>
    <p class="subtitle">
      Three-axis hardware-in-the-loop north-finding on the 200 MHz triad bitstream, comparing static alignment,
      two-position indexing, and hardware double-carrier notch gating against true Earth rotation.
    </p>
  </header>

  <div class="kpi-grid">
    <div class="kpi">
      <div class="label">Static 180 s RMS Heading Error</div>
      <div class="val ok">{d['static_rms_err_deg']:.3f}°</div>
      <div class="note">{d['static_rms_err_mrad']:.2f} mrad across 4 azimuths</div>
    </div>
    <div class="kpi">
      <div class="label">Maytag 0°/180° RMS Error</div>
      <div class="val ok">{d['maytag_rms_err_deg']:.3f}°</div>
      <div class="note">{d['maytag_rms_err_mrad']:.2f} mrad · cancels residual bias</div>
    </div>
    <div class="kpi">
      <div class="label">CTRL[10] = 0 Alias Failure</div>
      <div class="val err">{abs(ab['hdg_err_deg']):.2f}°</div>
      <div class="note">22 kHz beat ruins 1 kHz osr=1 north-finding</div>
    </div>
    <div class="kpi">
      <div class="label">Recovered Earth Rate &amp; Latitude</div>
      <div class="val">{mean_om:.2f} dph</div>
      <div class="note">{mean_lat:.2f}° N vs. {d['latitude_deg']:.2f}° N truth</div>
    </div>
  </div>

  <div class="card">
    <h2>1. Live Silicon Compass Rose &amp; Horizontal Earth-Rate Vector</h2>
    <p>
      Earth rotation projects a horizontal component onto the body north and east axes while the vertical
      axis measures local latitude. With the hardware comb notch enabled, all four live azimuths lock directly
      onto their injected true headings while disabling the notch pulls the heading vector tens of degrees off north.
    </p>
    <div id="plot_polar" class="plot-tall"></div>
  </div>

  <div class="card">
    <h2>2. Heading Accuracy vs. Alignment Dwell Time</h2>
    <p>
      As integration time grows, white angle random walk averages down along the theoretical Cramér-Rao slope.
      Two-position indexing flips the sensor by half a turn to cancel fixed horizontal bias, keeping the heading
      error tracking the random-walk floor across the full alignment window.
    </p>
    <div id="plot_conv" class="plot"></div>
  </div>

  <div class="card">
    <h2>3. Live Silicon Spot Check at 37° Azimuth: Hardware Notch ON vs. OFF</h2>
    <p>
      Sampling at one kilohertz avoids wideband lock-in noise folding but lands on an exact submultiple of
      the double-carrier ripple. Turning off the hardware comb notch injects a slow common-mode offset into
      both horizontal channels that corrupts north-finding, whereas enabling the notch keeps both channels
      centered cleanly on the injected Earth rate.
    </p>
    <div id="plot_ab" class="plot"></div>
  </div>

  <div class="card">
    <h2>4. Full Live-Silicon Gyrocompassing Summary</h2>
    <table>
      <thead>
        <tr>
          <th>True Azimuth</th>
          <th>Static Est.</th>
          <th>Static Error (180 s)</th>
          <th>Maytag Est.</th>
          <th>Maytag Error (90+90 s)</th>
          <th>Recovered Horiz. Bias</th>
          <th>Est. Latitude</th>
        </tr>
      </thead>
      <tbody>
        {''.join(rows_html)}
      </tbody>
    </table>
  </div>
</div>

<script>
const D = {json.dumps(d)};
{JS_BASE}

// 1. Polar Compass Rose
const trueAz = D.static_runs.map(r => r.true_az_deg);
const staticAz = D.static_runs.map(r => r.est_az_deg);
const maytagAz = D.maytag_runs.map(r => r.est_az_deg);
const trueR = trueAz.map(() => D.omega_horiz_dph);
const staticR = D.static_runs.map(r => Math.hypot(r.meas_mean_dph[0], r.meas_mean_dph[1]));
const maytagR = maytagAz.map(() => D.omega_horiz_dph);
const abR = Math.hypot(D.ctrl10_off_ab.meas_mean_dph[0], D.ctrl10_off_ab.meas_mean_dph[1]);

Plotly.newPlot('plot_polar', [
  {{ type: 'scatterpolar', r: trueR, theta: trueAz, mode: 'markers', name: 'Injected True Azimuth',
     marker: {{ color: '#161B22', size: 13, symbol: 'circle-open', line: {{ width: 2.5 }} }} }},
  {{ type: 'scatterpolar', r: staticR, theta: staticAz, mode: 'markers', name: 'Live Static 180 s (CTRL[10]=1)',
     marker: {{ color: '#1E4D8C', size: 10, symbol: 'circle' }} }},
  {{ type: 'scatterpolar', r: maytagR, theta: maytagAz, mode: 'markers', name: 'Live Maytag 0°/180° (CTRL[10]=1)',
     marker: {{ color: '#157F5B', size: 10, symbol: 'diamond' }} }},
  {{ type: 'scatterpolar', r: [0, abR], theta: [0, D.ctrl10_off_ab.est_az_deg], mode: 'lines+markers',
     name: 'Live CTRL[10]=0 Failure (True 37°)', line: {{ color: '#C84B28', width: 2.8, dash: 'dash' }},
     marker: {{ color: '#C84B28', size: 11, symbol: 'x' }} }}
], {{
  paper_bgcolor: '#FFFFFF',
  font: BASE.font,
  margin: {{ l: 40, r: 40, t: 48, b: 40 }},
  legend: {{ orientation: 'h', y: 1.12, x: 0 }},
  polar: {{
    bgcolor: '#FFFFFF',
    angularaxis: {{ direction: 'clockwise', rotation: 90, gridcolor: '#E8E5DD', linecolor: '#C9C4B8' }},
    radialaxis: {{ title: 'Horizontal Rate (dph)', gridcolor: '#E8E5DD', linecolor: '#C9C4B8', rangemode: 'tozero' }}
  }}
}}, CFG);

// 2. Convergence vs Alignment Time
const staticRmsT = D.crlb_times_s.map((_, j) => Math.sqrt(
  D.static_runs.reduce((acc, r) => acc + r.hdg_err_vs_t_deg[j] ** 2, 0) / D.static_runs.length
));
const mtTimes = D.maytag_runs[0].eval_times_s;
const maytagRmsT = mtTimes.map((_, j) => Math.sqrt(
  D.maytag_runs.reduce((acc, r) => acc + r.hdg_err_vs_t_deg[j] ** 2, 0) / D.maytag_runs.length
));
const abAbsT = D.ctrl10_off_ab.hdg_err_vs_t_deg.map(v => Math.abs(v));

Plotly.newPlot('plot_conv', [
  {{ x: D.crlb_times_s, y: abAbsT, name: 'Live CTRL[10]=0 (1 kHz Alias)', mode: 'lines+markers',
     line: {{ color: '#C84B28', width: 2.5 }}, marker: {{ size: 7 }} }},
  {{ x: D.crlb_times_s, y: staticRmsT, name: 'Live Static Dwell RMS (CTRL[10]=1)', mode: 'lines+markers',
     line: {{ color: '#1E4D8C', width: 2.8 }}, marker: {{ size: 7 }} }},
  {{ x: mtTimes, y: maytagRmsT, name: 'Live Maytag 0°/180° RMS (CTRL[10]=1)', mode: 'lines+markers',
     line: {{ color: '#157F5B', width: 3.0 }}, marker: {{ size: 8, symbol: 'diamond' }} }},
  {{ x: D.crlb_times_s, y: D.crlb_err_deg, name: 'Theoretical ARW Cramér-Rao Bound', mode: 'lines',
     line: {{ color: '#7A4B94', width: 1.8, dash: 'dash' }} }}
], {{
  ...BASE,
  xaxis: {{ ...BASE.xaxis, type: 'log', title: 'Total Alignment Dwell Time (s)' }},
  yaxis: {{ ...BASE.yaxis, type: 'log', title: 'Heading Error RMS (deg)' }}
}}, CFG);

// 3. Spot check 37 deg horizontal rates
const run37 = D.static_runs.find(r => r.true_az_deg === 37.0);
Plotly.newPlot('plot_ab', [
  {{ x: run37.t_10s, y: run37.wx_10s_dph, name: 'ω_x (CTRL[10]=1)', mode: 'lines+markers', line: {{ color: '#1E4D8C', width: 2.4 }} }},
  {{ x: run37.t_10s, y: run37.wy_10s_dph, name: 'ω_y (CTRL[10]=1)', mode: 'lines+markers', line: {{ color: '#157F5B', width: 2.4 }} }},
  {{ x: D.ctrl10_off_ab.t_10s, y: D.ctrl10_off_ab.wx_10s_dph, name: 'ω_x (CTRL[10]=0, Aliased)', mode: 'lines+markers', line: {{ color: '#C84B28', width: 2.2, dash: 'dot' }} }},
  {{ x: D.ctrl10_off_ab.t_10s, y: D.ctrl10_off_ab.wy_10s_dph, name: 'ω_y (CTRL[10]=0, Aliased)', mode: 'lines+markers', line: {{ color: '#C48A14', width: 2.2, dash: 'dot' }} }}
], {{
  ...BASE,
  xaxis: {{ ...BASE.xaxis, title: 'Dwell Time (s)' }},
  yaxis: {{ ...BASE.yaxis, title: '10-Second Mean Rate (deg/hr)' }},
  shapes: [
    {{ type: 'line', x0: 0, x1: 180, y0: run37.true_dph[0], y1: run37.true_dph[0], line: {{ color: '#1E4D8C', width: 1.2, dash: 'dash' }} }},
    {{ type: 'line', x0: 0, x1: 180, y0: run37.true_dph[1], y1: run37.true_dph[1], line: {{ color: '#157F5B', width: 1.2, dash: 'dash' }} }}
  ]
}}, CFG);
</script>
</body>
</html>
"""
    out = OUT_DIR / "stage1_gyrocompass_northfinding.html"
    out.write_text(html)
    print(f"Wrote {out} ({out.stat().st_size:,} bytes)")
    return out


def build_dynamics_coning_report() -> Path | None:
    src = DATA_DIR / "stage1_dynamics_coning_live.json"
    if not src.is_file():
        return None
    d = json.loads(src.read_text())
    sf = d["scale_factor"]
    gd = d["ctrl10_group_delay_100hz"]
    k_off = d["slew_kick_ab"]["ctrl11_off"]
    k_on = d["slew_kick_ab"]["ctrl11_on"]
    c40 = [r for r in d["coning"] if r["freq_hz"] == 40.0][0]
    b100 = [r for r in d["bode"] if r["freq_hz"] == 100.0][0]

    coning_rows_html = []
    for r in d["coning"]:
        coning_rows_html.append(
            f"<tr>"
            f"<td>{r['freq_hz']:.0f} Hz</td>"
            f"<td>{r['amp_dps']:.0f} dps ({r['cone_half_angle_mrad']:.2f} mrad)</td>"
            f"<td>{r['theo_coning_dph']:.2f} dph</td>"
            f"<td>{r['ff_naive_drift_dph']:+.2f} dph</td>"
            f"<td>{r['ftr_bortz_drift_dph']:+.2f} dph</td>"
            f"<td><span class=\"pill\">{r['ff_bortz_drift_dph']:+.2f} dph</span></td>"
            f"</tr>"
        )

    bode_rows_html = []
    for r in d["bode"]:
        bode_rows_html.append(
            f"<tr>"
            f"<td>{r['freq_hz']:.1f} Hz</td>"
            f"<td>{r['ftr_mag_db']:+.2f} dB</td>"
            f"<td>{r['ftr_phase_deg']:+.2f}°</td>"
            f"<td><strong>{r['ff_mag_db']:+.2f} dB</strong></td>"
            f"<td><strong>{r['ff_phase_deg']:+.2f}°</strong></td>"
            f"</tr>"
        )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Stage 1 v4 Live Silicon Bode, Scale-Factor Linearity &amp; 3-Axis Coning</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>{CSS_SHARED}</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>Stage 1 v4 Live Dynamic Bode, Scale-Factor Linearity &amp; 3-Axis Coning</h1>
    <p class="subtitle">
      End-to-end dynamic qualification on live 200 MHz triad silicon covering closed-loop bandwidth,
      full-scale linearity, high-slew quadrature protection, and non-commutative three-axis coning motion.
    </p>
  </header>

  <div class="kpi-grid">
    <div class="kpi">
      <div class="label">100 Hz Feedforward Gain</div>
      <div class="val ok">{b100['ff_mag_db']:+.2f} dB</div>
      <div class="note">vs. {b100['ftr_mag_db']:+.2f} dB raw FTR · CTRL[10] delay {gd['implied_delay_us']:.1f} µs</div>
    </div>
    <div class="kpi">
      <div class="label">Scale-Factor Nonlinearity</div>
      <div class="val ok">{sf['max_nonlinearity_ppm_fs']:.1f} ppm</div>
      <div class="note">Max residual across ±500 dps (RMS {sf['rms_nonlinearity_ppm_fs']:.1f} ppm)</div>
    </div>
    <div class="kpi">
      <div class="label">±400 dps Slew Peak Error (FF)</div>
      <div class="val ok">{k_on['ff_peak_err_dps']:.1f} dps</div>
      <div class="note">vs. {k_off['ff_peak_err_dps']:.1f} dps CTRL[11]=0 · held {k_on['hold_frames']} frames</div>
    </div>
    <div class="kpi">
      <div class="label">40 Hz Coning Drift (FF + Bortz)</div>
      <div class="val ok">{c40['ff_bortz_drift_dph']:+.2f} dph</div>
      <div class="note">vs. {c40['ff_naive_drift_dph']:+.1f} dph naive · {c40['ftr_bortz_drift_dph']:+.1f} dph FTR-Bortz</div>
    </div>
  </div>

  <div class="card">
    <h2>1. Live Silicon Bode Transfer Function (0.5 Hz to 200 Hz)</h2>
    <p>
      Closed-loop force-to-rebalance tracking rolls off near thirty hertz as angular motion outruns the sense
      proportional-integral controller. Adding the sense-channel derivative feedforward term extends flat magnitude
      response to nearly two hundred hertz, while the hardware comb notch adds zero phase penalty to the rate path.
    </p>
    <div class="two-col">
      <div id="plot_bode_mag" class="plot"></div>
      <div id="plot_bode_ph" class="plot"></div>
    </div>
  </div>

  <div class="card">
    <h2>2. Full-Scale Linearity &amp; Asymmetry Sweep (±500 deg/s)</h2>
    <p>
      Seventeen signed rate plateaus from negative five hundred to positive five hundred degrees per second were
      streamed through live silicon to measure scale-factor fidelity. Residuals stay tightly clustered in parts per
      million of full scale with negligible positive-to-negative asymmetry.
    </p>
    <div id="plot_sf" class="plot"></div>
  </div>

  <div class="card">
    <h2>3. High-Slew Trapezoid Kick (±400 deg/s): CTRL[11] Slew-Freeze A/B</h2>
    <p>
      Rapid angular acceleration momentarily opens a sense-channel error before the force loop catches up.
      Enabling the hardware Schmitt slew-freeze bit holds the quadrature integrator during these sharp ramps,
      cutting feedforward peak tracking error by nearly one third while flagging active hold events in the status register.
    </p>
    <div class="two-col">
      <div id="plot_kick_rate" class="plot"></div>
      <div id="plot_kick_clq" class="plot"></div>
    </div>
  </div>

  <div class="card">
    <h2>4. Live 3-Axis High-Frequency Coning Motion &amp; Strapdown Rectification</h2>
    <p>
      Out-of-phase vibration on the pitch and roll axes generates real net rotation about the yaw axis through
      non-commutative kinematics. Combining wide-bandwidth feedforward decoding with multi-sample Bortz coning
      compensation removes both naive integration rectification and closed-loop gain loss across the vibration band.
    </p>
    <div class="two-col">
      <div id="plot_coning_bar" class="plot"></div>
      <div id="plot_coning_ts" class="plot"></div>
    </div>
    <table>
      <thead>
        <tr>
          <th>Coning Freq</th>
          <th>Amplitude / Half-Angle</th>
          <th>True Coning Rate</th>
          <th>FF + Naive 100 Hz</th>
          <th>Raw FTR + Bortz</th>
          <th>FF + Bortz (1 kHz → 100 Hz)</th>
        </tr>
      </thead>
      <tbody>
        {''.join(coning_rows_html)}
      </tbody>
    </table>
  </div>

  <div class="card">
    <h2>5. Measured Live Bode &amp; Scale-Factor Signoff</h2>
    <table>
      <thead>
        <tr>
          <th>Frequency</th>
          <th>Raw FTR Mag</th>
          <th>Raw FTR Phase</th>
          <th>Feedforward Mag</th>
          <th>Feedforward Phase</th>
        </tr>
      </thead>
      <tbody>
        {''.join(bode_rows_html)}
      </tbody>
    </table>
  </div>
</div>

<script>
const D = {json.dumps(d)};
{JS_BASE}

// 1. Bode Mag & Phase
const bf = D.bode.map(r => r.freq_hz);
Plotly.newPlot('plot_bode_mag', [
  {{ x: bf, y: D.bode.map(r => r.ftr_mag_db), name: 'Closed-Loop FTR', mode: 'lines+markers', line: {{ color: '#C84B28', width: 2.6 }} }},
  {{ x: bf, y: D.bode.map(r => r.ff_mag_db), name: 'Feedforward (omega_ff)', mode: 'lines+markers', line: {{ color: '#1E4D8C', width: 3.0 }} }}
], {{
  ...BASE,
  xaxis: {{ ...BASE.xaxis, type: 'log', title: 'Frequency (Hz)' }},
  yaxis: {{ ...BASE.yaxis, title: 'Magnitude (dB)' }},
  shapes: [{{ type: 'line', x0: 0.5, x1: 200, y0: -3.0, y1: -3.0, line: {{ color: '#5C6778', width: 1.2, dash: 'dash' }} }}]
}}, CFG);

Plotly.newPlot('plot_bode_ph', [
  {{ x: bf, y: D.bode.map(r => r.ftr_phase_deg), name: 'Closed-Loop FTR', mode: 'lines+markers', line: {{ color: '#C84B28', width: 2.6 }} }},
  {{ x: bf, y: D.bode.map(r => r.ff_phase_deg), name: 'Feedforward (omega_ff)', mode: 'lines+markers', line: {{ color: '#1E4D8C', width: 3.0 }} }}
], {{
  ...BASE,
  xaxis: {{ ...BASE.xaxis, type: 'log', title: 'Frequency (Hz)' }},
  yaxis: {{ ...BASE.yaxis, title: 'Phase (deg)' }}
}}, CFG);

// 2. Scale-Factor Linearity Residual
Plotly.newPlot('plot_sf', [
  {{ x: D.scale_factor.rates_dps, y: D.scale_factor.resid_ppm_fs, name: 'Linearity Residual (ppm FS)',
     mode: 'lines+markers', line: {{ color: '#157F5B', width: 2.6 }}, marker: {{ size: 8 }} }}
], {{
  ...BASE,
  xaxis: {{ ...BASE.xaxis, title: 'Injected Angular Rate (deg/s)' }},
  yaxis: {{ ...BASE.yaxis, title: 'Scale-Factor Residual (ppm of 500 dps FS)' }},
  shapes: [{{ type: 'line', x0: -520, x1: 520, y0: 0, y1: 0, line: {{ color: '#5C6778', width: 1.2, dash: 'dot' }} }}]
}}, CFG);

// 3. Slew-Kick A/B
const ko = D.slew_kick_ab.ctrl11_off;
const kn = D.slew_kick_ab.ctrl11_on;
Plotly.newPlot('plot_kick_rate', [
  {{ x: kn.t_s, y: kn.w_true_dps, name: 'Injected Truth (±400 dps)', mode: 'lines', line: {{ color: '#161B22', width: 1.8, dash: 'dash' }} }},
  {{ x: kn.t_s, y: kn.w_ftr_dps, name: 'Raw FTR (Lags Ramp)', mode: 'lines', line: {{ color: '#C84B28', width: 2.2 }} }},
  {{ x: kn.t_s, y: kn.w_ff_dps, name: 'Feedforward FF (CTRL[11]=1)', mode: 'lines', line: {{ color: '#1E4D8C', width: 2.6 }} }}
], {{
  ...BASE,
  xaxis: {{ ...BASE.xaxis, title: 'Time (s)' }},
  yaxis: {{ ...BASE.yaxis, title: 'Angular Rate (deg/s)' }}
}}, CFG);

const clq0_off = ko.clq[0];
const clq0_on = kn.clq[0];
Plotly.newPlot('plot_kick_clq', [
  {{ x: ko.t_s, y: ko.clq.map(v => (v - clq0_off) * 1e3), name: 'CLQ Excursion (CTRL[11]=0)', mode: 'lines', line: {{ color: '#C84B28', width: 2.5 }} }},
  {{ x: kn.t_s, y: kn.clq.map(v => (v - clq0_on) * 1e3), name: 'CLQ Excursion (CTRL[11]=1 Freeze)', mode: 'lines', line: {{ color: '#157F5B', width: 2.8 }} }}
], {{
  ...BASE,
  xaxis: {{ ...BASE.xaxis, title: 'Time (s)' }},
  yaxis: {{ ...BASE.yaxis, title: 'Quadrature Perturbation ΔCLQ (×10⁻³)' }}
}}, CFG);

// 4. Coning Bar & 40 Hz Time Series
const cf = D.coning.map(r => r.freq_hz + ' Hz');
Plotly.newPlot('plot_coning_bar', [
  {{ x: cf, y: D.coning.map(r => Math.abs(r.ff_naive_drift_dph)), name: 'FF + Naive 100 Hz', type: 'bar', marker: {{ color: '#C84B28' }} }},
  {{ x: cf, y: D.coning.map(r => Math.abs(r.ftr_bortz_drift_dph)), name: 'Raw FTR + Bortz', type: 'bar', marker: {{ color: '#C48A14' }} }},
  {{ x: cf, y: D.coning.map(r => Math.abs(r.ff_bortz_drift_dph)), name: 'FF + Bortz (1 kHz→100 Hz)', type: 'bar', marker: {{ color: '#157F5B' }} }}
], {{
  ...BASE,
  barmode: 'group',
  xaxis: {{ ...BASE.xaxis, title: 'Coning Vibration Frequency' }},
  yaxis: {{ ...BASE.yaxis, title: 'Absolute Z-Axis Drift Error (deg/hr)' }}
}}, CFG);

const sp = D.coning_spot_40hz;
Plotly.newPlot('plot_coning_ts', [
  {{ x: sp.t_s, y: sp.ff_naive_arcsec, name: 'FF + Naive 100 Hz', mode: 'lines', line: {{ color: '#C84B28', width: 2.4 }} }},
  {{ x: sp.t_s, y: sp.ftr_bortz_arcsec, name: 'Raw FTR + Bortz', mode: 'lines', line: {{ color: '#C48A14', width: 2.4 }} }},
  {{ x: sp.t_s, y: sp.ff_bortz_arcsec, name: 'FF + Bortz (1 kHz→100 Hz)', mode: 'lines', line: {{ color: '#157F5B', width: 3.0 }} }}
], {{
  ...BASE,
  xaxis: {{ ...BASE.xaxis, title: '40 Hz Coning Elapsed Time (s)' }},
  yaxis: {{ ...BASE.yaxis, title: 'Yaw Attitude Error (arcsec)' }}
}}, CFG);
</script>
</body>
</html>
"""
    out = OUT_DIR / "stage1_dynamics_bode_sf_coning.html"
    out.write_text(html)
    print(f"Wrote {out} ({out.stat().st_size:,} bytes)")
    return out


def build_60min_bathtub_report() -> Path | None:
    src = DATA_DIR / "stage1_60min_bathtub_live.json"
    if not src.is_file():
        return None
    d = json.loads(src.read_text())
    bx_src = DATA_DIR / "stage1_60min_bathtub_box13_live.json"
    bx = json.loads(bx_src.read_text()) if bx_src.is_file() else None
    bx4_src = DATA_DIR / "stage1_4hr_bathtub_box13_live.json"
    bx4 = json.loads(bx4_src.read_text()) if bx4_src.is_file() else None
    fit = d["ieee952_fit"]
    taus = d["taus_s"]
    rms = d["adev_rms_ff_dph"]
    ax_x, ax_y, ax_z = d["adev_axes_ff_dph"]

    pick = [1.0, 10.0, 60.0, 200.0, 600.0, 900.0, 1200.0, 2400.0, 3600.0, 4800.0]
    rows_html = []
    for t_sel in pick:
        in_1k = t_sel in taus
        in_4h = bx4 is not None and t_sel in bx4["taus_s"]
        if not in_1k and not in_4h:
            continue
        if in_1k:
            j = taus.index(t_sel)
            c_x, c_y, c_z = f"{ax_x[j]:.3f}", f"{ax_y[j]:.3f}", f"{ax_z[j]:.3f}"
            c_1k = f"<strong>{rms[j]:.3f} dph</strong>"
            c_fit = f"{fit['fit_curve_dph'][j]:.3f} dph"
        else:
            c_x = c_y = c_z = c_1k = c_fit = "—"
        bx_cell = "—"
        if bx is not None and t_sel in bx["taus_s"]:
            jb = bx["taus_s"].index(t_sel)
            bx_cell = f"{bx['adev_rms_ftr_dph'][jb]:.3f} dph"
        bx4_cell = "—"
        if in_4h and bx4 is not None:
            j4 = bx4["taus_s"].index(t_sel)
            bx4_cell = f"<strong>{bx4['adev_rms_ftr_dph'][j4]:.4f} dph</strong>"
        rows_html.append(
            f"<tr>"
            f"<td>{t_sel:.1f} s</td>"
            f"<td>{c_x}</td>"
            f"<td>{c_y}</td>"
            f"<td>{c_z}</td>"
            f"<td>{c_1k}</td>"
            f"<td>{bx_cell}</td>"
            f"<td>{bx4_cell}</td>"
            f"<td>{c_fit}</td>"
            f"</tr>"
        )

    bx_kpi_html = (
        f"""
    <div class="kpi">
      <div class="label">4-Hr Boxcar (N=8192) Min</div>
      <div class="val ok">{bx4['min_adev_dph']:.4f} dph</div>
      <div class="note">@ τ = {bx4['min_tau_s']:.0f} s · BI {bx4['ieee952_fit']['bi_dph']:.4f} dph · {bx4['udp_retries']} retries</div>
    </div>"""
        if bx4 is not None
        else (
            f"""
    <div class="kpi">
      <div class="label">100 Hz Boxcar (N=8192) Min</div>
      <div class="val ok">{bx['min_adev_dph']:.3f} dph</div>
      <div class="note">@ τ = {bx['min_tau_s']:.0f} s · {bx['udp_mb']:.1f} MB UDP (10× cut)</div>
    </div>"""
            if bx is not None
            else ""
        )
    )
    bx_meta_rows = (
        f"""
        <tr><td>1-Hr 100 Hz Boxcar (N=8192)</td><td>{bx['wall_s']:.1f} s ({bx['realtime_factor']:.2f}× RT) · min {bx['min_adev_dph']:.4f} dph @ {bx['min_tau_s']:.0f} s</td><td>{bx['udp_mb']:.2f} MB UDP (10× cut) · {bx['host_decode_s']:.2f} s decode · {bx['udp_retries']} retry</td></tr>"""
        if bx is not None
        else ""
    ) + (
        f"""
        <tr><td>4-Hr 100 Hz Boxcar Ultra-Long Soak</td><td>{bx4['wall_s']:.1f} s ({bx4['realtime_factor']:.2f}× RT) · min <strong>{bx4['min_adev_dph']:.4f} dph</strong> @ {bx4['min_tau_s']:.0f} s ({bx4['adev_rms_ftr_dph'][-1]:.4f} @ 4,800 s)</td><td>1.44M frames · {bx4['udp_mb']:.2f} MB UDP · {bx4['host_decode_s']:.2f} s decode · {bx4['udp_retries']} retries</td></tr>"""
        if bx4 is not None
        else ""
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Stage 1 v4 True 60-Minute Live Silicon IEEE Std 952 Bathtub</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>{CSS_SHARED}</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>True 60-Minute Live Silicon IEEE Std 952 Allan Deviation Bathtub</h1>
    <p class="subtitle">
      Continuous one-hour hardware capture on the 200 MHz three-axis triad with the hardware comb notch enabled,
      mapping white angle random walk, bias instability floor, and rate random walk directly from real silicon.
    </p>
  </header>

  <div class="kpi-grid">
    <div class="kpi">
      <div class="label">Live Silicon Minimum OADEV</div>
      <div class="val ok">{d['min_adev_dph']:.3f} dph</div>
      <div class="note">Reached at τ = {d['min_tau_s']:.0f} s (1 kHz osr=1, CTRL[10]=1)</div>
    </div>
    <div class="kpi">
      <div class="label">Fitted ARW (N)</div>
      <div class="val">{fit['arw_deg_rt_hr']:.4f} °/√hr</div>
      <div class="note">White rate noise (-1/2 slope)</div>
    </div>
    <div class="kpi">
      <div class="label">Fitted Bias Instability (B)</div>
      <div class="val ok">{fit['bi_dph']:.3f} dph</div>
      <div class="note">Flicker / bathtub floor (0 slope)</div>
    </div>
    <div class="kpi">
      <div class="label">Fitted RRW (K)</div>
      <div class="val">{fit['rrw_deg_hr15']:.3f} °/hr¹·⁵</div>
      <div class="note">52-bit hardware RRW accumulator (+1/2 slope)</div>
    </div>{bx_kpi_html}
  </div>

  <div class="card">
    <h2>1. Four-Decade Live Silicon OADEV Bathtub (0.1 s to 1,200 s)</h2>
    <p>
      Streaming one full hour of continuous gyroscope time at turbo fabric speed resolves the entire stability
      bathtub without extrapolation. All three independent hardware cores descend cleanly along the white-noise
      slope into the sub-tenth-degree-per-hour bias floor before meeting the long-term random-walk boundary.
    </p>
    <div id="plot_bathtub" class="plot-tall"></div>
  </div>

  <div class="card">
    <h2>2. Continuous 60-Minute Three-Axis Rate Stability (30 s Block Means)</h2>
    <p>
      Averaging each axis in thirty-second blocks over the full hour confirms that all three cores fluctuate
      independently around their programmed residual biases with no common-mode alias wave or slow thermal ramp.
    </p>
    <div id="plot_ts" class="plot"></div>
  </div>

  <div class="card">
    <h2>3. Live Silicon OADEV Table Across Cluster Times</h2>
    <p>
      The full one-hour hardware capture completed in under nineteen minutes of wall time at turbo fabric speed.
      Low cross-axis correlation across the thirty-second blocks confirms independent noise across all three
      gyroscope cores.
    </p>
    <table>
      <thead>
        <tr>
          <th>Capture Metric</th>
          <th>Live Silicon Measurement</th>
          <th>Reference / Target</th>
        </tr>
      </thead>
      <tbody>
        <tr><td>1 kHz Wall Time / Speedup</td><td>{d['wall_s']:.1f} s ({d['realtime_factor']:.2f}× real time)</td><td>3,600 s continuous @ 1 kHz (345.6 MB UDP)</td></tr>{bx_meta_rows}
        <tr><td>1-Hour Mean Bias [X, Y, Z]</td><td>[{d['mean_bias_dph'][0]:+.3f}, {d['mean_bias_dph'][1]:+.3f}, {d['mean_bias_dph'][2]:+.3f}] dph</td><td>[+0.080, -0.060, +0.050] dph programmed</td></tr>
        <tr><td>30 s Cross-Axis Correlation (XY, XZ, YZ)</td><td>({d['corr_30s']['xy']:+.3f}, {d['corr_30s']['xz']:+.3f}, {d['corr_30s']['yz']:+.3f})</td><td>~0.0 (uncorrelated axes)</td></tr>
        <tr><td>Sustained 1-Hour mean(dy)</td><td>[{d['mean_dy'][0]:.2e}, {d['mean_dy'][1]:.2e}, {d['mean_dy'][2]:.2e}]</td><td>&lt; 1e-7 (CTRL[10] notch active)</td></tr>
      </tbody>
    </table>
    <table>
      <thead>
        <tr>
          <th>Cluster Time τ</th>
          <th>Axis X (dph)</th>
          <th>Axis Y (dph)</th>
          <th>Axis Z (dph)</th>
          <th>1 kHz RMS (dph)</th>
          <th>1-Hr Boxcar (100 Hz)</th>
          <th>4-Hr Boxcar (100 Hz)</th>
          <th>IEEE 952 Fit (dph)</th>
        </tr>
      </thead>
      <tbody>
        {''.join(rows_html)}
      </tbody>
    </table>
  </div>
</div>

<script>
const D = {json.dumps(d)};
const BX = {json.dumps(bx)};
const BX4 = {json.dumps(bx4)};
{JS_BASE}

const taus = D.taus_s;
const arwLine = taus.map(t => (D.ieee952_fit.arw_deg_rt_hr * 60.0) / Math.sqrt(t));
const rrwLine = taus.map(t => (D.ieee952_fit.rrw_deg_hr15 / 60.0) * Math.sqrt(t / 3.0));

const btTraces = [
  {{ x: taus, y: D.adev_axes_ff_dph[0], name: 'Live Axis X (1 kHz)', mode: 'lines', line: {{ color: 'rgba(30,77,140,0.32)', width: 1.4 }} }},
  {{ x: taus, y: D.adev_axes_ff_dph[1], name: 'Live Axis Y (1 kHz)', mode: 'lines', line: {{ color: 'rgba(21,127,91,0.32)', width: 1.4 }} }},
  {{ x: taus, y: D.adev_axes_ff_dph[2], name: 'Live Axis Z (1 kHz)', mode: 'lines', line: {{ color: 'rgba(196,138,20,0.32)', width: 1.4 }} }},
  {{ x: taus, y: D.adev_rms_ff_dph, name: '1-Hr 1 kHz RMS (345.6 MB)', mode: 'lines+markers',
     line: {{ color: '#1E4D8C', width: 2.8 }}, marker: {{ size: 6 }} }},
  {{ x: taus, y: D.ieee952_fit.fit_curve_dph, name: 'IEEE Std 952 3-Term Fit (1-Hr)', mode: 'lines',
     line: {{ color: '#C84B28', width: 2.0, dash: 'dash' }} }},
  {{ x: taus, y: arwLine, name: 'ARW (-1/2 slope)', mode: 'lines', line: {{ color: '#7A4B94', width: 1.3, dash: 'dot' }} }},
  {{ x: taus, y: rrwLine, name: 'RRW (+1/2 slope)', mode: 'lines', line: {{ color: '#5C6778', width: 1.3, dash: 'dot' }} }}
];
if (BX) {{
  btTraces.splice(4, 0, {{
    x: BX.taus_s, y: BX.adev_rms_ftr_dph, name: '1-Hr 100 Hz Boxcar N=8192 (34.6 MB)',
    mode: 'lines+markers', line: {{ color: '#157F5B', width: 2.6, dash: 'dot' }}, marker: {{ size: 6, symbol: 'diamond' }}
  }});
}}
if (BX4) {{
  btTraces.splice(5, 0, {{
    x: BX4.taus_s, y: BX4.adev_rms_ftr_dph, name: '4-Hr 100 Hz Boxcar N=8192 (138.2 MB · τ to 4,800 s)',
    mode: 'lines+markers', line: {{ color: '#0F6045', width: 3.4 }}, marker: {{ size: 7, symbol: 'square' }}
  }});
}}
Plotly.newPlot('plot_bathtub', btTraces, {{
  ...BASE,
  xaxis: {{ ...BASE.xaxis, type: 'log', title: 'Cluster Time τ (s)' }},
  yaxis: {{ ...BASE.yaxis, type: 'log', title: 'Overlapping Allan Deviation (deg/hr)' }},
  shapes: [{{ type: 'line', x0: 0.1, x1: 4800, y0: 0.14, y1: 0.14, line: {{ color: '#157F5B', width: 1.5, dash: 'dash' }} }}],
  annotations: [{{ x: Math.log10(0.3), y: Math.log10(0.148), text: '0.14 dph Target Floor', showarrow: false, yanchor: 'bottom', font: {{ size: 11, color: '#157F5B' }} }}]
}}, CFG);

Plotly.newPlot('plot_ts', [
  {{ x: D.t_30s_min, y: D.wx_30s_dph, name: 'Axis X (+0.08 true)', mode: 'lines', line: {{ color: '#1E4D8C', width: 1.9 }} }},
  {{ x: D.t_30s_min, y: D.wy_30s_dph, name: 'Axis Y (-0.06 true)', mode: 'lines', line: {{ color: '#157F5B', width: 1.9 }} }},
  {{ x: D.t_30s_min, y: D.wz_30s_dph, name: 'Axis Z (+0.05 true)', mode: 'lines', line: {{ color: '#C48A14', width: 1.9 }} }}
], {{
  ...BASE,
  xaxis: {{ ...BASE.xaxis, title: 'Elapsed Soak Time (minutes)' }},
  yaxis: {{ ...BASE.yaxis, title: '30-Second Mean Angular Rate (deg/hr)' }}
}}, CFG);
</script>
</body>
</html>
"""
    out = OUT_DIR / "stage1_60min_ieee952_bathtub.html"
    out.write_text(html)
    print(f"Wrote {out} ({out.stat().st_size:,} bytes)")
    return out


def main() -> None:
    build_gyrocompass_report()
    build_dynamics_coning_report()
    build_60min_bathtub_report()


if __name__ == "__main__":
    main()
