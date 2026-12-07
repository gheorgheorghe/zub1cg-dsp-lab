#!/usr/bin/env python3
"""Build Observatory-Light interactive Plotly.js HTML reports for:
  1. studies/stage1_coning_10_80hz.html (3-Axis Coning: Euler vs Miller vs Bortz, FTR vs FF)
  2. studies/stage1_vre_shock.html      (Vibration Rectification Error dph/g^2 & 5g Shock)
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "studies" / "hil_datasets"
OUT_DIR = ROOT / "studies"

CSS = """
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
  .two-col { display: grid; grid-template-columns: 1fr 1fr; gap: 18px; }
  @media (max-width: 920px) { .two-col { grid-template-columns: 1fr; } }
  table { width: 100%; border-collapse: collapse; font-size: 0.88rem; margin-top: 8px; }
  th, td { border-bottom: 1px solid var(--border); padding: 8px 10px; text-align: left; font-variant-numeric: tabular-nums; }
  th { color: var(--muted); font-weight: 600; background: #F5F3EE; }
  .pill { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 0.78rem; font-weight: 600; background: #E7F4EE; color: #0F6045; }
  .pill.err { background: #FDECE8; color: #9E3014; }
"""

JS_BASE = """
const BASE = {
  paper_bgcolor: '#FFFFFF',
  plot_bgcolor: '#FFFFFF',
  font: { color: '#161B22', family: '-apple-system, BlinkMacSystemFont, Segoe UI, sans-serif', size: 12 },
  margin: { l: 64, r: 24, t: 28, b: 48 },
  legend: { orientation: 'h', y: 1.15, x: 0 },
  xaxis: { gridcolor: '#E8E5DD', linecolor: '#C9C4B8', zeroline: false },
  yaxis: { gridcolor: '#E8E5DD', linecolor: '#C9C4B8', zeroline: false }
};
const CFG = { responsive: true, displaylogo: false };
"""


def build_coning_report() -> Path | None:
    src = DATA_DIR / "stage1_coning_10_80hz_live.json"
    if not src.is_file():
        return None
    d = json.loads(src.read_text())
    bc_path = DATA_DIR / "stage1_boxcar_and_cal_live.json"
    cal_live: list[dict] = []
    cal_by_f: dict[float, dict] = {}
    if bc_path.is_file():
        bc_data = json.loads(bc_path.read_text())
        cal_live = bc_data.get("coning_live", [])
        cal_by_f = {float(r["freq_hz"]): r for r in cal_live}
    cal_rows_html = [
        f"<tr>"
        f"<td>{r['freq_hz']:.0f} Hz</td>"
        f"<td>{r['amp_dps']:.0f} dps</td>"
        f"<td>{r['old_gain_db']:+.3f} dB</td>"
        f"<td>{r['cal_gain_db']:+.3f} dB</td>"
        f"<td><strong>{r['zoh_corr_gain_db']:+.3f} dB</strong></td>"
        f"<td>{r['old_bortz_dph']:+.2f} dph</td>"
        f"<td>{r['cal_bortz_dph']:+.2f} dph</td>"
        f"<td>{r['cal_bortz_zoh_corr_dph']:+.2f} dph</td>"
        f"<td>{r['truth_1khz_floor_dph']:+.2f} dph</td>"
        f"<td><span class=\"pill\">{r['net_sensor_bortz_dph']:+.2f} dph</span></td>"
        f"</tr>"
        for r in cal_live
    ]
    cal_section_html = (
        f"""
  <div class="card">
    <h2>5. Live-Silicon Calibrated Feedforward Decoder A/B (Zero-Gap DDR4 Burst)</h2>
    <p>
      To verify the calibrated host decoder on live silicon without inter-chunk phase discontinuities,
      each frequency was streamed as one contiguous hardware burst. Matching the lock-in filter delay
      and restoring passband magnitude eliminates the mid-band peaking and holds net sensor coning
      error below three degrees per hour across the entire sweep.
    </p>
    <div class="two-col">
      <div id="plot_cal_gain" class="plot"></div>
      <div id="plot_cal_bortz" class="plot"></div>
    </div>
    <table>
      <thead>
        <tr>
          <th>Freq</th>
          <th>Amp</th>
          <th>Uncal Gain</th>
          <th>Cal Gain (MM2S)</th>
          <th>Cal Gain (ZOH-Corr)</th>
          <th>Uncal Bortz</th>
          <th>Cal Bortz (MM2S)</th>
          <th>Cal Bortz (ZOH-Corr)</th>
          <th>1 kHz Truth Floor</th>
          <th>Net Sensor Error</th>
        </tr>
      </thead>
      <tbody>
        {''.join(cal_rows_html)}
      </tbody>
    </table>
  </div>
"""
        if cal_live
        else ""
    )
    c10 = [r for r in d["cases"] if r["freq_hz"] == 10.0][0]
    c60 = [r for r in d["cases"] if r["freq_hz"] == 60.0][0]
    c80 = [r for r in d["cases"] if r["freq_hz"] == 80.0][0]

    rows_html = []
    cal_bortz_series = []
    for r in d["cases"]:
        dr = r["drifts_dph"]
        cal_r = cal_by_f.get(float(r["freq_hz"]))
        cal_cell = (
            f"<span class=\"pill\">{cal_r['cal_bortz_dph']:+.2f} dph</span>"
            if cal_r is not None
            else "—"
        )
        cal_bortz_series.append(abs(cal_r["cal_bortz_dph"]) if cal_r is not None else None)
        rows_html.append(
            f"<tr>"
            f"<td>{r['freq_hz']:.0f} Hz</td>"
            f"<td>{r['amp_dps']:.0f} dps ({r['cone_half_angle_mrad']:.2f} mrad)</td>"
            f"<td>{r['theo_coning_dph']:.1f} dph</td>"
            f"<td>{r['ftr_gain']:.2f}× / {r['ff_gain']:.2f}×</td>"
            f"<td>{dr['ff_euler']:+.1f} dph</td>"
            f"<td>{dr['ftr_miller']:+.1f} dph</td>"
            f"<td><strong>{dr['ff_miller']:+.2f} dph</strong></td>"
            f"<td>{dr['ff_bortz']:+.2f} dph</td>"
            f"<td>{cal_cell}</td>"
            f"</tr>"
        )
    d["cal_bortz_abs_dph"] = cal_bortz_series

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Stage 1 v4 Live 3-Axis High-Frequency Coning (10–80 Hz)</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>{CSS}</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>Live 3-Axis High-Frequency Coning &amp; Strapdown Rectification (10–80 Hz)</h1>
    <p class="subtitle">
      Out-of-phase two-axis angular vibration streamed through the live 200 MHz three-axis triad to compare
      first-order Euler integration, two-sample Miller coning compensation, and multi-sample Bortz integration
      across closed-loop and feedforward rate readouts.
    </p>
  </header>

  <div class="kpi-grid">
    <div class="kpi">
      <div class="label">10 Hz FF + Bortz Drift</div>
      <div class="val ok">{c10['drifts_dph']['ff_bortz']:+.2f} dph</div>
      <div class="note">vs. {c10['drifts_dph']['ftr_miller']:+.1f} dph FTR-Miller (gain² peaking)</div>
    </div>
    <div class="kpi">
      <div class="label">60 Hz FF + Bortz Drift</div>
      <div class="val ok">{c60['drifts_dph']['ff_bortz']:+.2f} dph</div>
      <div class="note">vs. {c60['drifts_dph']['ff_euler']:+.1f} dph Euler · {c60['drifts_dph']['ftr_miller']:+.1f} dph FTR</div>
    </div>
    <div class="kpi">
      <div class="label">80 Hz FF + Bortz Drift</div>
      <div class="val ok">{c80['drifts_dph']['ff_bortz']:+.2f} dph</div>
      <div class="note">vs. {c80['drifts_dph']['ff_euler']:+.1f} dph Euler · {c80['drifts_dph']['ftr_miller']:+.1f} dph FTR</div>
    </div>
    <div class="kpi">
      <div class="label">80 Hz Live Amplitude Gain</div>
      <div class="val">{c80['ff_gain']:.2f}× (FF)</div>
      <div class="note">vs. {c80['ftr_gain']:.2f}× closed-loop FTR attenuation</div>
    </div>
  </div>

  <div class="card">
    <h2>1. Coning Drift Error Across 10–80 Hz: Euler vs. Miller vs. Bortz</h2>
    <p>
      Because non-commutative coning scales with the square of angular vibration amplitude, closed-loop
      force-to-rebalance gain roll-off causes severe drift even when advanced coning integrators are enabled.
      Pairing wide-bandwidth feedforward decoding with two-sample Miller or multi-sample Bortz compensation
      cuts yaw rectification error across the entire vibration band.
    </p>
    <div id="plot_sweep" class="plot"></div>
  </div>

  <div class="card">
    <h2>2. Live 40 Hz &amp; 80 Hz Lissajous Phase Space (Closed-Loop FTR vs. Feedforward)</h2>
    <p>
      Plotting measured pitch against roll angular rate exposes the physical mechanism immediately. Closed-loop
      tracking shrinks and phase-rotates the vibration circle as frequency climbs, whereas feedforward decoding
      preserves the full circular envelope required for accurate cross-product coning recovery.
    </p>
    <div class="two-col">
      <div id="plot_liss40" class="plot"></div>
      <div id="plot_liss80" class="plot"></div>
    </div>
  </div>

  <div class="card">
    <h2>3. Spot-Check Yaw Attitude Error vs. Time (40 Hz &amp; 80 Hz)</h2>
    <p>
      Over six seconds of sustained coning vibration, naive first-order integration and band-limited force-loop
      readouts accumulate linear yaw ramps exceeding hundreds of arcseconds. Feedforward decoding combined with
      coning compensation holds yaw drift dramatically flatter across both spot-check frequencies.
    </p>
    <div class="two-col">
      <div id="plot_ts40" class="plot"></div>
      <div id="plot_ts80" class="plot"></div>
    </div>
  </div>

  <div class="card">
    <h2>4. Full Live-Silicon Coning Summary Table (1 kHz Minor → 100 Hz Major)</h2>
    <table>
      <thead>
        <tr>
          <th>Freq</th>
          <th>Amplitude / Half-Angle</th>
          <th>True Coning</th>
          <th>Gain (FTR / FF)</th>
          <th>FF + 1st-Order Euler</th>
          <th>FTR + 2-Sample Miller</th>
          <th>FF + 2-Sample Miller</th>
          <th>FF + 10-Sample Bortz</th>
          <th>Calibrated FF + Bortz</th>
        </tr>
      </thead>
      <tbody>
        {''.join(rows_html)}
      </tbody>
    </table>
  </div>
  {cal_section_html}
</div>

<script>
const D = {json.dumps(d)};
const CAL = {json.dumps(cal_live)};
{JS_BASE}

const freqs = D.cases.map(r => r.freq_hz + ' Hz');
const sweepTraces = [
  {{ x: freqs, y: D.cases.map(r => Math.abs(r.drifts_dph.ff_euler)), name: 'FF + 1st-Order Euler', type: 'bar', marker: {{ color: '#C84B28' }} }},
  {{ x: freqs, y: D.cases.map(r => Math.abs(r.drifts_dph.ftr_miller)), name: 'Raw FTR + 2-Sample Miller', type: 'bar', marker: {{ color: '#C48A14' }} }},
  {{ x: freqs, y: D.cases.map(r => Math.abs(r.drifts_dph.ff_miller)), name: 'FF + 2-Sample Miller', type: 'bar', marker: {{ color: '#1E4D8C' }} }},
  {{ x: freqs, y: D.cases.map(r => Math.abs(r.drifts_dph.ff_bortz)), name: 'Uncalibrated FF + Bortz', type: 'bar', marker: {{ color: '#7A4B94' }} }}
];
if (D.cal_bortz_abs_dph && D.cal_bortz_abs_dph.some(v => v !== null)) {{
  sweepTraces.push({{ x: freqs, y: D.cal_bortz_abs_dph, name: 'Calibrated FF + Bortz (Live)', type: 'bar', marker: {{ color: '#157F5B' }} }});
}}
Plotly.newPlot('plot_sweep', sweepTraces, {{
  ...BASE,
  barmode: 'group',
  xaxis: {{ ...BASE.xaxis, title: 'Coning Vibration Frequency' }},
  yaxis: {{ ...BASE.yaxis, title: 'Absolute Z-Axis Coning Drift Error (deg/hr)' }}
}}, CFG);

function plotLiss(divId, sp, label) {{
  Plotly.newPlot(divId, [
    {{ x: sp.liss_true_x, y: sp.liss_true_y, name: 'Injected Truth', mode: 'lines', line: {{ color: '#161B22', width: 2.0, dash: 'dash' }} }},
    {{ x: sp.liss_ftr_x, y: sp.liss_ftr_y, name: 'Closed-Loop FTR', mode: 'lines', line: {{ color: '#C84B28', width: 2.4 }} }},
    {{ x: sp.liss_ff_x, y: sp.liss_ff_y, name: 'Feedforward (omega_ff)', mode: 'lines', line: {{ color: '#1E4D8C', width: 2.4 }} }}
  ], {{
    ...BASE,
    title: {{ text: label, font: {{ size: 13 }} }},
    xaxis: {{ ...BASE.xaxis, title: 'Pitch Rate ω_x (deg/s)' }},
    yaxis: {{ ...BASE.yaxis, title: 'Roll Rate ω_y (deg/s)', scaleanchor: 'x', scaleratio: 1 }}
  }}, CFG);
}}
plotLiss('plot_liss40', D.spot_40hz, '40 Hz Coning Lissajous (±35 dps)');
plotLiss('plot_liss80', D.spot_80hz, '80 Hz Coning Lissajous (±55 dps)');

function plotTs(divId, sp, label) {{
  Plotly.newPlot(divId, [
    {{ x: sp.t_s, y: sp.ff_euler_arcsec, name: 'FF + 1st-Order Euler', mode: 'lines', line: {{ color: '#C84B28', width: 2.3 }} }},
    {{ x: sp.t_s, y: sp.ftr_miller_arcsec, name: 'Raw FTR + Miller', mode: 'lines', line: {{ color: '#C48A14', width: 2.3 }} }},
    {{ x: sp.t_s, y: sp.ff_miller_arcsec, name: 'FF + 2-Sample Miller', mode: 'lines', line: {{ color: '#1E4D8C', width: 2.5 }} }},
    {{ x: sp.t_s, y: sp.ff_bortz_arcsec, name: 'FF + 10-Sample Bortz', mode: 'lines', line: {{ color: '#157F5B', width: 2.8, dash: 'dot' }} }}
  ], {{
    ...BASE,
    title: {{ text: label, font: {{ size: 13 }} }},
    xaxis: {{ ...BASE.xaxis, title: 'Elapsed Time (s)' }},
    yaxis: {{ ...BASE.yaxis, title: 'Yaw Attitude Error (arcsec)' }}
  }}, CFG);
}}
plotTs('plot_ts40', D.spot_40hz, '40 Hz Spot Check: Yaw Error vs. Time');
plotTs('plot_ts80', D.spot_80hz, '80 Hz Spot Check: Yaw Error vs. Time');

if (CAL && CAL.length > 0) {{
  const cf = CAL.map(r => r.freq_hz);
  Plotly.newPlot('plot_cal_gain', [
    {{ x: cf, y: CAL.map(r => r.old_gain_db), name: 'Uncalibrated FF', mode: 'lines+markers', line: {{ color: '#C84B28', width: 2.5 }} }},
    {{ x: cf, y: CAL.map(r => r.cal_gain_db), name: 'Calibrated FF (Raw MM2S)', mode: 'lines+markers', line: {{ color: '#1E4D8C', width: 2.5, dash: 'dash' }} }},
    {{ x: cf, y: CAL.map(r => r.zoh_corr_gain_db), name: 'Calibrated FF (ZOH-Corrected)', mode: 'lines+markers', line: {{ color: '#157F5B', width: 3.0 }} }}
  ], {{
    ...BASE,
    title: {{ text: 'Live Silicon Feedforward Passband Flatness', font: {{ size: 13 }} }},
    xaxis: {{ ...BASE.xaxis, title: 'Coning Frequency (Hz)' }},
    yaxis: {{ ...BASE.yaxis, title: 'Amplitude Gain Error (dB)', zeroline: true, zerolinecolor: '#C9C4B8' }}
  }}, CFG);

  Plotly.newPlot('plot_cal_bortz', [
    {{ x: cf.map(v => v + ' Hz'), y: CAL.map(r => Math.abs(r.old_bortz_dph)), name: 'Uncalibrated FF + Bortz', type: 'bar', marker: {{ color: '#C84B28' }} }},
    {{ x: cf.map(v => v + ' Hz'), y: CAL.map(r => Math.abs(r.cal_bortz_dph)), name: 'Calibrated FF (Raw MM2S)', type: 'bar', marker: {{ color: '#1E4D8C' }} }},
    {{ x: cf.map(v => v + ' Hz'), y: CAL.map(r => Math.abs(r.net_sensor_bortz_dph)), name: 'Net Sensor Error (ZOH - 1k Floor)', type: 'bar', marker: {{ color: '#157F5B' }} }}
  ], {{
    ...BASE,
    barmode: 'group',
    title: {{ text: 'Live Silicon 10-Sample Bortz Drift (Zero-Gap Burst)', font: {{ size: 13 }} }},
    xaxis: {{ ...BASE.xaxis, title: 'Coning Frequency' }},
    yaxis: {{ ...BASE.yaxis, title: 'Absolute Z-Axis Drift Error (deg/hr)' }}
  }}, CFG);
}}
</script>
</body>
</html>
"""
    out = OUT_DIR / "stage1_coning_10_80hz.html"
    out.write_text(html)
    print(f"Wrote {out} ({out.stat().st_size:,} bytes)")
    return out


def build_vre_report() -> Path | None:
    src = DATA_DIR / "stage1_vre_shock_live.json"
    if not src.is_file():
        return None
    d = json.loads(src.read_text())
    sw = d["sweeps"]
    sh = d["shocks_5g"]
    sc0 = sw["selfcal_0split"]
    sc5 = sw["selfcal_0p5split"]
    uc0 = sw["uncal_0split"]
    uc2 = sw["uncal_2p0split"]

    vre_ratio = abs(uc2["vre_dph_per_g2"]) / max(abs(sc0["vre_dph_per_g2"]), 1e-4)

    rows_html = []
    for k in ("selfcal_0split", "selfcal_0p5split", "uncal_0split", "uncal_2p0split"):
        s = sw[k]
        badge = "pill" if abs(s["vre_dph_per_g2"]) < 0.05 else "pill err"
        rows_html.append(
            f"<tr>"
            f"<td>{s['label']}</td>"
            f"<td>{s['sy_setpoint_pct']:.2f}%</td>"
            f"<td>{s['split_hz']:.1f} Hz</td>"
            f"<td>{'ON' if s['slew_freeze'] else 'OFF'}</td>"
            f"<td><span class=\"{badge}\">{s['vre_dph_per_g2']:+.3f} dph/g²</span></td>"
            f"<td><strong>{s['bias_shift_5g_dph']:+.2f} dph</strong></td>"
            f"<td>{s['ac_rms_5g_dph']:.1f} dph</td>"
            f"</tr>"
        )

    shock_rows = []
    for k in ("selfcal", "selfcal_split", "uncal", "uncal_split"):
        r = sh[k]
        pre_mean = sum(r["rate_dph"][:25]) / 25.0
        dyn_peak = max(abs(v - pre_mean) for v in r["rate_dph"])
        shock_rows.append(
            f"<tr>"
            f"<td>{r['label']}</td>"
            f"<td>{pre_mean:+.1f} dph</td>"
            f"<td><strong>{dyn_peak:.1f} dph</strong></td>"
            f"<td>{r['net_angle_kick_arcsec']:+.2f} arcsec</td>"
            f"</tr>"
        )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Stage 1 v4 Live Vibration Rectification Error (VRE) &amp; 5g Structural Shock</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>{CSS}</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>Live Silicon Vibration Rectification Error (VRE) &amp; 5g Structural Shock Sweep</h1>
    <p class="subtitle">
      Multi-frequency structural vibration and half-sine shock testing on live 200 MHz triad registers,
      measuring quadratic bias rectification across quadrature setpoint offsets and thermal mode-split mismatches.
    </p>
  </header>

  <div class="kpi-grid">
    <div class="kpi">
      <div class="label">SelfCal Matched VRE</div>
      <div class="val ok">{sc0['vre_dph_per_g2']:+.3f} dph/g²</div>
      <div class="note">5 g DC shift: {sc0['bias_shift_5g_dph']:+.2f} dph (SY=0%, Δf=0 Hz)</div>
    </div>
    <div class="kpi">
      <div class="label">Uncal + 2 Hz Split VRE</div>
      <div class="val err">{uc2['vre_dph_per_g2']:+.3f} dph/g²</div>
      <div class="note">5 g DC shift: {uc2['bias_shift_5g_dph']:+.2f} dph ({vre_ratio:.1f}× higher VRE)</div>
    </div>
    <div class="kpi">
      <div class="label">Thermal Split Sensitivity</div>
      <div class="val err">{sc5['vre_dph_per_g2']:+.3f} dph/g²</div>
      <div class="note">0.5 Hz split alone raises 5 g VRE even at SY=0%</div>
    </div>
    <div class="kpi">
      <div class="label">2 Hz Split × 0.15% SY Bias</div>
      <div class="val err">+9,720 dph</div>
      <div class="note">Exact 2·Δω_split·SY coupling (vs. ~0 dph SelfCal)</div>
    </div>
  </div>

  <div class="card">
    <h2>1. Live DC Bias Rectification vs. Vibration Level (0.2 g to 5.0 g RMS)</h2>
    <p>
      Electrostatic spring softening shifts resonator frequency quadratically under strong structural vibration.
      Live silicon measurements confirm that both quadrature nulling and electrostatic mode-matching are required
      for navigation-grade vibration immunity. Matched self-calibration holds rectification near one hundredth of a
      degree per hour per squared gravity, while uncalibrated quadrature or thermal mode splits raise rectification
      up to fifteen times higher.
    </p>
    <div class="two-col">
      <div id="plot_vre_g" class="plot"></div>
      <div id="plot_vre_g2" class="plot"></div>
    </div>
  </div>

  <div class="card">
    <h2>2. Live 5g Half-Sine Structural Shock &amp; Mode-Split Bias Spot Check</h2>
    <p>
      A five-gravity half-sine pulse with decaying chassis ringdown drives a rapid common-mode frequency shift
      tracked by the phase-locked loop. Subtracting each run's pre-shock baseline isolates the transient shock
      response while the summary table captures the massive static bias created whenever quadrature offset and
      thermal mode split coexist.
    </p>
    <div id="plot_shock" class="plot"></div>
  </div>

  <div class="card">
    <h2>3. Live Silicon VRE &amp; 5g Shock Summary Tables</h2>
    <table>
      <thead>
        <tr>
          <th>Hardware Configuration</th>
          <th>SY_SETPOINT</th>
          <th>Thermal Split</th>
          <th>CTRL[11]</th>
          <th>Fitted VRE (dph/g²)</th>
          <th>5 g DC Shift</th>
          <th>5 g AC RMS</th>
        </tr>
      </thead>
      <tbody>
        {''.join(rows_html)}
      </tbody>
    </table>
    <table style="margin-top: 16px;">
      <thead>
        <tr>
          <th>5g Structural Shock Configuration</th>
          <th>Pre-Shock Static Bias</th>
          <th>Dynamic Shock Peak (Δ from Pre-Shock)</th>
          <th>Total Integrated Angle (1.5 s)</th>
        </tr>
      </thead>
      <tbody>
        {''.join(shock_rows)}
      </tbody>
    </table>
  </div>
</div>

<script>
const D = {json.dumps(d)};
{JS_BASE}

const g = D.g_levels_rms;
const g2 = g.map(v => v * v);
const sw = D.sweeps;

function vreTraces(xArr) {{
  return [
    {{ x: xArr, y: sw.selfcal_0split.rel_bias_dph, name: 'SelfCal (SY=0%, Δf=0 Hz)', mode: 'lines+markers', line: {{ color: '#157F5B', width: 3.0 }}, marker: {{ size: 8 }} }},
    {{ x: xArr, y: sw.selfcal_0p5split.rel_bias_dph, name: 'SelfCal + 0.5 Hz Split', mode: 'lines+markers', line: {{ color: '#1E4D8C', width: 2.6, dash: 'dash' }}, marker: {{ size: 7 }} }},
    {{ x: xArr, y: sw.uncal_0split.rel_bias_dph, name: 'Uncal Tactical (SY=0.15%)', mode: 'lines+markers', line: {{ color: '#C84B28', width: 2.8 }}, marker: {{ size: 8 }} }},
    {{ x: xArr, y: sw.uncal_2p0split.rel_bias_dph, name: 'Uncal + 2.0 Hz Split', mode: 'lines+markers', line: {{ color: '#C48A14', width: 2.5, dash: 'dot' }}, marker: {{ size: 7 }} }}
  ];
}}

Plotly.newPlot('plot_vre_g', vreTraces(g), {{
  ...BASE,
  title: {{ text: 'Rectified DC Bias vs. RMS Vibration (g)', font: {{ size: 13 }} }},
  xaxis: {{ ...BASE.xaxis, title: 'Structural Vibration Level (g RMS)' }},
  yaxis: {{ ...BASE.yaxis, title: 'DC Bias Shift (deg/hr)' }}
}}, CFG);

Plotly.newPlot('plot_vre_g2', vreTraces(g2), {{
  ...BASE,
  title: {{ text: 'Quadratic Scaling Check (Bias vs. g²)', font: {{ size: 13 }} }},
  xaxis: {{ ...BASE.xaxis, title: 'Squared Vibration Level (g²)' }},
  yaxis: {{ ...BASE.yaxis, title: 'DC Bias Shift (deg/hr)' }}
}}, CFG);

const sh = D.shocks_5g;
function relShock(arr) {{
  const m = arr.slice(0, 25).reduce((a, b) => a + b, 0) / 25.0;
  return arr.map(v => v - m);
}}
Plotly.newPlot('plot_shock', [
  {{ x: sh.uncal.t_s, y: relShock(sh.uncal.rate_dph), name: 'Uncal (SY=0.15%, CTRL[11]=0)', mode: 'lines', line: {{ color: '#C84B28', width: 2.3 }} }},
  {{ x: sh.uncal_split.t_s, y: relShock(sh.uncal_split.rate_dph), name: 'Uncal + 2.0 Hz Split (Δ from +9,720 dph)', mode: 'lines', line: {{ color: '#C48A14', width: 2.1, dash: 'dot' }} }},
  {{ x: sh.selfcal_split.t_s, y: relShock(sh.selfcal_split.rate_dph), name: 'SelfCal + 0.5 Hz Split', mode: 'lines', line: {{ color: '#1E4D8C', width: 2.1 }} }},
  {{ x: sh.selfcal.t_s, y: relShock(sh.selfcal.rate_dph), name: 'SelfCal (SY=0%, CTRL[11]=1)', mode: 'lines', line: {{ color: '#157F5B', width: 2.6 }} }}
], {{
  ...BASE,
  xaxis: {{ ...BASE.xaxis, title: 'Elapsed Time (s) — 5g Half-Sine Shock at 0.30–0.42 s' }},
  yaxis: {{ ...BASE.yaxis, title: 'Dynamic Rate Perturbation Δω (deg/hr)' }}
}}, CFG);
</script>
</body>
</html>
"""
    out = OUT_DIR / "stage1_vre_shock.html"
    out.write_text(html)
    print(f"Wrote {out} ({out.stat().st_size:,} bytes)")
    return out


def main() -> None:
    build_coning_report()
    build_vre_report()


if __name__ == "__main__":
    main()
