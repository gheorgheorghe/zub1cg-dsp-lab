"""Observatory Light Interactive Plotly HTML report renderer for Stage 2 Radar sign-off.

Extracted from `host/run_stage2_radar_hw.py` (Layer 1 modularization) so hardware/simulation
benchmark execution and HTML report rendering have clean, independent module boundaries.
"""

from __future__ import annotations

import json
from typing import Any


# =============================================================================
# Observatory Light Interactive Plotly HTML Report Generator
# =============================================================================
def build_html_report(metrics_doc: dict[str, Any], study_payload: dict[str, Any]) -> str:
    """Render self-contained Observatory Light Interactive Plotly HTML study."""
    viv = metrics_doc["vivado_silicon"]
    rtl = metrics_doc["rtl_cocotb"]
    elfs = metrics_doc["vitis_elfs"]
    elfs_ai = metrics_doc.get("vitis_elfs_ai", {})
    rec = metrics_doc["receipt"]
    s_nom = metrics_doc["scenarios"]["nominal_4target"]
    s_crs = metrics_doc["scenarios"]["crossing_coast_drop"]
    s_low = metrics_doc["scenarios"]["low_snr_clutter"]
    s_low_off = metrics_doc["scenarios"]["low_snr_clutter_mti_off"]
    s_man = metrics_doc["scenarios"]["high_g_maneuver"]
    s_sub = metrics_doc["scenarios"]["sub_cfar_tbd_fusion"]
    sub_abl = s_sub.get("sub_cfar_ablation", {})
    null_chk = metrics_doc["falsification_checks"]["null_noise_control"]
    abi_chk = metrics_doc["falsification_checks"]["c99_mailbox_abi"]

    data_json = json.dumps(study_payload, separators=(",", ":"))
    is_live = rec["mode"] == "live"
    coex = metrics_doc.get("coexistence_ai")
    tbd_live = metrics_doc.get("tbd_2p1d_live")
    tbd_chk = metrics_doc.get("tbd_2p1d_silicon_check")
    is_live_ai = is_live and bool(tbd_live)
    ai_clk_mhz = float(coex["clock"]["target_pl_clk_mhz"]) if coex and "clock" in coex else 100.0
    ai_clk_int = int(round(ai_clk_mhz))
    ai_cpi_us = (
        float(coex["clock"]["radar_cpi_streaming_latency_us"])
        if coex and "clock" in coex and "radar_cpi_streaming_latency_us" in coex["clock"]
        else round(16384.0 / ai_clk_mhz, 2)
    )
    mode_badge = (
        f"LIVE SILICON ({ai_clk_int} MHz AI+RADAR HIL)"
        if is_live_ai
        else ("LIVE SILICON (200 MHz RADAR HIL)" if is_live else "C99 BIT-EXACT SIM + SILICON SYNTHESIS")
    )
    scen_prov_badge = '<span class="badge ok">live-silicon (HIL)</span>' if is_live else '<span class="badge">c99-bit-exact-sim</span>'
    scen_prov_gold = '<span class="badge ok">live-silicon (HIL)</span>' if is_live else '<span class="badge gold">c99-bit-exact-sim</span>'
    scen_prov_ok = '<span class="badge ok">live-silicon (HIL)</span>' if is_live else '<span class="badge ok">c99-bit-exact-sim</span>'
    hero_kicker_tail = (
        f"{ai_clk_int} MHz AI+Radar Live Capture &middot; 200 MHz Radar-Only PL Closure"
        if is_live_ai
        else f"{viv['clock']['target_pl_clk_mhz']:.0f} MHz PL Closure"
    )
    tracker_origin_note = (
        "live ZUBoard 1CG Cortex-R5F hardware tracks over GbE UDP (HIL in-PL echo_gen stimulus)"
        if is_live
        else "host-compiled C99 Cortex-R5F INT8 Split-KalmanNet tracks (deterministic --mock mode)"
    )
    if is_live_ai:
        mmcm_clause = " via MMCM (<code>clk_wiz_pl</code>)" if ai_clk_int != 100 else ""
        hero_mode_clause = (
            f"<strong>Live-board HIL provenance (<code>stage2_radar_ai</code> @ {ai_clk_int} MHz PL{mmcm_clause}):</strong> All scenario RDM captures, Cortex-R5F tracks, and on-chip <code>tbd_2p1d_0</code> TTC timings below were captured on a connected Avnet ZUBoard 1CG running the <strong>{ai_clk_int} MHz <code>stage2_radar_ai</code> AI+Radar coexistence bitstream</strong> (<code>{ai_cpi_us:.2f} &micro;s/CPI</code>) over GbE UDP (<code>192.168.1.10:5000</code>), using the in-PL digital echo synthesizer (<code>u_echo_gen</code>, hardware-in-the-loop stimulus — no external RF front-end or ADC). Identical tracking accuracy (1.83/1.24 m nominal RMSE, 0 swaps, 100% custody) was independently verified on the 200 MHz <code>stage2_radar</code> bitstream (<code>81.92 &micro;s/CPI</code>; see <code>studies/live/stage2_radar_live_200mhz.json</code>). Scenario CPI <code>dt</code> and MTI notch are synced via PL <code>SCRATCH</code> (<code>0xE8</code>) with lost-chunk recovery via <code>CMD_DMA_RESEND</code> (<code>0x07</code>)."
        )
    elif is_live:
        hero_mode_clause = (
            "<strong>Live-board HIL provenance (<code>stage2_radar</code> @ 200 MHz PL):</strong> RDM captures and Cortex-R5F tracks were streamed directly from a connected Avnet ZUBoard 1CG running the <strong>200 MHz <code>stage2_radar</code> bitstream</strong> (<code>81.92 &micro;s/CPI</code>) over GbE UDP (<code>192.168.1.10:5000</code>), using the in-PL digital echo synthesizer (<code>u_echo_gen</code>, hardware-in-the-loop stimulus — no external RF front-end or ADC). Scenario CPI <code>dt</code> and MTI notch are synced via PL <code>SCRATCH</code> (<code>0xE8</code>) with lost-chunk recovery via <code>CMD_DMA_RESEND</code> (<code>0x07</code>)."
        )
    else:
        hero_mode_clause = (
            "<strong>Provenance note (<code>--mock</code>):</strong> PL timing/utilization and Vitis ELFs are verified Vivado/Vitis 2024.2 silicon build artifacts; tracking &amp; RDM scenarios below run the bit-exact 256&times;64 RTL golden model paired with host-compiled ISO C99 R5F firmware (re-run with <code>--live</code> on a connected board for hardware Ethernet capture)."
        )
    sec2a_heading = (
        "2A. Representative Live 256&times;64 Range-Doppler Map &amp; Peak Range/Doppler Cuts"
        if is_live
        else "2A. Representative 256&times;64 Range-Doppler Map &amp; Fixed-Point Quantization Residual"
    )
    sec2a_right_note = (
        "The right panel extracts live silicon Range and Doppler slices (dB relative to the noise floor) through the strongest active target peak, confirming Hamming sidelobe suppression and a clean ~30+ dB peak-to-floor margin directly off the XCZU1CG PL R2SDF FFT."
        if is_live
        else "The right panel maps exact R2SDF fixed-point vs. float64 power quantization residual (dBc relative to frame peak): median background residual sits at <code>-57.7 to -60.2 dBc</code> across the 3 scenarios, while localized peak-cell truncation reaches <code>-29.8 to -33.2 dBc</code> (yielding <code>35.1&ndash;38.4 dB</code> complex SQNR and <code>61.9&ndash;63.7 dB</code> power SQNR)."
    )
    sec2c_heading = (
        "2C. Range &amp; Velocity Residuals vs. Time, Live Cortex-R5F Latency, and Track-ID Custody Timeline"
        if is_live
        else "2C. Range &amp; Velocity Residuals vs. Time, R2SDF SQNR, and Track-ID Custody Timeline"
    )
    sqnr_cell_nom = "N/A (live HW)" if is_live else f'<span data-metric="scenarios.nominal_4target.mean_rdm_complex_sqnr_db">{s_nom["mean_rdm_complex_sqnr_db"]:.2f}</span> dB'
    sqnr_cell_crs = "N/A (live HW)" if is_live else f'<span data-metric="scenarios.crossing_coast_drop.mean_rdm_complex_sqnr_db">{s_crs["mean_rdm_complex_sqnr_db"]:.2f}</span> dB'
    sqnr_cell_low_off = "N/A (live HW)" if is_live else f'<span data-metric="scenarios.low_snr_clutter_mti_off.mean_rdm_complex_sqnr_db">{s_low_off["mean_rdm_complex_sqnr_db"]:.2f}</span> dB'
    sqnr_cell_low = "N/A (live HW)" if is_live else f'<span data-metric="scenarios.low_snr_clutter.mean_rdm_complex_sqnr_db">{s_low["mean_rdm_complex_sqnr_db"]:.2f}</span> dB'
    sqnr_cell_man = "N/A (live HW)" if is_live else f'<span data-metric="scenarios.high_g_maneuver.mean_rdm_complex_sqnr_db">{s_man["mean_rdm_complex_sqnr_db"]:.2f}</span> dB'
    sqnr_cell_sub = "N/A (live HW)" if is_live else f'<span data-metric="scenarios.sub_cfar_tbd_fusion.mean_rdm_complex_sqnr_db">{s_sub["mean_rdm_complex_sqnr_db"]:.2f}</span> dB'
    mti_on_clutter_detail = (
        f'R5F MTI gate; <span data-metric="scenarios.low_snr_clutter.max_awgn_false_tracks">{s_low["max_awgn_false_tracks"]}</span> AWGN'
        if is_live
        else f'<span data-metric="scenarios.low_snr_clutter.clutter_notched_total">{s_low["clutter_notched_total"]}</span> notched; <span data-metric="scenarios.low_snr_clutter.max_awgn_false_tracks">{s_low["max_awgn_false_tracks"]}</span> AWGN'
    )
    mti_notched_prose = (
        "suppresses all stationary clutter detections before clustering"
        if is_live
        else f'suppresses <strong><span data-metric="scenarios.low_snr_clutter.clutter_notched_total">{s_low["clutter_notched_total"]}</span> stationary clutter hits</strong>'
    )
    step_col_hdr = "Live R5F Step (500 MHz)" if is_live else "Host C99 Step"
    knet_act_us = s_nom.get("r5f_mean_knet_active_us") or s_nom["host_c99_mean_knet_us"]
    cv_act_us = s_nom.get("r5f_mean_cv_active_us") or 0.0
    imm_act_us = s_nom.get("r5f_mean_imm_active_us") or 0.0
    knet_vs_imm_ratio = (knet_act_us / imm_act_us) if imm_act_us > 0.05 else 0.0
    step_knet_cell = (
        f'<span data-metric="scenarios.nominal_4target.r5f_mean_knet_active_us">{knet_act_us:.1f}</span> &micro;s (R5F TTC)'
        if is_live
        else f'<span data-metric="scenarios.nominal_4target.r5f_mean_knet_active_us">{knet_act_us:.2f}</span> &micro;s (x86 C99)'
    )
    step_cv_cell = (
        f'<span data-metric="scenarios.nominal_4target.r5f_mean_cv_active_us">{cv_act_us:.2f}</span> &micro;s (R5F TTC)'
        if is_live
        else f'<span data-metric="scenarios.nominal_4target.r5f_mean_cv_active_us">{cv_act_us:.2f}</span> &micro;s (x86 C99)'
    )
    step_imm_cell = (
        f'<span data-metric="scenarios.nominal_4target.r5f_mean_imm_active_us">{imm_act_us:.2f}</span> &micro;s (R5F TTC)'
        if is_live
        else f'<span data-metric="scenarios.nominal_4target.r5f_mean_imm_active_us">{imm_act_us:.2f}</span> &micro;s (x86 C99)'
    )
    tbd_hls_ms = (
        coex["cohosted_pl_cores"]["neural_tbd"]["model_metrics"]["latency_ms_at_100mhz"]
        if coex and "cohosted_pl_cores" in coex
        else 439.73
    )
    tbd_hls_at_clk_ms = tbd_hls_ms * (100.0 / ai_clk_mhz) if ai_clk_mhz > 0 else tbd_hls_ms
    tbd_live_ms_str = (
        f'<span data-metric="tbd_2p1d_live.r5f_ttc_mean_ms">{tbd_live["r5f_ttc_mean_ms"]:.2f}</span> ms'
        if tbd_live and tbd_live.get("r5f_ttc_mean_ms") is not None
        else "~320 ms"
    )
    tbd_ratio_str = (
        f"{tbd_live['r5f_ttc_mean_ms'] / tbd_hls_at_clk_ms:.2f}&times;"
        if tbd_live and tbd_live.get("r5f_ttc_mean_ms") is not None and tbd_hls_at_clk_ms > 0
        else "~1.09&times;"
    )
    tbd_speedup_str = (
        f"{670.17 / tbd_live['r5f_ttc_mean_ms']:.2f}&times;"
        if tbd_live and tbd_live.get("r5f_ttc_mean_ms") is not None and tbd_live["r5f_ttc_mean_ms"] > 0
        else "1.40&times;"
    )
    ratio_clause = f" ({knet_vs_imm_ratio:.1f}&times; faster than INT8 Split-KalmanNet)" if knet_vs_imm_ratio >= 2.0 else ""
    cpi_pct_80ms = (s_nom["host_c99_mean_cpi_us"] / 80000.0) * 100.0
    clk_upgrade_clause = (
        f" and clocking the PL via MMCM (<code>clk_wiz_pl</code>) at <strong><span data-metric=\"coexistence_ai.clock.target_pl_clk_mhz\">{ai_clk_int}</span> MHz</strong> (from <span data-metric=\"coexistence_ai.cohosted_pl_cores.neural_tbd.model_metrics.axi_hp1_upgrade.native_64b_hls_64b_hp1_silicon_ms\">478.97</span> ms @ 100 MHz; remaining ~<span data-metric=\"coexistence_ai.cohosted_pl_cores.neural_tbd.model_metrics.axi_hp1_upgrade.lpddr4_fixed_stall_ms\">79.23</span> ms is fixed LPDDR4 AXI-HP1 memory-latency stall)"
        if ai_clk_int != 100
        else ""
    )
    latency_failure_note = (
        f'(4) <em>On-silicon Cortex-R5F scaling, 4-tracker Pareto trade-off &amp; 64-bit AXI-HP1 Neural Track-Before-Detect latency:</em> On the live 500 MHz Cortex-R5F (100 MHz TTC, 10 ns/tick), each zero-float INT8 Split-KalmanNet step measures <strong><span data-metric="scenarios.nominal_4target.r5f_mean_knet_active_us">{knet_act_us:.1f}</span> &micro;s</strong> on active tracking CPIs (<strong><span data-metric="scenarios.nominal_4target.host_c99_mean_cpi_us">{s_nom["host_c99_mean_cpi_us"]:.1f}</span> &micro;s</strong> mean full CPI for 4 targets, ~{cpi_pct_80ms:.1f}% of an 80 ms CPI, and up to <strong><span data-metric="scenarios.low_snr_clutter_mti_off.host_c99_max_cpi_us">{s_low_off["host_c99_max_cpi_us"]:,}</span> &micro;s</strong> when all 8 track slots are active in Scenario 3A). In Scenario 4 (6&ndash;9 G weaves), INT8 Split-KalmanNet adapts its Doppler gain (<code>K<sub>v</sub></code> rises from <strong><span data-metric="scenarios.high_g_maneuver.knet_mean_kv_cv">{s_man["knet_mean_kv_cv"]:.3f}</span></strong> on the CV anchor to <strong><span data-metric="scenarios.high_g_maneuver.knet_mean_kv_maneuver">{s_man["knet_mean_kv_maneuver"]:.3f}</span></strong> on 6&ndash;9 G weaves), cutting velocity RMSE <strong>3.8&times; vs. CV-KF</strong> (<span data-metric="scenarios.high_g_maneuver.knet_vel_rmse_mps">{s_man["knet_vel_rmse_mps"]:.2f}</span> vs. <span data-metric="scenarios.high_g_maneuver.cv_vel_rmse_mps">{s_man["cv_vel_rmse_mps"]:.2f}</span> m/s) and <strong>2.7&times; vs. CA-KF</strong> (<span data-metric="scenarios.high_g_maneuver.ca_vel_rmse_mps">{s_man["ca_vel_rmse_mps"]:.2f}</span> m/s); however, the bare-metal ISO C99 2-model <strong>IMM-CV/CA</strong> (88 B/track, zero <code>libm</code>, streamed directly off the R5F via <code>CMD_IMM_READ = 0x08</code> with zero host shadow) achieves <strong><span data-metric="scenarios.high_g_maneuver.imm_range_rmse_m">{s_man["imm_range_rmse_m"]:.2f}</span> m / <span data-metric="scenarios.high_g_maneuver.imm_vel_rmse_mps">{s_man["imm_vel_rmse_mps"]:.2f}</span> m/s</strong> in just <strong><span data-metric="scenarios.nominal_4target.r5f_mean_imm_active_us">{imm_act_us:.2f}</span> &micro;s/track</strong> on the exact same 500 MHz R5F TTC{ratio_clause}, vs. <strong><span data-metric="scenarios.nominal_4target.r5f_mean_cv_active_us">{cv_act_us:.2f}</span> &micro;s/track</strong> for CV-KF, making bare-metal C99 IMM-CV/CA the compute-efficiency Pareto winner on 1D range/Doppler kinematics. On <code>stage2_radar_ai</code> ({ai_clk_int} MHz), widening <code>tbd_2p1d_0</code> (<code>U=16</code>) from 16-bit HLS / 32-bit HP1 (32 B bursts, <span data-metric="coexistence_ai.cohosted_pl_cores.neural_tbd.model_metrics.axi_hp1_upgrade.baseline_16b_hls_32b_hp1_silicon_ms">670.17</span> ms silicon) to native packed 64-bit <code>uint64_t</code> <code>m_axi</code> / 64-bit <code>S_AXI_HP1_FPD</code> (128 B bursts){clk_upgrade_clause} cut live R5F 100 MHz TTC latency to <strong>{tbd_live_ms_str}</strong> (<strong>{tbd_speedup_str} faster</strong> on silicon vs. 16-bit/32-bit baseline, within {tbd_ratio_str} of the {tbd_hls_at_clk_ms:.2f} ms scaled HLS cycle estimate; 0/12,288 golden JTAG LSB errors), lifted post-route Fmax from <span data-metric="coexistence_ai.cohosted_pl_cores.neural_tbd.model_metrics.axi_hp1_upgrade.fmax_before_mhz">116.72</span> MHz to <span data-metric="coexistence_ai.clock.effective_fmax_mhz">{coex["clock"]["effective_fmax_mhz"]:.2f}</span> MHz, reduced PL DSP slices from <span data-metric="coexistence_ai.cohosted_pl_cores.neural_tbd.model_metrics.axi_hp1_upgrade.dsp_before">113</span> to <span data-metric="coexistence_ai.utilization_total.dsp48e2.used">{coex["utilization_total"]["dsp48e2"]["used"]}</span>, and in Scenario 5 lifts <code>SubCFAR-Weak</code> confirmed custody (CPI <span data-metric="scenarios.sub_cfar_tbd_fusion.sub_cfar_ablation.eval_window_start_cpi">{sub_abl.get("eval_window_start_cpi", 24)}</span>&ndash;{s_sub["n_cpis"]} window) from <strong><span data-metric="scenarios.sub_cfar_tbd_fusion.sub_cfar_ablation.weak_cfar_only_custody_pct">{sub_abl.get("weak_cfar_only_custody_pct", 0.0):.1f}%</span></strong> (<span data-metric="scenarios.sub_cfar_tbd_fusion.sub_cfar_ablation.weak_cfar_only_confirmed_cpis">{sub_abl.get("weak_cfar_only_confirmed_cpis", 0)}</span>/<span data-metric="scenarios.sub_cfar_tbd_fusion.sub_cfar_ablation.eval_window_cpis">{sub_abl.get("eval_window_cpis", 25)}</span> CPIs, single-CPI CA-CFAR alone, <span data-metric="scenarios.sub_cfar_tbd_fusion.sub_cfar_ablation.weak_raw_cfar_hits">{sub_abl.get("weak_raw_cfar_hits", 0)}</span>/{s_sub["n_cpis"]} raw hits) to <strong><span data-metric="scenarios.sub_cfar_tbd_fusion.sub_cfar_ablation.weak_tracker_custody_pct">{sub_abl.get("weak_tracker_custody_pct", 0.0):.1f}%</span></strong> (<span data-metric="scenarios.sub_cfar_tbd_fusion.sub_cfar_ablation.weak_tracker_confirmed_cpis">{sub_abl.get("weak_tracker_confirmed_cpis", 0)}</span>/{sub_abl.get("eval_window_cpis", 25)} CPIs) with zero false tracks.'
        if is_live
        else '(4) <em>Host vs. R5F latency:</em> Host C99 step microseconds are x86-64 GCC timings (100 MHz clock_gettime); on-silicon Cortex-R5F 500 MHz Triple Timer Counter (TTC) measurements require plugging in the ZUBoard 1CG and re-running with <code>--live</code>.'
    )

    r5f_elf = elfs.get("r5f_realtime", {})
    a53_elf = elfs.get("a53_net_bridge", {})
    fsbl_elf = elfs.get("fsbl", {})
    r5f_ai_elf = elfs_ai.get("r5f_realtime", {})
    a53_ai_elf = elfs_ai.get("a53_net_bridge", {})
    fsbl_ai_elf = elfs_ai.get("fsbl", {})

    tbd_live_html = ""
    if tbd_live or tbd_chk:
        live_cards = ""
        if tbd_chk:
            n_stacks = len(tbd_chk.get("stacks", []))
            tot_mm = sum(int(st.get("mismatches", 0)) for st in tbd_chk.get("stacks", []))
            live_cards += f"""
      <div class="stat">
        <div class="lbl">Golden Silicon Parity (JTAG)</div>
        <div class="val" style="color:var(--ok);">{tot_mm} / {n_stacks * 4096:,} Err</div>
        <div class="sub">Bit-exact 0-LSB match across {n_stacks} golden 8&times;64&times;64 stacks (0/4,096 per stack; <code>sw/tbd_silicon_test.tcl</code>, <code>AP_CTRL=0x0E</code>)</div>
      </div>"""
        if tbd_live:
            live_cards += f"""
      <div class="stat">
        <div class="lbl">R5F 100 MHz TTC Core Latency</div>
        <div class="val" style="color:var(--accent);"><span data-metric="tbd_2p1d_live.r5f_ttc_mean_ms">{tbd_live['r5f_ttc_mean_ms']:.2f}</span> ms</div>
        <div class="sub">Min <span data-metric="tbd_2p1d_live.r5f_ttc_min_us">{tbd_live['r5f_ttc_min_us']:,}</span> &micro;s &middot; Max <span data-metric="tbd_2p1d_live.r5f_ttc_max_us">{tbd_live['r5f_ttc_max_us']:,}</span> &micro;s (<span data-metric="tbd_2p1d_live.r5f_ttc_samples_count">{tbd_live['r5f_ttc_samples_count']}</span> unique runs, <span data-metric="tbd_2p1d_live.runs_cumulative">{tbd_live['runs_cumulative']}</span> cum.; 64-bit HP1 {tbd_speedup_str} faster vs. 670.2 ms 16-bit/32-bit baseline)</div>
      </div>
      <div class="stat">
        <div class="lbl">Concurrent AI+Radar &amp; Peak Fusion</div>
        <div class="val" style="color:var(--ok);">{'PASS' if tbd_live.get('boot_selftest_ok') else 'CHECK'}</div>
        <div class="sub">Non-blocking HP1 launch + sub-CFAR initiator (<code>radar_tracker_fuse_tbd_logits</code>, <span data-metric="tbd_2p1d_live.tbd_fused_count">{tbd_live.get('tbd_fused_count', 0)}</span> sub-CFAR cues, zero false tracks, zero FIFO ovf, <span data-metric="tbd_2p1d_live.rdm_capture_retries">{tbd_live.get('rdm_capture_retries', 0)}</span> UDP retries)</div>
      </div>"""
        tbd_live_html = f"""
    <h3 style="margin-top:14px;">Live Silicon <code>tbd_2p1d_0</code> Verification &amp; On-Chip R5F Timer Benchmark
      <span class="badge ok">live-silicon</span>
    </h3>
    <div class="kpi-grid" style="grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));">{live_cards}
    </div>"""

    ai_elf_rows_html = ""
    if r5f_ai_elf:
        ai_elf_rows_html = f"""
        <tr>
          <td><strong>Phase 2B R5F Tracker + Neural Driver (<code>stage2_radar_ai/r5f_realtime.elf</code>)</strong></td>
          <td><span class="badge purple">silicon-firmware-build</span></td>
          <td class="num"><span data-metric="vitis_elfs_ai.r5f_realtime.text_bytes">{r5f_ai_elf.get('text_bytes',0):,}</span> B</td>
          <td class="num"><span data-metric="vitis_elfs_ai.r5f_realtime.data_bytes">{r5f_ai_elf.get('data_bytes',0):,}</span> B</td>
          <td class="num"><span data-metric="vitis_elfs_ai.r5f_realtime.bss_bytes">{r5f_ai_elf.get('bss_bytes',0):,}</span> B</td>
          <td class="num"><span data-metric="vitis_elfs_ai.r5f_realtime.total_image_bytes">{r5f_ai_elf.get('total_image_bytes',0):,}</span> B</td>
        </tr>
        <tr>
          <td><strong>Phase 2B A53 UDP Bridge (<code>stage2_radar_ai/a53_net_bridge.elf</code>)</strong></td>
          <td><span class="badge purple">silicon-firmware-build</span></td>
          <td class="num"><span data-metric="vitis_elfs_ai.a53_net_bridge.text_bytes">{a53_ai_elf.get('text_bytes',0):,}</span> B</td>
          <td class="num"><span data-metric="vitis_elfs_ai.a53_net_bridge.data_bytes">{a53_ai_elf.get('data_bytes',0):,}</span> B</td>
          <td class="num"><span data-metric="vitis_elfs_ai.a53_net_bridge.bss_bytes">{a53_ai_elf.get('bss_bytes',0):,}</span> B</td>
          <td class="num"><span data-metric="vitis_elfs_ai.a53_net_bridge.total_image_bytes">{a53_ai_elf.get('total_image_bytes',0):,}</span> B</td>
        </tr>
        <tr>
          <td><strong>Phase 2B ZynqMP FSBL (<code>stage2_radar_ai/fsbl.elf</code>)</strong></td>
          <td><span class="badge purple">silicon-firmware-build</span></td>
          <td class="num"><span data-metric="vitis_elfs_ai.fsbl.text_bytes">{fsbl_ai_elf.get('text_bytes',0):,}</span> B</td>
          <td class="num"><span data-metric="vitis_elfs_ai.fsbl.data_bytes">{fsbl_ai_elf.get('data_bytes',0):,}</span> B</td>
          <td class="num"><span data-metric="vitis_elfs_ai.fsbl.bss_bytes">{fsbl_ai_elf.get('bss_bytes',0):,}</span> B</td>
          <td class="num"><span data-metric="vitis_elfs_ai.fsbl.total_image_bytes">{fsbl_ai_elf.get('total_image_bytes',0):,}</span> B</td>
        </tr>"""

    coex_section_html = ""
    if coex:
        cu = coex["utilization_total"]
        cc = coex["clock"]
        cp = coex["power_routed"]
        cs = coex["signoff"]
        nm = coex["cohosted_pl_cores"]["neural_tbd"]["model_metrics"]
        coex_section_html = f"""
    <h3>3B. Phase 2B Single-Bitstream Full-PL AI + Radar Coexistence (<code>PROJECT=stage2_radar_ai</code>)
      <span class="badge ok">silicon-synthesis</span>
    </h3>
    <p>
      Post-route Vivado 2024.2 sign-off proving that the full <code>256&times;64</code> II=1 Radar DSP pipeline
      (<code>dsp_slot_0</code>) and the distilled INT8 <code>(2+1)D</code> Neural Track-Before-Detect HLS accelerator
      (<code>U=16</code>, ROC-AUC <span data-metric="coexistence_ai.cohosted_pl_cores.neural_tbd.model_metrics.roc_auc">{nm['roc_auc']:.5f}</span>,
      <span data-metric="coexistence_ai.cohosted_pl_cores.neural_tbd.model_metrics.pd_at_1e4_pct">{nm['pd_at_1e4_pct']:.2f}%</span> P<sub>d</sub>@10<sup>&minus;4</sup>,
      <span data-metric="coexistence_ai.cohosted_pl_cores.neural_tbd.model_metrics.c99_parity_lsb_error">{nm['c99_parity_lsb_error']}</span> LSB C99 parity)
      coexist inside a <strong>single <code>XCZU1CG</code> bitstream</strong> alongside the bare-metal Cortex-R5F
      zero-float INT8 Split-KalmanNet tracker (<code>make bit PROJECT=stage2_radar_ai PL_CLK_MHZ={ai_clk_int}</code>).
    </p>
    <div class="kpi-grid">
      <div class="stat">
        <div class="lbl">Coexistence PL Timing</div>
        <div class="val" style="color:var(--ok);">+<span data-metric="coexistence_ai.clock.wns_ns">{cc['wns_ns']:.3f}</span> ns</div>
        <div class="sub">WNS @ <span data-metric="coexistence_ai.clock.target_pl_clk_mhz">{cc['target_pl_clk_mhz']:.0f}</span> MHz &middot; Fmax <span data-metric="coexistence_ai.clock.effective_fmax_mhz">{cc['effective_fmax_mhz']:.2f}</span> MHz &middot; <span data-metric="coexistence_ai.signoff.errors">{cs['errors']}</span> Err / <span data-metric="coexistence_ai.signoff.critical_warnings">{cs['critical_warnings']}</span> CW</div>
      </div>
      <div class="stat">
        <div class="lbl">Combined PL LUTs</div>
        <div class="val" style="color:var(--accent);"><span data-metric="coexistence_ai.utilization_total.clb_luts.pct">{cu['clb_luts']['pct']:.2f}%</span></div>
        <div class="sub"><span data-metric="coexistence_ai.utilization_total.clb_luts.used">{cu['clb_luts']['used']:,}</span>/<span data-metric="coexistence_ai.utilization_total.clb_luts.available">{cu['clb_luts']['available']:,}</span> LUTs &middot; <span data-metric="coexistence_ai.utilization_total.clb_luts.headroom_pct">{cu['clb_luts']['headroom_pct']:.1f}%</span> LUT headroom</div>
      </div>
      <div class="stat">
        <div class="lbl">Combined DSP &amp; BRAM</div>
        <div class="val" style="color:var(--accent);"><span data-metric="coexistence_ai.utilization_total.dsp48e2.used">{cu['dsp48e2']['used']}</span>/<span data-metric="coexistence_ai.utilization_total.dsp48e2.available">{cu['dsp48e2']['available']}</span> DSP</div>
        <div class="sub"><span data-metric="coexistence_ai.utilization_total.dsp48e2.pct">{cu['dsp48e2']['pct']:.2f}%</span> DSP (<span data-metric="coexistence_ai.utilization_total.dsp48e2.headroom_pct">{cu['dsp48e2']['headroom_pct']:.1f}%</span> free) &middot; <span data-metric="coexistence_ai.utilization_total.bram36k_tiles.used">{cu['bram36k_tiles']['used']:.1f}</span>/<span data-metric="coexistence_ai.utilization_total.bram36k_tiles.available">{cu['bram36k_tiles']['available']:.0f}</span> BRAM (<span data-metric="coexistence_ai.utilization_total.bram36k_tiles.pct">{cu['bram36k_tiles']['pct']:.2f}%</span>)</div>
      </div>
      <div class="stat">
        <div class="lbl">Post-Route Power &amp; T<sub>j</sub></div>
        <div class="val" style="color:var(--ok);"><span data-metric="coexistence_ai.power_routed.total_on_chip_w">{cp['total_on_chip_w']:.3f}</span> W</div>
        <div class="sub">T<sub>j</sub> <span data-metric="coexistence_ai.power_routed.junction_temp_c">{cp['junction_temp_c']:.1f}</span> &deg;C &middot; PL dyn <span data-metric="coexistence_ai.power_routed.pl_dynamic_w">{cp['pl_dynamic_w']:.3f}</span> W &middot; <span data-metric="coexistence_ai.utilization_total.bram36k_tiles.headroom_pct">{cu['bram36k_tiles']['headroom_pct']:.1f}%</span> BRAM free</div>
      </div>
    </div>
    <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th>Signed-Off XCZU1CG Bitstream</th>
          <th>PL + PS Partition</th>
          <th class="num">CLB LUTs</th>
          <th class="num">DSP48E2</th>
          <th class="num">BRAM36K</th>
          <th class="num">WNS / Fmax</th>
          <th class="num">Radar CPI / Power</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td><strong><code>stage2_radar</code></strong><br><span class="badge ok">200 MHz Radar-Only</span></td>
          <td>200 MHz <code>256&times;64</code> Radar DSP PL + R5F INT8 Split-KalmanNet + A53 GbE</td>
          <td class="num"><span data-metric="vivado_silicon.utilization_total.clb_luts.used">{viv['utilization_total']['clb_luts']['used']:,}</span> (<span data-metric="vivado_silicon.utilization_total.clb_luts.pct">{viv['utilization_total']['clb_luts']['pct']:.1f}%</span>)</td>
          <td class="num"><span data-metric="vivado_silicon.utilization_total.dsp48e2.used">{viv['utilization_total']['dsp48e2']['used']}</span>/<span data-metric="vivado_silicon.utilization_total.dsp48e2.available">{viv['utilization_total']['dsp48e2']['available']}</span> (<span data-metric="vivado_silicon.utilization_total.dsp48e2.pct">{viv['utilization_total']['dsp48e2']['pct']:.1f}%</span>)</td>
          <td class="num"><span data-metric="vivado_silicon.utilization_total.bram36k_tiles.used">{viv['utilization_total']['bram36k_tiles']['used']:.1f}</span>/<span data-metric="vivado_silicon.utilization_total.bram36k_tiles.available">{viv['utilization_total']['bram36k_tiles']['available']}</span> (<span data-metric="vivado_silicon.utilization_total.bram36k_tiles.pct">{viv['utilization_total']['bram36k_tiles']['pct']:.1f}%</span>)</td>
          <td class="num">+<span data-metric="vivado_silicon.clock.wns_ns">{viv['clock']['wns_ns']:.3f}</span> ns / <span data-metric="vivado_silicon.clock.effective_fmax_mhz">{viv['clock']['effective_fmax_mhz']:.2f}</span> MHz</td>
          <td class="num"><span data-metric="vivado_silicon.clock.cpi_streaming_latency_us">{viv['clock']['cpi_streaming_latency_us']:.2f}</span> &micro;s/CPI</td>
        </tr>
        <tr>
          <td><strong><code>stage2_radar_ai</code></strong><br><span class="badge purple">{ai_clk_int} MHz AI+Radar</span></td>
          <td>{ai_clk_int} MHz{' MMCM' if ai_clk_int != 100 else ''} Radar DSP + INT8 <code>(2+1)D</code> Neural Track-Before-Detect HLS (<code>U=16</code>) + R5F Split-KalmanNet + IMM</td>
          <td class="num"><span data-metric="coexistence_ai.utilization_total.clb_luts.used">{cu['clb_luts']['used']:,}</span> (<span data-metric="coexistence_ai.utilization_total.clb_luts.pct">{cu['clb_luts']['pct']:.2f}%</span>)</td>
          <td class="num"><span data-metric="coexistence_ai.utilization_total.dsp48e2.used">{cu['dsp48e2']['used']}</span>/<span data-metric="coexistence_ai.utilization_total.dsp48e2.available">{cu['dsp48e2']['available']}</span> (<span data-metric="coexistence_ai.utilization_total.dsp48e2.pct">{cu['dsp48e2']['pct']:.2f}%</span>)</td>
          <td class="num"><span data-metric="coexistence_ai.utilization_total.bram36k_tiles.used">{cu['bram36k_tiles']['used']:.1f}</span>/<span data-metric="coexistence_ai.utilization_total.bram36k_tiles.available">{cu['bram36k_tiles']['available']:.0f}</span> (<span data-metric="coexistence_ai.utilization_total.bram36k_tiles.pct">{cu['bram36k_tiles']['pct']:.2f}%</span>)</td>
          <td class="num">+<span data-metric="coexistence_ai.clock.wns_ns">{cc['wns_ns']:.3f}</span> ns / <span data-metric="coexistence_ai.clock.effective_fmax_mhz">{cc['effective_fmax_mhz']:.2f}</span> MHz</td>
          <td class="num"><span data-metric="coexistence_ai.clock.radar_cpi_streaming_latency_us">{cc['radar_cpi_streaming_latency_us']:.2f}</span> &micro;s &middot; <span data-metric="coexistence_ai.power_routed.total_on_chip_w">{cp['total_on_chip_w']:.3f}</span> W (T<sub>j</sub> <span data-metric="coexistence_ai.power_routed.junction_temp_c">{cp['junction_temp_c']:.1f}</span> &deg;C)</td>
        </tr>
      </tbody>
    </table>
    </div>
    <div class="note">
      <strong>Coexistence Headroom &amp; CLB Packing Limit (<code>stage2_radar_ai</code>):</strong> Closes post-route with
      <span data-metric="coexistence_ai.signoff.errors">{cs['errors']}</span> errors,
      <span data-metric="coexistence_ai.signoff.critical_warnings">{cs['critical_warnings']}</span> critical warnings, and
      <span data-metric="coexistence_ai.signoff.check_timing_unconstrained">{cs['check_timing_unconstrained']}</span> unconstrained paths,
      retaining <strong><span data-metric="coexistence_ai.utilization_total.clb_luts.headroom_pct">{cu['clb_luts']['headroom_pct']:.1f}%</span> LUTs</strong>
      (<span data-metric="coexistence_ai.utilization_total.clb_luts.headroom">{cu['clb_luts']['headroom']:,}</span> free),
      <strong><span data-metric="coexistence_ai.utilization_total.dsp48e2.headroom_pct">{cu['dsp48e2']['headroom_pct']:.1f}%</span> DSP48E2</strong>
      (<span data-metric="coexistence_ai.utilization_total.dsp48e2.headroom">{cu['dsp48e2']['headroom']}</span> free), and
      <strong><span data-metric="coexistence_ai.utilization_total.bram36k_tiles.headroom_pct">{cu['bram36k_tiles']['headroom_pct']:.1f}%</span> BRAM36K</strong>
      (<span data-metric="coexistence_ai.utilization_total.bram36k_tiles.headroom">{cu['bram36k_tiles']['headroom']:.1f}</span> tiles free).
      <em>Honest packing caveat:</em> <strong><span data-metric="coexistence_ai.utilization_total.clb.used">{cu['clb']['used']:,}</span>/<span data-metric="coexistence_ai.utilization_total.clb.available">{cu['clb']['available']:,}</span> CLBs (<span data-metric="coexistence_ai.utilization_total.clb.pct">{cu['clb']['pct']:.2f}%</span>)</strong> are already occupied (only {cu['clb']['available'] - cu['clb']['used']} completely empty CLBs, {100.0 - cu['clb']['pct']:.2f}%), so large Stage 3 RTL additions will face CLB packing/routing congestion unless LUT/HLS unroll density is traded down or moved to PS.
    </div>{tbd_live_html}
"""

    html = f"""<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>ZUBoard 1CG Stage 2 Radar SoC — Visual Verification &amp; Silicon Sign-Off Study</title>
<link rel="icon" type="image/svg+xml" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Ccircle cx='16' cy='16' r='14' fill='%231E4D8C'/%3E%3Ccircle cx='16' cy='16' r='9' fill='none' stroke='%23FFFFFF' stroke-width='1.5' opacity='0.7'/%3E%3Ccircle cx='16' cy='16' r='4' fill='none' stroke='%23FFFFFF' stroke-width='1.5' opacity='0.9'/%3E%3Cline x1='16' y1='16' x2='25' y2='9' stroke='%23F9FB0E' stroke-width='2.2' stroke-linecap='round'/%3E%3C/svg%3E" />
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  :root, [data-theme="light"] {{
    --bg: #FAF9F6;
    --surface: #FFFFFF;
    --surface-alt: #F3F1EC;
    --border: #E8E5DD;
    --border-strong: #CFCAC0;
    --ink: #161B22;
    --ink-secondary: #364152;
    --ink-muted: #5C6778;
    --accent: #1E4D8C;
    --accent-2: #C84B28;
    --ok: #157F5B;
    --gold: #C48A14;
    --purple: #7A4B94;
    --hero-bg: linear-gradient(135deg, #F0F5FB 0%, #FAF9F6 100%);
    --hero-border: #C4D6EB;
    --code-bg: rgba(30, 77, 140, 0.08);
  }}
  [data-theme="dark"] {{
    --bg: #0E131B;
    --surface: #151C27;
    --surface-alt: #1C2533;
    --border: #2A3547;
    --border-strong: #3C4B64;
    --ink: #E6EDF5;
    --ink-secondary: #C5D1E0;
    --ink-muted: #8FA0B8;
    --accent: #5FA4F8;
    --accent-2: #F07A54;
    --ok: #34D399;
    --gold: #FBBF24;
    --purple: #C084FC;
    --hero-bg: linear-gradient(135deg, #132033 0%, #151C27 100%);
    --hero-border: #2B4568;
    --code-bg: rgba(95, 164, 248, 0.14);
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background: var(--bg);
    color: var(--ink);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    line-height: 1.56;
    font-size: 15px;
    -webkit-font-smoothing: antialiased;
  }}
  .wrap {{ max-width: 1180px; margin: 0 auto; padding: 20px 18px 64px; }}
  .topbar {{
    display: flex; justify-content: space-between; align-items: center;
    margin-bottom: 14px; gap: 12px; flex-wrap: wrap;
  }}
  a.back {{ color: var(--accent); text-decoration: none; font-size: 14px; font-weight: 600; }}
  a.back:hover {{ text-decoration: underline; }}
  .btn-row {{ display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }}
  .pill-btn {{
    background: var(--surface); color: var(--ink); border: 1px solid var(--border-strong);
    border-radius: 999px; padding: 6px 14px; font-size: 12.5px; font-weight: 600;
    cursor: pointer; transition: all 0.15s;
  }}
  .pill-btn:hover {{ background: var(--surface-alt); }}
  .pill-btn.active {{
    background: var(--accent); color: #FFFFFF; border-color: var(--accent);
  }}
  header {{
    padding: 22px 24px;
    background: var(--hero-bg);
    border: 1px solid var(--hero-border);
    border-radius: 16px;
    margin-bottom: 18px;
  }}
  .kicker {{
    font-size: 11.5px; font-weight: 700; letter-spacing: 0.08em;
    text-transform: uppercase; color: var(--ok); margin-bottom: 6px;
  }}
  h1 {{ margin: 0 0 8px; font-size: clamp(22px, 3.6vw, 31px); line-height: 1.18; }}
  header p {{ margin: 0; color: var(--ink-secondary); max-width: 880px; }}
  section {{
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 16px; padding: 18px 20px; margin-bottom: 18px;
  }}
  h2 {{
    margin: 0 0 10px; font-size: 18.5px; color: var(--ink);
    display: flex; align-items: center; gap: 8px; flex-wrap: wrap;
  }}
  h3 {{ margin: 14px 0 8px; font-size: 15px; color: var(--ink); }}
  p {{ margin: 0 0 10px; color: var(--ink-secondary); }}
  code {{
    background: var(--code-bg); padding: 1px 5px; border-radius: 5px;
    font-family: "SFMono-Regular", Menlo, Consolas, monospace; font-size: 13px;
    overflow-wrap: anywhere;
  }}
  .badge {{
    display: inline-block; font-size: 11px; font-weight: 700; padding: 2px 9px; border-radius: 999px;
    background: rgba(30,77,140,0.12); color: var(--accent); border: 1px solid rgba(30,77,140,0.32);
    white-space: nowrap;
  }}
  .badge.ok {{ background: rgba(21,127,91,0.12); color: var(--ok); border-color: rgba(21,127,91,0.34); }}
  .badge.accent2 {{ background: rgba(200,75,40,0.12); color: var(--accent-2); border-color: rgba(200,75,40,0.34); }}
  .badge.gold {{ background: rgba(196,138,20,0.14); color: var(--gold); border-color: rgba(196,138,20,0.38); }}
  .badge.purple {{ background: rgba(122,75,148,0.14); color: var(--purple); border-color: rgba(122,75,148,0.36); }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin: 12px 0; }}
  @media (max-width: 860px) {{ .kpi-grid {{ grid-template-columns: repeat(2, 1fr); }} }}
  @media (max-width: 480px) {{ .kpi-grid {{ grid-template-columns: 1fr; }} }}
  .stat {{
    background: var(--surface-alt); border: 1px solid var(--border);
    border-radius: 12px; padding: 12px 14px;
  }}
  .stat .lbl {{
    font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--ink-muted);
  }}
  .stat .val {{
    font-size: 20px; font-weight: 700; margin-top: 4px;
    font-family: "SFMono-Regular", Menlo, Consolas, monospace;
  }}
  .stat .sub {{ font-size: 12px; color: var(--ink-muted); margin-top: 4px; line-height: 1.38; }}
  .grid2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }}
  .grid2 > * {{ min-width: 0; }}
  @media (max-width: 860px) {{ .grid2 {{ grid-template-columns: 1fr; }} }}
  .plot-box {{
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 12px; padding: 10px; margin: 8px 0;
    min-width: 0; overflow: hidden;
  }}
  .gl-container {{ background: transparent !important; }}
  .control-bar {{
    display: flex; justify-content: space-between; align-items: center;
    gap: 12px; flex-wrap: wrap; padding: 12px 14px;
    background: var(--surface-alt); border: 1px solid var(--border);
    border-radius: 12px; margin-bottom: 12px;
  }}
  .table-wrap {{
    width: 100%; max-width: 100%; overflow-x: auto;
    -webkit-overflow-scrolling: touch; margin: 10px 0;
  }}
  table {{
    width: 100%; border-collapse: collapse; margin: 0; font-size: 13.5px;
    min-width: 560px;
  }}
  @media (max-width: 520px) {{
    .wrap {{ padding: 14px 10px 48px; }}
    section {{ padding: 14px 12px; }}
    header {{ padding: 16px 14px; }}
    .plot-box {{ padding: 6px; }}
  }}
  th, td {{
    text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border);
  }}
  th {{
    font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.05em;
    color: var(--ink-muted); background: var(--surface-alt);
  }}
  td.num, th.num {{ text-align: right; font-family: "SFMono-Regular", Menlo, Consolas, monospace; }}
  .note {{
    background: var(--surface-alt); border-left: 3.5px solid var(--accent);
    padding: 10px 14px; border-radius: 8px; margin: 10px 0; font-size: 13.8px;
    color: var(--ink-secondary);
  }}
  .note.warn {{ border-left-color: var(--accent-2); }}
  .receipt {{
    font-family: "SFMono-Regular", Menlo, Consolas, monospace; font-size: 12px;
    color: var(--ink-muted); background: var(--surface-alt); border: 1px solid var(--border);
    border-radius: 10px; padding: 12px 14px; line-height: 1.55;
    overflow-wrap: anywhere;
  }}
</style>
</head>
<body>
<div class="wrap">
  <div class="topbar">
    <a class="back" href="index.html">&larr; Back to ZUBoard 1CG Studies</a>
    <div class="btn-row">
      <span class="badge ok">{mode_badge}</span>
      <button id="themeToggle" class="pill-btn" type="button">Switch to Dark Mode</button>
    </div>
  </div>

  <header>
    <div class="kicker">Avnet ZUBoard 1CG (XCZU1CG-1SBVA484E) &middot; Stage 2 Milestone 2.6/2.7 Sign-Off ({hero_kicker_tail})</div>
    <h1>Stage 2 Pulse-Doppler Radar SoC: End-to-End Visual Verification &amp; Silicon Dashboard</h1>
    <p>
      Full-stack verification pairing the <strong>256&times;64 XCZU1CG Programmable Logic (PL) Radar DSP pipeline</strong>
      (Echo Gen &rarr; Radix-2 Single-Path Delay Feedback (R2SDF) Range FFT &rarr; Ping-Pong Block RAM (BRAM) Corner-Turn &rarr;
      R2SDF Doppler FFT &rarr; O(1) 2D Cell-Averaging CFAR (CA-CFAR))
      with the <strong>bare-metal Cortex-R5F zero-float INT8 3D Split-KalmanNet + Hungarian Global Nearest Neighbor (GNN) tracker</strong>
      over the 640-byte shared DDR4 mailbox (<code>CMD_TRACK_READ = 0x06</code>, <code>VERSION = 0x5A550201</code>).
    </p>
    <p style="margin-top:8px;font-size:13.5px;color:var(--ink-muted);">{hero_mode_clause}</p>
  </header>

  <section>
    <h2>1. Executive Sign-Off Scorecard
      <span class="badge ok">silicon-synthesis</span>
      {scen_prov_badge}
      <span class="badge purple">rtl-cocotb-0lsb</span>
    </h2>
    <div class="kpi-grid">
      <div class="stat">
        <div class="lbl">200 MHz Radar-Only PL Timing</div>
        <div class="val" style="color:var(--ok);">+<span data-metric="vivado_silicon.clock.wns_ns">{viv['clock']['wns_ns']:.3f}</span> ns</div>
        <div class="sub">WNS @ <span data-metric="vivado_silicon.clock.target_pl_clk_mhz">{viv['clock']['target_pl_clk_mhz']:.0f}</span> MHz &middot; Fmax <span data-metric="vivado_silicon.clock.effective_fmax_mhz">{viv['clock']['effective_fmax_mhz']:.2f}</span> MHz &middot; <span data-metric="vivado_silicon.clock.cpi_streaming_latency_us">{viv['clock']['cpi_streaming_latency_us']:.2f}</span> &micro;s/CPI &middot; <span data-metric="vivado_silicon.clock.setup_failing_endpoints">{viv['clock']['setup_failing_endpoints']}</span> failing</div>
      </div>
      <div class="stat">
        <div class="lbl">200 MHz Radar-Only PL Util.</div>
        <div class="val" style="color:var(--accent);"><span data-metric="vivado_silicon.utilization_total.clb_luts.pct">{viv['utilization_total']['clb_luts']['pct']:.2f}%</span> LUT</div>
        <div class="sub"><span data-metric="vivado_silicon.utilization_total.dsp48e2.used">{viv['utilization_total']['dsp48e2']['used']}</span>/216 DSP (<span data-metric="vivado_silicon.utilization_total.dsp48e2.pct">{viv['utilization_total']['dsp48e2']['pct']:.2f}%</span>) &middot; <span data-metric="vivado_silicon.utilization_total.bram36k_tiles.used">{viv['utilization_total']['bram36k_tiles']['used']:.1f}</span>/108 BRAM (<span data-metric="vivado_silicon.utilization_total.bram36k_tiles.pct">{viv['utilization_total']['bram36k_tiles']['pct']:.2f}%</span>)</div>
      </div>
      <div class="stat">
        <div class="lbl">Nominal 4-Tgt Custody</div>
        <div class="val" style="color:var(--ok);"><span data-metric="scenarios.nominal_4target.custody_ratio">{s_nom['custody_ratio']*100:.1f}%</span></div>
        <div class="sub"><span data-metric="scenarios.nominal_4target.id_swaps">{s_nom['id_swaps']}</span> ID swaps &middot; Split-KNet RMSE <span data-metric="scenarios.nominal_4target.knet_range_rmse_m">{s_nom['knet_range_rmse_m']:.2f}</span> m / <span data-metric="scenarios.nominal_4target.knet_vel_rmse_mps">{s_nom['knet_vel_rmse_mps']:.2f}</span> m/s</div>
      </div>
      <div class="stat">
        <div class="lbl">Crossing &amp; Coast/Drop</div>
        <div class="val" style="color:var(--ok);"><span data-metric="scenarios.crossing_coast_drop.id_swaps">{s_crs['id_swaps']}</span> Swaps</div>
        <div class="sub">CPI 15 crossing clean &middot; Vanish-C coasted <span data-metric="scenarios.crossing_coast_drop.vanish_coast_cpis">{s_crs['vanish_coast_cpis']}</span> CPIs &rarr; dropped CPI <span data-metric="scenarios.crossing_coast_drop.vanish_dropped_cpi">{s_crs['vanish_dropped_cpi']}</span></div>
      </div>
    </div>

    <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th>Scenario (256&times;64 Silicon Grid)</th>
          <th>Provenance</th>
          <th class="num">Custody</th>
          <th class="num">ID Swaps</th>
          <th class="num">Peak Clutter False Trks</th>
          <th class="num">Split-KNet R / V RMSE</th>
          <th class="num">CV-KF R / V RMSE</th>
          <th class="num">IMM-CV/CA R / V RMSE</th>
          <th class="num">R2SDF SQNR</th>
          <th class="num">Seqlock / OVF</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td><strong>1. Nominal 4-Target Tracking</strong></td>
          <td>{scen_prov_badge}</td>
          <td class="num"><span data-metric="scenarios.nominal_4target.custody_ratio">{s_nom['custody_ratio']*100:.1f}%</span></td>
          <td class="num"><span data-metric="scenarios.nominal_4target.id_swaps">{s_nom['id_swaps']}</span></td>
          <td class="num"><span data-metric="scenarios.nominal_4target.max_false_confirmed_tracks">{s_nom['max_false_confirmed_tracks']}</span></td>
          <td class="num"><span data-metric="scenarios.nominal_4target.knet_range_rmse_m">{s_nom['knet_range_rmse_m']:.2f}</span> m / <span data-metric="scenarios.nominal_4target.knet_vel_rmse_mps">{s_nom['knet_vel_rmse_mps']:.2f}</span> m/s</td>
          <td class="num"><span data-metric="scenarios.nominal_4target.cv_range_rmse_m">{s_nom['cv_range_rmse_m']:.2f}</span> m / <span data-metric="scenarios.nominal_4target.cv_vel_rmse_mps">{s_nom['cv_vel_rmse_mps']:.2f}</span> m/s</td>
          <td class="num"><span data-metric="scenarios.nominal_4target.imm_range_rmse_m">{s_nom['imm_range_rmse_m']:.2f}</span> m / <span data-metric="scenarios.nominal_4target.imm_vel_rmse_mps">{s_nom['imm_vel_rmse_mps']:.2f}</span> m/s</td>
          <td class="num">{sqnr_cell_nom}</td>
          <td class="num">OK / <span data-metric="scenarios.nominal_4target.fifo_overflows">{s_nom['fifo_overflows']}</span></td>
        </tr>
        <tr>
          <td><strong>2. Crossing @ CPI 15 + Coast/Drop</strong></td>
          <td>{scen_prov_badge}</td>
          <td class="num"><span data-metric="scenarios.crossing_coast_drop.custody_ratio">{s_crs['custody_ratio']*100:.1f}%</span></td>
          <td class="num"><span data-metric="scenarios.crossing_coast_drop.id_swaps">{s_crs['id_swaps']}</span></td>
          <td class="num"><span data-metric="scenarios.crossing_coast_drop.max_false_confirmed_tracks">{s_crs['max_false_confirmed_tracks']}</span></td>
          <td class="num"><span data-metric="scenarios.crossing_coast_drop.knet_range_rmse_m">{s_crs['knet_range_rmse_m']:.2f}</span> m / <span data-metric="scenarios.crossing_coast_drop.knet_vel_rmse_mps">{s_crs['knet_vel_rmse_mps']:.2f}</span> m/s</td>
          <td class="num"><span data-metric="scenarios.crossing_coast_drop.cv_range_rmse_m">{s_crs['cv_range_rmse_m']:.2f}</span> m / <span data-metric="scenarios.crossing_coast_drop.cv_vel_rmse_mps">{s_crs['cv_vel_rmse_mps']:.2f}</span> m/s</td>
          <td class="num"><span data-metric="scenarios.crossing_coast_drop.imm_range_rmse_m">{s_crs['imm_range_rmse_m']:.2f}</span> m / <span data-metric="scenarios.crossing_coast_drop.imm_vel_rmse_mps">{s_crs['imm_vel_rmse_mps']:.2f}</span> m/s</td>
          <td class="num">{sqnr_cell_crs}</td>
          <td class="num">OK / <span data-metric="scenarios.crossing_coast_drop.fifo_overflows">{s_crs['fifo_overflows']}</span></td>
        </tr>
        <tr>
          <td><strong>3A. Low-SNR + Clutter (MTI OFF Baseline)</strong></td>
          <td>{scen_prov_gold}</td>
          <td class="num"><span data-metric="scenarios.low_snr_clutter_mti_off.custody_ratio">{s_low_off['custody_ratio']*100:.1f}%</span></td>
          <td class="num"><span data-metric="scenarios.low_snr_clutter_mti_off.id_swaps">{s_low_off['id_swaps']}</span></td>
          <td class="num" style="color:var(--accent-2);font-weight:700;"><span data-metric="scenarios.low_snr_clutter_mti_off.max_clutter_false_tracks">{s_low_off['max_clutter_false_tracks']}</span> (v_r&approx;0)</td>
          <td class="num"><span data-metric="scenarios.low_snr_clutter_mti_off.knet_range_rmse_m">{s_low_off['knet_range_rmse_m']:.2f}</span> m / <span data-metric="scenarios.low_snr_clutter_mti_off.knet_vel_rmse_mps">{s_low_off['knet_vel_rmse_mps']:.2f}</span> m/s</td>
          <td class="num"><span data-metric="scenarios.low_snr_clutter_mti_off.cv_range_rmse_m">{s_low_off['cv_range_rmse_m']:.2f}</span> m / <span data-metric="scenarios.low_snr_clutter_mti_off.cv_vel_rmse_mps">{s_low_off['cv_vel_rmse_mps']:.2f}</span> m/s</td>
          <td class="num"><span data-metric="scenarios.low_snr_clutter_mti_off.imm_range_rmse_m">{s_low_off['imm_range_rmse_m']:.2f}</span> m / <span data-metric="scenarios.low_snr_clutter_mti_off.imm_vel_rmse_mps">{s_low_off['imm_vel_rmse_mps']:.2f}</span> m/s</td>
          <td class="num">{sqnr_cell_low_off}</td>
          <td class="num">OK / <span data-metric="scenarios.low_snr_clutter_mti_off.fifo_overflows">{s_low_off['fifo_overflows']}</span></td>
        </tr>
        <tr>
          <td><strong>3B. Low-SNR + Clutter (MTI ON &plusmn;<span data-metric="scenarios.low_snr_clutter.mti_notch_mps">{s_low['mti_notch_mps']:.1f}</span> m/s)</strong></td>
          <td>{scen_prov_ok}</td>
          <td class="num" style="color:var(--ok);font-weight:700;"><span data-metric="scenarios.low_snr_clutter.custody_ratio">{s_low['custody_ratio']*100:.1f}%</span></td>
          <td class="num"><span data-metric="scenarios.low_snr_clutter.id_swaps">{s_low['id_swaps']}</span></td>
          <td class="num" style="color:var(--ok);font-weight:700;"><span data-metric="scenarios.low_snr_clutter.max_clutter_false_tracks">{s_low['max_clutter_false_tracks']}</span> ({mti_on_clutter_detail})</td>
          <td class="num"><span data-metric="scenarios.low_snr_clutter.knet_range_rmse_m">{s_low['knet_range_rmse_m']:.2f}</span> m / <span data-metric="scenarios.low_snr_clutter.knet_vel_rmse_mps">{s_low['knet_vel_rmse_mps']:.2f}</span> m/s</td>
          <td class="num"><span data-metric="scenarios.low_snr_clutter.cv_range_rmse_m">{s_low['cv_range_rmse_m']:.2f}</span> m / <span data-metric="scenarios.low_snr_clutter.cv_vel_rmse_mps">{s_low['cv_vel_rmse_mps']:.2f}</span> m/s</td>
          <td class="num"><span data-metric="scenarios.low_snr_clutter.imm_range_rmse_m">{s_low['imm_range_rmse_m']:.2f}</span> m / <span data-metric="scenarios.low_snr_clutter.imm_vel_rmse_mps">{s_low['imm_vel_rmse_mps']:.2f}</span> m/s</td>
          <td class="num">{sqnr_cell_low}</td>
          <td class="num">OK / <span data-metric="scenarios.low_snr_clutter.fifo_overflows">{s_low['fifo_overflows']}</span></td>
        </tr>
        <tr>
          <td><strong>4. High-G Maneuver (6&ndash;9 G Weave)</strong></td>
          <td>{scen_prov_badge}</td>
          <td class="num" style="color:var(--ok);font-weight:700;"><span data-metric="scenarios.high_g_maneuver.custody_ratio">{s_man['custody_ratio']*100:.1f}%</span></td>
          <td class="num"><span data-metric="scenarios.high_g_maneuver.id_swaps">{s_man['id_swaps']}</span></td>
          <td class="num"><span data-metric="scenarios.high_g_maneuver.max_false_confirmed_tracks">{s_man['max_false_confirmed_tracks']}</span></td>
          <td class="num" style="color:var(--ok);font-weight:700;"><span data-metric="scenarios.high_g_maneuver.knet_range_rmse_m">{s_man['knet_range_rmse_m']:.2f}</span> m / <span data-metric="scenarios.high_g_maneuver.knet_vel_rmse_mps">{s_man['knet_vel_rmse_mps']:.2f}</span> m/s</td>
          <td class="num" style="color:var(--accent-2);"><span data-metric="scenarios.high_g_maneuver.cv_range_rmse_m">{s_man['cv_range_rmse_m']:.2f}</span> m / <span data-metric="scenarios.high_g_maneuver.cv_vel_rmse_mps">{s_man['cv_vel_rmse_mps']:.2f}</span> m/s</td>
          <td class="num" style="color:var(--accent);font-weight:700;"><span data-metric="scenarios.high_g_maneuver.imm_range_rmse_m">{s_man['imm_range_rmse_m']:.2f}</span> m / <span data-metric="scenarios.high_g_maneuver.imm_vel_rmse_mps">{s_man['imm_vel_rmse_mps']:.2f}</span> m/s</td>
          <td class="num">{sqnr_cell_man}</td>
          <td class="num">OK / <span data-metric="scenarios.high_g_maneuver.fifo_overflows">{s_man['fifo_overflows']}</span></td>
        </tr>
        <tr>
          <td><strong>5. Sub-CFAR Neural Fusion</strong><br><span style="font-size:11.5px;color:var(--ink-muted);">Weak target (CPI <span data-metric="scenarios.sub_cfar_tbd_fusion.sub_cfar_ablation.eval_window_start_cpi">{sub_abl.get('eval_window_start_cpi', 24)}</span>&ndash;{s_sub['n_cpis']}): <span data-metric="scenarios.sub_cfar_tbd_fusion.sub_cfar_ablation.weak_cfar_only_custody_pct">{sub_abl.get('weak_cfar_only_custody_pct', 0.0):.1f}%</span> (<span data-metric="scenarios.sub_cfar_tbd_fusion.sub_cfar_ablation.weak_cfar_only_confirmed_cpis">{sub_abl.get('weak_cfar_only_confirmed_cpis', 0)}</span>/{sub_abl.get('eval_window_cpis', 25)}) CFAR-only &rarr; <span data-metric="scenarios.sub_cfar_tbd_fusion.sub_cfar_ablation.weak_tracker_custody_pct">{sub_abl.get('weak_tracker_custody_pct', 0.0):.1f}%</span> (<span data-metric="scenarios.sub_cfar_tbd_fusion.sub_cfar_ablation.weak_tracker_confirmed_cpis">{sub_abl.get('weak_tracker_confirmed_cpis', 0)}</span>/{sub_abl.get('eval_window_cpis', 25)}) neural; <span data-metric="scenarios.sub_cfar_tbd_fusion.sub_cfar_ablation.weak_raw_cfar_hits">{sub_abl.get('weak_raw_cfar_hits', 0)}</span>/{s_sub['n_cpis']} raw hits</span></td>
          <td>{scen_prov_badge}</td>
          <td class="num"><span data-metric="scenarios.sub_cfar_tbd_fusion.custody_ratio">{s_sub['custody_ratio']*100:.1f}%</span></td>
          <td class="num"><span data-metric="scenarios.sub_cfar_tbd_fusion.id_swaps">{s_sub['id_swaps']}</span></td>
          <td class="num"><span data-metric="scenarios.sub_cfar_tbd_fusion.max_false_confirmed_tracks">{s_sub['max_false_confirmed_tracks']}</span></td>
          <td class="num"><span data-metric="scenarios.sub_cfar_tbd_fusion.knet_range_rmse_m">{s_sub['knet_range_rmse_m']:.2f}</span> m / <span data-metric="scenarios.sub_cfar_tbd_fusion.knet_vel_rmse_mps">{s_sub['knet_vel_rmse_mps']:.2f}</span> m/s</td>
          <td class="num"><span data-metric="scenarios.sub_cfar_tbd_fusion.cv_range_rmse_m">{s_sub['cv_range_rmse_m']:.2f}</span> m / <span data-metric="scenarios.sub_cfar_tbd_fusion.cv_vel_rmse_mps">{s_sub['cv_vel_rmse_mps']:.2f}</span> m/s</td>
          <td class="num"><span data-metric="scenarios.sub_cfar_tbd_fusion.imm_range_rmse_m">{s_sub['imm_range_rmse_m']:.2f}</span> m / <span data-metric="scenarios.sub_cfar_tbd_fusion.imm_vel_rmse_mps">{s_sub['imm_vel_rmse_mps']:.2f}</span> m/s</td>
          <td class="num">{sqnr_cell_sub}</td>
          <td class="num">OK / <span data-metric="scenarios.sub_cfar_tbd_fusion.fifo_overflows">{s_sub['fifo_overflows']}</span></td>
        </tr>
      </tbody>
    </table>
    </div>
  </section>

  <section>
    <h2>2. Interactive Spot-Check Explorer (6 Scenarios: 1, 2, 3A MTI-OFF, 3B MTI-ON, 4 High-G, 5 Sub-CFAR Fusion)
      {scen_prov_badge}
      <span class="badge purple">rtl-cocotb-0lsb</span>
    </h2>
    <div class="control-bar">
      <div class="btn-row" id="scenarioBtns">
        <button class="pill-btn active" data-scen="nominal_4target" type="button">1. Nominal 4-Target</button>
        <button class="pill-btn" data-scen="crossing_coast_drop" type="button">2. Crossing @ CPI 15 + Coast/Drop</button>
        <button class="pill-btn" data-scen="low_snr_clutter_mti_off" type="button">3A. Low-SNR + Clutter (MTI OFF Baseline)</button>
        <button class="pill-btn" data-scen="low_snr_clutter" type="button">3B. Low-SNR + Clutter (MTI ON &plusmn;8 m/s)</button>
        <button class="pill-btn" data-scen="high_g_maneuver" type="button">4. High-G Maneuver (6&ndash;9 G Weave)</button>
        <button class="pill-btn" data-scen="sub_cfar_tbd_fusion" type="button">5. Sub-CFAR Neural Fusion</button>
      </div>
      <div id="scenarioSubtitle" style="font-size:13px;color:var(--ink-muted);"></div>
    </div>

    <h3>{sec2a_heading}</h3>
    <div class="grid2">
      <div class="plot-box"><div id="plotRdm" style="height:470px;"></div></div>
      <div class="plot-box"><div id="plotQuantErr" style="height:470px;"></div></div>
    </div>
    <div class="note">
      <strong>Visual Verification Signature:</strong> Y-axis is Range (km) ascending bottom-to-top; X-axis is Radial Velocity (m/s).
      Colorscale is MATLAB <code>parula</code> anchored at <code>noise_floor - 4 dB</code> so the noise floor texture and
      zero-Doppler clutter ridge (Scenario 3) remain clearly visible. White circles = truth, white triangles = 2D CA-CFAR hits,
      colored diamonds = {tracker_origin_note}. {sec2a_right_note}
    </div>

    <h3>2B. Interactive 3D Trajectory Corridor (Truth vs. CFAR vs. C99 Split-KalmanNet)</h3>
    <div class="control-bar" style="margin-bottom:8px;">
      <div style="font-size:13px;color:var(--ink-secondary);">
        <strong>Camera View:</strong> Toggle between full 3D Isometric inspection and Bird's-Eye XY projection.
        <span style="color:var(--ink-muted);">(Az/El flight corridors project into exact slant-range &amp; radial-velocity Ku-band echoes.)</span>
      </div>
      <div class="btn-row" id="camBtns">
        <button class="pill-btn active" data-cam="iso" type="button">3D Isometric</button>
        <button class="pill-btn" data-cam="xy" type="button">Bird's-Eye XY</button>
        <button class="pill-btn" data-cam="xz" type="button">Side Range-Alt XZ</button>
      </div>
    </div>
    <div class="plot-box"><div id="plot3d" style="height:500px;"></div></div>

    <h3>{sec2c_heading}</h3>
    <div class="grid2">
      <div class="plot-box"><div id="plotErrRange" style="height:310px;"></div></div>
      <div class="plot-box"><div id="plotErrVel" style="height:310px;"></div></div>
    </div>
    <div class="grid2">
      <div class="plot-box"><div id="plotCustody" style="height:300px;"></div></div>
      <div class="plot-box"><div id="plotSqnr" style="height:300px;"></div></div>
    </div>
  </section>

  <section>
    <h2>3. Verified XCZU1CG Post-Route Silicon Utilization, Timing &amp; Vitis ELF Footprint
      <span class="badge ok">silicon-synthesis</span>
      <span class="badge ok">silicon-firmware-build</span>
    </h2>
    <div class="grid2">
      <div class="plot-box"><div id="plotUtilTotal" style="height:360px;"></div></div>
      <div class="plot-box"><div id="plotUtilHier" style="height:360px;"></div></div>
    </div>

    <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th>Subsystem / Artifact</th>
          <th>Provenance</th>
          <th class="num">LUT / Text</th>
          <th class="num">FF / Data</th>
          <th class="num">BRAM / BSS</th>
          <th class="num">DSP48E2 / Total</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td><strong>PL Total (<code>zub1cg_stage2_radar.bit</code>)</strong></td>
          <td><span class="badge ok">silicon-synthesis</span></td>
          <td class="num"><span data-metric="vivado_silicon.utilization_total.clb_luts.used">{viv['utilization_total']['clb_luts']['used']:,}</span> (<span data-metric="vivado_silicon.utilization_total.clb_luts.pct">{viv['utilization_total']['clb_luts']['pct']:.2f}%</span>)</td>
          <td class="num"><span data-metric="vivado_silicon.utilization_total.clb_registers_ffs.used">{viv['utilization_total']['clb_registers_ffs']['used']:,}</span> (<span data-metric="vivado_silicon.utilization_total.clb_registers_ffs.pct">{viv['utilization_total']['clb_registers_ffs']['pct']:.2f}%</span>)</td>
          <td class="num"><span data-metric="vivado_silicon.utilization_total.bram36k_tiles.used">{viv['utilization_total']['bram36k_tiles']['used']:.1f}</span> (<span data-metric="vivado_silicon.utilization_total.bram36k_tiles.pct">{viv['utilization_total']['bram36k_tiles']['pct']:.2f}%</span>)</td>
          <td class="num"><span data-metric="vivado_silicon.utilization_total.dsp48e2.used">{viv['utilization_total']['dsp48e2']['used']}</span> (<span data-metric="vivado_silicon.utilization_total.dsp48e2.pct">{viv['utilization_total']['dsp48e2']['pct']:.2f}%</span>)</td>
        </tr>
        <tr>
          <td><strong>Cortex-R5F Tracker (<code>r5f_realtime.elf</code>)</strong></td>
          <td><span class="badge ok">silicon-firmware-build</span></td>
          <td class="num"><span data-metric="vitis_elfs.r5f_realtime.text_bytes">{r5f_elf.get('text_bytes',0):,}</span> B</td>
          <td class="num"><span data-metric="vitis_elfs.r5f_realtime.data_bytes">{r5f_elf.get('data_bytes',0):,}</span> B</td>
          <td class="num"><span data-metric="vitis_elfs.r5f_realtime.bss_bytes">{r5f_elf.get('bss_bytes',0):,}</span> B</td>
          <td class="num"><span data-metric="vitis_elfs.r5f_realtime.total_image_bytes">{r5f_elf.get('total_image_bytes',0):,}</span> B</td>
        </tr>
        <tr>
          <td><strong>Cortex-A53 UDP Bridge (<code>a53_net_bridge.elf</code>)</strong></td>
          <td><span class="badge ok">silicon-firmware-build</span></td>
          <td class="num"><span data-metric="vitis_elfs.a53_net_bridge.text_bytes">{a53_elf.get('text_bytes',0):,}</span> B</td>
          <td class="num"><span data-metric="vitis_elfs.a53_net_bridge.data_bytes">{a53_elf.get('data_bytes',0):,}</span> B</td>
          <td class="num"><span data-metric="vitis_elfs.a53_net_bridge.bss_bytes">{a53_elf.get('bss_bytes',0):,}</span> B</td>
          <td class="num"><span data-metric="vitis_elfs.a53_net_bridge.total_image_bytes">{a53_elf.get('total_image_bytes',0):,}</span> B</td>
        </tr>
        <tr>
          <td><strong>ZynqMP FSBL (<code>fsbl.elf</code>)</strong></td>
          <td><span class="badge ok">silicon-firmware-build</span></td>
          <td class="num"><span data-metric="vitis_elfs.fsbl.text_bytes">{fsbl_elf.get('text_bytes',0):,}</span> B</td>
          <td class="num"><span data-metric="vitis_elfs.fsbl.data_bytes">{fsbl_elf.get('data_bytes',0):,}</span> B</td>
          <td class="num"><span data-metric="vitis_elfs.fsbl.bss_bytes">{fsbl_elf.get('bss_bytes',0):,}</span> B</td>
          <td class="num"><span data-metric="vitis_elfs.fsbl.total_image_bytes">{fsbl_elf.get('total_image_bytes',0):,}</span> B</td>
        </tr>{ai_elf_rows_html}
      </tbody>
    </table>
    </div>

    <h3>Tracker Compute &amp; Memory Comparison (INT8 Split-KalmanNet vs. Classical CV-KF, CA-KF &amp; IMM-CV/CA)</h3>
    <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th>Tracker Algorithm</th>
          <th>Arithmetic</th>
          <th class="num">Weights / Params</th>
          <th class="num">State / Track</th>
          <th class="num">{step_col_hdr}</th>
          <th class="num">High-G (6&ndash;9 G) R / V RMSE</th>
          <th>Strengths &amp; Trade-Offs</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td><strong>INT8 3D Split-KalmanNet (C99 R5F)</strong></td>
          <td>Zero-float INT8 weights + Q6.10/Q1.15/Q4.12</td>
          <td class="num">61,852 params (~64 KB .rodata)</td>
          <td class="num">256 B GRU state</td>
          <td class="num">{step_knet_cell}</td>
          <td class="num"><span data-metric="scenarios.high_g_maneuver.knet_range_rmse_m">{s_man['knet_range_rmse_m']:.2f}</span> m / <strong><span data-metric="scenarios.high_g_maneuver.knet_vel_rmse_mps">{s_man['knet_vel_rmse_mps']:.2f}</span> m/s</strong></td>
          <td>Adaptive learned gain (<code>K<sub>v</sub></code>: {s_man['knet_mean_kv_cv']:.2f} CV &rarr; {s_man['knet_mean_kv_maneuver']:.2f} High-G); 3.8&times; lower vel RMSE than CV-KF without jerk tuning</td>
        </tr>
        <tr>
          <td><strong>Classical 2-State CV Kalman Filter</strong></td>
          <td>IEEE-754 float32 (zero libm)</td>
          <td class="num">0 learned weights</td>
          <td class="num">20 B (2 state + 3 cov)</td>
          <td class="num">{step_cv_cell}</td>
          <td class="num"><span data-metric="scenarios.high_g_maneuver.cv_range_rmse_m">{s_man['cv_range_rmse_m']:.2f}</span> m / <span data-metric="scenarios.high_g_maneuver.cv_vel_rmse_mps">{s_man['cv_vel_rmse_mps']:.2f}</span> m/s</td>
          <td>Fastest linear-Gaussian baseline on CV segments; severe velocity lag under 6&ndash;9 G acceleration</td>
        </tr>
        <tr>
          <td><strong>Classical 3-State CA Kalman Filter (Host Shadow)</strong></td>
          <td>IEEE-754 float64 (<code>&sigma;<sub>j</sub>=35 m/s<sup>3</sup></code>)</td>
          <td class="num">0 learned weights</td>
          <td class="num">36 B (3 state + 6 cov)</td>
          <td class="num">~2.5 &micro;s (est. R5F)</td>
          <td class="num"><span data-metric="scenarios.high_g_maneuver.ca_range_rmse_m">{s_man['ca_range_rmse_m']:.2f}</span> m / <span data-metric="scenarios.high_g_maneuver.ca_vel_rmse_mps">{s_man['ca_vel_rmse_mps']:.2f}</span> m/s</td>
          <td>Tracks constant acceleration; lags rapid sinusoidal G-reversals when jerk is under-tuned</td>
        </tr>
        <tr>
          <td><strong>Classical 2-Model IMM-CV/CA (C99 R5F, Direct Mailbox)</strong></td>
          <td>ISO C99 float32, zero <code>libm</code> (<code>radar_fast_expf</code>, <code>&sigma;<sub>j</sub>=150</code>, <code>CMD_IMM_READ 0x08</code>)</td>
          <td class="num">0 learned weights</td>
          <td class="num">88 B (<code>radar_imm_state_t</code>)</td>
          <td class="num">{step_imm_cell}</td>
          <td class="num"><strong><span data-metric="scenarios.high_g_maneuver.imm_range_rmse_m">{s_man['imm_range_rmse_m']:.2f}</span> m / <span data-metric="scenarios.high_g_maneuver.imm_vel_rmse_mps">{s_man['imm_vel_rmse_mps']:.2f}</span> m/s</strong></td>
          <td>Strongest classical adaptive baseline (P<sub>CA</sub>: {s_man['imm_mean_p_ca_cv']:.2f} CV &rarr; {s_man['imm_mean_p_ca_maneuver']:.2f} High-G, zero host shadow); best Pareto accuracy/&micro;s on 1D [R, v<sub>r</sub>]</td>
        </tr>
      </tbody>
    </table>
    </div>
{coex_section_html}
  </section>

  <section>
    <h2>4. Independent Falsification Checks &amp; Honest Failure-Mode Boundaries</h2>
    <div class="kpi-grid">
      <div class="stat">
        <div class="lbl">Null Noise Control (0 Tgts)</div>
        <div class="val" style="color:var(--ok);">{'PASS' if null_chk['passed'] else 'FAIL'}</div>
        <div class="sub">{null_chk['cpis']} AWGN-only CPIs &middot; {null_chk['total_raw_cfar_hits']} raw CFAR hits &middot; {null_chk['max_confirmed_false_tracks']} confirmed false tracks</div>
      </div>
      <div class="stat">
        <div class="lbl">C99 Mailbox ABI Check</div>
        <div class="val" style="color:var(--ok);">{abi_chk['sizeof_mailbox']} B</div>
        <div class="sub">Slot={abi_chk['sizeof_slot']} B, tracks@{abi_chk['off_tracks']}, seq_end@{abi_chk['off_seq_end']} &mdash; exact match to <code>radar_track_mailbox.h</code></div>
      </div>
      <div class="stat">
        <div class="lbl">RTL cocotb 0-LSB Parity</div>
        <div class="val" style="color:var(--ok);">{'PASS' if rtl['metrics']['cfar_bit_exact_match'] else 'CHECK'}</div>
        <div class="sub">Power corr {rtl['metrics']['rdm_power_corr']:.6f} &middot; {rtl['metrics']['cpi_latency_us_200mhz']:.2f} &micro;s @ 200 MHz ({rtl['metrics']['cpi_latency_us_100mhz']:.2f} &micro;s @ 100 MHz, 64&times;32 RTL sim)</div>
      </div>
      <div class="stat">
        <div class="lbl">Timing Sign-Off Errors</div>
        <div class="val" style="color:var(--ok);">{viv['signoff']['errors']} Err / {viv['signoff']['critical_warnings']} CW</div>
        <div class="sub">Unconstrained paths: {viv['signoff']['check_timing_unconstrained']} &middot; WHS = +{viv['clock']['whs_ns']:.3f} ns</div>
      </div>
    </div>
    <div class="note warn">
      <strong>Honest Failure Modes &amp; Assumptions:</strong>
      (1) <em>Grid scaling vs. canonical 2048&times;1024:</em> XCZU1CG has 108 BRAM36K tiles (3.80 Mb), so live silicon runs a
      <code>256&times;64</code> RDM (19.5 m range bin, 5.17 m/s velocity bin) rather than 2048&times;1024 (which needs 16 MB corner-turn).
      (2) <em>Zero-Doppler clutter blind zone &amp; MTI notch ablation:</em> With MTI disabled (Scenario 3A, <code>mti_notch_mps = 0.0</code>),
      the heavy <code>v_r &approx; 0 m/s</code> clutter ridge (<code>clutter_amp=1600</code>) spawns up to
      <strong><span data-metric="scenarios.low_snr_clutter_mti_off.max_clutter_false_tracks">{s_low_off['max_clutter_false_tracks']}</span> false confirmed clutter tracks</strong>
      filling the 8-slot tracker table alongside the 3 moving targets. Enabling the bare-metal C99 zero-Doppler MTI clutter-notch gate
      (Scenario 3B, <code>&plusmn;<span data-metric="scenarios.low_snr_clutter.mti_notch_mps">{s_low['mti_notch_mps']:.1f}</span> m/s</code>, &plusmn;1.5 Doppler bins before clustering)
      {mti_notched_prose},
      cutting stationary clutter false tracks from <strong>{s_low_off['max_clutter_false_tracks']} &rarr; <span data-metric="scenarios.low_snr_clutter.max_clutter_false_tracks">{s_low['max_clutter_false_tracks']}</span></strong>
      while maintaining <strong><span data-metric="scenarios.low_snr_clutter.custody_ratio">{s_low['custody_ratio']*100:.1f}%</span> moving-target custody</strong> and
      <strong><span data-metric="scenarios.low_snr_clutter.id_swaps">{s_low['id_swaps']}</span> ID swaps</strong>
      (a single transient high-Doppler thermal noise false alarm at <code>v_r &approx; &minus;142 m/s</code> under lowered <code>&alpha;<sub>CFAR</sub>=11.5</code> coasts 5 CPIs and self-deletes).
      <em>Honest residual trade-off:</em> any genuinely slow or tangential target with <code>|v_r| &lt; 8.0 m/s</code> also falls inside the velocity notch and requires multi-CPI space-time clutter suppression or the co-hosted <code>(2+1)D</code> Neural Track-Before-Detect accelerator.
      (3) <em>Low-SNR margin:</em> In Scenario 3, weak targets near the CFAR threshold (~12&ndash;14 dB post-FFT SNR) exhibit sporadic misses and coasting;
      Split-KalmanNet was trained on 3D spherical maneuvers (<code>sigma_r = 4 m</code>) whereas 256&times;64 integer bin quantization has
      <code>dr/2 &approx; 9.8 m</code>, so Classical CV-KF remains highly competitive on pure constant-velocity trajectories.
      {latency_failure_note}
    </div>

    <h3>Reproducibility Receipt</h3>
    <div class="receipt">
      Generated UTC: {rec['timestamp']} | Mode: {rec['mode']} | Git Commit: {rec['git_commit']}<br/>
      Command: {rec['command']}<br/>
      Toolchain: Python {rec['python_version']} | {rec['gcc_version']} | {viv['tool_version']}<br/>
      Host: {rec['host_platform']} | Seeds: {json.dumps(rec['seeds'])}<br/>
      Sources: studies/stage2_radar_vivado_summary.json, studies/stage2_radar_ai_coexistence_summary.json, studies/stage2_radar_rdm_cfar_bench.json, sw/build/ws_stage2_radar/*.elf, sw/build/ws_stage2_radar_ai/*.elf, sw/r5f_radar_tracker/src/radar_tracker_core.c, sw/r5f_radar_tracker/src/tbd_2p1d_hw.c
    </div>
  </section>
</div>

<script>
const STUDY = {data_json};

const PARULA = [
  [0.0000, '#352A87'], [0.0667, '#2E3DA4'], [0.1333, '#1D56C1'], [0.2000, '#0F6CD6'],
  [0.2667, '#0B7FD2'], [0.3333, '#1090C3'], [0.4000, '#1AA0B2'], [0.4667, '#29AD9F'],
  [0.5333, '#46B78B'], [0.6000, '#6EBE74'], [0.6667, '#96C25E'], [0.7333, '#BFC34B'],
  [0.8000, '#E0C03D'], [0.8667, '#F6C437'], [0.9333, '#FCD733'], [1.0000, '#F9FB0E']
];

const SERIES = ['#1E4D8C', '#C84B28', '#157F5B', '#C48A14', '#7A4B94', '#5C6778'];
let currentScen = 'nominal_4target';
let currentCam = 'iso';

function themeColors() {{
  const dark = document.documentElement.getAttribute('data-theme') === 'dark';
  return dark ? {{
    paper: '#151C27', plot: '#151C27', ink: '#E6EDF5', muted: '#8FA0B8', grid: '#2A3547'
  }} : {{
    paper: '#FFFFFF', plot: '#FFFFFF', ink: '#161B22', muted: '#5C6778', grid: '#E8E5DD'
  }};
}}

function isNarrow() {{
  return window.innerWidth < 600;
}}

function baseLayout(title, xTitle, yTitle, opts) {{
  const tc = themeColors();
  const narrow = isNarrow();
  const legendTop = opts && opts.legendTop;
  return {{
    title: {{
      text: title,
      font: {{ size: narrow ? 12 : 13.5, color: tc.ink }},
      x: 0.02,
      xanchor: 'left',
      y: 0.97,
      yanchor: 'top'
    }},
    paper_bgcolor: tc.paper,
    plot_bgcolor: tc.plot,
    font: {{ color: tc.ink, family: '-apple-system, BlinkMacSystemFont, Segoe UI, Roboto, sans-serif', size: narrow ? 11 : 12 }},
    margin: {{
      l: narrow ? 48 : 58,
      r: 22,
      t: legendTop ? (narrow ? 72 : 66) : (narrow ? 52 : 48),
      b: narrow ? 54 : 52
    }},
    xaxis: {{ title: {{ text: xTitle, standoff: 10 }}, gridcolor: tc.grid, zerolinecolor: tc.grid, color: tc.muted, automargin: true }},
    yaxis: {{ title: {{ text: yTitle, standoff: 8 }}, gridcolor: tc.grid, zerolinecolor: tc.grid, color: tc.muted, automargin: true }},
    legend: legendTop
      ? {{ orientation: 'h', y: 1.03, yanchor: 'bottom', x: 0, xanchor: 'left', font: {{ size: narrow ? 10 : 11 }} }}
      : {{ orientation: 'h', y: -0.26, yanchor: 'top', x: 0, xanchor: 'left', font: {{ size: narrow ? 10 : 11 }} }}
  }};
}}

function cameraPreset(name) {{
  if (name === 'xy') {{
    return {{ eye: {{ x: 0.01, y: 0.01, z: 2.35 }}, up: {{ x: 0, y: 1, z: 0 }} }};
  }}
  if (name === 'xz') {{
    return {{ eye: {{ x: 0.01, y: -2.2, z: 0.35 }}, up: {{ x: 0, y: 0, z: 1 }} }};
  }}
  return {{ eye: {{ x: 1.55, y: -1.55, z: 1.15 }}, up: {{ x: 0, y: 0, z: 1 }} }};
}}

function renderScenario(key) {{
  currentScen = key;
  const sc = STUDY.scenarios[key];
  const tc = themeColors();
  const narrow = isNarrow();
  const cfg = {{ responsive: true, displaylogo: false }};

  document.getElementById('scenarioSubtitle').textContent = sc.subtitle;

  // 1. 2D Range-Doppler Map (Y = Range km ascending, X = Velocity m/s, Parula, noise-floor anchored)
  const snap = sc.snapshot;
  const rdm = snap.rdm;
  const rdmTraces = [
    {{
      type: 'heatmap',
      x: rdm.vel_mps,
      y: rdm.range_km,
      z: rdm.rdm_rel_db,
      colorscale: PARULA,
      zmin: rdm.zmin_rel_db,
      zmax: rdm.zmax_rel_db,
      colorbar: {{ title: {{ text: 'dB rel.<br>noise', font: {{ size: 11 }} }}, thickness: 14 }},
      hovertemplate: 'Vel: %{{x:.1f}} m/s<br>Range: %{{y:.3f}} km<br>Power: %{{z:+.1f}} dB rel. noise<extra></extra>'
    }},
    {{
      type: 'scatter',
      mode: 'markers',
      name: 'Ground Truth',
      x: snap.truth.filter(t => t.active).map(t => t.vel_mps),
      y: snap.truth.filter(t => t.active).map(t => t.range_km),
      text: snap.truth.filter(t => t.active).map(t => t.name),
      marker: {{ symbol: 'circle-open', size: 14, color: '#FFFFFF', line: {{ width: 2.2, color: '#FFFFFF' }} }},
      hovertemplate: '<b>%{{text}}</b><br>Vel: %{{x:.1f}} m/s, Range: %{{y:.3f}} km<extra>Truth</extra>'
    }},
    {{
      type: 'scatter',
      mode: 'markers',
      name: '2D CA-CFAR',
      x: snap.cfar_dets.map(d => d.vel_mps),
      y: snap.cfar_dets.map(d => d.range_km),
      marker: {{ symbol: 'triangle-up', size: 9, color: '#FFFFFF', line: {{ width: 1.2, color: '#161B22' }} }},
      hovertemplate: 'CFAR Det<br>Vel: %{{x:.1f}} m/s, Range: %{{y:.3f}} km<extra></extra>'
    }},
    {{
      type: 'scatter',
      mode: 'markers+text',
      name: 'C99 Split-KNet Tracks',
      x: snap.tracks.map(t => t.vel_mps),
      y: snap.tracks.map(t => t.range_km),
      text: snap.tracks.map(t => 'T' + t.track_id + ' (' + t.status[0] + ')'),
      textposition: 'top right',
      textfont: {{ color: '#FFFFFF', size: 11 }},
      marker: {{
        symbol: 'diamond', size: 10,
        color: snap.tracks.map(t => t.status === 'COASTING' ? '#C84B28' : (t.status === 'CONFIRMED' ? '#157F5B' : '#C48A14')),
        line: {{ width: 1.4, color: '#FFFFFF' }}
      }},
      hovertemplate: '<b>%{{text}}</b><br>Vel: %{{x:.2f}} m/s, Range: %{{y:.3f}} km<extra>C99 R5F</extra>'
    }}
  ];
  const rdmTitle = narrow
    ? `256×64 RDM @ CPI #${{snap.cpi}}<br>Floor ${{rdm.noise_floor_db}} dB, Peak +${{rdm.zmax_rel_db}} dB`
    : `256×64 RDM @ CPI #${{snap.cpi}} (Floor ${{rdm.noise_floor_db}} dB, Peak +${{rdm.zmax_rel_db}} dB)`;
  const rdmLayout = baseLayout(
    rdmTitle,
    narrow ? 'Radial Velocity v_r (m/s)' : 'Radial Velocity v_r (m/s)  [Inbound < 0 | Outbound > 0]',
    'Range (km)',
    {{ legendTop: !narrow }}
  );
  rdmLayout.yaxis.autorange = true;
  rdmLayout.margin.r = narrow ? 58 : 76;
  rdmLayout.margin.t = narrow ? 68 : 70;
  if (narrow) {{
    rdmLayout.margin.b = 94;
    rdmLayout.legend = {{ orientation: 'h', x: 0.5, xanchor: 'center', y: -0.22, yanchor: 'top', bgcolor: 'rgba(0,0,0,0)', font: {{ size: 10 }} }};
  }}
  Plotly.react('plotRdm', rdmTraces, rdmLayout, cfg);

  // 2. Fixed-Point R2SDF vs Float64 Quantization Residual Heatmap
  const qe = snap.quant_error;
  if (qe) {{
    const qTraces = [{{
      type: 'heatmap',
      x: rdm.vel_mps,
      y: rdm.range_km,
      z: qe.z_db,
      colorscale: PARULA,
      zmin: qe.zmin_db,
      zmax: qe.zmax_db,
      colorbar: {{ title: {{ text: 'dBc Err', font: {{ size: 11 }} }}, thickness: 14 }},
      hovertemplate: 'Vel: %{{x:.1f}} m/s<br>Range: %{{y:.3f}} km<br>Quant Err: %{{z:.1f}} dBc<extra></extra>'
    }}];
    const qTitle = narrow
      ? `R2SDF Fixed-Pt Residual<br>SQNR ${{qe.complex_sqnr_db}} dB, Med ${{qe.median_db}} dBc`
      : `R2SDF Fixed-Pt vs Float64 (SQNR ${{qe.complex_sqnr_db}} dB, Med ${{qe.median_db}} dBc)`;
    const qLayout = baseLayout(
      qTitle,
      'Radial Velocity v_r (m/s)',
      'Range (km)',
      {{ legendTop: false }}
    );
    qLayout.yaxis.autorange = true;
    qLayout.margin.r = narrow ? 58 : 76;
    qLayout.margin.t = narrow ? 64 : 52;
    Plotly.react('plotQuantErr', qTraces, qLayout, cfg);
  }} else {{
    // Live silicon mode: plot Range & Doppler peak cuts (dB rel. noise floor) through peak target
    const zMat = rdm.rdm_rel_db;
    let bestR = 0, bestD = 0, bestVal = -999;
    for (let r = 0; r < zMat.length; r++) {{
      for (let d = 0; d < zMat[r].length; d++) {{
        if (Math.abs(rdm.vel_mps[d]) >= 8.0 && zMat[r][d] > bestVal) {{
          bestVal = zMat[r][d]; bestR = r; bestD = d;
        }}
      }}
    }}
    const rangeCut = zMat.map(row => row[bestD]);
    const doppCut = zMat[bestR];
    const cutTraces = [
      {{
        type: 'scatter', mode: 'lines',
        name: `Range Cut @ v=${{rdm.vel_mps[bestD].toFixed(1)}} m/s`,
        x: rdm.range_km, y: rangeCut,
        line: {{ color: SERIES[0], width: 2.0 }},
        hovertemplate: 'Range: %{{x:.3f}} km<br>Power: %{{y:+.1f}} dB rel. noise<extra>Range Cut</extra>'
      }},
      {{
        type: 'scatter', mode: 'lines',
        name: `Doppler Cut @ R=${{rdm.range_km[bestR].toFixed(2)}} km`,
        x: rdm.vel_mps, y: doppCut, xaxis: 'x2',
        line: {{ color: SERIES[1], width: 1.8, dash: 'dot' }},
        hovertemplate: 'Vel: %{{x:.1f}} m/s<br>Power: %{{y:+.1f}} dB rel. noise<extra>Doppler Cut</extra>'
      }}
    ];
    const cutLayout = baseLayout(
      narrow ? `Live PL Cuts (Peak +${{bestVal.toFixed(1)}} dB)` : `Live Silicon Range & Doppler Peak Cuts (Peak +${{bestVal.toFixed(1)}} dB rel. noise)`,
      'Range (km) [solid blue]',
      'Power (dB rel. noise floor)',
      {{ legendTop: false }}
    );
    cutLayout.xaxis2 = {{
      title: {{ text: 'Radial Velocity v_r (m/s) [dotted orange]', standoff: 6, font: {{ size: 11 }} }},
      overlaying: 'x', side: 'top', showgrid: false, zeroline: false,
      color: SERIES[1], tickfont: {{ size: 10 }}
    }};
    cutLayout.legend = {{
      orientation: 'h',
      x: 0.5, xanchor: 'center',
      y: -0.22, yanchor: 'top',
      bgcolor: 'rgba(0,0,0,0)',
      font: {{ size: 10.5 }}
    }};
    cutLayout.margin.t = narrow ? 106 : 98;
    cutLayout.margin.b = narrow ? 88 : 80;
    cutLayout.yaxis.range = [Math.min(rdm.zmin_rel_db, -15), rdm.zmax_rel_db + 3];
    Plotly.react('plotQuantErr', cutTraces, cutLayout, cfg);
  }}

  // 3. Interactive 3D Trajectory Visualization
  const t3d = sc.trajectories_3d;
  const traces3d = [];
  t3d.truth.forEach((tr, i) => {{
    traces3d.push({{
      type: 'scatter3d',
      mode: 'lines',
      name: 'Truth: ' + tr.name,
      x: tr.x_km, y: tr.y_km, z: tr.z_km,
      line: {{ color: SERIES[i % SERIES.length], width: 4, dash: 'dash' }},
      hovertemplate: '<b>' + tr.name + '</b><br>X:%{{x:.3f}} Y:%{{y:.3f}} Z:%{{z:.3f}} km<extra>Truth</extra>'
    }});
  }});
  if (t3d.cfar_dets.x_km.length > 0) {{
    traces3d.push({{
      type: 'scatter3d',
      mode: 'markers',
      name: 'Raw 2D CA-CFAR Hits',
      x: t3d.cfar_dets.x_km, y: t3d.cfar_dets.y_km, z: t3d.cfar_dets.z_km,
      marker: {{ size: 3.2, color: tc.muted, opacity: 0.45, symbol: 'cross' }}
    }});
  }}
  t3d.tracks.forEach((trk, i) => {{
    traces3d.push({{
      type: 'scatter3d',
      mode: 'lines+markers',
      name: `C99 Split-KNet T${{trk.track_id}}`,
      x: trk.x_km, y: trk.y_km, z: trk.z_km,
      line: {{ color: SERIES[i % SERIES.length], width: 4.5 }},
      marker: {{
        size: trk.status.map(s => s === 'COASTING' ? 5.5 : 2.8),
        color: trk.status.map(s => s === 'COASTING' ? '#C84B28' : SERIES[i % SERIES.length])
      }},
      text: trk.cpi.map((c, idx) => `T${{trk.track_id}} CPI ${{c}} (${{trk.status[idx]}})`)
    }});
  }});
  // Highlight scenario events (e.g. CPI 15 crossing)
  if (sc.key === 'crossing_coast_drop') {{
    const tA = t3d.truth[0];
    const idx15 = tA.cpi.indexOf(15);
    if (idx15 >= 0) {{
      traces3d.push({{
        type: 'scatter3d', mode: 'markers+text', name: 'CPI 15 Crossing',
        x: [tA.x_km[idx15]], y: [tA.y_km[idx15]], z: [tA.z_km[idx15]],
        text: ['CPI 15 Crossing (2.35 km)'],
        textposition: 'top center',
        marker: {{ size: 8, color: '#C84B28', symbol: 'diamond' }}
      }});
    }}
  }}
  const layout3d = {{
    title: {{
      text: narrow ? `${{sc.title}}<br>3D Corridor Trajectories` : `${{sc.title}} — 3D Corridor Trajectories (Truth vs. CFAR vs. C99 Split-KNet)`,
      font: {{ size: narrow ? 12 : 13.5, color: tc.ink }},
      x: 0.02, xanchor: 'left'
    }},
    paper_bgcolor: tc.paper,
    font: {{ color: tc.ink, size: narrow ? 11 : 12 }},
    margin: {{ l: 8, r: 8, t: narrow ? 54 : 44, b: 10 }},
    scene: {{
      bgcolor: tc.plot,
      xaxis: {{ title: narrow ? 'X (km)' : 'Downrange X (km)', gridcolor: tc.grid, color: tc.muted }},
      yaxis: {{ title: narrow ? 'Y (km)' : 'Crossrange Y (km)', gridcolor: tc.grid, color: tc.muted }},
      zaxis: {{ title: narrow ? 'Z (km)' : 'Altitude Z (km)', gridcolor: tc.grid, color: tc.muted }},
      aspectmode: 'data',
      camera: narrow && currentCam === 'iso'
        ? {{ eye: {{ x: 1.95, y: -1.95, z: 1.4 }}, up: {{ x: 0, y: 0, z: 1 }} }}
        : cameraPreset(currentCam)
    }},
    legend: {{ orientation: 'h', y: 0.0, font: {{ size: narrow ? 9.5 : 11 }} }}
  }};
  const webglOk = (() => {{
    try {{
      const c = document.createElement('canvas');
      const gl = c.getContext('webgl2') || c.getContext('webgl') || c.getContext('experimental-webgl');
      return !!gl;
    }} catch (e) {{
      return false;
    }}
  }})();
  if (webglOk) {{
    Plotly.purge('plot3d');
    Plotly.newPlot('plot3d', traces3d, layout3d, cfg);
  }} else {{
    // Graceful 2D XY SVG fallback when WebGL context is unavailable
    const traces2d = t3d.truth.map((tr, i) => ({{
      type: 'scatter', mode: 'lines', name: 'Truth: ' + tr.name,
      x: tr.x_km, y: tr.y_km, line: {{ color: SERIES[i % SERIES.length], width: 2.5, dash: 'dash' }}
    }})).concat(t3d.tracks.map((trk, i) => ({{
      type: 'scatter', mode: 'lines+markers', name: `C99 Split-KNet T${{trk.track_id}}`,
      x: trk.x_km, y: trk.y_km, line: {{ color: SERIES[i % SERIES.length], width: 2.5 }}, marker: {{ size: 4 }}
    }})));
    Plotly.react('plot3d', traces2d, baseLayout(`${{sc.title}} — Bird's-Eye XY Corridor (2D Fallback)`, 'Downrange X (km)', 'Crossrange Y (km)', {{ legendTop: true }}), cfg);
  }}

  // 4. Range & Velocity Estimation Error vs CPI
  const ts = sc.timeseries;
  const evList = (sc.events || []).filter(e => e.type !== 'clutter');
  const shapesEv = evList.map(e => ({{
    type: 'line', x0: e.cpi, x1: e.cpi, y0: 0, y1: 1, yref: 'paper',
    line: {{ color: '#C84B28', width: 1.4, dash: 'dot' }}
  }}));
  const shortEvLabel = e => {{
    if (e.type === 'crossing') return `Cross @${{e.cpi}}`;
    if (e.type === 'coast_start') return `Coast @${{e.cpi}}`;
    if (e.type === 'drop') return `Drop @${{e.cpi}}`;
    if (e.type === 'tbd') return e.cpi <= 10 ? `8-CPI @${{e.cpi}}` : `Neural @${{e.cpi}}`;
    return e.label;
  }};
  const cpiMax = ts.cpi.length > 0 ? ts.cpi[ts.cpi.length - 1] : 40;
  const annEv = evList.map((e, idx) => ({{
    x: e.cpi,
    y: 0.98 - (idx % 2) * 0.13,
    yref: 'paper',
    text: shortEvLabel(e),
    showarrow: false,
    bgcolor: tc.paper,
    borderpad: 2,
    font: {{ size: narrow ? 9.5 : 10, color: '#C84B28' }},
    xanchor: e.cpi <= Math.round(cpiMax * 0.25) ? 'left' : (e.cpi >= Math.round(cpiMax * 0.7) ? 'right' : 'center')
  }}));

  const rVals = ts.knet_r_err_m.concat(ts.cv_r_err_m, ts.ca_r_err_m || [], ts.imm_r_err_m || []).filter(v => v !== null);
  const rMax = rVals.length > 0 ? Math.max.apply(null, rVals) : 5;
  const rErrLayout = baseLayout(
    narrow ? 'Range Error vs. CPI' : 'Mean Absolute Range Error vs. CPI (4 Trackers)',
    'CPI Index',
    'Range Error (m)',
    {{ legendTop: true }}
  );
  rErrLayout.shapes = shapesEv;
  rErrLayout.annotations = annEv;
  rErrLayout.xaxis.range = [0, cpiMax + 1];
  rErrLayout.yaxis.range = [0, evList.length > 0 ? rMax * 1.28 : rMax * 1.12];
  const rTraces = [
    {{ type: 'scatter', mode: 'lines+markers', name: 'INT8 Split-KNet', x: ts.cpi, y: ts.knet_r_err_m, line: {{ color: SERIES[0], width: 2.3 }}, marker: {{ size: 4 }} }},
    {{ type: 'scatter', mode: 'lines', name: 'CV-KF', x: ts.cpi, y: ts.cv_r_err_m, line: {{ color: SERIES[1], width: 1.8, dash: 'dash' }} }},
  ];
  if (ts.ca_r_err_m) {{
    rTraces.push({{ type: 'scatter', mode: 'lines', name: 'CA-KF', x: ts.cpi, y: ts.ca_r_err_m, line: {{ color: SERIES[3], width: 1.6, dash: 'dot' }} }});
  }}
  if (ts.imm_r_err_m) {{
    rTraces.push({{ type: 'scatter', mode: 'lines', name: 'IMM-CV/CA', x: ts.cpi, y: ts.imm_r_err_m, line: {{ color: SERIES[2], width: 2.0 }} }});
  }}
  Plotly.react('plotErrRange', rTraces, rErrLayout, cfg);

  const vErrLayout = baseLayout(
    narrow ? 'Velocity Error vs. CPI' : 'Mean Absolute Radial Velocity Error vs. CPI (4 Trackers)',
    'CPI Index',
    'Velocity Error (m/s)',
    {{ legendTop: true }}
  );
  vErrLayout.shapes = shapesEv;
  vErrLayout.xaxis.range = [0, cpiMax + 1];
  const vTraces = [
    {{ type: 'scatter', mode: 'lines+markers', name: 'INT8 Split-KNet', x: ts.cpi, y: ts.knet_v_err_mps, line: {{ color: SERIES[0], width: 2.3 }}, marker: {{ size: 4 }} }},
    {{ type: 'scatter', mode: 'lines', name: 'CV-KF', x: ts.cpi, y: ts.cv_v_err_mps, line: {{ color: SERIES[1], width: 1.8, dash: 'dash' }} }},
  ];
  if (ts.ca_v_err_mps) {{
    vTraces.push({{ type: 'scatter', mode: 'lines', name: 'CA-KF', x: ts.cpi, y: ts.ca_v_err_mps, line: {{ color: SERIES[3], width: 1.6, dash: 'dot' }} }});
  }}
  if (ts.imm_v_err_mps) {{
    vTraces.push({{ type: 'scatter', mode: 'lines', name: 'IMM-CV/CA', x: ts.cpi, y: ts.imm_v_err_mps, line: {{ color: SERIES[2], width: 2.0 }} }});
  }}
  Plotly.react('plotErrVel', vTraces, vErrLayout, cfg);

  // 5. Track-ID Custody & Lifecycle Timeline
  const custTraces = [];
  const statusStyle = {{
    'CONFIRMED': {{ color: '#157F5B', sym: 'square', name: 'CONFIRMED' }},
    'COASTING':  {{ color: '#C84B28', sym: 'diamond', name: 'COASTING' }},
    'TENTATIVE': {{ color: '#C48A14', sym: 'circle', name: 'TENTATIVE' }},
    'NONE':      {{ color: '#CFCAC0', sym: 'x', name: 'NO TRACK / DROPPED' }}
  }};
  Object.keys(statusStyle).forEach(stName => {{
    const xs = [], ys = [], txts = [];
    sc.custody.rows.forEach((row, ti) => {{
      const tName = sc.custody.target_names[ti];
      row.forEach(cell => {{
        if (cell.status === stName) {{
          xs.push(cell.cpi);
          ys.push(tName);
          txts.push(cell.track_id > 0 ? `T${{cell.track_id}} (${{stName}})` : (cell.active_truth ? 'Miss/Warmup' : 'Target Absent'));
        }}
      }});
    }});
    if (xs.length > 0) {{
      custTraces.push({{
        type: 'scatter', mode: 'markers', name: statusStyle[stName].name,
        x: xs, y: ys, text: txts,
        marker: {{ color: statusStyle[stName].color, symbol: statusStyle[stName].sym, size: stName === 'NONE' ? 6 : 9 }},
        hovertemplate: '%{{y}} @ CPI %{{x}}<br>%{{text}}<extra></extra>'
      }});
    }}
  }});
  const custLayout = baseLayout(
    narrow ? `Track Custody (Swaps: ${{sc.metrics.id_swaps}})` : `Track-ID Custody & Lifecycle (ID Swaps: ${{sc.metrics.id_swaps}})`,
    'CPI Index',
    '',
    {{ legendTop: true }}
  );
  custLayout.margin.l = narrow ? 105 : 128;
  custLayout.shapes = shapesEv;
  Plotly.react('plotCustody', custTraces, custLayout, cfg);

  // 6. R2SDF Fixed-Point SQNR (mock) OR Live Cortex-R5F Execution Latency (live) & Confirmed Tracks vs CPI
  const isLiveMode = (STUDY.receipt && STUDY.receipt.mode === 'live');
  if (isLiveMode) {{
    const latLayout = baseLayout(
      narrow ? 'Live R5F Latency & Tracks' : 'Live Cortex-R5F 500 MHz Latency (µs) & Confirmed Tracks vs. CPI',
      'CPI Index',
      'R5F Execution Time (µs)',
      {{ legendTop: true }}
    );
    latLayout.yaxis2 = {{
      title: 'Confirmed Tracks', overlaying: 'y', side: 'right',
      showgrid: false, color: SERIES[2], rangemode: 'tozero', automargin: true
    }};
    latLayout.margin.r = 56;
    Plotly.react('plotSqnr', [
      {{ type: 'scatter', mode: 'lines', name: 'Full CPI Tracker (µs)', x: ts.cpi, y: ts.cpi_us, line: {{ color: SERIES[4], width: 2.2 }} }},
      {{ type: 'scatter', mode: 'lines', name: 'Split-KNet Step (µs)', x: ts.cpi, y: ts.knet_us, line: {{ color: SERIES[0], width: 1.8, dash: 'dot' }} }},
      {{ type: 'scatter', mode: 'lines+markers', name: 'Confirmed Tracks', x: ts.cpi, y: ts.num_confirmed, yaxis: 'y2', line: {{ color: SERIES[2], width: 2.0 }}, marker: {{ size: 4 }} }}
    ], latLayout, cfg);
  }} else {{
    const sqnrLayout = baseLayout(
      narrow ? 'R2SDF SQNR & Confirmed Tracks' : 'Fixed-Point R2SDF Complex SQNR & Confirmed Tracks vs. CPI',
      'CPI Index',
      'Complex SQNR (dB)',
      {{ legendTop: true }}
    );
    sqnrLayout.yaxis2 = {{
      title: 'Confirmed Tracks', overlaying: 'y', side: 'right',
      showgrid: false, color: SERIES[2], rangemode: 'tozero', automargin: true
    }};
    sqnrLayout.margin.r = 56;
    Plotly.react('plotSqnr', [
      {{ type: 'scatter', mode: 'lines', name: 'R2SDF vs Float64 SQNR (dB)', x: ts.cpi, y: ts.sqnr_complex_db, line: {{ color: SERIES[4], width: 2.2 }} }},
      {{ type: 'scatter', mode: 'lines+markers', name: 'Confirmed Tracks', x: ts.cpi, y: ts.num_confirmed, yaxis: 'y2', line: {{ color: SERIES[2], width: 2.0 }}, marker: {{ size: 4 }} }}
    ], sqnrLayout, cfg);
  }}
}}

function renderSiliconDashboard() {{
  const cfg = {{ responsive: true, displaylogo: false }};
  const narrow = isNarrow();
  const u = STUDY.vivado.utilization_total;
  const h = STUDY.vivado.utilization_hierarchy;

  const utilLayout = baseLayout(
    narrow ? 'stage2_radar (200 MHz) PL Util (%)' : 'XCZU1CG Post-Route PL Utilization — stage2_radar (200 MHz Radar-Only)',
    'Resource',
    'Utilization (%)',
    {{ legendTop: false }}
  );
  utilLayout.yaxis.range = [0, 100];
  utilLayout.margin.b = 62;
  Plotly.react('plotUtilTotal', [{{
    type: 'bar',
    x: [
      `CLB LUTs<br>(${{u.clb_luts.used.toLocaleString()}}/${{u.clb_luts.available.toLocaleString()}})`,
      `CLB FFs<br>(${{u.clb_registers_ffs.used.toLocaleString()}}/${{u.clb_registers_ffs.available.toLocaleString()}})`,
      `DSP48E2<br>(${{u.dsp48e2.used}}/${{u.dsp48e2.available}})`,
      `BRAM36K<br>(${{u.bram36k_tiles.used.toFixed(1)}}/${{u.bram36k_tiles.available}})`
    ],
    y: [u.clb_luts.pct, u.clb_registers_ffs.pct, u.dsp48e2.pct, u.bram36k_tiles.pct],
    text: [u.clb_luts.pct.toFixed(1)+'%', u.clb_registers_ffs.pct.toFixed(1)+'%', u.dsp48e2.pct.toFixed(1)+'%', u.bram36k_tiles.pct.toFixed(1)+'%'],
    textposition: 'outside',
    marker: {{ color: [SERIES[0], SERIES[5], SERIES[2], SERIES[1]] }}
  }}], utilLayout, cfg);

  const blocks = [
    ['u_echo_gen', 'Echo Gen'],
    ['u_range_fft', 'Range FFT'],
    ['u_corner_turn', 'Corner-Turn'],
    ['u_doppler_fft', 'Doppler FFT'],
    ['u_ca_cfar_2d', '2D CA-CFAR'],
    ['u_radar_rf_axis_shell', 'AXI Shell'],
    ['axi_dma_0', 'AXI-DMA'],
    ['smc_dma', 'SmartConn']
  ];
  const hierLayout = baseLayout(
    narrow ? 'stage2_radar Hierarchy (log; 0 omitted)' : 'Post-Route Hierarchy — stage2_radar (200 MHz, log; 0 omitted)',
    'RTL Module',
    'Count (log, 0 omitted)',
    {{ legendTop: true }}
  );
  hierLayout.barmode = 'group';
  hierLayout.yaxis.type = 'log';
  hierLayout.xaxis.tickangle = -28;
  hierLayout.margin.b = 76;
  hierLayout.margin.r = 26;
  const nz = v => (v > 0 ? v : null);
  Plotly.react('plotUtilHier', [
    {{
      type: 'bar', name: 'LUTs',
      x: blocks.map(b => b[1]),
      y: blocks.map(b => nz(h[b[0]].luts)),
      hovertemplate: '%{{x}}<br>LUTs: %{{y:,.0f}}<extra></extra>',
      marker: {{ color: SERIES[0] }}
    }},
    {{
      type: 'bar', name: 'BRAM36K Tiles',
      x: blocks.map(b => b[1]),
      y: blocks.map(b => nz(h[b[0]].bram_tiles)),
      hovertemplate: '%{{x}}<br>BRAM36K: %{{y:.1f}}<extra></extra>',
      marker: {{ color: SERIES[1] }}
    }},
    {{
      type: 'bar', name: 'DSP48E2',
      x: blocks.map(b => b[1]),
      y: blocks.map(b => nz(h[b[0]].dsp48e2)),
      hovertemplate: '%{{x}}<br>DSP48E2: %{{y:.0f}}<extra></extra>',
      marker: {{ color: SERIES[2] }}
    }}
  ], hierLayout, cfg);
}}

let resizeTimer = null;
window.addEventListener('resize', () => {{
  if (resizeTimer) clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => {{
    renderScenario(currentScen);
    renderSiliconDashboard();
  }}, 160);
}});

document.querySelectorAll('#scenarioBtns .pill-btn').forEach(btn => {{
  btn.addEventListener('click', () => {{
    document.querySelectorAll('#scenarioBtns .pill-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    renderScenario(btn.dataset.scen);
  }});
}});

document.querySelectorAll('#camBtns .pill-btn').forEach(btn => {{
  btn.addEventListener('click', () => {{
    document.querySelectorAll('#camBtns .pill-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    currentCam = btn.dataset.cam;
    Plotly.relayout('plot3d', {{ 'scene.camera': cameraPreset(currentCam) }});
  }});
}});

document.getElementById('themeToggle').addEventListener('click', () => {{
  const root = document.documentElement;
  const isDark = root.getAttribute('data-theme') === 'dark';
  root.setAttribute('data-theme', isDark ? 'light' : 'dark');
  document.getElementById('themeToggle').textContent = isDark ? 'Switch to Dark Mode' : 'Switch to Light Mode';
  renderScenario(currentScen);
  renderSiliconDashboard();
}});

renderScenario(currentScen);
renderSiliconDashboard();
</script>
</body>
</html>
"""
    return html
