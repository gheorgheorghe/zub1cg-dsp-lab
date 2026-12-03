/*
 * ZUBoard 1CG Stage 2 Radar — Bare-Metal Cortex-R5F Deterministic Multi-Target
 * Tracker with Zero-Float INT8 3D Split-KalmanNet (`zu1cg_split_kalmannet`).
 *
 * Build in Vitis 2024.2 Unified IDE (standalone on psu_cortexr5_0, PROJECT=stage2_radar).
 *
 * LPDDR4 Partition (sw/build_vitis.py):
 *   - 0x0000_0000 .. 0x2FFF_FFFF (768 MB): Cortex-A53 private
 *   - 0x3000_0000 .. 0x3FDF_FFFF (254 MB): Cortex-R5F private
 *   - 0x3FE0_0000 .. 0x3FEF_FFFF (  1 MB): Shared A53 <-> R5F Track Telemetry Mailbox
 *
 * Per-CPI Real-Time Loop:
 *   1. Poll PL CPI_COUNT (0x84) at S2_DSP_SLOT_BASEADDR (0x8001_0000).
 *   2. Drain AXI-Lite CFAR Detection FIFO Mailbox (0x90/0x94/0x98 + W1P 0x9C POP).
 *   3. Cluster adjacent hits, run exact Hungarian GNN + M-of-N (2-of-3, coast=5),
 *      update each track with zero-float INT8 Split-KalmanNet (`split_knet_step_q10`)
 *      alongside a classical 2-state CV Kalman reference, profiling exact TTC latency.
 *   4. Publish 64-byte-aligned 640-byte Track Telemetry Mailbox to 0x3FE0_0000 with
 *      seqlock + Xil_DCacheFlushRange() for tear-free Cortex-A53 UDP CMD_TRACK_READ.
 */

#include <stdint.h>
#include <string.h>
#include "xil_io.h"
#include "xil_cache.h"
#include "xil_printf.h"
#include "xiltimer.h"

#include "radar_tracker_core.h"
#ifdef STAGE2_RADAR_AI
#include "tbd_2p1d_hw.h"
#endif

static inline uint32_t reg_rd(uint32_t off) {
    return Xil_In32(S2_DSP_SLOT_BASEADDR + off);
}

static inline void reg_wr(uint32_t off, uint32_t val) {
    Xil_Out32(S2_DSP_SLOT_BASEADDR + off, val);
}

/*
 * Vitis 2024.2 xiltimer (ttcps.c) backs u64 XTime with a 32-bit 100 MHz TTC
 * counter (wraps every 42.95 s). Use 32-bit unsigned differences for wrap safety.
 */
static uint32_t get_time_u32(void) {
    XTime t = 0ULL;
    XTime_GetTime(&t);
    return (uint32_t)t;
}

static inline void data_sync_barrier(void) {
#if defined(__GNUC__)
    __asm__ __volatile__("dsb" ::: "memory");
#endif
}

/* Static contexts in R5F private DDR4 .bss (zero heap allocation) */
static radar_tracker_ctx_t   g_tracker;
static radar_raw_det_t       g_raw_dets[RADAR_MAX_RAW_DETS];
static radar_track_mailbox_t g_mb_stage __attribute__((aligned(64)));
#ifdef STAGE2_RADAR_AI
static tbd_2p1d_hw_t         g_tbd_hw;
#endif

/*
 * Publish 640-byte Track Telemetry Mailbox to shared DDR4 (0x3FE0_0000)
 * using an even/odd seqlock + 64-byte cache-line flush so Cortex-A53 always
 * reads a coherent, tear-free snapshot.
 */
static void publish_mailbox(uint32_t pl_status, uint32_t *seq_counter) {
    volatile radar_track_mailbox_t *shared_mb =
        (volatile radar_track_mailbox_t *)(UINTPTR)RADAR_TRACK_MAILBOX_ADDR;

    uint32_t seq_odd  = (*seq_counter) + 1U;
    uint32_t seq_even = (*seq_counter) + 2U;
    *seq_counter = seq_even;

    /* 1. Signal write-in-progress on first cache line */
    shared_mb->seq_begin = seq_odd;
    data_sync_barrier();
    Xil_DCacheFlushRange((INTPTR)RADAR_TRACK_MAILBOX_ADDR, 64U);

    /* 2. Prepare full 640-byte payload locally with seq_begin still odd while flushing body */
    radar_tracker_export_mailbox(&g_tracker, pl_status, seq_even, &g_mb_stage);
    g_mb_stage.seq_begin = seq_odd;
    memcpy((void *)(UINTPTR)RADAR_TRACK_MAILBOX_ADDR, &g_mb_stage, sizeof(radar_track_mailbox_t));
    data_sync_barrier();
    Xil_DCacheFlushRange((INTPTR)RADAR_TRACK_MAILBOX_ADDR, sizeof(radar_track_mailbox_t));

    /* 3. Commit even seq_begin and flush line 0 so A53 sees complete 640B snapshot */
    shared_mb->seq_begin = seq_even;
    data_sync_barrier();
    Xil_DCacheFlushRange((INTPTR)RADAR_TRACK_MAILBOX_ADDR, 64U);
}

static uint32_t drain_cfar_fifo(radar_raw_det_t *dets, uint32_t max_dets) {
    uint32_t count = 0U;
    while (count < max_dets) {
        uint32_t st = reg_rd(S2_REG_STATUS);
        if (st & S2_STATUS_DET_EMPTY) {
            break;
        }
        uint32_t meta  = reg_rd(S2_REG_DET_FIFO_META);
        uint32_t pow   = reg_rd(S2_REG_DET_FIFO_POW);
        uint32_t noise = reg_rd(S2_REG_DET_FIFO_NOISE);
        reg_wr(S2_REG_DET_FIFO_POP, 1U);
        radar_decode_fifo_entry(meta, pow, noise, &dets[count]);
        count++;
    }
    return count;
}

int main(void) {
    uint32_t ver       = reg_rd(S2_REG_VERSION);
    uint32_t ver_stage = (ver >> S2_VERSION_STAGE_SHIFT) & 0xFFU;
    uint32_t grid_info = reg_rd(S2_REG_GRID_INFO);
    uint16_t n_range   = (uint16_t)((grid_info >> 16) & 0xFFFFU);
    uint16_t m_pulses  = (uint16_t)(grid_info & 0xFFFFU);

    xil_printf("\r\n============================================================\r\n");
    xil_printf("[R5F-S2] ZUBoard 1CG Stage 2 Radar Split-KalmanNet Tracker\r\n");
    xil_printf("[R5F-S2] PL VERSION=0x%08X (stage=%u) GRID=%ux%u\r\n",
               ver, ver_stage, (unsigned)n_range, (unsigned)m_pulses);
    xil_printf("[R5F-S2] Shared DDR4 Mailbox @ 0x%08X (%u bytes, 64B aligned)\r\n",
               RADAR_TRACK_MAILBOX_ADDR, (unsigned)sizeof(radar_track_mailbox_t));
    xil_printf("============================================================\r\n");

    if ((ver & S2_VERSION_MAGIC_MASK) != S2_VERSION_MAGIC_VAL ||
        ver_stage != S2_VERSION_STAGE_RADAR) {
        xil_printf("[R5F-S2] WARN: Unexpected PL VERSION 0x%08X (expected 0x5A5502xx)\r\n", ver);
    }

    radar_tracker_cfg_t cfg;
    radar_tracker_default_cfg(&cfg);
    if (n_range > 0U && m_pulses > 0U) {
        cfg.n_range  = n_range;
        cfg.m_pulses = m_pulses;
    }
    radar_tracker_init(&g_tracker, &cfg);
    radar_tracker_set_profiler(&g_tracker, get_time_u32, (uint32_t)COUNTS_PER_SECOND);
    xil_printf("[R5F-S2] Zero-Doppler MTI clutter notch: +/-%u.%u m/s\r\n",
               (unsigned)cfg.mti_notch_mps,
               (unsigned)((cfg.mti_notch_mps - (float)(unsigned)cfg.mti_notch_mps) * 10.0f));
#ifdef STAGE2_RADAR_AI
    tbd_2p1d_hw_init_default(&g_tbd_hw);
    xil_printf("[R5F-S2] Phase 2B tbd_2p1d_0 driver ready @ CTRL=0x%08X ARGS=0x%08X (idle=%u)\r\n",
               (unsigned)g_tbd_hw.ctrl_base,
               (unsigned)g_tbd_hw.control_base,
               tbd_2p1d_is_idle(&g_tbd_hw) ? 1U : 0U);
#endif

    const float nom_cpi_dt_s = (float)cfg.m_pulses / cfg.prf_hz;
    uint32_t mb_seq = 0U;
    uint32_t last_cpi = reg_rd(S2_REG_CPI_COUNT);
    uint32_t prev_cpi_t = get_time_u32();
    uint32_t last_log_t = prev_cpi_t;
    uint32_t log_sec = 0U;

    /* Clear any stale detections left before boot and publish initial empty mailbox */
    (void)drain_cfar_fifo(g_raw_dets, RADAR_MAX_RAW_DETS);
    publish_mailbox(reg_rd(S2_REG_STATUS), &mb_seq);

    while (1) {
        uint32_t cpi_now = reg_rd(S2_REG_CPI_COUNT);
        uint32_t now_t   = get_time_u32();

        if (cpi_now != last_cpi) {
            /* If PL soft_reset reset CPI_COUNT back to 0, re-init tracker cleanly */
            if (cpi_now < last_cpi) {
                xil_printf("[R5F-S2] PL CPI reset detected (%u -> %u), resetting tracks\r\n",
                           last_cpi, cpi_now);
                radar_tracker_init(&g_tracker, &cfg);
                radar_tracker_set_profiler(&g_tracker, get_time_u32, (uint32_t)COUNTS_PER_SECOND);
                prev_cpi_t = now_t;
            }

            uint32_t dt_ticks = now_t - prev_cpi_t;
            prev_cpi_t = now_t;
            float dt_s = (float)dt_ticks / (float)COUNTS_PER_SECOND;
            if (dt_s < nom_cpi_dt_s) {
                dt_s = nom_cpi_dt_s;
            } else if (dt_s > 0.25f) {
                dt_s = 0.25f;
            }

            /* Host scenario-replay override via PL SCRATCH (0xE8):
             *   [31:24]=0xA5 magic, [23:16]=MTI notch in 0.1 m/s (0=off), [15:0]=CPI dt in ms.
             * Host-driven replay steps CPIs as fast as UDP allows, but truth advances by the
             * scenario dt; wall-clock dt would make the tracker under-predict (lag bias ∝ v_r).
             * Any other magic keeps free-running behaviour (wall-clock dt, boot notch). */
            uint32_t ovr = reg_rd(S2_REG_SCRATCH);
            if ((ovr >> 24) == S2_SCRATCH_OVR_MAGIC) {
                uint32_t dt_ms = ovr & 0xFFFFU;
                if (dt_ms != 0U) {
                    dt_s = (float)dt_ms * 1.0e-3f;
                }
                float notch = (float)((ovr >> 16) & 0xFFU) * 0.1f;
                if (notch != g_tracker.cfg.mti_notch_mps) {
                    radar_tracker_set_mti_notch(&g_tracker, notch);
                }
            } else if (g_tracker.cfg.mti_notch_mps != cfg.mti_notch_mps) {
                radar_tracker_set_mti_notch(&g_tracker, cfg.mti_notch_mps);
            }

            uint32_t pl_status = reg_rd(S2_REG_STATUS);
            uint32_t n_raw = drain_cfar_fifo(g_raw_dets, RADAR_MAX_RAW_DETS);

            radar_tracker_step_cpi(&g_tracker, cpi_now, pl_status, g_raw_dets, n_raw, dt_s);
            publish_mailbox(pl_status, &mb_seq);
            last_cpi = cpi_now;
        }

        /* 1 Hz UART telemetry heartbeat */
        if ((now_t - last_log_t) >= (uint32_t)COUNTS_PER_SECOND) {
            last_log_t = now_t;
            log_sec++;
            xil_printf("[R5F-S2] t=%us cpi=%u dets=%u/%u notch=%u trk=%u/%u | knet=%uus cpi=%uus max=%uus calls=%u\r\n",
                       log_sec,
                       g_tracker.last_cpi_count,
                       g_tracker.last_raw_count,
                       g_tracker.last_clust_count,
                       g_tracker.clutter_notched_count,
                       radar_tracker_count_active(&g_tracker),
                       radar_tracker_count_confirmed(&g_tracker),
                       g_tracker.last_knet_us,
                       g_tracker.last_cpi_us,
                       g_tracker.max_cpi_us,
                       g_tracker.knet_calls);
        }
    }

    return 0;
}
