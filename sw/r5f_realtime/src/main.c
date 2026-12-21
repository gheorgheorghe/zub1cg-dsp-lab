/*
 * ZUBoard 1CG Stage 1 v4 — Cortex-R5F 1 kHz Deterministic MEMS/CVG Supervisor
 * with Autonomous Gauss-Newton Electrostatic Tuning (BT1/BT2/BX1/BX2),
 * Fix 1A–4C Real-Silicon SelfCal (Sync LMS f_d+2f_d, Band-Limited dsx/dt,
 * Exact Integer-Period Dither, Ultra-Slow Wiener tau_SC), and Strictly-Causal
 * INT8/Q6.10 Gyro TCN Hybrid Thermal-Hysteresis Fusion.
 *
 * Build in Vitis 2024.2 Unified IDE (standalone on psu_cortexr5_0).
 * LPDDR4 partition (sw/build_vitis.py): R5F owns 0x3000_0000..0x3FEF_FFFF
 * (zero overlap with Cortex-A53 0x0000_0000..0x2FFF_FFFF).
 *
 * Implements the deterministic 1 kHz state machine over AXI4-Lite (0x8001_0000):
 *   IDLE -> OPEN_LOOP_SWEEP -> PLL_ACQUIRE -> AGC_LOCK -> QUAD_NULL -> FTR_ACTIVE -> FAULT
 *
 * Inside FTR_ACTIVE (when R5F owns autonomous bring-up on Stage 1 v4 >= 0x5A55_0104
 * and CTRL_RAW_HOST is clear), runs drg_selfcal_step() (Fix 1A–4C) at 1 kHz paired
 * with the 5 Hz INT8 Causal Gyro TCN (drg_tcn_comp_tick_1khz) with zero heap
 * allocation and zero libm: the TCN cancels fast/medium thermal hysteresis from
 * PLL self-thermometry with zero rate ARW injection, while Fix 4A–4C cancels the
 * 20 Hz exact-integer dither (+ 2nd harmonic) via adaptive LMS and trims slow
 * non-thermal aging/charging with an ultra-slow tau_SC = 90 s loop.
 *
 * Also degrades gracefully to Stage 0 heartbeat mode if a Stage 0 bitstream is loaded.
 */

#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include "xil_io.h"
#include "xil_printf.h"
#include "xiltimer.h"
#include "r5f_hal.h"
#include "ipc_seqlock.h"
#include "drg_selfcal_gn.h"
#include "drg_tcn_comp.h"
#include "imu_nav_runner.h"

/* Must match hw/scripts/create_bd.tcl & sw/common/ipc_seqlock.h */
#define DSP_SLOT_BASEADDR   ZUB1CG_SLOT_DSP_BASE

/* Stage 0 RO registers (fallback) */
#define S0_REG_STATUS       0x30U
#define S0_REG_SAMPLE_CNT   0x34U
#define S0_REG_VERSION      0x38U

/* Fixed-point thresholds in Q2.22 (1.0 = 4,194,304) */
#define Q22_ONE             4194304
#define TH_DY_LOCK          83886    /* |DY| < 0.020 -> PLL locked */
#define TH_DX_LOCK          83886    /* |DX - DX_ref| < 0.020 -> AGC locked */
#define TH_SY_LOCK          41943    /* |SY| < 0.010 -> CLQ nulled */
#define TH_DX_COLLAPSE      838860   /* DX < 0.20 -> amplitude collapse fault */
#define TH_DY_UNLOCK        1468006  /* |DY| > 0.35 -> PLL unlock fault */

/* Timing constants (1 kHz deterministic loop) */
#define LOOP_HZ             1000U
#define LOCK_QUAL_TICKS     20U      /* 20 ms consecutive in-band to qualify lock */
#define SWEEP_STEPS         41U      /* +-200 Hz in 10 Hz steps @ 1 MHz HIL tick */
#define SWEEP_DWELL_TICKS   5U       /* 5 ms per frequency bin */
#define SWEEP_STEP_FTW      42950U   /* 10 Hz / 1 MHz * 2^32 */
#define FAULT_COOLDOWN_MS   500U

/* Fault bitmask */
#define FLT_AMP_COLLAPSE    (1U << 0)
#define FLT_PLL_UNLOCK      (1U << 1)
#define FLT_STREAM_OVF      (1U << 2)
#define FLT_STATE_TIMEOUT   (1U << 3)

typedef enum {
    ST_IDLE = 0,
    ST_OPEN_LOOP_SWEEP,
    ST_PLL_ACQUIRE,
    ST_AGC_LOCK,
    ST_QUAD_NULL,
    ST_FTR_ACTIVE,
    ST_FAULT
} gyro_state_t;

static const char *state_name(gyro_state_t s) {
    switch (s) {
        case ST_IDLE:            return "IDLE";
        case ST_OPEN_LOOP_SWEEP: return "OPEN_LOOP_SWEEP";
        case ST_PLL_ACQUIRE:     return "PLL_ACQUIRE";
        case ST_AGC_LOCK:        return "AGC_LOCK";
        case ST_QUAD_NULL:       return "QUAD_NULL";
        case ST_FTR_ACTIVE:      return "FTR_ACTIVE";
        case ST_FAULT:           return "FAULT";
        default:                 return "UNKNOWN";
    }
}

static inline uint32_t reg_rd(uint32_t off) {
    return r5f_reg_rd((uintptr_t)DSP_SLOT_BASEADDR, off);
}

static inline void reg_wr(uint32_t off, uint32_t val) {
    r5f_reg_wr((uintptr_t)DSP_SLOT_BASEADDR, off, val);
}

static inline int32_t reg_rd_s32(uint32_t off) {
    return r5f_reg_rd_s32((uintptr_t)DSP_SLOT_BASEADDR, off);
}

static inline uint32_t iabs32(int32_t v) {
    return (v < 0) ? (uint32_t)(-v) : (uint32_t)v;
}

static inline uint32_t get_time_u32(void) {
    return r5f_get_time_u32();
}

static void run_stage0_heartbeat(void) {
    const uint32_t tick_counts = (uint32_t)(COUNTS_PER_SECOND / LOOP_HZ);
    uint32_t next_deadline = get_time_u32();

    uint32_t tick = 0;
    while (1) {
        next_deadline += tick_counts;
        uint32_t now;
        do {
            now = get_time_u32();
        } while ((int32_t)(now - next_deadline) < 0);

        tick++;
        if ((tick % 1000U) == 0U) {
            uint32_t status = reg_rd(S0_REG_STATUS);
            uint32_t scnt   = reg_rd(S0_REG_SAMPLE_CNT);
            xil_printf("[R5F-S0] t=%us status=0x%08X samples=%u\r\n",
                       tick / 1000U, status, scnt);
        }
    }
}

/* Static Autonomous SelfCal + Gauss-Newton Context (lives in R5F DDR 0x3000_0000+) */
static drg_selfcal_ctx_t g_selfcal_ctx;
static drg_selfcal_out_t g_selfcal_out;

/* Static Strictly-Causal INT8/Q6.10 Gyro TCN Thermal-Hysteresis Compensator (R5F DDR .bss) */
static drg_tcn_comp_ctx_t g_tcn_ctx;
static drg_tcn_comp_out_t g_tcn_out;

/* Static Level 2/3 SO(3) ESKF + Causal INT8 AI-IMU 1D-CNN + Click SPI Runner (R5F DDR .bss) */
static imu_nav_runner_t g_imu_nav;

static uint32_t r5f_time_us(void) {
    const uint32_t ticks_per_us = (uint32_t)(COUNTS_PER_SECOND / 1000000ULL);
    return (ticks_per_us > 0U) ? (get_time_u32() / ticks_per_us) : get_time_u32();
}

static uint32_t r5f_mmio_rd_cb(uintptr_t base, uint32_t off) {
    return r5f_reg_rd(base, off);
}

static void r5f_mmio_wr_cb(uintptr_t base, uint32_t off, uint32_t val) {
    r5f_reg_wr(base, off, val);
}

/* Program Stage 1 v4 SelfCal/Dynamics AXI-Lite registers from R5F supervisor output */
static void apply_selfcal_hw_outputs(uint32_t ctrl_cur, const drg_selfcal_out_t *out) {
    /* Update FTR-setpoint sine dither (0x14, 24-bit signed Q2.22) */
    reg_wr(S1_REG_SX_REF, (uint32_t)out->sx_ref_q22 & 0xFFFFFFU);

    if (out->hw_cfg_dirty) {
        reg_wr(S1_REG_DRIVE_PHI_BASE,   (uint32_t)out->drive_phi_base_q22 & 0xFFFFFFU);
        reg_wr(S1_REG_DRIVE_PHI_FREQCO, (uint32_t)out->drive_phi_freqco_reg & 0xFFFFFFU);
        reg_wr(S1_REG_SLEW_SX_THRESH,   out->slew_sx_thresh_q22 & 0xFFFFFFU);
        reg_wr(S1_REG_CLQ_DECOUPLE_K,   (uint32_t)out->clq_decouple_k_q14 & 0xFFFFU);
    }

    uint32_t ctrl_next = (ctrl_cur | out->ctrl_set_mask) & ~out->ctrl_clr_mask;
    if (ctrl_next != ctrl_cur) {
        reg_wr(S1_REG_CTRL, ctrl_next);
    }
}

int main(void) {
    uint32_t ver_s1 = reg_rd(S1_REG_VERSION);
    if (((ver_s1 >> 16) & 0xFFFFU) != 0x5A55U) {
        uint32_t ver_s0 = reg_rd(S0_REG_VERSION);
        xil_printf("[R5F] Stage 0 slot detected (VER=0x%08X). Running heartbeat.\r\n", ver_s0);
        run_stage0_heartbeat();
        return 0;
    }

    const bool is_v4_rtl = ((ver_s1 & 0xFFFFU) >= 0x0104U);
    xil_printf("\r\n[R5F] Stage 1 v4 CVG 1 kHz Supervisor + Autonomous SelfCal/GN started (VER=0x%08X)\r\n",
               ver_s1);

    drg_selfcal_cfg_t sc_cfg;
    drg_selfcal_default_cfg(&sc_cfg);
    sc_cfg.loop_hz = (double)LOOP_HZ;
    /* Real-Silicon Hybrid Fusion: Fix 4A (Sync LMS f_d+2f_d) + Fix 4B (80 Hz BL dsx/dt)
     * + Fix 4C (exact integer-period 20 Hz dither + ultra-slow 90 s SelfCal trim) paired
     * with the 5 Hz INT8 Causal Gyro TCN (zero-ARW thermal-hysteresis feedforward). */
    sc_cfg.fix_mask = SELFCAL_ALL_FIXES_REALSILICON;
    sc_cfg.dither_freq_hz = drg_nearest_integer_period_dither_hz((double)LOOP_HZ, 20.0);
    sc_cfg.diff_cutoff_hz = 80.0;
    sc_cfg.sc_wiener_tau_s = 90.0;
    drg_selfcal_init(&g_selfcal_ctx, &sc_cfg);

    drg_tcn_comp_cfg_t tcn_cfg;
    drg_tcn_comp_default_cfg(&tcn_cfg);
    tcn_cfg.loop_hz = LOOP_HZ;
    drg_tcn_comp_init(&g_tcn_ctx, &tcn_cfg);

    /* Initialize Level 2 SO(3) ESKF + Causal INT8 AI-IMU 1D-CNN (+ Level 3 Click SPI if enabled) */
#ifdef ENABLE_CLICK_IMU
    const bool enable_click_spi = true;
#else
    const bool enable_click_spi = false;
#endif
    /* Initialize shared DDR4 FTRT batch IPC ring header cleanly (0x3FE0_2000) */
    imu_nav_runner_init_batch((uintptr_t)IMU_NAV_BATCH_ADDR);

    uint32_t pl_tcn_st = reg_rd(0xF4U);
    double pl_clk_hz = ((((pl_tcn_st >> 4) & 0xFU) >= 2U) ? 240000000.0 : 200000000.0);
    imu_nav_runner_init(
        &g_imu_nav,
        (uintptr_t)IMU_NAV_CMD_ADDR,
        (uintptr_t)IMU_NAV_MAILBOX_ADDR,
        (uintptr_t)ZUB1CG_SLOT_IMU_SPI_BASE,
        enable_click_spi,
        pl_clk_hz,
        r5f_time_us,
        r5f_mmio_rd_cb,
        r5f_mmio_wr_cb
    );
    xil_printf("[R5F-IMU] Level 2 SO(3) ESKF + INT8 AI-IMU CNN online (SPI=%u chip=%s WHO=0x%02X/0x%02X)\r\n",
               g_imu_nav.spi_hw_present ? 1U : 0U,
               imu_nav_chip_name(g_imu_nav.spi_chip_type),
               (unsigned)g_imu_nav.spi_whoami_icm,
               (unsigned)g_imu_nav.spi_whoami_lsm);

    const uint32_t tick_counts = (uint32_t)(COUNTS_PER_SECOND / LOOP_HZ);
    uint32_t next_deadline = get_time_u32();

    gyro_state_t state = ST_IDLE;
    gyro_state_t prev_state = ST_FAULT;
    uint32_t tick_ms = 0U;
    uint32_t state_ticks = 0U;
    uint32_t qual_cnt = 0U;
    uint32_t fault_cnt = 0U;
    uint32_t fault_mask = 0U;
    bool r5f_owns_selfcal = false;

    /* Open-loop frequency sweep state */
    uint32_t sweep_nom_ftw = 0U;
    uint32_t sweep_best_ftw = 0U;
    uint32_t sweep_best_amp = 0U;
    uint32_t sweep_idx = 0U;
    uint32_t sweep_dwell = 0U;

    uint32_t max_exec_us = 0U;
    uint32_t cached_status = reg_rd(S1_REG_STATUS);

    while (1) {
        /* Deterministic 1 kHz deadline pacing with event-driven FTRT batch drain while idle */
        next_deadline += tick_counts;
        uint32_t t_start, t_end;
        do {
            uint32_t batch_n = imu_nav_runner_service_batch(
                &g_imu_nav,
                (uintptr_t)IMU_NAV_BATCH_ADDR,
                (int32_t)g_tcn_out.bias_comp_mdph,
                (int32_t)(g_selfcal_out.bias_est_dph * 1000.0),
                0U,
                max_exec_us,
                cached_status,
                (state == ST_FTR_ACTIVE),
                g_selfcal_out.slew_blank_active
            );
            t_start = get_time_u32();
            if (batch_n > 0U && (int32_t)(t_start - next_deadline) >= 0) {
                /* Batch exceeded spare slice; re-anchor deadline cleanly without burst catch-up */
                next_deadline = t_start;
                break;
            }
        } while ((int32_t)(t_start - next_deadline) < 0);

        tick_ms++;
        state_ticks++;

        uint32_t ctrl   = reg_rd(S1_REG_CTRL);
        uint32_t status = reg_rd(S1_REG_STATUS);
        cached_status   = status;
        int32_t  dx     = reg_rd_s32(S1_REG_DX_RO);
        int32_t  dy     = reg_rd_s32(S1_REG_DY_RO);
        int32_t  sx     = reg_rd_s32(S1_REG_SX_RO);
        int32_t  sy     = reg_rd_s32(S1_REG_SY_RO);
        int32_t  dx_ref = reg_rd_s32(S1_REG_DX_REF);
        if (dx_ref <= 0) dx_ref = Q22_ONE;

        if (state != prev_state) {
            xil_printf("[R5F] t=%ums STATE -> %s (CTRL=0x%03X STATUS=0x%08X)\r\n",
                       tick_ms, state_name(state), ctrl & 0xFFFU, status);
            if (state == ST_FTR_ACTIVE) {
                drg_tcn_comp_reset(&g_tcn_ctx);
                if (r5f_owns_selfcal && is_v4_rtl) {
                    drg_selfcal_init(&g_selfcal_ctx, &sc_cfg);
                    drg_selfcal_trigger_gn(&g_selfcal_ctx);
                    xil_printf("[R5F] Hybrid Fix 1A-4C SelfCal (20Hz LMS, tau=90s) + GN + INT8 TCN armed\r\n");
                } else {
                    xil_printf("[R5F] INT8 Causal TCN thermal-hysteresis compensator armed (5 Hz)\r\n");
                }
            }
            prev_state = state;
            state_ticks = 0U;
            qual_cnt = 0U;
            fault_cnt = 0U;
        }

        switch (state) {
            case ST_IDLE:
                r5f_owns_selfcal = false;
                /* Wait for host/preset to assert RUN, then either join active loop or acquire */
                if ((ctrl & CTRL_RUN) && !(ctrl & CTRL_SOFT_RST)) {
                    if (ctrl & CTRL_RAW_HOST) {
                        /* Host running open-loop free ringdown / Q-fit: stay passive! */
                        break;
                    }
                    if ((ctrl & (CTRL_PLL | CTRL_AGC)) == (CTRL_PLL | CTRL_AGC)) {
                        /* Host already armed PLL+AGC (e.g., step/quad/adev/v4 demo): monitor passively */
                        r5f_owns_selfcal = false;
                        state = (ctrl & CTRL_FTR) ? ST_FTR_ACTIVE : ST_PLL_ACQUIRE;
                    } else {
                        /* Autonomous R5F bring-up: engage PLL+AGC directly on programmed BASE_FTW
                         * (avoids knocking a high-Q DRG off its 0.11 Hz linewidth with a +/-200 Hz sweep). */
                        r5f_owns_selfcal = true;
                        sweep_nom_ftw  = reg_rd(S1_REG_BASE_FTW);
                        sweep_best_ftw = sweep_nom_ftw;
                        sweep_best_amp = 0U;
                        sweep_idx      = 0U;
                        sweep_dwell    = 0U;
                        reg_wr(S1_REG_CTRL, (ctrl & ~(CTRL_CLQ | CTRL_FTR)) | CTRL_RUN | CTRL_PLL | CTRL_AGC);
                        state = ST_PLL_ACQUIRE;
                    }
                }
                break;

            case ST_OPEN_LOOP_SWEEP: {
                if (sweep_dwell == 0U) {
                    int32_t step_off = (int32_t)sweep_idx - (int32_t)(SWEEP_STEPS / 2U);
                    uint32_t ftw = (uint32_t)((int32_t)sweep_nom_ftw + step_off * (int32_t)SWEEP_STEP_FTW);
                    reg_wr(S1_REG_BASE_FTW, ftw);
                }
                sweep_dwell++;
                if (sweep_dwell >= SWEEP_DWELL_TICKS) {
                    /* L1 amplitude proxy |DX| + |DY| (fast integer peak detector) */
                    uint32_t amp = iabs32(dx) + iabs32(dy);
                    if (amp > sweep_best_amp) {
                        sweep_best_amp = amp;
                        sweep_best_ftw = reg_rd(S1_REG_BASE_FTW);
                    }
                    sweep_dwell = 0U;
                    sweep_idx++;
                    if (sweep_idx >= SWEEP_STEPS) {
                        reg_wr(S1_REG_BASE_FTW, sweep_best_ftw);
                        reg_wr(S1_REG_CTRL, (ctrl & ~(CTRL_CLQ | CTRL_FTR)) | CTRL_RUN | CTRL_PLL | CTRL_AGC);
                        state = ST_PLL_ACQUIRE;
                    }
                }
                break;
            }

            case ST_PLL_ACQUIRE:
                if (!(ctrl & CTRL_RUN) || (ctrl & CTRL_SOFT_RST) || (ctrl & CTRL_RAW_HOST)) {
                    r5f_owns_selfcal = false;
                    state = ST_IDLE;
                    break;
                }
                if (iabs32(dy) < TH_DY_LOCK) {
                    qual_cnt++;
                    if (qual_cnt >= LOCK_QUAL_TICKS) {
                        state = ST_AGC_LOCK;
                    }
                } else {
                    qual_cnt = 0U;
                }
                if (r5f_owns_selfcal && state_ticks > 2000U) {
                    fault_mask |= FLT_STATE_TIMEOUT;
                    state = ST_FAULT;
                }
                break;

            case ST_AGC_LOCK:
                if (!(ctrl & CTRL_RUN) || (ctrl & CTRL_SOFT_RST) || (ctrl & CTRL_RAW_HOST)) {
                    r5f_owns_selfcal = false;
                    state = ST_IDLE;
                    break;
                }
                if (iabs32(dx - dx_ref) < TH_DX_LOCK) {
                    qual_cnt++;
                    if (qual_cnt >= LOCK_QUAL_TICKS) {
                        if (r5f_owns_selfcal) {
                            reg_wr(S1_REG_CTRL, ctrl | CTRL_RUN | CTRL_PLL | CTRL_AGC | CTRL_CLQ);
                        }
                        state = ST_QUAD_NULL;
                    }
                } else {
                    qual_cnt = 0U;
                }
                if (r5f_owns_selfcal && state_ticks > 2000U) {
                    fault_mask |= FLT_STATE_TIMEOUT;
                    state = ST_FAULT;
                }
                break;

            case ST_QUAD_NULL:
                if (!(ctrl & CTRL_RUN) || (ctrl & CTRL_SOFT_RST) || (ctrl & CTRL_RAW_HOST)) {
                    r5f_owns_selfcal = false;
                    state = ST_IDLE;
                    break;
                }
                if (iabs32(sy) < TH_SY_LOCK) {
                    qual_cnt++;
                    if (qual_cnt >= LOCK_QUAL_TICKS) {
                        if (r5f_owns_selfcal) {
                            reg_wr(S1_REG_CTRL, ctrl | CTRL_RUN | CTRL_PLL | CTRL_AGC | CTRL_CLQ | CTRL_FTR);
                        }
                        state = ST_FTR_ACTIVE;
                    }
                } else {
                    qual_cnt = 0U;
                }
                if (r5f_owns_selfcal && state_ticks > 2000U) {
                    fault_mask |= FLT_STATE_TIMEOUT;
                    state = ST_FAULT;
                }
                break;

            case ST_FTR_ACTIVE: {
                /* Continuous real-time fault supervision */
                if (!(ctrl & CTRL_RUN) || (ctrl & CTRL_SOFT_RST) || (ctrl & CTRL_RAW_HOST)) {
                    if (r5f_owns_selfcal) {
                        reg_wr(S1_REG_SX_REF, 0U);
                        r5f_owns_selfcal = false;
                    }
                    state = ST_IDLE;
                    break;
                }
                /* Only trip ST_FAULT / modify CTRL when R5F owns autonomous bring-up
                 * (never interfere with host-owned mode-swap or diagnostic demos!). */
                if (r5f_owns_selfcal) {
                    uint32_t flt_now = 0U;
                    if (dx < TH_DX_COLLAPSE) {
                        flt_now |= FLT_AMP_COLLAPSE;
                    }
                    if (iabs32(dy) > TH_DY_UNLOCK) {
                        flt_now |= FLT_PLL_UNLOCK;
                    }
                    if (flt_now != 0U) {
                        fault_cnt++;
                        if (fault_cnt >= 50U) {
                            fault_mask |= flt_now;
                            state = ST_FAULT;
                            break;
                        }
                    } else {
                        fault_cnt = 0U;
                    }
                }

                /* Autonomous 1 kHz SelfCal (Fix 1A-4C) + Gauss-Newton supervisor */
                int32_t pll_adj_ftr = reg_rd_s32(S1_REG_PLL_ADJ_RO);
                int32_t ftr_adj_ftr = reg_rd_s32(S1_REG_FTR_ADJ_RO);
                double omega_for_tcn_dps;

                if (r5f_owns_selfcal && is_v4_rtl) {
                    drg_selfcal_in_t sc_in;
                    sc_in.dx_q22             = dx;
                    sc_in.dy_q22             = dy;
                    sc_in.sx_q22             = sx;
                    sc_in.sy_q22             = sy;
                    sc_in.pll_adj_40b        = pll_adj_ftr;
                    sc_in.agc_adj_q22        = reg_rd_s32(S1_REG_AGC_ADJ_RO);
                    sc_in.clq_adj_q22        = reg_rd_s32(S1_REG_CLQ_ADJ_RO);
                    sc_in.ftr_adj_q22        = ftr_adj_ftr;
                    sc_in.status_reg         = status;
                    sc_in.ctrl_reg           = ctrl;
                    sc_in.use_direct_phys    = false;
                    sc_in.df_center_hz       = 0.0;
                    sc_in.df_diag_hz         = 0.0;
                    sc_in.clq_dps            = 0.0;
                    sc_in.omega_meas_dps     = 0.0;
                    sc_in.dq_demod_i_err     = 0.0;
                    sc_in.dq_demod_q_err     = 0.0;
                    sc_in.drive_phi_meas_deg = 0.0;

                    drg_selfcal_step(&g_selfcal_ctx, &sc_in, &g_selfcal_out);
                    apply_selfcal_hw_outputs(ctrl, &g_selfcal_out);
                    omega_for_tcn_dps = g_selfcal_out.omega_cal_dps;
                } else {
                    double amp = drg_hypot2((double)dx / DRG_Q22_ONE_F, (double)dy / DRG_Q22_ONE_F);
                    if (amp < 1e-3) amp = 1.0;
                    double scale_dps = DRG_RAD2DEG / (2.0 * sc_cfg.angular_gain * amp);
                    omega_for_tcn_dps = ((double)ftr_adj_ftr / DRG_Q22_ONE_F) * scale_dps;
                }

                /* Strictly-causal INT8/Q6.10 TCN (8-stage time-sliced 1 kHz -> 5 Hz, <450 us/tick) */
                double pll_adj_hz = (double)pll_adj_ftr * DRG_PLL_40B_LSB_HZ;
                double temp_est_c = drg_tcn_temp_from_pll_hz(&g_tcn_ctx, pll_adj_hz);
                drg_tcn_comp_tick_1khz_sliced(&g_tcn_ctx, temp_est_c, omega_for_tcn_dps, &g_tcn_out);
                break;
            }

            case ST_FAULT:
                if (state_ticks == 1U) {
                    xil_printf("[R5F] FAULT mask=0x%02X (DX=%d DY=%d SX=%d SY=%d)\r\n",
                               fault_mask, dx, dy, sx, sy);
                    /* Drop FTR/CLQ & dither safely while keeping drive alive for recovery */
                    if (r5f_owns_selfcal) {
                        reg_wr(S1_REG_SX_REF, 0U);
                        r5f_owns_selfcal = false;
                    }
                    reg_wr(S1_REG_CTRL, ctrl & ~(CTRL_CLQ | CTRL_FTR));
                }
                if (state_ticks >= FAULT_COOLDOWN_MS) {
                    fault_mask = 0U;
                    state = ST_IDLE;
                }
                break;
        }

        /* Level 2/3 SO(3) ESKF + time-sliced INT8 AI-IMU 1D-CNN + Click SPI tick */
        (void)imu_nav_runner_tick_1khz(
            &g_imu_nav,
            (int32_t)g_tcn_out.bias_comp_mdph,
            (int32_t)(g_selfcal_out.bias_est_dph * 1000.0),
            0U,
            max_exec_us,
            status,
            (state == ST_FTR_ACTIVE),
            g_selfcal_out.slew_blank_active
        );

        t_end = get_time_u32();
        uint32_t exec_us = (uint32_t)(((uint64_t)(t_end - t_start) * 1000000ULL) / COUNTS_PER_SECOND);
        if (exec_us > max_exec_us) {
            max_exec_us = exec_us;
        }

        /* 1 Hz health & telemetry summary on UART */
        if ((tick_ms % 1000U) == 0U) {
            int32_t pll_adj = reg_rd_s32(S1_REG_PLL_ADJ_RO);
            int32_t ftr_adj = reg_rd_s32(S1_REG_FTR_ADJ_RO);
            uint32_t fcnt   = reg_rd(S1_REG_FRAME_CNT);
            if (r5f_owns_selfcal && state == ST_FTR_ACTIVE) {
                xil_printf("[R5F] t=%us %s/%s(%s) | V_mV=[%d,%d,%d,%d] | bias_mdph=%d | tcn_mdph=%d | slew=%u | frames=%u | max_us=%u\r\n",
                           tick_ms / 1000U, state_name(state),
                           drg_selfcal_mode_name(g_selfcal_ctx.mode),
                           drg_gn_state_name(g_selfcal_ctx.gn_state),
                           (int)(g_selfcal_out.v_cmd[0] * 1000.0),
                           (int)(g_selfcal_out.v_cmd[1] * 1000.0),
                           (int)(g_selfcal_out.v_cmd[2] * 1000.0),
                           (int)(g_selfcal_out.v_cmd[3] * 1000.0),
                           (int)(g_selfcal_out.bias_est_dph * 1000.0),
                           (int)g_tcn_out.bias_comp_mdph,
                           g_selfcal_out.slew_blank_active ? 1U : 0U,
                           fcnt, max_exec_us);
            } else if (state == ST_FTR_ACTIVE) {
                xil_printf("[R5F] t=%us %s | DX=%d DY=%d SX=%d SY=%d | PLL=%d FTR=%d | tcn_mdph=%d | frames=%u | max_us=%u\r\n",
                           tick_ms / 1000U, state_name(state),
                           dx, dy, sx, sy, pll_adj, ftr_adj,
                           (int)g_tcn_out.bias_comp_mdph, fcnt, max_exec_us);
            } else {
                xil_printf("[R5F] t=%us %s | DX=%d DY=%d SX=%d SY=%d | PLL=%d FTR=%d | frames=%u | max_us=%u\r\n",
                           tick_ms / 1000U, state_name(state),
                           dx, dy, sx, sy, pll_adj, ftr_adj, fcnt, max_exec_us);
            }
            if (g_imu_nav.eskf.step_count > 0U || g_imu_nav.spi_hw_present) {
                xil_printf("[R5F-IMU] steps=%u ai_evals=%u eskf_max=%uus ai_max=%uus spi=%s seq=%u\r\n",
                           (unsigned)g_imu_nav.eskf.step_count,
                           (unsigned)g_imu_nav.ai_eval_count,
                           (unsigned)g_imu_nav.eskf_max_us,
                           (unsigned)g_imu_nav.ai_slice_max_us,
                           imu_nav_chip_name(g_imu_nav.spi_chip_type),
                           (unsigned)g_imu_nav.spi_last_seq);
            }
            max_exec_us = 0U;
        }
    }

    return 0;
}
