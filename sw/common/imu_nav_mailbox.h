/*
 * ZUBoard 1CG Stage 1 v4 Level 2 — Shared LPDDR4 IMU Navigation Mailbox
 *
 * Shared between:
 *   - Cortex-A53 (`sw/a53_net_bridge/src/main.c`): writes external aiding/accel
 *     commands (`imu_nav_cmd_t`) and reads navigation telemetry (`imu_nav_mailbox_t`)
 *   - Cortex-R5F (`sw/r5f_realtime/src/main.c`): runs 15-State SO(3) ESKF +
 *     causal INT8 AI-IMU 1D-CNN + SelfCal/GN + INT8 Gyro TCN, updates telemetry.
 *
 * LPDDR4 Partitioning (1 GB total, XPAR_PSU_DDR_0_HIGHADDRESS = 0x3FEF_FFFF):
 *   - 0x0000_0000 .. 0x2FFF_FFFF (768 MB): Cortex-A53 private (lscript.ld)
 *   - 0x3000_0000 .. 0x3FDF_FFFF (254 MB): Cortex-R5F private (lscript.ld)
 *   - 0x3FE0_0000 .. 0x3FE0_007F (128 B) : A53 -> R5F Command/Input Slot (2 cache lines)
 *   - 0x3FE0_0100 .. 0x3FE0_01FF (256 B) : R5F -> A53 Navigation Telemetry (4 cache lines)
 *
 * Cache & Concurrency Protocol:
 *   - Both structs are strictly 64-byte cache-line aligned multiples.
 *   - Writer brackets every update with odd/even seqlock (`seq_begin` / `seq_end`)
 *     and flushes via `Xil_DCacheFlushRange()`.
 *   - Reader invalidates via `Xil_DCacheInvalidateRange()` and verifies
 *     `(seq_begin == seq_end) && ((seq_begin & 1U) == 0U)` for tear-free reads.
 */

#ifndef IMU_NAV_MAILBOX_H
#define IMU_NAV_MAILBOX_H

#include <stdint.h>
#include "ipc_seqlock.h"

#ifdef __cplusplus
extern "C" {
#endif

#define IMU_NAV_CMD_ADDR        IPC_ADDR_IMU_CMD     /* 0x3FE0_1000 (non-overlapping w/ Radar) */
#define IMU_NAV_MAILBOX_ADDR    IPC_ADDR_IMU_NAV     /* 0x3FE0_1100 (non-overlapping w/ Radar) */
#define IMU_NAV_CMD_MAGIC       0x494D5543U /* 'IMUC' */
#define IMU_NAV_MAILBOX_MAGIC   0x494D554EU /* 'IMUN' */
#define IMU_NAV_MAILBOX_VERSION 0x00010200U /* Stage 1 Level 2 Rev 0 */

/* Command flags (`imu_nav_cmd_t.flags`) */
#define IMU_CMD_FLAG_RESET      (1U << 0) /* Reset ESKF state & AI-IMU ring to init pose */
#define IMU_CMD_FLAG_GNSS_VALID (1U << 1) /* gnss_pos[0..2] valid this step */
#define IMU_CMD_FLAG_ODO_VALID  (1U << 2) /* v_odo_mps valid (NHC + Wheel/Airspeed) */
#define IMU_CMD_FLAG_BARO_VALID (1U << 3) /* alt_baro_m valid (Baro / RadAlt) */
#define IMU_CMD_FLAG_ZUPT_HINT  (1U << 4) /* Stance/stop hint for fixed-cov ESKF */
#define IMU_CMD_FLAG_SPHERICAL  (1U << 5) /* Spherical-Earth central gravity (flight) */
#define IMU_CMD_FLAG_AI_ADAPT   (1U << 6) /* Use causal INT8 AI-IMU Q/R/ZUPT adapter */
#define IMU_CMD_FLAG_STRAPDOWN  (1U << 7) /* Pure open-loop strapdown (skip ESKF updates) */
#define IMU_CMD_FLAG_USE_SPI       (1U << 8)  /* Source IMU directly from PL Level 3 SPI master */
#define IMU_NAV_FLAG_GNC_FC_EN      (1U << 9)  /* Enable bare-metal R5F GNC flight computer */
#define IMU_NAV_FLAG_FLEX_NOTCH_EN  (1U << 10) /* Enable 14.2/23.8 Hz cascaded bending notch */
#define IMU_NAV_FLAG_GNC_EXT_NAV    (1U << 11) /* Single-nav fusion: feed so3_eskf into GNC FC (use_external_nav=1) */
#define IMU_NAV_FLAG_GNC_SINGLE_F32 (1U << 12) /* Single-nav FTRT: run only float32 GNC clamped ESKF + mirror pose */
#define IMU_NAV_FLAG_GNC_CLOSED_6DOF (1U << 13) /* Closed-loop 6-DOF rigid-body booster plant inside R5F */
#define IMU_NAV_FLAG_GNC_PLANT_DISP  (1U << 14) /* RESET carries packed int16 wind-gust shear & int8 thrust/Isp dispersion */
#define IMU_GNC_MAGIC               0x474E4335U /* 'GNC5' when GNC flight computer active */

/* Telemetry status flags (`imu_nav_mailbox_t.status_flags`) */
#define IMU_STS_ESKF_LOCKED     (1U << 0)
#define IMU_STS_AI_ACTIVE       (1U << 1)
#define IMU_STS_TCN_ACTIVE      (1U << 2)
#define IMU_STS_SPI_ONLINE      (1U << 3)
#define IMU_STS_ZUPT_ACTIVE     (1U << 4)
#define IMU_STS_SLEW_HOLD       (1U << 5)

/*
 * A53 -> R5F Command & Sensor Input Slot:
 * Exactly 128 bytes (2 x 64-byte cache lines = 32 uint32 words).
 */
typedef struct {
    /* Cache line 0 (0x00..0x3F) */
    uint32_t magic;            /* 0x00: IMU_NAV_CMD_MAGIC */
    uint32_t version;          /* 0x04: IMU_NAV_MAILBOX_VERSION */
    uint32_t seq_begin;        /* 0x08: Seqlock start (even when stable) */
    uint32_t step_id;          /* 0x0C: Monotonic sample counter (new step when changed) */
    uint32_t flags;            /* 0x10: IMU_CMD_FLAG_* bitmask */
    float    dt_s;             /* 0x14: Integration timestep (s), e.g. 0.01 or 0.05 */
    float    w_meas_rads[3];   /* 0x18..0x23: Body gyro rate [wx, wy, wz] (rad/s) */
    float    f_meas_mps2[3];   /* 0x24..0x2F: Body specific force [ax, ay, az] (m/s^2) */
    float    gnss_pos_m[3];    /* 0x30..0x3B: GNSS/init position [E, N, U] (m) */
    float    v_odo_mps;        /* 0x3C: Forward wheel-speed / airspeed (m/s) */

    /* Cache line 1 (0x40..0x7F) */
    float    alt_baro_m;       /* 0x40: Barometer / RadAlt altitude (m) */
    float    init_vel_mps[3];  /* 0x44..0x4F: Initial velocity on RESET (m/s) */
    float    init_quat[4];     /* 0x50..0x5F: Initial Hamilton quat [w,x,y,z] on RESET */
    float    sig_a_nom;        /* 0x60: Nominal accel white noise std (m/s^2) */
    float    sig_g_nom;        /* 0x64: Nominal gyro white noise std (rad/s) */
    float    sig_bg_rw;        /* 0x68: Gyro bias random walk std (rad/s/sqrt(s)) */
    float    bg0_std;          /* 0x6C: Initial gyro bias uncertainty std (rad/s) */
    uint32_t reserved_cmd[3];  /* 0x70..0x7B: Optional GNC packed f32 [radalt_m, raddop_vz_mps, t_cur_s] when bit 9 set; else 0 */
    uint32_t seq_end;          /* 0x7C: Seqlock end (must match seq_begin & be even) */
} imu_nav_cmd_t;

/*
 * R5F -> A53 Navigation & AI-IMU Telemetry Mailbox:
 * Exactly 256 bytes (4 x 64-byte cache lines = 64 uint32 words).
 */
typedef struct {
    /* Cache line 0 (0x00..0x3F): Header & Nominal Pose */
    uint32_t magic;            /* 0x00: IMU_NAV_MAILBOX_MAGIC */
    uint32_t version;          /* 0x04: IMU_NAV_MAILBOX_VERSION */
    uint32_t seq_begin;        /* 0x08: Seqlock start (even when stable) */
    uint32_t last_step_id;     /* 0x0C: Last processed step_id from imu_nav_cmd_t */
    uint32_t status_flags;     /* 0x10: IMU_STS_* bitmask */
    uint32_t total_steps;      /* 0x14: Cumulative ESKF steps processed */
    float    pos_m[3];         /* 0x18..0x23: Estimated position [E, N, U] (m) */
    float    vel_mps[3];       /* 0x24..0x2F: Estimated velocity [vE, vN, vU] (m/s) */
    float    quat[4];          /* 0x30..0x3F: Estimated attitude [w, x, y, z] (body->nav) */

    /* Cache line 1 (0x40..0x7F): Biases, Covariance Sigmas & AI-IMU Outputs */
    float    ba_mps2[3];       /* 0x40..0x4B: Estimated accel bias (m/s^2) */
    float    bg_rads[3];       /* 0x4C..0x57: Estimated gyro bias (rad/s) */
    float    pos_std_m[3];     /* 0x58..0x63: sqrt(diag(P_pos)) (m) */
    float    att_std_rad[3];   /* 0x64..0x6F: sqrt(diag(P_att)) (rad) */
    float    q_acc_mult;       /* 0x70: AI-IMU accel process-noise multiplier */
    float    q_gyr_mult;       /* 0x74: AI-IMU gyro process-noise multiplier */
    float    r_nhc_mult;       /* 0x78: AI-IMU NHC measurement-noise multiplier */
    float    r_grav_mult;      /* 0x7C: AI-IMU gravity/ZUPT measurement multiplier */

    /* Cache line 2 (0x80..0xBF): TCN, SelfCal & Real-Time Profiling */
    float    p_zupt;           /* 0x80: AI-IMU zero-velocity stop probability [0, 1] */
    int32_t  tcn_bias_mdph;    /* 0x84: R5F INT8 Gyro TCN thermal bias comp (mdph) */
    int32_t  selfcal_bias_mdph;/* 0x88: R5F SelfCal slow trim bias (mdph) */
    uint32_t eskf_last_us;     /* 0x8C: Last SO(3) ESKF propagate+update time (us) */
    uint32_t eskf_max_us;      /* 0x90: Peak SO(3) ESKF execution time (us) */
    uint32_t ai_slice_last_us; /* 0x94: Last AI-IMU causal conv/head slice time (us) */
    uint32_t ai_slice_max_us;  /* 0x98: Peak AI-IMU slice execution time (us) */
    uint32_t tcn_slice_max_us; /* 0x9C: Peak Gyro TCN slice execution time (us) */
    uint32_t loop_wcet_us;     /* 0xA0: Aggregate 1 kHz R5F loop peak WCET (us) */
    uint32_t ai_eval_count;    /* 0xA4: Completed 20 Hz AI-IMU head evaluations */
    uint32_t spi_sample_seq;   /* 0xA8: Latest Level 3 PL SPI IMU sequence count */
    uint32_t spi_ts_lo;        /* 0xAC: Latest Level 3 PL SPI DRDY timestamp [31:0] */
    uint32_t spi_ts_hi;        /* 0xB0: Latest Level 3 PL SPI DRDY timestamp [63:32] */
    int16_t  spi_temp_raw;     /* 0xB4: Latest raw SPI die temperature */
    int16_t  spi_pad;          /* 0xB6: Padding */
    uint32_t reserved_mid[2];  /* 0xB8..0xBF: Reserved (0) */

    /* Cache line 3 (0xC0..0xFF): Diagnostics & Seqlock Trailer */
    int16_t  ai_raw_q10[5];    /* 0xC0..0xC9: Raw Q6.10 AI-IMU 5-output vector */
    int16_t  reserved_q10;     /* 0xCA..0xCB: Padding */
    uint32_t pl_status;        /* 0xCC: Snapshot of Stage 1 PL STATUS (0xE4) */
    uint32_t gnc_magic;            /* 0xD0: IMU_GNC_MAGIC ('GNC5') when GNC FC active */
    uint32_t gnc_step_us_last;     /* 0xD4: Latest GNC FC step duration (0.1 us = 100 ns units) */
    uint32_t gnc_step_us_max;      /* 0xD8: Peak GNC FC step WCET (0.1 us = 100 ns units) */
    float    gnc_throttle;         /* 0xDC: Normalized TVC throttle command [0.0, 1.0] */
    float    gnc_gimbal_y_rad;     /* 0xE0: TVC pitch/Y gimbal deflection (rad) */
    float    gnc_gimbal_z_rad;     /* 0xE4: TVC yaw/Z gimbal deflection (rad) */
    float    gnc_gridfin_y_rad;    /* 0xE8: Grid-fin Y deflection command (rad) */
    float    gnc_gridfin_z_rad;    /* 0xEC: Grid-fin Z deflection command (rad) */
    float    gnc_mahalanobis_d;    /* 0xF0: Latest nav innovation Mahalanobis distance */
    uint32_t gnc_phase_flags;      /* 0xF4: [7:0] flight phase, [12:8] notch/clamp/reacq flags */
    uint32_t reserved_tail_rem[1]; /* 0xF8..0xFB: Reserved (0) */
    uint32_t seq_end;          /* 0xFC: Seqlock end (must match seq_begin & be even) */
} imu_nav_mailbox_t;

/* Compile-time ABI size verification (strict cache-line multiples) */
typedef char imu_nav_cmd_size_check[(sizeof(imu_nav_cmd_t) == 128U) ? 1 : -1];
typedef char imu_nav_mailbox_size_check[(sizeof(imu_nav_mailbox_t) == 256U) ? 1 : -1];

/*
 * Faster-Than-Real-Time (FTRT) Event-Driven Batch IPC Ring @ 0x3FE0_2000:
 *   Allows A53 -> R5F submission of up to 32 IMU/GNC steps in one handshake
 *   so Cortex-R5F drains steps back-to-back at full 500 MHz speed (~35-55 us/step,
 *   >180x RT @ 100 Hz) instead of waiting for the 1 kHz real-time wall-clock loop.
 *   Zero dynamic allocation, strictly 64-byte cache-line aligned (12,352 bytes total).
 */
#define IMU_NAV_BATCH_ADDR         IPC_ADDR_IMU_BATCH /* 0x3FE0_2000 */
#define IMU_NAV_BATCH_MAGIC        0x494D5542U        /* 'IMUB' */
#define IMU_NAV_BATCH_MAX_CMDS     32U
#define IMU_BATCH_FLAG_FLUSH_AI    (1U << 0)          /* Run AI-IMU CNN slices synchronously per step */
#define IMU_BATCH_FLAG_LAST_ONLY   (1U << 1)          /* UDP response returns only final mailbox */
#define IMU_BATCH_FLAG_STAGE_ONLY  (1U << 2)          /* Stage cmds at offset [23:16] without triggering R5F */
#define IMU_BATCH_FLAG_COMPACT     (1U << 3)          /* 52-byte bit-exact compact records (up to 27/MTU pkt) */
#define IMU_BATCH_OFFSET_SHIFT     16U
#define IMU_BATCH_OFFSET_MASK      0xFFU

/* Bit-exact 52-byte (13 x 32-bit word) compact step payload expanded by A53 into imu_nav_cmd_t */
typedef struct {
    uint32_t flags;            /* 0x00: Full 32-bit IMU_CMD_FLAG_* / IMU_NAV_FLAG_* */
    float    w_meas_rads[3];   /* 0x04..0x0F: Body gyro rate [wx, wy, wz] (rad/s) */
    float    f_meas_mps2[3];   /* 0x10..0x1B: Body specific force [ax, ay, az] (m/s^2) */
    float    gnss_pos_m[3];    /* 0x1C..0x27: GNSS position [E, N, U] (m) */
    float    alt_baro_m;       /* 0x28: Barometer / RadAlt altitude (m) */
    uint32_t aux1_bits;        /* 0x2C: reserved_cmd[1] (raddop_vz_mps) when GNC_FC_EN, else v_odo_mps bits */
    uint32_t aux2_bits;        /* 0x30: reserved_cmd[2] (t_cur_s bits) */
} imu_nav_compact_step_t;

typedef char imu_nav_compact_size_check[(sizeof(imu_nav_compact_step_t) == 52U) ? 1 : -1];

typedef struct {
    /* Cache line 0 (0x00..0x3F): Handshake header */
    uint32_t magic;            /* 0x00: IMU_NAV_BATCH_MAGIC */
    uint32_t req_seq;          /* 0x04: Incremented by A53 after flushing cmds[] */
    uint32_t ack_seq;          /* 0x08: Set to req_seq by R5F after flushing outs[] */
    uint32_t count;            /* 0x0C: Commands in batch (1..IMU_NAV_BATCH_MAX_CMDS) */
    uint32_t flags;            /* 0x10: IMU_BATCH_FLAG_* */
    uint32_t r5f_batch_us;     /* 0x14: R5F total execution time for this batch (us) */
    uint32_t reserved_hdr[10]; /* 0x18..0x3F: Pad to 64 bytes */

    /* Cache lines 1..64 (4096 B): A53 -> R5F command array */
    imu_nav_cmd_t     cmds[IMU_NAV_BATCH_MAX_CMDS];

    /* Cache lines 65..192 (8192 B): R5F -> A53 output telemetry array */
    imu_nav_mailbox_t outs[IMU_NAV_BATCH_MAX_CMDS];
} imu_nav_batch_t;

typedef char imu_nav_batch_size_check[(sizeof(imu_nav_batch_t) == 12352U) ? 1 : -1];

#ifdef __cplusplus
}
#endif

#endif /* IMU_NAV_MAILBOX_H */
