/*
 * ZUBoard 1CG Stage 2 Radar — Shared LPDDR4 Track Telemetry Mailbox
 *
 * Shared between:
 *   - Cortex-R5F (`sw/r5f_radar_tracker/src/main.c`): writer (flushes D-cache)
 *   - Cortex-A53 (`sw/a53_net_bridge/src/main.c`):    reader (invalidates D-cache,
 *                                                     serves UDP CMD_TRACK_READ 0x06)
 *
 * LPDDR4 Partitioning (1 GB total, XPAR_PSU_DDR_0_HIGHADDRESS = 0x3FEF_FFFF):
 *   - 0x0000_0000 .. 0x2FFF_FFFF (768 MB): Cortex-A53 private (lscript.ld)
 *   - 0x3000_0000 .. 0x3FDF_FFFF (254 MB): Cortex-R5F private (lscript.ld)
 *   - 0x3FE0_0000 .. 0x3FEF_FFFF (  1 MB): Shared A53 <-> R5F IPC Mailbox
 *
 * Cache & Concurrency Protocol:
 *   - Struct is strictly 64-byte aligned and 640 bytes (10 cache lines) total.
 *   - Writer (R5F) uses an even/odd seqlock (`seq_begin` / `seq_end`) and flushes
 *     the full 640-byte range via `Xil_DCacheFlushRange()` after updating.
 *   - Reader (A53) invalidates via `Xil_DCacheInvalidateRange()` and verifies
 *     `(seq_begin == seq_end) && ((seq_begin & 1U) == 0U)` for a tear-free copy.
 *
 * UDP Protocol (`CMD_TRACK_READ = 0x06`, Port 5000, little-endian uint32):
 *   - Request  : `[0x06, 0x00]` (8 bytes)
 *   - Response : `[0x86, 640, <160 uint32 words of radar_track_mailbox_t>]`
 *                (648 bytes total -> fits in a single Ethernet/UDP packet).
 */

#ifndef RADAR_TRACK_MAILBOX_H
#define RADAR_TRACK_MAILBOX_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RADAR_TRACK_MAILBOX_ADDR    0x3FE00000U
#define RADAR_TRACK_MAILBOX_MAGIC   0x52445254U /* 'RDRT' */
#define RADAR_TRACK_MAILBOX_VERSION 0x00020001U /* Stage 2 Rev 1 */
#define RADAR_MAX_TRACKS            8U

/* Track lifecycle status codes */
#define RADAR_TRK_FREE              0U
#define RADAR_TRK_TENTATIVE         1U
#define RADAR_TRK_CONFIRMED         2U
#define RADAR_TRK_COASTING          3U

/*
 * Per-track telemetry slot: exactly 64 bytes (1 cache line), naturally aligned.
 */
typedef struct {
    uint32_t track_id;         /* 0x00: Monotonic non-zero ID (0 = empty slot) */
    uint8_t  status;           /* 0x04: 0=FREE, 1=TENTATIVE, 2=CONFIRMED, 3=COASTING */
    uint8_t  hits;             /* 0x05: Total associated hits (clamped at 255) */
    uint8_t  misses;           /* 0x06: Consecutive missed CPIs (coast count) */
    uint8_t  age;              /* 0x07: Track age in CPIs (clamped at 255) */

    float    range_m;          /* 0x08: Split-KalmanNet filtered range (m) */
    float    vel_mps;          /* 0x0C: Split-KalmanNet filtered radial velocity (m/s) */
    float    ref_range_m;      /* 0x10: Classical CV Kalman reference range (m) */
    float    ref_vel_mps;      /* 0x14: Classical CV Kalman reference velocity (m/s) */
    float    meas_range_m;     /* 0x18: Last associated CFAR range measurement (m) */
    float    meas_vel_mps;     /* 0x1C: Last associated CFAR velocity measurement (m/s) */
    float    snr_db;           /* 0x20: Last associated detection SNR (dB) */
    float    innov_norm;       /* 0x24: Last normalized 2D innovation magnitude */
    float    k_gain_r;         /* 0x28: Last Split-KalmanNet LOS range gain K[0][0] */
    float    k_gain_v;         /* 0x2C: Last Split-KalmanNet LOS vel gain K[1][3] */

    uint16_t last_range_bin;   /* 0x30: Last associated integer range bin */
    uint16_t last_doppler_bin; /* 0x32: Last associated integer Doppler bin */
    int16_t  k_los_r_q12;      /* 0x34: Raw INT8 Split-KalmanNet Q4.12 K_los[0][0] */
    int16_t  k_los_v_q12;      /* 0x36: Raw INT8 Split-KalmanNet Q4.12 K_los[1][3] */
    int32_t  range_q10;        /* 0x38: Split-KalmanNet range (m) in Q22.10 fixed-point */
    int32_t  vel_q10;          /* 0x3C: Split-KalmanNet velocity (m/s) in Q22.10 fixed-point */
} radar_track_slot_t;

/*
 * Full shared DDR4 Track Telemetry Mailbox:
 *   Header  :  64 bytes (1 cache line)
 *   Tracks  : 512 bytes (8 x 64 bytes, 8 cache lines)
 *   Trailer :  64 bytes (1 cache line)
 *   Total   : 640 bytes (10 x 64-byte cache lines = 160 uint32 words)
 */
typedef struct {
    /* Header (64 bytes, 0x000..0x03F) */
    uint32_t magic;            /* 0x000: RADAR_TRACK_MAILBOX_MAGIC (0x52445254) */
    uint32_t version;          /* 0x004: RADAR_TRACK_MAILBOX_VERSION (0x00020001) */
    uint32_t seq_begin;        /* 0x008: Seqlock start (even when stable) */
    uint32_t cpi_count;        /* 0x00C: Latest PL CPI_COUNT (0x84) processed */
    uint32_t grid_info;        /* 0x010: PL GRID_INFO (0x8C) = {N_RANGE[15:0], M_PULSES[15:0]} */
    uint32_t pl_status;        /* 0x014: PL STATUS (0x80) snapshot */
    uint32_t det_raw_count;    /* 0x018: Raw CFAR detections drained this CPI */
    uint32_t det_clust_count;  /* 0x01C: Clustered detections after peak merging */
    uint32_t num_active;       /* 0x020: Active track count (TENTATIVE+CONFIRMED+COASTING) */
    uint32_t num_confirmed;    /* 0x024: Confirmed+Coasting track count */
    uint32_t knet_step_us;     /* 0x028: Last Split-KalmanNet step latency (us) */
    uint32_t cpi_exec_us;      /* 0x02C: Last full CPI tracker execution time (us) */
    uint32_t max_cpi_exec_us;  /* 0x030: Peak CPI tracker execution time (us) */
    uint32_t knet_step_ticks;  /* 0x034: Last Split-KalmanNet step TTC ticks (100 MHz) */
    uint32_t total_cpi_proc;   /* 0x038: Total CPIs processed by R5F since boot */
    uint32_t reserved_hdr;     /* 0x03C: Reserved (0) */

    /* Track slots (512 bytes, 0x040..0x23F) */
    radar_track_slot_t tracks[RADAR_MAX_TRACKS];

    /* Trailer (64 bytes, 0x240..0x27F) */
    uint32_t seq_end;          /* 0x240: Seqlock end (must match seq_begin & be even) */
    uint32_t cpi_dropped;      /* 0x244: Skipped CPIs if PL outran R5F */
    uint32_t fifo_overflows;   /* 0x248: Cumulative PL det_fifo_overflow events */
    uint32_t knet_calls;       /* 0x24C: Cumulative split_knet_step_q10 calls */
    uint32_t reserved_tail[12];/* 0x250..0x27F: Reserved (0) */
} radar_track_mailbox_t;

/* ISO C99 compile-time ABI assertions */
typedef char radar_track_slot_size_check[(sizeof(radar_track_slot_t) == 64U) ? 1 : -1];
typedef char radar_track_mailbox_size_check[(sizeof(radar_track_mailbox_t) == 640U) ? 1 : -1];

#ifdef __cplusplus
}
#endif

#endif /* RADAR_TRACK_MAILBOX_H */
