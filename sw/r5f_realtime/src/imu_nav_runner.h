/*
 * ZUBoard 1CG Stage 1 v4 Level 2/3 — Cortex-R5F SO(3) ESKF + Causal INT8 AI-IMU
 * 1D-CNN + MikroE 6DOF IMU Click SPI Master Real-Time Runner.
 *
 * Pure deterministic ISO C99 (zero heap, zero libm):
 *   - Polls A53 -> R5F `imu_nav_cmd_t` (0x3FE0_1000) via tear-free seqlock
 *   - Optional Level 3 PL `sv_imu_spi_master` (0x8004_0000) auto-detect & bring-up
 *     for MikroE 6DOF IMU 14 Click (ICM-42688-P) and IMU 11 Click (LSM6DSO)
 *   - Time-slices the 4-layer causal INT8 AI-IMU 1D-CNN + 20 Hz head across
 *     1 kHz R5F ticks (<250 us/tick) to preserve the 1000 us hard real-time budget
 *   - Runs 15-state float64 quaternion SO(3) ESKF with adaptive Q/R/ZUPT
 *   - Publishes `imu_nav_mailbox_t` (0x3FE0_1100) via tear-free seqlock
 */

#ifndef IMU_NAV_RUNNER_H
#define IMU_NAV_RUNNER_H

#include <stdbool.h>
#include <stdint.h>
#include "imu_nav_mailbox.h"
#include "so3_eskf.h"
#include "ai_imu_cnn.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Level 3 PL SPI Master register offsets (rtl/robotics_io/sv_imu_spi_master.sv) */
#define IMU_SPI_REG_CTRL        0x00U
#define IMU_SPI_REG_TX_CMD      0x04U
#define IMU_SPI_REG_RX_DATA     0x08U
#define IMU_SPI_REG_STATUS      0x0CU
#define IMU_SPI_REG_TS_LO       0x10U
#define IMU_SPI_REG_TS_HI       0x14U
#define IMU_SPI_REG_TEMP_AX     0x18U
#define IMU_SPI_REG_AY_AZ       0x1CU
#define IMU_SPI_REG_GX_GY       0x20U
#define IMU_SPI_REG_GZ_SEQ      0x24U
#define IMU_SPI_REG_VERSION     0x3CU
#define IMU_SPI_EXPECTED_VER    0x5A550301U

/* Detected physical Click IMU chip IDs */
typedef enum {
    IMU_CHIP_NONE      = 0,
    IMU_CHIP_ICM42688P = 1, /* MikroE 6DOF IMU 14 Click (WHO_AM_I @ 0x75 = 0x47) */
    IMU_CHIP_LSM6DSO   = 2  /* MikroE 6DOF IMU 11 Click (WHO_AM_I @ 0x0F = 0x6C) */
} imu_click_chip_t;

/* Optional platform callbacks (time in microseconds + PL SPI MMIO) */
typedef uint32_t (*imu_time_us_fn)(void);
typedef uint32_t (*imu_mmio_rd_fn)(uintptr_t base, uint32_t off);
typedef void     (*imu_mmio_wr_fn)(uintptr_t base, uint32_t off, uint32_t val);

typedef struct {
    so3_eskf_t        eskf;
    ai_imu_cnn_state_t cnn;
    ai_imu_cnn_out_t  cnn_out;

    imu_nav_cmd_t     last_cmd;
    imu_nav_mailbox_t mb_stage;

    /* IPC base addresses (default: shared LPDDR4 slots; overridable for host tests) */
    uintptr_t         cmd_addr;
    uintptr_t         mb_addr;
    uintptr_t         spi_base_addr;

    /* Platform hooks */
    imu_time_us_fn    time_us_fn;
    imu_mmio_rd_fn    mmio_rd_fn;
    imu_mmio_wr_fn    mmio_wr_fn;

    /* Runtime state */
    bool              eskf_initialized;
    bool              spi_hw_present;
    bool              spi_chip_online;
    imu_click_chip_t  spi_chip_type;
    uint8_t           spi_whoami_icm;
    uint8_t           spi_whoami_lsm;
    uint16_t          spi_last_seq;
    uint64_t          spi_last_ts;
    double            spi_acc_scale; /* m/s^2 per LSB */
    double            spi_gyr_scale; /* rad/s per LSB */
    double            spi_clk_hz;    /* PL timestamp clock (default 200 MHz) */

    uint32_t          mb_seq_even;
    uint32_t          last_cmd_step_id;
    uint32_t          last_single_cmd_step_id;
    uint32_t          ai_sample_count;
    uint32_t          ai_eval_count;
    uint8_t           ai_slice_stage; /* 0=idle, 1=need L2, 2=need L3, 3=need L4, 4=need head */
    bool              ai_head_pending;

    double            f_prev[3];

    /* Profiling (microseconds) */
    uint32_t          eskf_last_us;
    uint32_t          eskf_max_us;
    uint32_t          ai_slice_last_us;
    uint32_t          ai_slice_max_us;
} imu_nav_runner_t;

/*
 * Initialize runner state, reset ESKF + AI-IMU CNN, optionally probe/bring-up
 * Level 3 PL `sv_imu_spi_master` when `probe_spi` is true, and publish an
 * initial clean `imu_nav_mailbox_t` snapshot.
 */
void imu_nav_runner_init(
    imu_nav_runner_t *r,
    uintptr_t         cmd_addr,
    uintptr_t         mb_addr,
    uintptr_t         spi_base_addr,
    bool              probe_spi,
    double            spi_clk_hz,
    imu_time_us_fn    time_us_fn,
    imu_mmio_rd_fn    mmio_rd_fn,
    imu_mmio_wr_fn    mmio_wr_fn
);

/*
 * Advance one deterministic 1 kHz tick:
 *   1. Runs at most one pending AI-IMU CNN time-slice (L2/L3/L4/head)
 *   2. Checks for a new A53 -> R5F `imu_nav_cmd_t` step or Level 3 PL SPI burst
 *   3. Propagates + updates `so3_eskf_t` and publishes `imu_nav_mailbox_t`
 * Returns true if a new ESKF navigation step was processed on this tick.
 */
bool imu_nav_runner_tick_1khz(
    imu_nav_runner_t *r,
    int32_t           tcn_bias_mdph,
    int32_t           selfcal_bias_mdph,
    uint32_t          tcn_slice_max_us,
    uint32_t          loop_wcet_us,
    uint32_t          pl_status,
    bool              tcn_active,
    bool              slew_hold
);

/*
 * Event-driven FTRT batch drain for shared DDR4 `imu_nav_batch_t` (0x3FE0_2000).
 * Checks the 64-byte header cache line (< 0.3 us when idle); if A53 posted a
 * new batch (`req_seq != ack_seq`), executes all `count` commands back-to-back
 * at full 500 MHz R5F speed, writes all `outs[0..count-1]`, publishes the final
 * snapshot to `IMU_NAV_MAILBOX_ADDR`, and commits `ack_seq = req_seq`.
 * Returns number of commands processed (0 when idle).
 */
uint32_t imu_nav_runner_service_batch(
    imu_nav_runner_t *r,
    uintptr_t         batch_addr,
    int32_t           tcn_bias_mdph,
    int32_t           selfcal_bias_mdph,
    uint32_t          tcn_slice_max_us,
    uint32_t          loop_wcet_us,
    uint32_t          pl_status,
    bool              tcn_active,
    bool              slew_hold
);

/* Initialize the shared DDR4 batch ring header cleanly on R5F boot. */
void imu_nav_runner_init_batch(uintptr_t batch_addr);

/* Human-readable detected SPI Click chip name for UART diagnostics. */
const char *imu_nav_chip_name(imu_click_chip_t chip);

#ifdef __cplusplus
}
#endif

#endif /* IMU_NAV_RUNNER_H */
