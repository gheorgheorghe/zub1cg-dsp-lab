/*
 * ZUBoard 1CG Stage 2 Phase 2B — Bare-Metal Pure ISO C99 Driver for
 * Vitis HLS INT8 (2+1)D Neural Track-Before-Detect Accelerator (`tbd_2p1d_0`).
 *
 * Vivado 2024.2 Block Design (`PROJECT=stage2_radar_ai`, `hw/scripts/create_bd.tcl`):
 *   - VLNV           : zub1cg_lab:radar_tbd:tbd_2p1d_infer_q10_hls:1.0 (U=16)
 *   - s_axi_CTRL     : 0x8002_0000 (64K) — AP_CTRL, GIE, IER, ISR
 *   - s_axi_control  : 0x8003_0000 (64K) — 64-bit DDR4 pointers (x_in_q10, y_out_q10, ws_ddr)
 *   - m_axi_GMEM_IO  : S_AXI_HP1_FPD (x_in_q10 [64 KB], y_out_q10 [8 KB])
 *   - m_axi_GMEM_WS  : S_AXI_HP1_FPD (ws_ddr [5,701,632 B])
 *   - interrupt      : pl_ps_irq0[2] (xlconcat_irq/In2)
 *
 * Portable across:
 *   - Bare-metal AMD Zynq UltraScale+ Cortex-R5F (`armr5-none-eabi-gcc`)
 *     using Xil_Out32 / Xil_In32 + Xil_DCacheFlushRange / Xil_DCacheInvalidateRange
 *   - Linux host GCC unit testing (`gcc -std=c99 -Wall -Wextra -Werror -O2`)
 *     using zero-heap register-array MMIO mock (`tbd_2p1d_mock_regs_t`).
 *
 * Zero heap allocation, zero libm dependency.
 */

#ifndef TBD_2P1D_HW_H
#define TBD_2P1D_HW_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * 1. AXI4-Lite Base Addresses & Exact Vitis HLS 2024.2 Register Offsets
 *    (verified against xtbd_2p1d_infer_q10_hls_hw.h)
 * ============================================================================ */
#define TBD_2P1D_CTRL_BASEADDR        0x80020000U
#define TBD_2P1D_CONTROL_BASEADDR     0x80030000U

/* s_axi_CTRL (0x8002_0000) */
#define TBD_2P1D_REG_AP_CTRL          0x00U
#define TBD_2P1D_REG_GIE              0x04U
#define TBD_2P1D_REG_IER              0x08U
#define TBD_2P1D_REG_ISR              0x0CU

#define TBD_2P1D_AP_START             (1U << 0)
#define TBD_2P1D_AP_DONE              (1U << 1)
#define TBD_2P1D_AP_IDLE              (1U << 2)
#define TBD_2P1D_AP_READY             (1U << 3)
#define TBD_2P1D_AP_AUTO_RESTART      (1U << 7)
#define TBD_2P1D_AP_INTERRUPT         (1U << 9)

#define TBD_2P1D_GIE_ENABLE           (1U << 0)
#define TBD_2P1D_IRQ_AP_DONE          (1U << 0)
#define TBD_2P1D_IRQ_AP_READY         (1U << 1)

/* s_axi_control (0x8003_0000) — 64-bit DDR4 pointer registers */
#define TBD_2P1D_REG_X_IN_LO          0x10U
#define TBD_2P1D_REG_X_IN_HI          0x14U
#define TBD_2P1D_REG_Y_OUT_LO         0x1CU
#define TBD_2P1D_REG_Y_OUT_HI         0x20U
#define TBD_2P1D_REG_WS_DDR_LO        0x28U
#define TBD_2P1D_REG_WS_DDR_HI        0x2CU

/* ============================================================================
 * 2. Exact Tensor & LPDDR4 Buffer Sizes (Q6.10 int16_t elements)
 * ============================================================================ */
#define TBD_2P1D_N_CPI                8U
#define TBD_2P1D_H                    64U
#define TBD_2P1D_W                    64U

#define TBD_2P1D_X_IN_ELEMS           32768U    /* 8 * 64 * 64 int16_t */
#define TBD_2P1D_Y_OUT_ELEMS          4096U     /* 64 * 64 int16_t */
#define TBD_2P1D_WS_DDR_ELEMS         2850816U  /* Flat DDR workspace int16_t */

#define TBD_2P1D_X_IN_BYTES           (TBD_2P1D_X_IN_ELEMS * 2U)    /* 65,536 B (64 KB) */
#define TBD_2P1D_Y_OUT_BYTES          (TBD_2P1D_Y_OUT_ELEMS * 2U)   /* 8,192 B (8 KB) */
#define TBD_2P1D_WS_DDR_BYTES         (TBD_2P1D_WS_DDR_ELEMS * 2U)  /* 5,701,632 B (5.44 MB) */

#define TBD_2P1D_MOCK_LOG_CAP         32U

/* ============================================================================
 * 3. Zero-Heap Register-Array Mock (for Host GCC Verification)
 * ============================================================================ */
typedef struct {
    uint32_t addr;
    uint32_t val;
} tbd_2p1d_reg_write_t;

typedef struct {
    uint32_t             ctrl_regs[4];     /* 0x00, 0x04, 0x08, 0x0C */
    uint32_t             control_regs[16]; /* 0x00..0x3C */
    uint32_t             auto_done_polls;  /* If >0, asserts ap_done after N polls post-start */
    uint32_t             poll_counter;
    uint32_t             write_count;
    tbd_2p1d_reg_write_t write_log[TBD_2P1D_MOCK_LOG_CAP];
    uint32_t             flush_calls;
    uint32_t             inv_calls;
    uint64_t             last_flush_addr;
    uint32_t             last_flush_len;
    uint64_t             last_inv_addr;
    uint32_t             last_inv_len;
} tbd_2p1d_mock_regs_t;

/* ============================================================================
 * 4. Driver Instance Handle (Zero Heap)
 * ============================================================================ */
typedef struct {
    uint32_t              ctrl_base;
    uint32_t              control_base;
    tbd_2p1d_mock_regs_t *mock;  /* NULL -> live hardware MMIO; non-NULL -> mock array */
    bool                  is_ready;
} tbd_2p1d_hw_t;

/* Initialize driver targeting live ZynqMP AXI4-Lite MMIO registers. */
void tbd_2p1d_hw_init(tbd_2p1d_hw_t *dev, uint32_t ctrl_base, uint32_t control_base);

/* Initialize driver at canonical stage2_radar_ai addresses (0x8002_0000 / 0x8003_0000). */
void tbd_2p1d_hw_init_default(tbd_2p1d_hw_t *dev);

/* Initialize driver backed by a caller-owned zero-heap register mock for host tests. */
void tbd_2p1d_hw_init_mock(tbd_2p1d_hw_t *dev, tbd_2p1d_mock_regs_t *mock);

/* Program 64-bit LPDDR4 buffer addresses into s_axi_control (lo/hi 32-bit splits). */
void tbd_2p1d_set_x_in_addr(tbd_2p1d_hw_t *dev, uint64_t addr);
void tbd_2p1d_set_y_out_addr(tbd_2p1d_hw_t *dev, uint64_t addr);
void tbd_2p1d_set_ws_ddr_addr(tbd_2p1d_hw_t *dev, uint64_t addr);
void tbd_2p1d_set_buffers(tbd_2p1d_hw_t *dev, uint64_t x_in_addr, uint64_t y_out_addr, uint64_t ws_ddr_addr);

/* Read back programmed 64-bit LPDDR4 buffer addresses from s_axi_control. */
uint64_t tbd_2p1d_get_x_in_addr(const tbd_2p1d_hw_t *dev);
uint64_t tbd_2p1d_get_y_out_addr(const tbd_2p1d_hw_t *dev);
uint64_t tbd_2p1d_get_ws_ddr_addr(const tbd_2p1d_hw_t *dev);

/* Control & status helpers on s_axi_CTRL (0x8002_0000). */
void     tbd_2p1d_start(tbd_2p1d_hw_t *dev);
bool     tbd_2p1d_is_done(const tbd_2p1d_hw_t *dev);
bool     tbd_2p1d_is_idle(const tbd_2p1d_hw_t *dev);
bool     tbd_2p1d_is_ready(const tbd_2p1d_hw_t *dev);
void     tbd_2p1d_irq_enable(tbd_2p1d_hw_t *dev, uint32_t mask);
void     tbd_2p1d_irq_disable(tbd_2p1d_hw_t *dev, uint32_t mask);
uint32_t tbd_2p1d_irq_status(const tbd_2p1d_hw_t *dev);
void     tbd_2p1d_irq_clear(tbd_2p1d_hw_t *dev, uint32_t mask);

/* Cache maintenance helpers (Xil_DCacheFlushRange / Xil_DCacheInvalidateRange on R5F). */
void tbd_2p1d_prepare_buffers_cache(
    tbd_2p1d_hw_t *dev,
    uint64_t x_in_addr,
    uint64_t y_out_addr,
    uint64_t ws_ddr_addr
);
void tbd_2p1d_finish_output_cache(tbd_2p1d_hw_t *dev, uint64_t y_out_addr);

/*
 * Complete synchronous inference launch:
 *   1. Flush x_in_q10 and invalidate y_out_q10 / ws_ddr cache ranges
 *   2. Program 64-bit x_in_q10, y_out_q10, ws_ddr pointers
 *   3. Assert ap_start and poll ap_done up to max_polls (0 = wait forever)
 *   4. Invalidate y_out_q10 cache range for fresh CPU readback
 * Returns 0 on success, -1 on invalid handle or timeout.
 */
int tbd_2p1d_run_blocking(
    tbd_2p1d_hw_t *dev,
    uint64_t x_in_addr,
    uint64_t y_out_addr,
    uint64_t ws_ddr_addr,
    uint32_t max_polls
);

#ifdef __cplusplus
}
#endif

#endif /* TBD_2P1D_HW_H */
