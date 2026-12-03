/*
 * Host ISO C99 Unit Test for Bare-Metal `tbd_2p1d_0` HLS Accelerator Driver.
 * Verifies:
 *   1. Exact AXI4-Lite register addresses (`0x8002_0000` CTRL & `0x8003_0000` control args)
 *      matching Vivado HLS `xtbd_2p1d_infer_q10_hls_hw.h`.
 *   2. Exact 64-bit DDR4 pointer lo/hi register splitting & readback.
 *   3. IRQ enable/status/TOW clear sequencing.
 *   4. Blocking launch flow: cache flush (x_in, ws_ddr, y_out), ap_start, ap_done poll,
 *      and output cache invalidation (plus timeout handling).
 *
 * Build & run (strict C99, zero libm):
 *   gcc -std=c99 -Wall -Wextra -Werror -O2 \
 *     -Isw/r5f_radar_tracker/src \
 *     sw/r5f_radar_tracker/test_tbd_2p1d_hw.c \
 *     sw/r5f_radar_tracker/src/tbd_2p1d_hw.c \
 *     -o /tmp/test_tbd_2p1d_hw && /tmp/test_tbd_2p1d_hw
 */

#include <stdint.h>
#include <stdio.h>
#include <stdbool.h>

#include "tbd_2p1d_hw.h"

#define CHECK(cond, msg)                                                  \
    do {                                                                  \
        if (!(cond)) {                                                    \
            fprintf(stderr, "FAIL: %s (line %d)\n", (msg), __LINE__);     \
            return 1;                                                     \
        }                                                                 \
    } while (0)

int main(void) {
    printf("=== ZUBoard 1CG Phase 2B `tbd_2p1d_0` HLS Driver Host C99 Test ===\n");

    tbd_2p1d_hw_t dev;
    tbd_2p1d_mock_regs_t mock;
    tbd_2p1d_hw_init_mock(&dev, &mock);

    CHECK(dev.ctrl_base == 0x80020000U, "ctrl_base == 0x8002_0000");
    CHECK(dev.control_base == 0x80030000U, "control_base == 0x8003_0000");
    CHECK(tbd_2p1d_is_idle(&dev), "initial ap_idle == true");
    CHECK(tbd_2p1d_is_ready(&dev), "initial ap_ready == true");
    CHECK(!tbd_2p1d_is_done(&dev), "initial ap_done == false");

    /* 1. Verify exact 64-bit DDR pointer splitting and register addresses */
    const uint64_t x_in_addr   = 0x0000000138000000ULL;
    const uint64_t y_out_addr  = 0x0000000238010000ULL;
    const uint64_t ws_ddr_addr = 0x0000000338100000ULL;

    mock.auto_done_polls = 3U;
    int rc = tbd_2p1d_run_blocking(&dev, x_in_addr, y_out_addr, ws_ddr_addr, 16U);
    CHECK(rc == 0, "tbd_2p1d_run_blocking succeeded");
    CHECK(tbd_2p1d_is_done(&dev), "ap_done asserted after completion");
    CHECK(tbd_2p1d_is_idle(&dev), "ap_idle restored after completion");

    /* Verify exact write log addresses and 32-bit split values */
    CHECK(mock.write_count == 7U, "exact 7 AXI-Lite register writes (6 ptr + 1 ap_start)");
    CHECK(mock.write_log[0].addr == 0x80030010U && mock.write_log[0].val == 0x38000000U, "x_in_q10 lo @ 0x8003_0010");
    CHECK(mock.write_log[1].addr == 0x80030014U && mock.write_log[1].val == 0x00000001U, "x_in_q10 hi @ 0x8003_0014");
    CHECK(mock.write_log[2].addr == 0x8003001CU && mock.write_log[2].val == 0x38010000U, "y_out_q10 lo @ 0x8003_001C");
    CHECK(mock.write_log[3].addr == 0x80030020U && mock.write_log[3].val == 0x00000002U, "y_out_q10 hi @ 0x8003_0020");
    CHECK(mock.write_log[4].addr == 0x80030028U && mock.write_log[4].val == 0x38100000U, "ws_ddr lo @ 0x8003_0028");
    CHECK(mock.write_log[5].addr == 0x8003002CU && mock.write_log[5].val == 0x00000003U, "ws_ddr hi @ 0x8003_002C");
    CHECK(mock.write_log[6].addr == 0x80020000U && mock.write_log[6].val == 0x00000001U, "ap_start @ 0x8002_0000");

    /* Verify 64-bit readback parity */
    CHECK(tbd_2p1d_get_x_in_addr(&dev)   == x_in_addr,   "x_in_q10 64-bit readback");
    CHECK(tbd_2p1d_get_y_out_addr(&dev)  == y_out_addr,  "y_out_q10 64-bit readback");
    CHECK(tbd_2p1d_get_ws_ddr_addr(&dev) == ws_ddr_addr, "ws_ddr 64-bit readback");

    /* Verify cache flush / invalidate counts and byte sizes */
    CHECK(mock.flush_calls == 3U, "3 cache flush calls (x_in, ws_ddr, y_out)");
    CHECK(mock.inv_calls == 1U, "1 cache invalidate call (y_out)");
    CHECK(mock.last_inv_addr == y_out_addr && mock.last_inv_len == 8192U, "y_out invalidate 8192 B");
    CHECK(TBD_2P1D_X_IN_BYTES == 65536U && TBD_2P1D_WS_DDR_BYTES == 5701632U, "buffer sizes match HLS pragmas");

    /* 2. Verify IRQ enable, ISR read, TOW clear, and disable */
    tbd_2p1d_irq_enable(&dev, TBD_2P1D_IRQ_AP_DONE);
    CHECK(mock.ctrl_regs[1] == 0x1U, "GIE enabled @ 0x8002_0004");
    CHECK(mock.ctrl_regs[2] == 0x1U, "IER ap_done enabled @ 0x8002_0008");
    CHECK((tbd_2p1d_irq_status(&dev) & TBD_2P1D_IRQ_AP_DONE) != 0U, "ISR reports ap_done");
    tbd_2p1d_irq_clear(&dev, TBD_2P1D_IRQ_AP_DONE);
    CHECK(tbd_2p1d_irq_status(&dev) == 0U, "ISR cleared via TOW @ 0x8002_000C");
    tbd_2p1d_irq_disable(&dev, TBD_2P1D_IRQ_AP_DONE);
    CHECK(mock.ctrl_regs[1] == 0x0U && mock.ctrl_regs[2] == 0x0U, "GIE & IER disabled");

    /* 3. Verify timeout when ap_done never asserts */
    mock.auto_done_polls = 0U;
    rc = tbd_2p1d_run_blocking(&dev, 0x38000000ULL, 0x38010000ULL, 0x38100000ULL, 5U);
    CHECK(rc == -1, "timeout returns -1 when ap_done never asserts");

    printf("[TEST HLS] tbd_2p1d_0 driver PASS: 0x8002_0000 CTRL & 0x8003_0000 args, 64-bit ptr split, cache flush/inv, IRQ & timeout verified!\n");
    return 0;
}
