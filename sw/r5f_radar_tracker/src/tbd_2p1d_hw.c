/*
 * ZUBoard 1CG Stage 2 Phase 2B — Bare-Metal Pure ISO C99 Driver for
 * Vitis HLS INT8 (2+1)D Neural Track-Before-Detect Accelerator (`tbd_2p1d_0`).
 */

#include "tbd_2p1d_hw.h"

#include <stddef.h>
#include <string.h>

#if !defined(TBD_2P1D_HOST_MOCK) && (defined(__arm__) || defined(__aarch64__))
#define TBD_2P1D_BARE_METAL 1
#include "xil_cache.h"
#include "xil_io.h"
#else
#define TBD_2P1D_BARE_METAL 0
#endif

static inline void tbd_dsb(void) {
#if TBD_2P1D_BARE_METAL && defined(__GNUC__)
    __asm__ __volatile__("dsb" ::: "memory");
#endif
}

static void mock_record_write(tbd_2p1d_mock_regs_t *m, uint32_t addr, uint32_t val) {
    if (m->write_count < TBD_2P1D_MOCK_LOG_CAP) {
        m->write_log[m->write_count].addr = addr;
        m->write_log[m->write_count].val  = val;
    }
    m->write_count++;
}

static void hw_wr32(const tbd_2p1d_hw_t *dev, uint32_t base, uint32_t off, uint32_t val) {
    if (!dev || !dev->is_ready) {
        return;
    }
    if (dev->mock != NULL) {
        tbd_2p1d_mock_regs_t *m = dev->mock;
        mock_record_write(m, base + off, val);
        if (base == dev->ctrl_base) {
            uint32_t idx = off >> 2;
            if (idx < 4U) {
                if (off == TBD_2P1D_REG_ISR) {
                    /* TOW (Toggle-on-Write) clears asserted interrupt bits */
                    m->ctrl_regs[idx] &= ~val;
                } else if (off == TBD_2P1D_REG_AP_CTRL) {
                    m->ctrl_regs[idx] = val;
                    if ((val & TBD_2P1D_AP_START) != 0U) {
                        /* Clear idle & done while running; reset poll counter */
                        m->ctrl_regs[idx] &= ~(TBD_2P1D_AP_IDLE | TBD_2P1D_AP_DONE);
                        m->poll_counter = 0U;
                    }
                } else {
                    m->ctrl_regs[idx] = val;
                }
            }
        } else if (base == dev->control_base) {
            uint32_t idx = off >> 2;
            if (idx < 16U) {
                m->control_regs[idx] = val;
            }
        }
        return;
    }

#if TBD_2P1D_BARE_METAL
    Xil_Out32((UINTPTR)(base + off), val);
#else
    (void)base;
    (void)off;
    (void)val;
#endif
}

static uint32_t hw_rd32(const tbd_2p1d_hw_t *dev, uint32_t base, uint32_t off) {
    if (!dev || !dev->is_ready) {
        return 0U;
    }
    if (dev->mock != NULL) {
        tbd_2p1d_mock_regs_t *m = dev->mock;
        if (base == dev->ctrl_base) {
            uint32_t idx = off >> 2;
            if (idx < 4U) {
                if (off == TBD_2P1D_REG_AP_CTRL && m->auto_done_polls > 0U &&
                    (m->ctrl_regs[0] & TBD_2P1D_AP_START) != 0U) {
                    m->poll_counter++;
                    if (m->poll_counter >= m->auto_done_polls) {
                        m->ctrl_regs[0] &= ~TBD_2P1D_AP_START;
                        m->ctrl_regs[0] |= (TBD_2P1D_AP_DONE | TBD_2P1D_AP_IDLE | TBD_2P1D_AP_READY);
                        m->ctrl_regs[3] |= TBD_2P1D_IRQ_AP_DONE;
                    }
                }
                return m->ctrl_regs[idx];
            }
        } else if (base == dev->control_base) {
            uint32_t idx = off >> 2;
            if (idx < 16U) {
                return m->control_regs[idx];
            }
        }
        return 0U;
    }

#if TBD_2P1D_BARE_METAL
    return Xil_In32((UINTPTR)(base + off));
#else
    (void)base;
    (void)off;
    return 0U;
#endif
}

static void hw_dcache_flush(const tbd_2p1d_hw_t *dev, uint64_t addr, uint32_t len) {
    if (!dev || !dev->is_ready || len == 0U) {
        return;
    }
    if (dev->mock != NULL) {
        dev->mock->flush_calls++;
        dev->mock->last_flush_addr = addr;
        dev->mock->last_flush_len  = len;
        return;
    }
#if TBD_2P1D_BARE_METAL
    tbd_dsb();
    Xil_DCacheFlushRange((INTPTR)addr, (u32)len);
#else
    (void)addr;
    (void)len;
#endif
}

static void hw_dcache_invalidate(const tbd_2p1d_hw_t *dev, uint64_t addr, uint32_t len) {
    if (!dev || !dev->is_ready || len == 0U) {
        return;
    }
    if (dev->mock != NULL) {
        dev->mock->inv_calls++;
        dev->mock->last_inv_addr = addr;
        dev->mock->last_inv_len  = len;
        return;
    }
#if TBD_2P1D_BARE_METAL
    Xil_DCacheInvalidateRange((INTPTR)addr, (u32)len);
    tbd_dsb();
#else
    (void)addr;
    (void)len;
#endif
}

void tbd_2p1d_hw_init(tbd_2p1d_hw_t *dev, uint32_t ctrl_base, uint32_t control_base) {
    if (!dev) {
        return;
    }
    dev->ctrl_base    = ctrl_base;
    dev->control_base = control_base;
    dev->mock         = NULL;
    dev->is_ready     = true;
}

void tbd_2p1d_hw_init_default(tbd_2p1d_hw_t *dev) {
    tbd_2p1d_hw_init(dev, TBD_2P1D_CTRL_BASEADDR, TBD_2P1D_CONTROL_BASEADDR);
}

void tbd_2p1d_hw_init_mock(tbd_2p1d_hw_t *dev, tbd_2p1d_mock_regs_t *mock) {
    if (!dev || !mock) {
        return;
    }
    memset(mock, 0, sizeof(*mock));
    mock->ctrl_regs[0] = TBD_2P1D_AP_IDLE;
    dev->ctrl_base     = TBD_2P1D_CTRL_BASEADDR;
    dev->control_base  = TBD_2P1D_CONTROL_BASEADDR;
    dev->mock          = mock;
    dev->is_ready      = true;
}

void tbd_2p1d_set_x_in_addr(tbd_2p1d_hw_t *dev, uint64_t addr) {
    hw_wr32(dev, dev ? dev->control_base : 0U, TBD_2P1D_REG_X_IN_LO, (uint32_t)(addr & 0xFFFFFFFFULL));
    hw_wr32(dev, dev ? dev->control_base : 0U, TBD_2P1D_REG_X_IN_HI, (uint32_t)(addr >> 32));
}

void tbd_2p1d_set_y_out_addr(tbd_2p1d_hw_t *dev, uint64_t addr) {
    hw_wr32(dev, dev ? dev->control_base : 0U, TBD_2P1D_REG_Y_OUT_LO, (uint32_t)(addr & 0xFFFFFFFFULL));
    hw_wr32(dev, dev ? dev->control_base : 0U, TBD_2P1D_REG_Y_OUT_HI, (uint32_t)(addr >> 32));
}

void tbd_2p1d_set_ws_ddr_addr(tbd_2p1d_hw_t *dev, uint64_t addr) {
    hw_wr32(dev, dev ? dev->control_base : 0U, TBD_2P1D_REG_WS_DDR_LO, (uint32_t)(addr & 0xFFFFFFFFULL));
    hw_wr32(dev, dev ? dev->control_base : 0U, TBD_2P1D_REG_WS_DDR_HI, (uint32_t)(addr >> 32));
}

void tbd_2p1d_set_buffers(tbd_2p1d_hw_t *dev, uint64_t x_in_addr, uint64_t y_out_addr, uint64_t ws_ddr_addr) {
    tbd_2p1d_set_x_in_addr(dev, x_in_addr);
    tbd_2p1d_set_y_out_addr(dev, y_out_addr);
    tbd_2p1d_set_ws_ddr_addr(dev, ws_ddr_addr);
}

uint64_t tbd_2p1d_get_x_in_addr(const tbd_2p1d_hw_t *dev) {
    if (!dev || !dev->is_ready) return 0ULL;
    uint64_t lo = (uint64_t)hw_rd32(dev, dev->control_base, TBD_2P1D_REG_X_IN_LO);
    uint64_t hi = (uint64_t)hw_rd32(dev, dev->control_base, TBD_2P1D_REG_X_IN_HI);
    return lo | (hi << 32);
}

uint64_t tbd_2p1d_get_y_out_addr(const tbd_2p1d_hw_t *dev) {
    if (!dev || !dev->is_ready) return 0ULL;
    uint64_t lo = (uint64_t)hw_rd32(dev, dev->control_base, TBD_2P1D_REG_Y_OUT_LO);
    uint64_t hi = (uint64_t)hw_rd32(dev, dev->control_base, TBD_2P1D_REG_Y_OUT_HI);
    return lo | (hi << 32);
}

uint64_t tbd_2p1d_get_ws_ddr_addr(const tbd_2p1d_hw_t *dev) {
    if (!dev || !dev->is_ready) return 0ULL;
    uint64_t lo = (uint64_t)hw_rd32(dev, dev->control_base, TBD_2P1D_REG_WS_DDR_LO);
    uint64_t hi = (uint64_t)hw_rd32(dev, dev->control_base, TBD_2P1D_REG_WS_DDR_HI);
    return lo | (hi << 32);
}

void tbd_2p1d_start(tbd_2p1d_hw_t *dev) {
    if (!dev || !dev->is_ready) return;
    uint32_t cur = hw_rd32(dev, dev->ctrl_base, TBD_2P1D_REG_AP_CTRL) & TBD_2P1D_AP_AUTO_RESTART;
    hw_wr32(dev, dev->ctrl_base, TBD_2P1D_REG_AP_CTRL, cur | TBD_2P1D_AP_START);
}

bool tbd_2p1d_is_done(const tbd_2p1d_hw_t *dev) {
    if (!dev || !dev->is_ready) return false;
    return (hw_rd32(dev, dev->ctrl_base, TBD_2P1D_REG_AP_CTRL) & TBD_2P1D_AP_DONE) != 0U;
}

bool tbd_2p1d_is_idle(const tbd_2p1d_hw_t *dev) {
    if (!dev || !dev->is_ready) return false;
    return (hw_rd32(dev, dev->ctrl_base, TBD_2P1D_REG_AP_CTRL) & TBD_2P1D_AP_IDLE) != 0U;
}

bool tbd_2p1d_is_ready(const tbd_2p1d_hw_t *dev) {
    if (!dev || !dev->is_ready) return false;
    return (hw_rd32(dev, dev->ctrl_base, TBD_2P1D_REG_AP_CTRL) & TBD_2P1D_AP_START) == 0U;
}

void tbd_2p1d_irq_enable(tbd_2p1d_hw_t *dev, uint32_t mask) {
    if (!dev || !dev->is_ready) return;
    uint32_t ier = hw_rd32(dev, dev->ctrl_base, TBD_2P1D_REG_IER);
    hw_wr32(dev, dev->ctrl_base, TBD_2P1D_REG_IER, ier | (mask & 0x3U));
    hw_wr32(dev, dev->ctrl_base, TBD_2P1D_REG_GIE, TBD_2P1D_GIE_ENABLE);
}

void tbd_2p1d_irq_disable(tbd_2p1d_hw_t *dev, uint32_t mask) {
    if (!dev || !dev->is_ready) return;
    uint32_t ier = hw_rd32(dev, dev->ctrl_base, TBD_2P1D_REG_IER) & ~(mask & 0x3U);
    hw_wr32(dev, dev->ctrl_base, TBD_2P1D_REG_IER, ier);
    if (ier == 0U) {
        hw_wr32(dev, dev->ctrl_base, TBD_2P1D_REG_GIE, 0U);
    }
}

uint32_t tbd_2p1d_irq_status(const tbd_2p1d_hw_t *dev) {
    if (!dev || !dev->is_ready) return 0U;
    return hw_rd32(dev, dev->ctrl_base, TBD_2P1D_REG_ISR);
}

void tbd_2p1d_irq_clear(tbd_2p1d_hw_t *dev, uint32_t mask) {
    if (!dev || !dev->is_ready) return;
    hw_wr32(dev, dev->ctrl_base, TBD_2P1D_REG_ISR, mask & 0x3U);
}

void tbd_2p1d_prepare_buffers_cache(
    tbd_2p1d_hw_t *dev,
    uint64_t x_in_addr,
    uint64_t y_out_addr,
    uint64_t ws_ddr_addr
) {
    /* Flush input tensor so HP1 DMA reads fresh CPU-prepared Q6.10 RDM stack */
    hw_dcache_flush(dev, x_in_addr, TBD_2P1D_X_IN_BYTES);
    /* Flush/clean workspace & output lines so no stale dirty cache lines evict into DMA */
    hw_dcache_flush(dev, ws_ddr_addr, TBD_2P1D_WS_DDR_BYTES);
    hw_dcache_flush(dev, y_out_addr, TBD_2P1D_Y_OUT_BYTES);
}

void tbd_2p1d_finish_output_cache(tbd_2p1d_hw_t *dev, uint64_t y_out_addr) {
    hw_dcache_invalidate(dev, y_out_addr, TBD_2P1D_Y_OUT_BYTES);
}

int tbd_2p1d_run_blocking(
    tbd_2p1d_hw_t *dev,
    uint64_t x_in_addr,
    uint64_t y_out_addr,
    uint64_t ws_ddr_addr,
    uint32_t max_polls
) {
    if (!dev || !dev->is_ready) {
        return -1;
    }
    tbd_2p1d_prepare_buffers_cache(dev, x_in_addr, y_out_addr, ws_ddr_addr);
    tbd_2p1d_set_buffers(dev, x_in_addr, y_out_addr, ws_ddr_addr);
    tbd_dsb();
    tbd_2p1d_start(dev);

    uint32_t polls = 0U;
    while (!tbd_2p1d_is_done(dev)) {
        polls++;
        if (max_polls > 0U && polls >= max_polls) {
            return -1;
        }
    }

    tbd_2p1d_finish_output_cache(dev, y_out_addr);
    return 0;
}
