/*
 * ZUBoard 1CG — Shared PL-to-PS Address Map & Cache-Coherent A53 <-> R5F IPC
 *
 * Single source of truth for:
 *   1. Non-overlapping PL AXI4-Lite peripheral slots (0x8000_0000..0x800F_FFFF)
 *   2. Non-overlapping Shared LPDDR4 IPC mailbox slots (0x3FE0_0000..0x3FEF_FFFF)
 *   3. Tear-free, 64-byte cache-line-aligned even/odd seqlock publish & read
 *      helpers shared across Cortex-A53 (`a53_net_bridge`) and Cortex-R5F
 *      (`r5f_realtime`, `r5f_radar_tracker`).
 */

#ifndef ZUB1CG_IPC_SEQLOCK_H
#define ZUB1CG_IPC_SEQLOCK_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if defined(__aarch64__) || defined(__arm__)
#include "xil_cache.h"
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * 1. Canonical PL AXI4-Lite Multi-Slot Address Map (M_AXI_HPM0_LPD)
 * ============================================================================ */
#define ZUB1CG_PL_BASE_ADDR        0x80000000U
#define ZUB1CG_PL_WINDOW_BYTES     0x00100000U /* 1 MB: 0x8000_0000..0x800F_FFFF */

#define ZUB1CG_SLOT_DMA_BASE       0x80000000U /* AXI-DMA S_AXI_LITE (64 KB) */
#define ZUB1CG_SLOT_DSP_BASE       0x80010000U /* Primary DSP slot (Stage 0/1/2) */
#define ZUB1CG_SLOT_TBD_CTRL_BASE  0x80020000U /* Stage 2 AI tbd_2p1d_0 CTRL */
#define ZUB1CG_SLOT_TBD_ARGS_BASE  0x80030000U /* Stage 2 AI tbd_2p1d_0 args */
#define ZUB1CG_SLOT_IMU_SPI_BASE   0x80040000U /* Co-hostable sv_imu_spi_master */

/* ============================================================================
 * 2. Non-Overlapping Shared LPDDR4 IPC Slot Table (0x3FE0_0000..0x3FEF_FFFF)
 *    All slots are 64-byte cache-line aligned multiples.
 * ============================================================================ */
#define IPC_DDR_WINDOW_BASE        0x3FE00000U
#define IPC_DDR_WINDOW_BYTES       0x00100000U /* 1 MB shared A53 <-> R5F */
#define IPC_CACHE_LINE_BYTES       64U

/* Slot IDs for generic UDP CMD_IPC_READ (0x09) / CMD_IPC_WRITE (0x0A) */
#define IPC_SLOT_RADAR_TRACK       0U /* R5F -> A53: 640 B @ 0x3FE0_0000 */
#define IPC_SLOT_RADAR_IMM         1U /* R5F -> A53: 192 B @ 0x3FE0_0280 */
#define IPC_SLOT_IMU_CMD           2U /* A53 -> R5F: 128 B @ 0x3FE0_1000 */
#define IPC_SLOT_IMU_NAV           3U /* R5F -> A53: 256 B @ 0x3FE0_1100 */
#define IPC_SLOT_COUNT             4U

/* Non-overlapping physical LPDDR4 base addresses */
#define IPC_ADDR_RADAR_TRACK       0x3FE00000U /* 0x3FE0_0000 .. 0x3FE0_027F (640 B) */
#define IPC_ADDR_RADAR_IMM         0x3FE00280U /* 0x3FE0_0280 .. 0x3FE0_033F (192 B) */
#define IPC_ADDR_IMU_CMD           0x3FE01000U /* 0x3FE0_1000 .. 0x3FE0_107F (128 B) */
#define IPC_ADDR_IMU_NAV           0x3FE01100U /* 0x3FE0_1100 .. 0x3FE0_11FF (256 B) */
#define IPC_ADDR_IMU_BATCH         0x3FE02000U /* 0x3FE0_2000 .. 0x3FE0_383F (6,208 B, 16-cmd FTRT batch) */
#define IPC_ADDR_RADAR_TBD_RING    0x3FE10000U /* 0x3FE1_0000 .. 0x3FE2_003F (65,600 B) */

/* ============================================================================
 * 3. Memory Barrier & Cache-Coherent Seqlock Primitives
 * ============================================================================ */
static inline void ipc_dsb(void) {
#if defined(__aarch64__)
    __asm__ __volatile__("dsb sy" ::: "memory");
#elif defined(__arm__)
    __asm__ __volatile__("dsb" ::: "memory");
#elif defined(__GNUC__)
    __asm__ __volatile__("" ::: "memory");
#endif
}

static inline void ipc_cache_flush(uintptr_t addr, size_t len) {
#if defined(__aarch64__) || defined(__arm__)
    Xil_DCacheFlushRange((INTPTR)addr, (unsigned int)len);
#else
    (void)addr;
    (void)len;
#endif
}

static inline void ipc_cache_invalidate(uintptr_t addr, size_t len) {
#if defined(__aarch64__) || defined(__arm__)
    Xil_DCacheInvalidateRange((INTPTR)addr, (unsigned int)len);
#else
    (void)addr;
    (void)len;
#endif
}

/*
 * Publish a 64-byte-aligned struct from a local staging buffer to shared DDR4
 * using an odd/even seqlock so the peer core never observes a torn snapshot.
 *
 * Caller provides `seq_even` (strictly even, >= 2). This helper writes
 * `seq_even - 1` (odd) first to cache line 0, flushes the full body with
 * `seq_begin = odd` and `seq_end = even`, then commits `seq_begin = even`
 * and flushes cache line 0.
 */
static inline void ipc_seqlock_publish(
    uintptr_t dst_addr,
    void     *stage_buf,
    size_t    size_bytes,
    size_t    seq_begin_off,
    size_t    seq_end_off,
    uint32_t  seq_even
) {
    uint32_t seq_odd = seq_even - 1U;
    volatile uint32_t *dst_seq_begin =
        (volatile uint32_t *)(dst_addr + seq_begin_off);
    uint8_t *stage_bytes = (uint8_t *)stage_buf;

    /* 1. Mark write-in-progress on cache line 0 */
    *dst_seq_begin = seq_odd;
    ipc_dsb();
    ipc_cache_flush(dst_addr, IPC_CACHE_LINE_BYTES);

    /* 2. Copy full payload with seq_begin=odd, seq_end=even and flush body */
    memcpy(stage_bytes + seq_begin_off, &seq_odd,  sizeof(uint32_t));
    memcpy(stage_bytes + seq_end_off,   &seq_even, sizeof(uint32_t));
    memcpy((void *)dst_addr, stage_buf, size_bytes);
    ipc_dsb();
    ipc_cache_flush(dst_addr, size_bytes);

    /* 3. Commit even seq_begin and flush cache line 0 */
    *dst_seq_begin = seq_even;
    ipc_dsb();
    ipc_cache_flush(dst_addr, IPC_CACHE_LINE_BYTES);
}

/*
 * Read a 64-byte-aligned struct from shared DDR4 with D-cache invalidation and
 * seqlock verification. Returns 1 if `expected_magic` matched and the snapshot
 * is tear-free (`seq_begin == seq_end` and even), 0 otherwise (last snapshot
 * is still copied into `out_buf`).
 */
static inline int ipc_seqlock_read(
    uintptr_t src_addr,
    void     *out_buf,
    size_t    size_bytes,
    uint32_t  expected_magic,
    size_t    seq_begin_off,
    size_t    seq_end_off,
    int       max_attempts
) {
    uint8_t *out_bytes = (uint8_t *)out_buf;
    if (max_attempts < 1) {
        max_attempts = 1;
    }

    for (int attempt = 0; attempt < max_attempts; ++attempt) {
        ipc_cache_invalidate(src_addr, size_bytes);
        ipc_dsb();
        memcpy(out_buf, (const void *)src_addr, size_bytes);

        uint32_t magic = 0U, seq_begin = 0U, seq_end = 0U;
        memcpy(&magic,     out_bytes,                 sizeof(uint32_t));
        memcpy(&seq_begin, out_bytes + seq_begin_off, sizeof(uint32_t));
        memcpy(&seq_end,   out_bytes + seq_end_off,   sizeof(uint32_t));

        if (expected_magic != 0U && magic != expected_magic) {
            return 0;
        }
        if ((seq_begin == seq_end) && ((seq_begin & 1U) == 0U)) {
            return 1;
        }
    }
    return 0;
}

#ifdef __cplusplus
}
#endif

#endif /* ZUB1CG_IPC_SEQLOCK_H */
