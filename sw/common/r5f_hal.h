/*
 * ZUBoard 1CG — Shared Bare-Metal Cortex-R5F HAL Helpers
 *
 * Eliminates duplicated MMIO, 32-bit TTC wrap-safe timer, and barrier helpers
 * across `sw/r5f_realtime` (Stage 1 IMU/CVG) and `sw/r5f_radar_tracker`
 * (Stage 2 Radar).
 */

#ifndef ZUB1CG_R5F_HAL_H
#define ZUB1CG_R5F_HAL_H

#include <stdint.h>
#include "xil_io.h"
#include "xiltimer.h"

#ifdef __cplusplus
extern "C" {
#endif

static inline uint32_t r5f_reg_rd(uintptr_t base, uint32_t off) {
    return Xil_In32(base + (uintptr_t)off);
}

static inline int32_t r5f_reg_rd_s32(uintptr_t base, uint32_t off) {
    return (int32_t)Xil_In32(base + (uintptr_t)off);
}

static inline void r5f_reg_wr(uintptr_t base, uint32_t off, uint32_t val) {
    Xil_Out32(base + (uintptr_t)off, val);
}

/*
 * Vitis 2024.2 xiltimer (ttcps.c) backs u64 XTime with a 32-bit 100 MHz TTC
 * counter (wraps every 42.95 s) and zeroes the upper 32 bits. Always compare
 * deadlines with 32-bit modular arithmetic so real-time loops never hang
 * across counter wraparound.
 */
static inline uint32_t r5f_get_time_u32(void) {
    XTime t = 0ULL;
    XTime_GetTime(&t);
    return (uint32_t)t;
}

static inline void r5f_dsb(void) {
#if defined(__GNUC__)
    __asm__ __volatile__("dsb" ::: "memory");
#endif
}

#ifdef __cplusplus
}
#endif

#endif /* ZUB1CG_R5F_HAL_H */
