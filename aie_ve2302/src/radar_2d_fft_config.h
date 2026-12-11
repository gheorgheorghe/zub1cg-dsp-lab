// =============================================================================
// radar_2d_fft_config.h — Compile-Time Configuration for XCVE2302 AIE-ML 2D FFT
// =============================================================================
// Targets AMD Versal AI Edge XCVE2302 (xcve2302-sfva784-1LP-e-S) as mounted on
// the Avnet AES-VE2302-DK-G and Trenz TE0950 development boards.
//
// Device architectural constants grounded in AMD DS957 (Versal AI Edge Series
// Data Sheet) and AM020 (Versal Adaptive SoC AIE-ML Architecture Manual):
//   - 34 AIE-ML compute tiles (17 columns x 2 rows)
//   - 17 AIE-ML Memory Tiles (MemTiles) x 512 KB = 8.5 MB (8,704 KB) SRAM
//   - 64 KB local data memory per AIE-ML compute tile
//   - 17 SHIM / PLIO + NoC interface tiles
//   - 1.00 GHz AIE-ML clock (-1LP speed grade), 1.25 GHz (-2MP speed grade)
//   - 8 complex cint32 x cint16 MACs/cycle per AIE-ML vector unit (cacc64)
//
// Select profile via -DRADAR_PROFILE=<0|1|2> when invoking v++ --mode aie:
//   0 = PROFILE_ZUBOARD_PARITY     ( 256 x   64)  128 KB single /  256 KB ping-pong
//   1 = PROFILE_MEMTILE_SWEETSPOT  (1024 x  512)  4.0 MB single /  8.0 MB ping-pong
//   2 = PROFILE_CANONICAL_2048x1024(2048 x 1024) 16.0 MB single -> EXCEEDS 8.5 MB MemTiles!
// =============================================================================
#pragma once

#include <cstdint>

namespace radar_aie {

// -----------------------------------------------------------------------------
// Profile selector macros
// -----------------------------------------------------------------------------
#define PROFILE_ZUBOARD_PARITY      0
#define PROFILE_MEMTILE_SWEETSPOT   1
#define PROFILE_CANONICAL_2048x1024 2

#ifndef RADAR_PROFILE
#define RADAR_PROFILE PROFILE_MEMTILE_SWEETSPOT
#endif

// -----------------------------------------------------------------------------
// XCVE2302 Hardware Resource Ceilings (AMD DS957 / AM020)
// -----------------------------------------------------------------------------
constexpr unsigned int kVe2302ComputeTiles        = 34;
constexpr unsigned int kVe2302MemTiles            = 17;
constexpr unsigned int kVe2302MemTileBytes        = 512U * 1024U;   // 512 KB / MemTile
constexpr std::uint64_t kVe2302TotalMemTileBytes  =
    static_cast<std::uint64_t>(kVe2302MemTiles) * kVe2302MemTileBytes; // 8,704 KB = 8.5 MB
constexpr unsigned int kVe2302TileLocalRamBytes   = 64U * 1024U;    // 64 KB / compute tile
constexpr unsigned int kVe2302ShimTiles           = 17;
constexpr unsigned int kAieMlCint32xCint16MacsCyc = 8;              // AM020 Table 1

// -----------------------------------------------------------------------------
// Profile-specific 2D FFT parameters (N_RANGE fast-time x M_PULSES slow-time)
// -----------------------------------------------------------------------------
#if RADAR_PROFILE == PROFILE_ZUBOARD_PARITY
    // Direct apples-to-apples parity against ZUBoard 1CG PL (81.92 us @ 200 MHz)
    // DSPLib fft_ifft_dit_1ch_graph applies TP_SHIFT only on the final radix-4 rank
    // (intermediate Stockham stages are unscaled). Using kRangeShift = 5 (BH-92 Doppler
    // coherent gain <= 0.36 * 64 = 23x < 2^5) and kDopplerShift = 0 preserves full
    // 30-bit output dynamic range with zero intermediate overflow.
    constexpr unsigned int kNRange             = 256;
    constexpr unsigned int kMPulses            = 64;
    constexpr unsigned int kRangeShift         = 5;    // Headroom for 64-pt BH-92 Doppler FFT
    constexpr unsigned int kDopplerShift       = 0;    // Retain full 32-bit RDM output precision
    constexpr unsigned int kRangeCascLen       = 1;    // Fits in 1 tile (64 KB local RAM)
    constexpr unsigned int kDopplerCascLen     = 1;    // Fits in 1 tile
    constexpr unsigned int kParallelLanes      = 2;    // 2 parallel range + 2 Doppler lanes
    constexpr bool         kDoubleBufCornerTurn = true;
    constexpr bool         kUseExternalDdrNoC  = false;
    constexpr const char*  kProfileName        = "PROFILE_ZUBOARD_PARITY (256x64)";

#elif RADAR_PROFILE == PROFILE_MEMTILE_SWEETSPOT
    // Maximum power-of-2 cint32 radar cube whose double-buffered corner-turn
    // (8.0 MB) fits 100% on-chip inside XCVE2302's 8.5 MB (17 x 512 KB) MemTiles!
    constexpr unsigned int kNRange             = 1024;
    constexpr unsigned int kMPulses            = 512;
    constexpr unsigned int kRangeShift         = 8;    // Headroom for 512-pt BH-92 Doppler (0.36*512=184 < 2^8)
    constexpr unsigned int kDopplerShift       = 0;    // Retain full 32-bit RDM output precision
    constexpr unsigned int kRangeCascLen       = 1;    // Max single-tile cint32 point size = 1024
    constexpr unsigned int kDopplerCascLen     = 1;    // 512-pt cint32 fits in 1 tile
    constexpr unsigned int kParallelLanes      = 4;    // 4 lanes x (1 rng + 1 win + 1 dop) = 12/34 tiles
    constexpr bool         kDoubleBufCornerTurn = true;
    constexpr bool         kUseExternalDdrNoC  = false;
    constexpr const char*  kProfileName        = "PROFILE_MEMTILE_SWEETSPOT (1024x512)";

#elif RADAR_PROFILE == PROFILE_CANONICAL_2048x1024
    // Canonical high-resolution Ku-band RDM grid (2048 fast-time x 1024 slow-time).
    // CRITICAL PRE-PURCHASE HARDWARE FINDING:
    //   2048 x 1024 x 8 B (cint32) = 16.0 MB single-buffered (32.0 MB ping-pong),
    //   which EXCEEDS XCVE2302's 8.5 MB MemTile SRAM by 1.88x (3.76x ping-pong).
    //   Furthermore, 2048-pt cint32 exceeds single-tile 64 KB local ping-pong RAM,
    //   requiring TP_CASC_LEN = 2 per range FFT lane and LPDDR4/DDR4 NoC streaming
    //   (GMIO / PL-DDR corner-turn) on XCVE2302, OR stepping up to XCVE2802 (19 MB).
    constexpr unsigned int kNRange             = 2048;
    constexpr unsigned int kMPulses            = 1024;
    constexpr unsigned int kRangeShift         = 9;    // Headroom for 1024-pt BH-92 Doppler (0.36*1024=368 < 2^9)
    constexpr unsigned int kDopplerShift       = 0;    // Retain full 32-bit RDM output precision
    constexpr unsigned int kRangeCascLen       = 2;    // Required: 2048-pt cint32 > 64 KB tile RAM
    constexpr unsigned int kDopplerCascLen     = 1;    // 1024-pt cint32 fits in 1 tile
    constexpr unsigned int kParallelLanes      = 4;    // 4 lanes x (2 rng + 1 win + 1 dop) = 16/34 tiles
    constexpr bool         kDoubleBufCornerTurn = false;
    constexpr bool         kUseExternalDdrNoC  = true; // Spills to LPDDR4/DDR4 via NoC GMIO
    constexpr const char*  kProfileName        = "PROFILE_CANONICAL_2048x1024 (2048x1024, DDR4 NoC Transpose)";

#else
    #error "Unsupported RADAR_PROFILE: choose 0 (ZUBOARD_PARITY), 1 (MEMTILE_SWEETSPOT), or 2 (CANONICAL_2048x1024)"
#endif

// -----------------------------------------------------------------------------
// Derived compile-time SRAM & rounding constants
// -----------------------------------------------------------------------------
constexpr unsigned int  kBytesPerCint32       = 8;  // int32 real + int32 imag
constexpr std::uint64_t kCubeBytesSingle      =
    static_cast<std::uint64_t>(kNRange) * kMPulses * kBytesPerCint32;
constexpr std::uint64_t kCubeBytesCornerTurn  =
    kDoubleBufCornerTurn ? (2ULL * kCubeBytesSingle) : kCubeBytesSingle;
constexpr bool          kFitsInVe2302MemTiles =
    (kCubeBytesCornerTurn <= kVe2302TotalMemTileBytes);

// Vitis DSPLib fixed-point arithmetic settings (UG1295 / device_defs.h):
//   TP_TWIDDLE = cint16 (only twiddle width supported on AIE-ML for cint32 data)
//   TP_RND     = rnd_sym_inf = 11 on AIE-ML (__AIE_ARCH__==20; 4 on AIE1)
//   TP_SAT     = 1 (saturate to [INT32_MIN, INT32_MAX] rather than wrap)
//   Window     = 4-term -92 dB Blackman-Harris (int32 Q1.30, TP_SHIFT = 30)
constexpr unsigned int kWindowCoeffShift      = 30;
#ifdef rnd_sym_inf
constexpr unsigned int kDspLibRndSymInf       = rnd_sym_inf;
#else
constexpr unsigned int kDspLibRndSymInf       = 11; // AIE-ML rnd_sym_inf (AM020 / DSPLib device_defs.h)
#endif
constexpr unsigned int kDspLibSatEnable       = 1;
constexpr unsigned int kDspLibTwiddleMode     = 1;  // 0.5 amplitude (16384/2^14 = 1.0 exact, avoids 32767/32768 bias)
constexpr unsigned int kPlioBitWidth          = 128;
constexpr unsigned int kPlioClockMhz          = 500;

#ifndef RADAR_NITER
#define RADAR_NITER 1
#endif
constexpr unsigned int kRadarNumCpis          = RADAR_NITER;

// Compile-time guard: never accidentally allocate >8.5 MB inside XCVE2302 MemTiles
static_assert(
    kUseExternalDdrNoC || kFitsInVe2302MemTiles,
    "Selected corner-turn buffer exceeds XCVE2302 8.5 MB MemTile capacity; enable kUseExternalDdrNoC."
);

}  // namespace radar_aie
