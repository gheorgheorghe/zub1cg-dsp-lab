// =============================================================================
// radar_2d_fft_graph.h — Vitis 2024.2 DSPLib AIE-ML 2D Radar FFT ADF Graph
// =============================================================================
// End-to-end MTI-less high-dynamic-range cint32 2D Range-Doppler FFT graph
// targeting AMD Versal AI Edge XCVE2302 (AIE-ML architecture, AM020 / UG1295):
//
//   PLIO (fast-time IQ cint32, pulse-major [M x N])
//     -> Range FFT:   xf::dsp::aie::fft::dit_1ch::fft_ifft_dit_1ch_graph
//                     <cint32, cint16, kNRange, 1, kRangeShift, kRangeCascLen, ...>
//     -> Corner-Turn: adf::shared_buffer<cint32> in AIE-ML MemTiles (for <=8.5 MB
//                     profiles) with hardware DMA tiling_parameters performing
//                     row-major write (fast-time) -> column-major read (slow-time),
//                     OR external NoC GMIO transpose for 2048x1024 (>8.5 MB).
//     -> Windowing:   xf::dsp::aie::fft::windowfn::fft_window_graph
//                     <cint32, int32, kMPulses, kMPulses, kWindowCoeffShift, ...>
//                     applying a zero-phase 4-term -92 dB Blackman-Harris taper.
//     -> Doppler FFT: xf::dsp::aie::fft::dit_1ch::fft_ifft_dit_1ch_graph
//                     <cint32, cint16, kMPulses, 1, kDopplerShift, kDopplerCascLen, ...>
//     -> PLIO (Range-Doppler complex map cint32, range-major [N x M])
//
// Build prerequisite (once Xilinx Unified Installer adds Versal AI Edge + aietools):
//   v++ -c --mode aie --part xcve2302-sfva784-1LP-e-S \
//       -I${DSPLIB_ROOT}/L2/include/aie -I${DSPLIB_ROOT}/L1/include/aie ...
// =============================================================================
#pragma once

#include <adf.h>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>

#include "fft_ifft_dit_1ch_graph.hpp"
#include "fft_window_graph.hpp"
#include "radar_2d_fft_config.h"

namespace radar_aie {

// Periodic 4-term -92 dB Blackman-Harris window coefficients quantized to Q1.30 int32.
// Exact coefficients match scipy.signal.windows.blackmanharris(M, sym=False).
template <unsigned int M>
inline std::array<int32_t, M> make_blackman_harris_q30() {
    constexpr double kTwoPi = 6.28318530717958647692;
    constexpr double a0     = 0.35875;
    constexpr double a1     = 0.48829;
    constexpr double a2     = 0.14128;
    constexpr double a3     = 0.01168;
    constexpr double kScale = static_cast<double>(1ULL << kWindowCoeffShift);

    std::array<int32_t, M> coeffs{};
    for (unsigned int n = 0; n < M; ++n) {
        const double phase = kTwoPi * static_cast<double>(n) / static_cast<double>(M);
        const double w = a0 - a1 * std::cos(phase)
                            + a2 * std::cos(2.0 * phase)
                            - a3 * std::cos(3.0 * phase);
        const long long q = std::llround(w * kScale);
        coeffs[n] = static_cast<int32_t>(q);
    }
    return coeffs;
}

// -----------------------------------------------------------------------------
// Top-Level 2D Radar Range-Doppler FFT Graph (Multi-Lane, MemTile Corner-Turn)
// -----------------------------------------------------------------------------
class Radar2DFftGraph : public adf::graph {
public:
    static constexpr unsigned int kLanes          = kParallelLanes;
    static constexpr unsigned int kRowsPerLane    = kMPulses / kLanes;
    static constexpr unsigned int kColsPerLane    = kNRange / kLanes;

    // 128-bit PLIO interfaces (2 cint32 samples per 500 MHz PLIO clock = 8 GB/s/port)
    std::array<adf::input_plio, kLanes>  in_fast_iq;
    std::array<adf::output_plio, kLanes> out_rdm_cint32;

    // If the corner-turn cube exceeds XCVE2302's 8.5 MB MemTile budget (2048x1024),
    // expose intermediate PLIO/GMIO ports so the LPDDR4/DDR4 NoC performs the transpose.
#if RADAR_PROFILE == PROFILE_CANONICAL_2048x1024
    std::array<adf::output_gmio, kLanes> noc_corner_wr;
    std::array<adf::input_gmio, kLanes>  noc_corner_rd;
#endif

    // DSPLib Range FFT subgraphs (TT_DATA=cint32, TT_TWIDDLE=cint16, Forward FFT)
    using RangeFftType = xf::dsp::aie::fft::dit_1ch::fft_ifft_dit_1ch_graph<
        cint32,                  // TT_DATA
        cint16,                  // TT_TWIDDLE (AIE-ML native high-throughput twiddle)
        kNRange,                 // TP_POINT_SIZE
        1,                       // TP_FFT_NIFFT (1 = Forward FFT)
        kRangeShift,             // TP_SHIFT
        kRangeCascLen,           // TP_CASC_LEN (1 for <=1024, 2 for 2048)
        0,                       // TP_DYN_PT_SIZE (static point size)
        kNRange,                 // TP_WINDOW_VSIZE (1 pulse per invocation)
        0,                       // TP_API (0 = iobuffer / window API)
        0,                       // TP_PARALLEL_POWER
        0,                       // TP_USE_WIDGETS
        kDspLibRndSymInf,        // TP_RND (symmetric round half away from zero)
        kDspLibSatEnable,        // TP_SAT (saturating arithmetic)
        kDspLibTwiddleMode       // TP_TWIDDLE_MODE
    >;

    // DSPLib Slow-Time -92 dB Blackman-Harris Window subgraphs (cint32 x int32 Q1.30)
    using DopplerWinType = xf::dsp::aie::fft::windowfn::fft_window_graph<
        cint32,                  // TT_DATA
        int32,                   // TT_COEFF (Q1.30 Blackman-Harris)
        kMPulses,                // TP_POINT_SIZE
        kMPulses,                // TP_WINDOW_VSIZE
        kWindowCoeffShift,       // TP_SHIFT (30)
        0,                       // TP_API (0 = iobuffer)
        1,                       // TP_SSR
        0,                       // TP_DYN_PT_SIZE
        kDspLibRndSymInf,        // TP_RND
        kDspLibSatEnable         // TP_SAT
    >;

    // DSPLib Doppler FFT subgraphs (TT_DATA=cint32, TT_TWIDDLE=cint16, Forward FFT)
    using DopplerFftType = xf::dsp::aie::fft::dit_1ch::fft_ifft_dit_1ch_graph<
        cint32,                  // TT_DATA
        cint16,                  // TT_TWIDDLE
        kMPulses,                // TP_POINT_SIZE
        1,                       // TP_FFT_NIFFT (1 = Forward FFT)
        kDopplerShift,           // TP_SHIFT
        kDopplerCascLen,         // TP_CASC_LEN
        0,                       // TP_DYN_PT_SIZE
        kMPulses,                // TP_WINDOW_VSIZE (1 range gate per invocation)
        0,                       // TP_API (0 = iobuffer)
        0,                       // TP_PARALLEL_POWER
        0,                       // TP_USE_WIDGETS
        kDspLibRndSymInf,        // TP_RND
        kDspLibSatEnable,        // TP_SAT
        kDspLibTwiddleMode       // TP_TWIDDLE_MODE
    >;

    std::array<RangeFftType, kLanes>   range_fft;
    std::array<DopplerWinType, kLanes> doppler_win;
    std::array<DopplerFftType, kLanes> doppler_fft;

#if RADAR_PROFILE != PROFILE_CANONICAL_2048x1024
    // On-chip AIE-ML MemTile 2D Corner-Turn Buffer:
    //   Stores [kNRange x kMPulses] cint32 cube across up to 17 x 512 KB MemTiles.
    //   Hardware MemTile DMA engines perform zero-cycle-overhead 2D matrix transpose:
    //     - Write side: kLanes writers push contiguous range-FFT rows (stride 1 in range)
    //     - Read side:  kLanes readers pull strided slow-time columns (stride kNRange)
    adf::shared_buffer<cint32> memtile_corner_turn;
#endif

    Radar2DFftGraph()
        : doppler_win(make_window_graphs()) {
        // 1. Instantiate PLIO ports
        for (unsigned int lane = 0; lane < kLanes; ++lane) {
            in_fast_iq[lane] = adf::input_plio::create(
                "plio_fast_iq_" + std::to_string(lane),
                adf::plio_128_bits,
                "data/in_fast_iq_lane" + std::to_string(lane) + ".txt",
                kPlioClockMhz
            );
            out_rdm_cint32[lane] = adf::output_plio::create(
                "plio_rdm_out_" + std::to_string(lane),
                adf::plio_128_bits,
                "data/out_rdm_lane" + std::to_string(lane) + ".txt",
                kPlioClockMhz
            );
            adf::connect<>(in_fast_iq[lane].out[0], range_fft[lane].in[0]);
        }

#if RADAR_PROFILE != PROFILE_CANONICAL_2048x1024
        // 2a. On-chip MemTile 2D corner-turn (fits cleanly inside XCVE2302 8.5 MB SRAM)
        memtile_corner_turn = adf::shared_buffer<cint32>::create(
            {kNRange, kMPulses},
            kLanes,  // number of input DMA write ports
            kLanes   // number of output DMA read ports
        );
        if constexpr (kDoubleBufCornerTurn) {
            adf::num_buffers(memtile_corner_turn) = 2;  // Ping-pong overlap of CPI n / n+1
        }

        for (unsigned int lane = 0; lane < kLanes; ++lane) {
            adf::connect<>(range_fft[lane].out[0], memtile_corner_turn.in[lane]);

            // Row-major write tiling: each lane writes kRowsPerLane contiguous range rows
            adf::write_access(memtile_corner_turn.in[lane]) = adf::tiling({
                .buffer_dimension   = {kNRange, kMPulses},
                .tiling_dimension   = {kNRange, 1},
                .offset             = {0, static_cast<int>(lane * kRowsPerLane)},
                .tile_traversal     = {
                    {.dimension = 0, .stride = kNRange, .wrap = 1},
                    {.dimension = 1, .stride = 1,       .wrap = kRowsPerLane}
                }
            });

            // Column-major read tiling: each lane reads kColsPerLane transposed Doppler columns
            adf::read_access(memtile_corner_turn.out[lane]) = adf::tiling({
                .buffer_dimension   = {kNRange, kMPulses},
                .tiling_dimension   = {1, kMPulses},
                .offset             = {static_cast<int>(lane * kColsPerLane), 0},
                .tile_traversal     = {
                    {.dimension = 1, .stride = kMPulses, .wrap = 1},
                    {.dimension = 0, .stride = 1,        .wrap = kColsPerLane}
                }
            });

            adf::connect<>(memtile_corner_turn.out[lane], doppler_win[lane].in[0]);
            adf::connect<>(doppler_win[lane].out[0], doppler_fft[lane].in[0]);
            adf::connect<>(doppler_fft[lane].out[0], out_rdm_cint32[lane].in[0]);
        }
#else
        // 2b. External LPDDR4/DDR4 NoC transpose path for 2048x1024 (16 MB > 8.5 MB MemTiles)
        for (unsigned int lane = 0; lane < kLanes; ++lane) {
            noc_corner_wr[lane] = adf::output_gmio::create(
                "gmio_corner_wr_" + std::to_string(lane), 256, 4000
            );
            noc_corner_rd[lane] = adf::input_gmio::create(
                "gmio_corner_rd_" + std::to_string(lane), 256, 4000
            );
            for (unsigned int c = 0; c < kRangeCascLen; ++c) {
                adf::repetition_count(range_fft[lane].getKernels()[c]) = kRowsPerLane;
            }
            adf::repetition_count(doppler_win[lane].getKernels()[0]) = kColsPerLane;
            for (unsigned int c = 0; c < kDopplerCascLen; ++c) {
                adf::repetition_count(doppler_fft[lane].getKernels()[c]) = kColsPerLane;
            }
            adf::connect<>(range_fft[lane].out[0], noc_corner_wr[lane].in[0]);
            adf::connect<>(noc_corner_rd[lane].out[0], doppler_win[lane].in[0]);
            adf::connect<>(doppler_win[lane].out[0], doppler_fft[lane].in[0]);
            adf::connect<>(doppler_fft[lane].out[0], out_rdm_cint32[lane].in[0]);
        }
#endif
    }

private:
    static std::array<DopplerWinType, kLanes> make_window_graphs() {
        const auto bh_coeffs = make_blackman_harris_q30<kMPulses>();
        // Construct per-lane window subgraphs with identical -92 dB Blackman-Harris LUT
        return make_window_graphs_impl(bh_coeffs, std::make_index_sequence<kLanes>{});
    }

    template <std::size_t... Is>
    static std::array<DopplerWinType, kLanes> make_window_graphs_impl(
        const std::array<int32_t, kMPulses>& coeffs,
        std::index_sequence<Is...>
    ) {
        return {((void)Is, DopplerWinType(coeffs))...};
    }
};

}  // namespace radar_aie
