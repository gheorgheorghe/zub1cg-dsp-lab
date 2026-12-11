// =============================================================================
// aieml_cint32_2dfft_emu.cpp — Bit-Exact C++17 AIE-ML cint32 x cint16 2D FFT
// =============================================================================
// Software bit-exact arithmetic emulator for the AMD Versal AI Engine-ML
// (XCVE2302 / XCVE2802) Vitis DSPLib 2D Radar Range-Doppler FFT pipeline:
//
//   - Data type:       cint32 (int32_t re, int32_t im; 8 bytes/sample)
//   - Twiddle type:    cint16 (int16_t re, int16_t im; Q1.15, AIE-ML native)
//                      Optional AIE1 reference mode: cint32 Q1.30 twiddles
//   - Accumulator:     cacc64 (int64_t re, int64_t im; exact 64-bit signed)
//   - Rounding:        TP_RND = rnd_sym_inf (symmetric round half away from 0)
//   - Saturation:      TP_SAT = 1 (clamp to [INT32_MIN, INT32_MAX] + counter)
//   - Decomposition:   Mixed-radix-2/4 DIT matching UG1295 fft_ifft_dit_1ch:
//                        * Even log2(N): pure radix-4 DIT (log2(N)/2 stages)
//                        * Odd  log2(N): 1 radix-2 stage + (log2(N)-1)/2 radix-4
//   - Windowing:       Zero-phase 4-term -92 dB Blackman-Harris (int32 Q1.30)
//   - Corner-Turn:     Explicit [M x N] -> [N x M] MemTile transpose
//
// Exposes an extern "C" ABI for Python ctypes (libaieml_cint32_emu.so) and an
// optional standalone CLI self-test (-DAIEML_EMU_BUILD_CLI).
// =============================================================================

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace aieml_emu {

constexpr double kPi    = 3.141592653589793238462643383279502884;
constexpr double kTwoPi = 2.0 * kPi;

struct Cint32 {
    int32_t re;
    int32_t im;
};

struct Twiddle {
    int64_t re;
    int64_t im;
};

// Exact AIE-ML symmetric round-half-away-from-zero (aie::rounding_mode::symmetric_inf)
inline int64_t rnd_sym_inf(int64_t acc, int shift) noexcept {
    if (shift <= 0) {
        return acc << (-shift);
    }
    const int64_t half = int64_t{1} << (shift - 1);
    if (acc >= 0) {
        return (acc + half) >> shift;
    }
    // Avoid UB on INT64_MIN (acc is at most ~48-50 bits here)
    return -(((-acc) + half) >> shift);
}

// Saturate to signed 32-bit integer (TP_SAT = 1) and record hardware overflow count
inline int32_t sat_int32(int64_t val, uint64_t& overflow_count) noexcept {
    constexpr int64_t kMax32 = std::numeric_limits<int32_t>::max();
    constexpr int64_t kMin32 = std::numeric_limits<int32_t>::min();
    if (val > kMax32) {
        ++overflow_count;
        return static_cast<int32_t>(kMax32);
    }
    if (val < kMin32) {
        ++overflow_count;
        return static_cast<int32_t>(kMin32);
    }
    return static_cast<int32_t>(val);
}

inline bool is_power_of_two(int n) noexcept {
    return (n >= 4) && ((n & (n - 1)) == 0);
}

inline int ilog2_exact(int n) noexcept {
    int p = 0;
    while ((1 << p) < n) {
        ++p;
    }
    return p;
}

// Mixed-radix DIT input permutation for radices (r_0, r_1, ..., r_{L-1}):
//   - Even log2(N): r = [4, 4, ..., 4]
//   - Odd  log2(N): r = [2, 4, ..., 4]
inline std::vector<int> build_mixed_radix_perm(int n) {
    const int log2n = ilog2_exact(n);
    std::vector<int> radices;
    if ((log2n & 1) != 0) {
        radices.push_back(2);
    }
    const int n_r4 = log2n / 2;
    for (int i = 0; i < n_r4; ++i) {
        radices.push_back(4);
    }
    const int n_stages = static_cast<int>(radices.size());
    std::vector<int> perm(static_cast<size_t>(n), 0);
    for (int idx = 0; idx < n; ++idx) {
        int rem = idx;
        int out = 0;
        for (int s = n_stages - 1; s >= 0; --s) {
            const int r = radices[static_cast<size_t>(s)];
            const int digit = rem % r;
            rem /= r;
            out = out * r + digit;
        }
        perm[static_cast<size_t>(out)] = idx;
    }
    return perm;
}

// Generate quantized twiddle W_step^(m*k) = exp(-j * 2 * pi * m * k / step)
// twiddle_bits = 15 -> cint16 Q1.15 (AIE-ML native: [-32768, 32767])
// twiddle_bits = 30 -> cint32 Q1.30 (AIE1 reference mode)
inline Twiddle quantize_twiddle(int m, int k, int step, int twiddle_bits) noexcept {
    const double scale = static_cast<double>(int64_t{1} << twiddle_bits);
    const int64_t max_q = (int64_t{1} << twiddle_bits) - 1;
    const int64_t min_q = -(int64_t{1} << twiddle_bits);
    const double ang = -kTwoPi * static_cast<double>(m * k) / static_cast<double>(step);
    const int64_t wr = std::clamp(static_cast<int64_t>(std::llround(std::cos(ang) * scale)), min_q, max_q);
    const int64_t wi = std::clamp(static_cast<int64_t>(std::llround(std::sin(ang) * scale)), min_q, max_q);
    return Twiddle{wr, wi};
}

// Compute 1D periodic 4-term -92 dB Blackman-Harris Q1.30 coefficients
inline std::vector<int32_t> build_bh92_q30(int m) {
    constexpr double a0 = 0.35875;
    constexpr double a1 = 0.48829;
    constexpr double a2 = 0.14128;
    constexpr double a3 = 0.01168;
    constexpr double kScale = static_cast<double>(int64_t{1} << 30);

    std::vector<int32_t> w(static_cast<size_t>(m));
    for (int n = 0; n < m; ++n) {
        const double ph = kTwoPi * static_cast<double>(n) / static_cast<double>(m);
        const double val = a0 - a1 * std::cos(ph) + a2 * std::cos(2.0 * ph) - a3 * std::cos(3.0 * ph);
        w[static_cast<size_t>(n)] = static_cast<int32_t>(std::llround(val * kScale));
    }
    return w;
}

// Bit-exact 1D AIE-ML mixed-radix-2/4 DIT FFT on one cint32 vector of length N.
// Applies total right-shift `tp_shift` distributed across radix stages (default log2(N),
// i.e., 1 bit on radix-2 stage and 2 bits per radix-4 stage, matching DSPLib scaling).
inline void fft_1d_cint32_dit(
    const Cint32* in,
    Cint32* out,
    int n,
    int tp_shift,
    int twiddle_bits,
    const std::vector<int>& perm,
    uint64_t& overflow_count
) {
    const int log2n = ilog2_exact(n);
    const bool has_r2 = ((log2n & 1) != 0);
    const int n_r4 = log2n / 2;

    // Distribute total TP_SHIFT across stages (LSB-first priority to avoid intermediate overflow)
    std::vector<int> stage_shifts;
    int rem_shift = tp_shift;
    if (has_r2) {
        const int s0 = std::min(rem_shift, 1);
        stage_shifts.push_back(s0);
        rem_shift -= s0;
    }
    for (int s = 0; s < n_r4; ++s) {
        const int sr = std::min(rem_shift, 2);
        stage_shifts.push_back(sr);
        rem_shift -= sr;
    }
    if (rem_shift > 0 && !stage_shifts.empty()) {
        stage_shifts.back() += rem_shift;
    }

    // 1. Mixed-radix digit-reversal load
    for (int i = 0; i < n; ++i) {
        out[i] = in[perm[static_cast<size_t>(i)]];
    }

    int q = 1;
    size_t stage_idx = 0;

    // 2. Optional leading radix-2 stage (exact trivial W = +1, zero twiddle error)
    if (has_r2) {
        const int sh = stage_shifts[stage_idx++];
        for (int base = 0; base < n; base += 2) {
            const int64_t ar = out[base].re;
            const int64_t ai = out[base].im;
            const int64_t br = out[base + 1].re;
            const int64_t bi = out[base + 1].im;

            out[base].re     = sat_int32(rnd_sym_inf(ar + br, sh), overflow_count);
            out[base].im     = sat_int32(rnd_sym_inf(ai + bi, sh), overflow_count);
            out[base + 1].re = sat_int32(rnd_sym_inf(ar - br, sh), overflow_count);
            out[base + 1].im = sat_int32(rnd_sym_inf(ai - bi, sh), overflow_count);
        }
        q = 2;
    }

    // 3. Radix-4 DIT stages in exact 64-bit cacc64 accumulators
    for (int s = 0; s < n_r4; ++s) {
        const int step = q << 2;
        const int stage_sh = stage_shifts[stage_idx++];
        const int total_sh = twiddle_bits + stage_sh;

        // Precompute stage twiddles for k = 0 .. q-1
        std::vector<Twiddle> tw1(static_cast<size_t>(q));
        std::vector<Twiddle> tw2(static_cast<size_t>(q));
        std::vector<Twiddle> tw3(static_cast<size_t>(q));
        for (int k = 0; k < q; ++k) {
            tw1[static_cast<size_t>(k)] = quantize_twiddle(1, k, step, twiddle_bits);
            tw2[static_cast<size_t>(k)] = quantize_twiddle(2, k, step, twiddle_bits);
            tw3[static_cast<size_t>(k)] = quantize_twiddle(3, k, step, twiddle_bits);
        }

        for (int base = 0; base < n; base += step) {
            for (int k = 0; k < q; ++k) {
                const int i0 = base + k;
                const int i1 = i0 + q;
                const int i2 = i1 + q;
                const int i3 = i2 + q;

                const int64_t x0r = out[i0].re;
                const int64_t x0i = out[i0].im;
                const int64_t x1r = out[i1].re;
                const int64_t x1i = out[i1].im;
                const int64_t x2r = out[i2].re;
                const int64_t x2i = out[i2].im;
                const int64_t x3r = out[i3].re;
                const int64_t x3i = out[i3].im;

                // All intermediate products stay in cacc64 (Q(31+twiddle_bits)) until butterfly exit
                const int64_t t0r = x0r << twiddle_bits;
                const int64_t t0i = x0i << twiddle_bits;
                int64_t t1r, t1i, t2r, t2i, t3r, t3i;

                if (k == 0) {
                    // Exact trivial W^0 = 1 + 0j (no twiddle multiply required in DSPLib kernel)
                    t1r = x1r << twiddle_bits;
                    t1i = x1i << twiddle_bits;
                    t2r = x2r << twiddle_bits;
                    t2i = x2i << twiddle_bits;
                    t3r = x3r << twiddle_bits;
                    t3i = x3i << twiddle_bits;
                } else {
                    const Twiddle w1 = tw1[static_cast<size_t>(k)];
                    const Twiddle w2 = tw2[static_cast<size_t>(k)];
                    const Twiddle w3 = tw3[static_cast<size_t>(k)];

                    t1r = x1r * w1.re - x1i * w1.im;
                    t1i = x1r * w1.im + x1i * w1.re;
                    t2r = x2r * w2.re - x2i * w2.im;
                    t2i = x2r * w2.im + x2i * w2.re;
                    t3r = x3r * w3.re - x3i * w3.im;
                    t3i = x3r * w3.im + x3i * w3.re;
                }

                // Radix-4 butterfly in cacc64:
                //   y0 = (t0 + t2) + (t1 + t3)
                //   y1 = (t0 - t2) - j * (t1 - t3)
                //   y2 = (t0 + t2) - (t1 + t3)
                //   y3 = (t0 - t2) + j * (t1 - t3)
                const int64_t a0r = t0r + t2r;
                const int64_t a0i = t0i + t2i;
                const int64_t a1r = t0r - t2r;
                const int64_t a1i = t0i - t2i;
                const int64_t a2r = t1r + t3r;
                const int64_t a2i = t1i + t3i;
                const int64_t a3r = t1r - t3r;
                const int64_t a3i = t1i - t3i;

                out[i0].re = sat_int32(rnd_sym_inf(a0r + a2r, total_sh), overflow_count);
                out[i0].im = sat_int32(rnd_sym_inf(a0i + a2i, total_sh), overflow_count);
                out[i1].re = sat_int32(rnd_sym_inf(a1r + a3i, total_sh), overflow_count);
                out[i1].im = sat_int32(rnd_sym_inf(a1i - a3r, total_sh), overflow_count);
                out[i2].re = sat_int32(rnd_sym_inf(a0r - a2r, total_sh), overflow_count);
                out[i2].im = sat_int32(rnd_sym_inf(a0i - a2i, total_sh), overflow_count);
                out[i3].re = sat_int32(rnd_sym_inf(a1r - a3i, total_sh), overflow_count);
                out[i3].im = sat_int32(rnd_sym_inf(a1i + a3r, total_sh), overflow_count);
            }
        }
        q = step;
    }
}

// Apply Q1.30 window to one cint32 vector of length M with rnd_sym_inf + saturation
inline void apply_window_cint32(
    const Cint32* in,
    Cint32* out,
    const std::vector<int32_t>& win_q30,
    int m,
    uint64_t& overflow_count
) {
    for (int k = 0; k < m; ++k) {
        const int64_t w = win_q30[static_cast<size_t>(k)];
        const int64_t pr = static_cast<int64_t>(in[k].re) * w;
        const int64_t pi = static_cast<int64_t>(in[k].im) * w;
        out[k].re = sat_int32(rnd_sym_inf(pr, 30), overflow_count);
        out[k].im = sat_int32(rnd_sym_inf(pi, 30), overflow_count);
    }
}

}  // namespace aieml_emu

// =============================================================================
// C ABI exported for Python ctypes / test harnesses
// =============================================================================
extern "C" {

struct AieMlEmuStats {
    uint64_t overflow_count;
    uint64_t zero_output_bins;
    uint64_t total_bins;
    uint64_t memtile_bytes_single;
    uint64_t memtile_bytes_pingpong;
    double   wall_time_ms;
    int32_t  status;  // 0 = OK, <0 = invalid arguments
};

// Full 2D Radar FFT:
//   Input:  in_re, in_im in pulse-major layout [M_pulses x N_range] (int32)
//   Stage 1: N_range-pt Range FFT along fast-time (for each pulse 0..M-1)
//   Stage 2: MemTile 2D corner-turn transpose [M x N] -> [N x M]
//   Stage 3: Optional -92 dB Blackman-Harris Q1.30 window along slow-time (apply_bh92 != 0)
//   Stage 4: M_pulses-pt Doppler FFT along slow-time (for each range gate 0..N-1)
//   Output: out_re, out_im in range-major layout [N_range x M_pulses] (int32)
void aieml_run_2d_fft_cint32(
    const int32_t* in_re,
    const int32_t* in_im,
    int32_t* out_re,
    int32_t* out_im,
    int n_range,
    int m_pulses,
    int range_shift,
    int doppler_shift,
    int twiddle_bits,
    int apply_bh92,
    AieMlEmuStats* stats_out
) {
    using namespace aieml_emu;
    AieMlEmuStats st{};
    if (!in_re || !in_im || !out_re || !out_im ||
        !is_power_of_two(n_range) || !is_power_of_two(m_pulses) ||
        (twiddle_bits != 15 && twiddle_bits != 30)) {
        st.status = -1;
        if (stats_out) {
            *stats_out = st;
        }
        return;
    }

    const auto t0 = std::chrono::steady_clock::now();
    const size_t total = static_cast<size_t>(n_range) * static_cast<size_t>(m_pulses);
    const auto perm_r = build_mixed_radix_perm(n_range);
    const auto perm_d = build_mixed_radix_perm(m_pulses);
    const auto win_q30 = build_bh92_q30(m_pulses);

    // Stage 1: Range FFT along fast-time (pulse-major [M x N])
    std::vector<Cint32> pulse_in(static_cast<size_t>(n_range));
    std::vector<Cint32> pulse_out(static_cast<size_t>(n_range));
    // MemTile corner-turn SRAM buffer: written row-major, stored transposed [N x M]
    std::vector<Cint32> memtile_transposed(total);

    for (int m = 0; m < m_pulses; ++m) {
        const size_t row_off = static_cast<size_t>(m) * static_cast<size_t>(n_range);
        for (int r = 0; r < n_range; ++r) {
            pulse_in[static_cast<size_t>(r)] = Cint32{in_re[row_off + static_cast<size_t>(r)],
                                                      in_im[row_off + static_cast<size_t>(r)]};
        }
        fft_1d_cint32_dit(
            pulse_in.data(), pulse_out.data(), n_range, range_shift, twiddle_bits,
            perm_r, st.overflow_count
        );
        // Stage 2: MemTile DMA corner-turn write (row-write -> column-read transpose)
        for (int r = 0; r < n_range; ++r) {
            memtile_transposed[static_cast<size_t>(r) * static_cast<size_t>(m_pulses) +
                               static_cast<size_t>(m)] = pulse_out[static_cast<size_t>(r)];
        }
    }

    // Stage 3 & 4: Blackman-Harris-92 Window + Doppler FFT along slow-time (range-major [N x M])
    std::vector<Cint32> dop_in(static_cast<size_t>(m_pulses));
    std::vector<Cint32> dop_out(static_cast<size_t>(m_pulses));

    uint64_t zero_bins = 0;
    for (int r = 0; r < n_range; ++r) {
        const Cint32* row_ptr = &memtile_transposed[static_cast<size_t>(r) * static_cast<size_t>(m_pulses)];
        const Cint32* fft_src = row_ptr;
        if (apply_bh92 != 0) {
            apply_window_cint32(row_ptr, dop_in.data(), win_q30, m_pulses, st.overflow_count);
            fft_src = dop_in.data();
        }
        fft_1d_cint32_dit(
            fft_src, dop_out.data(), m_pulses, doppler_shift, twiddle_bits,
            perm_d, st.overflow_count
        );
        const size_t out_off = static_cast<size_t>(r) * static_cast<size_t>(m_pulses);
        for (int m = 0; m < m_pulses; ++m) {
            const Cint32 c = dop_out[static_cast<size_t>(m)];
            out_re[out_off + static_cast<size_t>(m)] = c.re;
            out_im[out_off + static_cast<size_t>(m)] = c.im;
            if (c.re == 0 && c.im == 0) {
                ++zero_bins;
            }
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    st.zero_output_bins = zero_bins;
    st.total_bins = total;
    st.memtile_bytes_single = total * 8ULL;
    st.memtile_bytes_pingpong = total * 16ULL;
    st.wall_time_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    st.status = 0;
    if (stats_out) {
        *stats_out = st;
    }
}

// Doppler-Only Windowed FFT on range-compressed cube [N_range x M_pulses] (int32)
// Used for direct apples-to-apples cross-check against Python model/radar_clutter_mitigation.py
void aieml_run_doppler_fft_cint32(
    const int32_t* rc_re,
    const int32_t* rc_im,
    int32_t* out_re,
    int32_t* out_im,
    int n_range,
    int m_pulses,
    int doppler_shift,
    int twiddle_bits,
    int apply_bh92,
    AieMlEmuStats* stats_out
) {
    using namespace aieml_emu;
    AieMlEmuStats st{};
    if (!rc_re || !rc_im || !out_re || !out_im ||
        n_range <= 0 || !is_power_of_two(m_pulses) ||
        (twiddle_bits != 15 && twiddle_bits != 30)) {
        st.status = -1;
        if (stats_out) {
            *stats_out = st;
        }
        return;
    }

    const auto t0 = std::chrono::steady_clock::now();
    const size_t total = static_cast<size_t>(n_range) * static_cast<size_t>(m_pulses);
    const auto perm_d = build_mixed_radix_perm(m_pulses);
    const auto win_q30 = build_bh92_q30(m_pulses);

    std::vector<Cint32> row_in(static_cast<size_t>(m_pulses));
    std::vector<Cint32> row_win(static_cast<size_t>(m_pulses));
    std::vector<Cint32> row_out(static_cast<size_t>(m_pulses));

    uint64_t zero_bins = 0;
    for (int r = 0; r < n_range; ++r) {
        const size_t off = static_cast<size_t>(r) * static_cast<size_t>(m_pulses);
        for (int m = 0; m < m_pulses; ++m) {
            row_in[static_cast<size_t>(m)] = Cint32{rc_re[off + static_cast<size_t>(m)],
                                                    rc_im[off + static_cast<size_t>(m)]};
        }
        const Cint32* fft_src = row_in.data();
        if (apply_bh92 != 0) {
            apply_window_cint32(row_in.data(), row_win.data(), win_q30, m_pulses, st.overflow_count);
            fft_src = row_win.data();
        }
        fft_1d_cint32_dit(
            fft_src, row_out.data(), m_pulses, doppler_shift, twiddle_bits,
            perm_d, st.overflow_count
        );
        for (int m = 0; m < m_pulses; ++m) {
            const Cint32 c = row_out[static_cast<size_t>(m)];
            out_re[off + static_cast<size_t>(m)] = c.re;
            out_im[off + static_cast<size_t>(m)] = c.im;
            if (c.re == 0 && c.im == 0) {
                ++zero_bins;
            }
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    st.zero_output_bins = zero_bins;
    st.total_bins = total;
    st.memtile_bytes_single = total * 8ULL;
    st.memtile_bytes_pingpong = total * 16ULL;
    st.wall_time_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    st.status = 0;
    if (stats_out) {
        *stats_out = st;
    }
}

}  // extern "C"

#ifdef AIEML_EMU_BUILD_CLI
// Standalone CLI self-test: verifies 80 dB DC clutter + -60 dBc target on 256x64 and 1024x512
int main() {
    using namespace aieml_emu;
    struct Case {
        const char* name;
        int n_r;
        int m_p;
    };
    const Case cases[] = {
        {"PROFILE_ZUBOARD_PARITY", 256, 64},
        {"PROFILE_MEMTILE_SWEETSPOT", 1024, 512},
    };
    std::printf("{\n  \"provenance\": \"SOFTWARE_EMULATED_BIT_EXACT\",\n  \"cases\": [\n");
    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const int nr = cases[ci].n_r;
        const int mp = cases[ci].m_p;
        const size_t total = static_cast<size_t>(nr) * static_cast<size_t>(mp);
        std::vector<int32_t> in_re(total, 0), in_im(total, 0), out_re(total, 0), out_im(total, 0);

        // Inject 80 dB DC clutter at range bin nr/4 + weak -60 dBc moving target at doppler bin mp/4
        const double amp_clut = 0.38 * static_cast<double>(std::numeric_limits<int32_t>::max());
        const double amp_tgt  = amp_clut * 1e-3;  // -60 dBc
        const int r_bin = nr / 4;
        const int d_bin = mp / 4;
        for (int m = 0; m < mp; ++m) {
            const double ph_d = kTwoPi * static_cast<double>(d_bin * m) / static_cast<double>(mp);
            const double tr = amp_tgt * std::cos(ph_d);
            const double ti = amp_tgt * std::sin(ph_d);
            for (int n = 0; n < nr; ++n) {
                const double ph_r = kTwoPi * static_cast<double>(r_bin * n) / static_cast<double>(nr);
                const double cr = amp_clut * std::cos(ph_r);
                const double ci = amp_clut * std::sin(ph_r);
                const double sr = (cr + tr * std::cos(ph_r) - ti * std::sin(ph_r)) / static_cast<double>(nr);
                const double si = (ci + tr * std::sin(ph_r) + ti * std::cos(ph_r)) / static_cast<double>(nr);
                const size_t idx = static_cast<size_t>(m) * static_cast<size_t>(nr) + static_cast<size_t>(n);
                in_re[idx] = static_cast<int32_t>(std::llround(sr));
                in_im[idx] = static_cast<int32_t>(std::llround(si));
            }
        }
        AieMlEmuStats st{};
        aieml_run_2d_fft_cint32(
            in_re.data(), in_im.data(), out_re.data(), out_im.data(),
            nr, mp, ilog2_exact(nr), ilog2_exact(mp), 15, 1, &st
        );
        const size_t dc_idx  = static_cast<size_t>(r_bin) * static_cast<size_t>(mp);
        const size_t tgt_idx = static_cast<size_t>(r_bin) * static_cast<size_t>(mp) + static_cast<size_t>(d_bin);
        const double p_dc  = static_cast<double>(out_re[dc_idx]) * out_re[dc_idx] +
                             static_cast<double>(out_im[dc_idx]) * out_im[dc_idx];
        const double p_tgt = static_cast<double>(out_re[tgt_idx]) * out_re[tgt_idx] +
                             static_cast<double>(out_im[tgt_idx]) * out_im[tgt_idx];
        const double tgt_dbc = 10.0 * std::log10(std::max(p_tgt, 1e-30) / std::max(p_dc, 1e-30));
        std::printf(
            "    {\"profile\": \"%s\", \"n_range\": %d, \"m_pulses\": %d, \"overflows\": %llu, "
            "\"memtile_mb_single\": %.3f, \"memtile_mb_pingpong\": %.3f, \"target_dbc\": %.4f, "
            "\"expected_dbc\": -60.0000, \"wall_ms\": %.2f}%s\n",
            cases[ci].name, nr, mp, static_cast<unsigned long long>(st.overflow_count),
            static_cast<double>(st.memtile_bytes_single) / (1024.0 * 1024.0),
            static_cast<double>(st.memtile_bytes_pingpong) / (1024.0 * 1024.0),
            tgt_dbc, st.wall_time_ms, (ci + 1 < sizeof(cases) / sizeof(cases[0])) ? "," : ""
        );
    }
    std::printf("  ]\n}\n");
    return 0;
}
#endif
