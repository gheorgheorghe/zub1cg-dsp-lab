/*
 * Fast C99 bit-exact kernel for model/radar_dsp_fixed.py.
 * Matches rtl/radar_rf/sv_radar_echo_gen.sv bit-for-bit (0-LSB).
 */
#include <stdint.h>
#include <stdlib.h>

static inline uint32_t xorshift32_step(uint32_t x) {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return x;
}

static inline int32_t sign_ext_12(uint32_t val) {
    uint32_t v = val & 0xFFFu;
    return (v & 0x800u) ? (int32_t)(v - 0x1000u) : (int32_t)v;
}

static inline int16_t sat_i16(int64_t x) {
    if (x > 32767) return 32767;
    if (x < -32768) return -32768;
    return (int16_t)x;
}

/*
 * Standalone 4-lane xorshift32 CLT complex AWGN generator.
 * Advances rng[0..3] by `total` steps; if noise_amp > 0, writes scaled int64
 * noise samples into out_i / out_q (caller may pass NULL when noise_amp == 0).
 */
void xorshift32_clt_noise_c(
    uint32_t rng[4],
    int64_t total,
    int32_t noise_amp,
    int32_t noise_shift,
    int64_t *out_i,
    int64_t *out_q
) {
    uint32_t r0 = rng[0];
    uint32_t r1 = rng[1];
    uint32_t r2 = rng[2];
    uint32_t r3 = rng[3];

    if (noise_amp > 0 && out_i != NULL && out_q != NULL) {
        const int64_t amp = (int64_t)(noise_amp & 0xFFFF);
        const int sh = noise_shift & 0xF;
        for (int64_t k = 0; k < total; ++k) {
            int64_t gi = (int64_t)sign_ext_12(r0)
                       + (int64_t)sign_ext_12(r1)
                       + (int64_t)sign_ext_12(r2)
                       + (int64_t)sign_ext_12(r3)
                       + 2;
            int64_t gq = (int64_t)sign_ext_12(r0 >> 12)
                       + (int64_t)sign_ext_12(r1 >> 12)
                       + (int64_t)sign_ext_12(r2 >> 12)
                       + (int64_t)sign_ext_12(r3 >> 12)
                       + 2;
            out_i[k] = ((gi * amp + 2048) >> 12) >> sh;
            out_q[k] = ((gq * amp + 2048) >> 12) >> sh;
            r0 = xorshift32_step(r0);
            r1 = xorshift32_step(r1);
            r2 = xorshift32_step(r2);
            r3 = xorshift32_step(r3);
        }
    } else {
        for (int64_t k = 0; k < total; ++k) {
            r0 = xorshift32_step(r0);
            r1 = xorshift32_step(r1);
            r2 = xorshift32_step(r2);
            r3 = xorshift32_step(r3);
        }
    }

    rng[0] = r0;
    rng[1] = r1;
    rng[2] = r2;
    rng[3] = r3;
}

/*
 * Fused bit-exact CPI echo + 4-lane CLT AWGN + stationary clutter + Q1.15 sat.
 * Zero intermediate (M, N) int64 allocations; 0-LSB identical to sv_radar_echo_gen.sv.
 */
int generate_echo_cpi_c(
    int32_t m_pulses,
    int32_t n_range,
    int32_t n_active_tgts,
    const uint32_t *base_p,
    const uint32_t *phase_r,
    const uint32_t *phase_d,
    const int32_t *amp_q15,
    const int32_t *cos_qw,
    uint32_t rng[4],
    int32_t noise_amp,
    int32_t noise_shift,
    uint32_t clut_seed,
    int32_t clutter_amp,
    int16_t *out_i,
    int16_t *out_q
) {
    if (m_pulses <= 0 || n_range <= 0 || n_active_tgts < 0 || n_active_tgts > 16) {
        return -1;
    }

    int64_t *clut_i = NULL;
    int64_t *clut_q = NULL;
    const int has_clut = (clutter_amp & 0xFFFF) > 0;
    if (has_clut) {
        clut_i = (int64_t *)malloc((size_t)n_range * sizeof(int64_t));
        clut_q = (int64_t *)malloc((size_t)n_range * sizeof(int64_t));
        if (!clut_i || !clut_q) {
            free(clut_i);
            free(clut_q);
            return -2;
        }
        uint32_t crng = clut_seed;
        const int64_t camp = (int64_t)(clutter_amp & 0xFFFF);
        for (int32_t k = 0; k < n_range; ++k) {
            int64_t ci = (int64_t)sign_ext_12(crng >> 4);
            int64_t cq = (int64_t)sign_ext_12(crng >> 16);
            clut_i[k] = (ci * camp + 1024) >> 11;
            clut_q[k] = (cq * camp + 1024) >> 11;
            crng = xorshift32_step(crng);
        }
    }

    uint32_t r0 = rng[0];
    uint32_t r1 = rng[1];
    uint32_t r2 = rng[2];
    uint32_t r3 = rng[3];
    const int64_t namp = (int64_t)(noise_amp & 0xFFFF);
    const int nsh = noise_shift & 0xF;
    const int has_noise = (namp > 0);

    uint32_t ph_cur[16];
    int64_t idx_k = 0;

    for (int32_t p = 0; p < m_pulses; ++p) {
        for (int32_t t = 0; t < n_active_tgts; ++t) {
            ph_cur[t] = base_p[t] + (uint32_t)p * phase_d[t];
        }
        for (int32_t n = 0; n < n_range; ++n) {
            int64_t ai = has_clut ? clut_i[n] : 0;
            int64_t aq = has_clut ? clut_q[n] : 0;

            for (int32_t t = 0; t < n_active_tgts; ++t) {
                uint32_t ph = ph_cur[t];
                ph_cur[t] = ph + phase_r[t];
                uint32_t ph12 = ph >> 20;
                uint32_t quad = (ph12 >> 10) & 3u;
                uint32_t idx = ph12 & 0x3FFu;

                int64_t c0 = (int64_t)cos_qw[idx];
                int64_t s0 = (idx == 0u) ? 0 : (int64_t)cos_qw[1024u - idx];
                int64_t cos_q, sin_q;
                switch (quad) {
                    case 0u: cos_q =  c0; sin_q =  s0; break;
                    case 1u: cos_q = -s0; sin_q =  c0; break;
                    case 2u: cos_q = -c0; sin_q = -s0; break;
                    default: cos_q =  s0; sin_q = -c0; break;
                }
                int64_t amp = (int64_t)(amp_q15[t] & 0xFFFF);
                ai += (cos_q * amp + 16384) >> 15;
                aq += (sin_q * amp + 16384) >> 15;
            }

            if (has_noise) {
                int64_t gi = (int64_t)sign_ext_12(r0)
                           + (int64_t)sign_ext_12(r1)
                           + (int64_t)sign_ext_12(r2)
                           + (int64_t)sign_ext_12(r3)
                           + 2;
                int64_t gq = (int64_t)sign_ext_12(r0 >> 12)
                           + (int64_t)sign_ext_12(r1 >> 12)
                           + (int64_t)sign_ext_12(r2 >> 12)
                           + (int64_t)sign_ext_12(r3 >> 12)
                           + 2;
                ai += ((gi * namp + 2048) >> 12) >> nsh;
                aq += ((gq * namp + 2048) >> 12) >> nsh;
            }

            r0 = xorshift32_step(r0);
            r1 = xorshift32_step(r1);
            r2 = xorshift32_step(r2);
            r3 = xorshift32_step(r3);

            out_i[idx_k] = sat_i16(ai);
            out_q[idx_k] = sat_i16(aq);
            idx_k++;
        }
    }

    rng[0] = r0;
    rng[1] = r1;
    rng[2] = r2;
    rng[3] = r3;

    free(clut_i);
    free(clut_q);
    return 0;
}
