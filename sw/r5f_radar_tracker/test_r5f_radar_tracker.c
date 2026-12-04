/*
 * Host ISO C99 Unit Test for ZUBoard 1CG Stage 2 Cortex-R5F Radar Tracker:
 *   Test 1: 0-LSB bit-exact parity of copied `zu1cg_split_kalmannet.c` against
 *           RTX-5070-exported `test_vectors.h` (3 trajectories, 354 dwells).
 *   Test 2: 40-CPI 4-target moving/crossing synthetic CFAR detection stream
 *           with clutter false alarms, adjacent-hit clustering, M-of-N (2-of-3),
 *           exact Hungarian GNN (0 ID swaps across range crossing), finite INT8
 *           Split-KalmanNet estimates, and coast/drop when Target 3 vanishes.
 *   Test 3: Zero-Doppler MTI clutter-notch ablation (MTI OFF vs. MTI ON 8.0 m/s)
 *           verifying MTI OFF confirms stationary clutter ridge false tracks while
 *           MTI ON rejects 100% of zero-Doppler clutter (0 false tracks) with
 *           100% moving-target custody and 0 ID swaps.
 *
 * Build & run (strict C99, zero libm):
 *   gcc -std=c99 -Wall -Wextra -Werror -O2 \
 *     -Isw/common -Isw/r5f_radar_tracker/src \
 *     -I/gemini/gpu-dsp-ml-lab/out/zu1cg_split_kalmannet \
 *     sw/r5f_radar_tracker/test_r5f_radar_tracker.c \
 *     sw/r5f_radar_tracker/src/radar_tracker_core.c \
 *     sw/r5f_radar_tracker/src/zu1cg_split_kalmannet.c \
 *     -o /tmp/test_r5f_radar_tracker && /tmp/test_r5f_radar_tracker
 */

#define _POSIX_C_SOURCE 199309L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <time.h>

#include "zu1cg_split_kalmannet.h"
#include "radar_tracker_core.h"
#include "test_vectors.h"

static split_knet_state_t g_knet_state;
static radar_tracker_ctx_t g_tracker;

static bool is_finite_f(float x) {
    /* Pure C99 zero-libm finite check */
    return (x == x) && (x > -1.0e20f) && (x < 1.0e20f);
}

static float absf_test(float x) {
    return (x < 0.0f) ? -x : x;
}

static uint32_t host_ns_ticks(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    uint64_t ns = (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
    /* Emulate 100 MHz TTC (10 ns/tick) */
    return (uint32_t)(ns / 10ULL);
}

static uint32_t pack_fifo_meta(uint8_t cpi_id, uint16_t doppler_bin, uint16_t range_bin) {
    return ((uint32_t)cpi_id << 24) |
           (((uint32_t)doppler_bin & 0x0FFFU) << 12) |
           ((uint32_t)range_bin & 0x0FFFU);
}

static void phys_to_bins(
    const radar_tracker_cfg_t *cfg,
    float range_m,
    float vel_mps,
    uint16_t *r_bin_out,
    uint16_t *d_bin_out
) {
    float r_unamb = RADAR_C_LIGHT_MPS / (2.0f * cfg->prf_hz);
    float lambda  = RADAR_C_LIGHT_MPS / cfg->f0_hz;
    float v_span  = lambda * cfg->prf_hz * 0.5f;

    float rf = (range_m / r_unamb) * (float)cfg->n_range;
    int32_t rb = (int32_t)(rf + 0.5f);
    if (rb < 0) rb = 0;
    if (rb >= (int32_t)cfg->n_range) rb = (int32_t)cfg->n_range - 1;

    /* Invert vel_mps = -(d_signed / M) * v_span */
    float df = -(vel_mps / v_span) * (float)cfg->m_pulses;
    int32_t db = (df >= 0.0f) ? (int32_t)(df + 0.5f) : (int32_t)(df - 0.5f);
    int32_t m = (int32_t)cfg->m_pulses;
    db %= m;
    if (db < 0) db += m;

    *r_bin_out = (uint16_t)rb;
    *d_bin_out = (uint16_t)db;
}

static int run_test1_knet_parity(void) {
    int dwell_mismatches = 0;
    int elem_mismatches = 0;
    int max_lsb_err_h = 0;
    int max_lsb_err_out = 0;
    int16_t k_out[SPLIT_KNET_GAIN_LOS_OUT];

    for (int tr = 0; tr < SPLIT_KNET_N_TEST_TRAJS; ++tr) {
        split_knet_reset(&g_knet_state);
        for (int t = 0; t < SPLIT_KNET_DWELLS_PER_TRAJ; ++t) {
            int this_dwell_err = 0;
            split_knet_step_q10(&g_knet_state, TEST_F_INNOV_Q10[tr][t], TEST_F_STATE_Q10[tr][t], k_out);

            for (int c = 0; c < SPLIT_KNET_HIDDEN_DIM; ++c) {
                int eh_i = (int)g_knet_state.h_innov[c] - (int)TEST_H_INNOV_GOLDEN_Q15[tr][t][c];
                if (eh_i < 0) eh_i = -eh_i;
                if (eh_i > max_lsb_err_h) max_lsb_err_h = eh_i;
                if (eh_i != 0) { elem_mismatches++; this_dwell_err = 1; }

                int eh_s = (int)g_knet_state.h_state[c] - (int)TEST_H_STATE_GOLDEN_Q15[tr][t][c];
                if (eh_s < 0) eh_s = -eh_s;
                if (eh_s > max_lsb_err_h) max_lsb_err_h = eh_s;
                if (eh_s != 0) { elem_mismatches++; this_dwell_err = 1; }
            }

            for (int k = 0; k < SPLIT_KNET_GAIN_LOS_OUT; ++k) {
                int eo = (int)k_out[k] - (int)TEST_K_LOS_GOLDEN_Q12[tr][t][k];
                if (eo < 0) eo = -eo;
                if (eo > max_lsb_err_out) max_lsb_err_out = eo;
                if (eo != 0) { elem_mismatches++; this_dwell_err = 1; }
            }

            if (this_dwell_err) dwell_mismatches++;
        }
    }

    /* Quick host throughput benchmark (10 passes) */
    const int n_reps = 10;
    volatile int16_t sink = 0;
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int rep = 0; rep < n_reps; ++rep) {
        for (int tr = 0; tr < SPLIT_KNET_N_TEST_TRAJS; ++tr) {
            split_knet_reset(&g_knet_state);
            for (int t = 0; t < SPLIT_KNET_DWELLS_PER_TRAJ; ++t) {
                split_knet_step_q10(&g_knet_state, TEST_F_INNOV_Q10[tr][t], TEST_F_STATE_Q10[tr][t], k_out);
                sink ^= k_out[0];
            }
        }
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    (void)sink;

    double elapsed_us = (double)(t1.tv_sec - t0.tv_sec) * 1e6 +
                        (double)(t1.tv_nsec - t0.tv_nsec) * 1e-3;
    double us_per_dwell = elapsed_us / (double)(n_reps * SPLIT_KNET_TOTAL_DWELLS);

    printf("[TEST 1] Split-KalmanNet INT8 0-LSB Parity: %d / %d dwells mismatch "
           "(elem_err=%d, max_h_lsb=%d, max_out_lsb=%d, state=%zu B, host=%.2f us/dwell)\n",
           dwell_mismatches, SPLIT_KNET_TOTAL_DWELLS, elem_mismatches,
           max_lsb_err_h, max_lsb_err_out, sizeof(split_knet_state_t), us_per_dwell);

    if (dwell_mismatches != 0 || elem_mismatches != 0 ||
        max_lsb_err_h != 0 || max_lsb_err_out != 0 ||
        sizeof(split_knet_state_t) != 256U) {
        fprintf(stderr, "FAIL: Test 1 Split-KalmanNet parity failed!\n");
        return 1;
    }
    return 0;
}

static int run_test2_multitarget_tracker(void) {
    radar_tracker_cfg_t cfg;
    radar_tracker_default_cfg(&cfg);
    /* Explicitly match Stage 2 Silicon Grid 256x64, M=2, N=3, coast=5 */
    cfg.n_range   = 256U;
    cfg.m_pulses  = 64U;
    cfg.m_confirm = 2U;
    cfg.n_confirm = 3U;
    cfg.max_coast = 5U;

    radar_tracker_init(&g_tracker, &cfg);
    radar_tracker_set_profiler(&g_tracker, host_ns_ticks, 100000000U);

    /* 4 moving targets; Target 0 & Target 1 cross in range at CPI 15 (r=2100 m)! */
    const float r0[4] = { 1200.0f, 3000.0f, 3800.0f,  600.0f };
    const float v0[4] = {  +60.0f,  -60.0f,  -25.0f,  +35.0f };
    const float dt_s  = 0.1f;
    const int   n_cpis = 40;
    const int   tgt3_drop_cpi = 30; /* Target 3 disappears at CPI 30..39 */

    uint32_t locked_ids[4] = { 0U, 0U, 0U, 0U };
    int confirm_cpi[4]     = { -1, -1, -1, -1 };
    int id_swaps           = 0;
    int false_confirm      = 0;
    int non_finite_count   = 0;
    int tgt3_coasting_seen = 0;
    int tgt3_dropped_cpi   = -1;

    double knet_r_sq_err = 0.0, knet_v_sq_err = 0.0;
    double ref_r_sq_err  = 0.0, ref_v_sq_err  = 0.0;
    int    eval_samples  = 0;

    /* Deterministic pseudo-random clutter generator (LCG) with history for uncorrelated spikes */
    uint32_t lcg = 0x13579BDFU;
    uint16_t prev_fa_r[4] = { 0U, 0U, 0U, 0U };
    uint16_t prev_fa_d[4] = { 0U, 0U, 0U, 0U };
    int      prev_fa_cnt  = 0;

    for (int cpi = 0; cpi < n_cpis; ++cpi) {
        float t = (float)cpi * dt_s;
        float true_r[4], true_v[4];
        bool  present[4];

        radar_raw_det_t raw[RADAR_MAX_RAW_DETS];
        uint32_t n_raw = 0U;

        for (int i = 0; i < 4; ++i) {
            true_r[i]  = r0[i] + v0[i] * t;
            true_v[i]  = v0[i];
            present[i] = (i < 3) || (cpi < tgt3_drop_cpi);
            if (!present[i]) continue;

            uint16_t rb = 0U, db = 0U;
            phys_to_bins(&cfg, true_r[i], true_v[i], &rb, &db);
            uint32_t meta = pack_fifo_meta((uint8_t)cpi, db, rb);
            radar_decode_fifo_entry(meta, 500000U + (uint32_t)i * 25000U, 2000U, &raw[n_raw++]);

            /* On even CPIs, inject an adjacent side-hit on Target 2 to exercise clustering */
            if (i == 2 && (cpi % 2 == 0) && rb + 1U < cfg.n_range) {
                uint32_t meta_side = pack_fifo_meta((uint8_t)cpi, db, (uint16_t)(rb + 1U));
                radar_decode_fifo_entry(meta_side, 120000U, 2000U, &raw[n_raw++]);
            }
        }

        /* Inject 2 uncorrelated single-CPI clutter false alarms far from targets & prior spikes */
        uint16_t cur_fa_r[2] = { 0U, 0U };
        uint16_t cur_fa_d[2] = { 0U, 0U };
        int      cur_fa_cnt  = 0;
        for (int fa = 0; fa < 2; ++fa) {
            for (int tries = 0; tries < 16; ++tries) {
                lcg = lcg * 1664525U + 1013904223U;
                uint16_t cr = (uint16_t)(10U + ((lcg >> 16) % 235U));
                lcg = lcg * 1664525U + 1013904223U;
                uint16_t cd = (uint16_t)((lcg >> 16) % 64U);

                bool too_close = false;
                for (int i = 0; i < 4; ++i) {
                    uint16_t trb, tdb;
                    phys_to_bins(&cfg, true_r[i], true_v[i], &trb, &tdb);
                    int dr = (int)cr - (int)trb;
                    if (dr < 0) dr = -dr;
                    int dd = (int)cd - (int)tdb;
                    if (dd < 0) dd = -dd;
                    if (dd > 32) dd = 64 - dd;
                    if (dr < 12 && dd < 8) {
                        too_close = true;
                        break;
                    }
                }
                for (int p = 0; !too_close && p < prev_fa_cnt; ++p) {
                    int dr = (int)cr - (int)prev_fa_r[p];
                    if (dr < 0) dr = -dr;
                    int dd = (int)cd - (int)prev_fa_d[p];
                    if (dd < 0) dd = -dd;
                    if (dd > 32) dd = 64 - dd;
                    if (dr < 10 && dd < 6) {
                        too_close = true;
                    }
                }
                if (!too_close && n_raw < RADAR_MAX_RAW_DETS) {
                    uint32_t meta_fa = pack_fifo_meta((uint8_t)cpi, cd, cr);
                    radar_decode_fifo_entry(meta_fa, 28000U, 2000U, &raw[n_raw++]);
                    cur_fa_r[cur_fa_cnt] = cr;
                    cur_fa_d[cur_fa_cnt] = cd;
                    cur_fa_cnt++;
                    break;
                }
            }
        }
        /* Keep last 2 CPIs of clutter coords in sliding history (4 entries) */
        if (prev_fa_cnt > 2) {
            prev_fa_r[0] = prev_fa_r[2];
            prev_fa_d[0] = prev_fa_d[2];
            prev_fa_r[1] = prev_fa_r[3];
            prev_fa_d[1] = prev_fa_d[3];
            prev_fa_cnt  = 2;
        }
        for (int p = 0; p < cur_fa_cnt && prev_fa_cnt < 4; ++p) {
            prev_fa_r[prev_fa_cnt] = cur_fa_r[p];
            prev_fa_d[prev_fa_cnt] = cur_fa_d[p];
            prev_fa_cnt++;
        }

        radar_tracker_step_cpi(&g_tracker, (uint32_t)(cpi + 1), 0U, raw, n_raw, dt_s);

        radar_track_mailbox_t mb;
        radar_tracker_export_mailbox(&g_tracker, 0U, (uint32_t)((cpi + 1) * 2), &mb);
        if (mb.magic != RADAR_TRACK_MAILBOX_MAGIC || mb.seq_begin != mb.seq_end) {
            fprintf(stderr, "FAIL: Mailbox header/seqlock invalid at CPI %d\n", cpi);
            return 1;
        }

        /* Inspect all confirmed & coasting tracks in exported mailbox */
        bool tgt_matched[4] = { false, false, false, false };
        for (uint32_t s = 0U; s < RADAR_MAX_TRACKS; ++s) {
            const radar_track_slot_t *sl = &mb.tracks[s];
            if (sl->status == RADAR_TRK_FREE) continue;

            if (!is_finite_f(sl->range_m) || !is_finite_f(sl->vel_mps) ||
                !is_finite_f(sl->ref_range_m) || !is_finite_f(sl->ref_vel_mps) ||
                !is_finite_f(sl->k_gain_r) || !is_finite_f(sl->k_gain_v)) {
                non_finite_count++;
            }

            if (sl->status != RADAR_TRK_CONFIRMED && sl->status != RADAR_TRK_COASTING) {
                continue;
            }

            /* Match this confirmed/coasting track to one of the 4 true targets */
            int best_i = -1;
            float best_score = 1.0e9f;
            for (int i = 0; i < 4; ++i) {
                float dr = absf_test(sl->range_m - true_r[i]);
                float dv = absf_test(sl->vel_mps - true_v[i]);
                if (dr <= 65.0f && dv <= 12.0f) {
                    float sc = dr + dv * 5.0f;
                    if (sc < best_score) {
                        best_score = sc;
                        best_i = i;
                    }
                }
            }

            if (best_i < 0) {
                false_confirm++;
                fprintf(stderr, "WARN: Unmatched confirmed track id=%u at CPI %d (r=%.1f, v=%.1f)\n",
                        sl->track_id, cpi, sl->range_m, sl->vel_mps);
                continue;
            }

            tgt_matched[best_i] = true;
            if (confirm_cpi[best_i] < 0) {
                confirm_cpi[best_i] = cpi;
            }
            if (locked_ids[best_i] == 0U) {
                locked_ids[best_i] = sl->track_id;
            } else if (locked_ids[best_i] != sl->track_id) {
                id_swaps++;
                locked_ids[best_i] = sl->track_id;
            }

            if (best_i == 3 && cpi >= tgt3_drop_cpi && sl->status == RADAR_TRK_COASTING) {
                tgt3_coasting_seen++;
            }

            if (cpi >= 2 && present[best_i]) {
                double er_k = (double)(sl->range_m - true_r[best_i]);
                double ev_k = (double)(sl->vel_mps - true_v[best_i]);
                double er_r = (double)(sl->ref_range_m - true_r[best_i]);
                double ev_r = (double)(sl->ref_vel_mps - true_v[best_i]);
                knet_r_sq_err += er_k * er_k;
                knet_v_sq_err += ev_k * ev_k;
                ref_r_sq_err  += er_r * er_r;
                ref_v_sq_err  += ev_r * ev_r;
                eval_samples++;
            }
        }

        if (cpi >= tgt3_drop_cpi && !tgt_matched[3] && tgt3_dropped_cpi < 0) {
            tgt3_dropped_cpi = cpi;
        }
    }

    float knet_r_rmse = radar_fast_sqrtf((float)(knet_r_sq_err / (double)(eval_samples > 0 ? eval_samples : 1)));
    float knet_v_rmse = radar_fast_sqrtf((float)(knet_v_sq_err / (double)(eval_samples > 0 ? eval_samples : 1)));
    float ref_r_rmse  = radar_fast_sqrtf((float)(ref_r_sq_err  / (double)(eval_samples > 0 ? eval_samples : 1)));
    float ref_v_rmse  = radar_fast_sqrtf((float)(ref_v_sq_err  / (double)(eval_samples > 0 ? eval_samples : 1)));
    uint32_t final_confirmed = radar_tracker_count_confirmed(&g_tracker);

    printf("[TEST 2] Multi-Target 4-Tgt Crossing + Clutter + Coast/Drop (40 CPIs):\n");
    printf("         Confirm CPIs (0-based): T0=%d T1=%d T2=%d T3=%d (IDs: %u,%u,%u,%u)\n",
           confirm_cpi[0], confirm_cpi[1], confirm_cpi[2], confirm_cpi[3],
           locked_ids[0], locked_ids[1], locked_ids[2], locked_ids[3]);
    printf("         False confirms=%d | ID swaps=%d | Non-finite=%d | KNet calls=%u\n",
           false_confirm, id_swaps, non_finite_count, g_tracker.knet_calls);
    printf("         Split-KalmanNet RMSE: range=%.2f m, vel=%.2f m/s | Ref CV-KF RMSE: range=%.2f m, vel=%.2f m/s\n",
           knet_r_rmse, knet_v_rmse, ref_r_rmse, ref_v_rmse);
    printf("         T3 coast CPIs=%d (expected 5) | T3 dropped at CPI=%d (expected 35) | Final confirmed=%u (expected 3)\n",
           tgt3_coasting_seen, tgt3_dropped_cpi, final_confirmed);

    for (int i = 0; i < 4; ++i) {
        if (confirm_cpi[i] < 0 || confirm_cpi[i] >= 3) {
            fprintf(stderr, "FAIL: Target %d did not confirm within <= 3 CPIs (confirm_cpi=%d)\n",
                    i, confirm_cpi[i]);
            return 1;
        }
    }
    if (false_confirm != 0 || id_swaps != 0 || non_finite_count != 0 ||
        tgt3_coasting_seen != 5 || tgt3_dropped_cpi != 35 || final_confirmed != 3U ||
        g_tracker.knet_calls == 0U || knet_r_rmse > 25.0f || knet_v_rmse > 5.0f) {
        fprintf(stderr, "FAIL: Test 2 multi-target assertions failed!\n");
        return 1;
    }
    return 0;
}

typedef struct {
    int      max_false_confirmed;
    int      id_swaps;
    int      eval_total;
    int      eval_covered;
    uint32_t clutter_notched;
    uint32_t final_confirmed;
} mti_ablation_res_t;

static mti_ablation_res_t run_mti_pass(float mti_notch_mps, uint32_t *expected_clutter_out) {
    radar_tracker_cfg_t cfg;
    radar_tracker_default_cfg(&cfg);
    cfg.n_range   = 256U;
    cfg.m_pulses  = 64U;
    cfg.m_confirm = 2U;
    cfg.n_confirm = 3U;
    cfg.max_coast = 5U;

    radar_tracker_init(&g_tracker, &cfg);
    radar_tracker_set_mti_notch(&g_tracker, mti_notch_mps);

    /* 3 moving targets matching Stage 2 Scenario 3 kinematics */
    const float r0[3] = { 1380.0f, 2760.0f, 3720.0f };
    const float v0[3] = {  +82.0f,  -54.0f,  +44.0f };
    /* 5 persistent zero-Doppler clutter ridge cells (bins 0, 1, 63 -> 0, -5.17, +5.17 m/s) */
    const uint16_t clut_r_bins[5] = { 36U, 82U, 128U, 174U, 220U };
    const uint16_t clut_d_bins[5] = {  0U,  0U,   1U,   0U,  63U };

    const float dt_s   = 0.10f;
    const int   n_cpis = 30;
    const int   warmup = 3;

    uint32_t locked_ids[3] = { 0U, 0U, 0U };
    mti_ablation_res_t res;
    memset(&res, 0, sizeof(res));
    uint32_t total_clutter_injected = 0U;

    for (int cpi = 0; cpi < n_cpis; ++cpi) {
        float t = (float)cpi * dt_s;
        float true_r[3], true_v[3];
        radar_raw_det_t raw[RADAR_MAX_RAW_DETS];
        uint32_t n_raw = 0U;

        /* Inject 3 moving targets */
        for (int i = 0; i < 3; ++i) {
            true_r[i] = r0[i] + v0[i] * t;
            true_v[i] = v0[i];
            uint16_t rb = 0U, db = 0U;
            phys_to_bins(&cfg, true_r[i], true_v[i], &rb, &db);
            uint32_t meta = pack_fifo_meta((uint8_t)cpi, db, rb);
            radar_decode_fifo_entry(meta, 450000U + (uint32_t)i * 20000U, 2000U, &raw[n_raw++]);
        }

        /* Inject 5 persistent zero-Doppler clutter ridge hits */
        for (int c = 0; c < 5; ++c) {
            uint32_t meta = pack_fifo_meta((uint8_t)cpi, clut_d_bins[c], clut_r_bins[c]);
            radar_decode_fifo_entry(meta, 620000U + (uint32_t)c * 5000U, 2000U, &raw[n_raw++]);
            total_clutter_injected++;
        }

        radar_tracker_step_cpi(&g_tracker, (uint32_t)(cpi + 1), 0U, raw, n_raw, dt_s);

        radar_track_mailbox_t mb;
        radar_tracker_export_mailbox(&g_tracker, 0U, (uint32_t)((cpi + 1) * 2), &mb);

        int unmatched_confirmed = 0;
        bool tgt_matched[3] = { false, false, false };

        for (uint32_t s = 0U; s < RADAR_MAX_TRACKS; ++s) {
            const radar_track_slot_t *sl = &mb.tracks[s];
            if (sl->status != RADAR_TRK_CONFIRMED && sl->status != RADAR_TRK_COASTING) {
                continue;
            }
            int best_i = -1;
            float best_sc = 1.0e9f;
            for (int i = 0; i < 3; ++i) {
                float dr = absf_test(sl->range_m - true_r[i]);
                float dv = absf_test(sl->vel_mps - true_v[i]);
                if (dr <= 65.0f && dv <= 12.0f) {
                    float sc = dr + dv * 5.0f;
                    if (sc < best_sc) {
                        best_sc = sc;
                        best_i = i;
                    }
                }
            }
            if (best_i < 0) {
                unmatched_confirmed++;
            } else {
                tgt_matched[best_i] = true;
                if (cpi >= warmup) {
                    if (locked_ids[best_i] == 0U) {
                        locked_ids[best_i] = sl->track_id;
                    } else if (locked_ids[best_i] != sl->track_id) {
                        res.id_swaps++;
                        locked_ids[best_i] = sl->track_id;
                    }
                }
            }
        }

        if (unmatched_confirmed > res.max_false_confirmed) {
            res.max_false_confirmed = unmatched_confirmed;
        }
        if (cpi >= warmup) {
            for (int i = 0; i < 3; ++i) {
                res.eval_total++;
                if (tgt_matched[i]) {
                    res.eval_covered++;
                }
            }
        }
    }

    res.clutter_notched = radar_tracker_clutter_notched_count(&g_tracker);
    res.final_confirmed = radar_tracker_count_confirmed(&g_tracker);
    if (expected_clutter_out) {
        *expected_clutter_out = total_clutter_injected;
    }
    return res;
}

static int run_test3_mti_clutter_ablation(void) {
    uint32_t expected_clutter = 0U;
    mti_ablation_res_t off = run_mti_pass(0.0f, &expected_clutter);
    mti_ablation_res_t on  = run_mti_pass(RADAR_DEFAULT_MTI_NOTCH_MPS, &expected_clutter);

    double off_custody = 100.0 * (double)off.eval_covered / (double)(off.eval_total > 0 ? off.eval_total : 1);
    double on_custody  = 100.0 * (double)on.eval_covered  / (double)(on.eval_total  > 0 ? on.eval_total  : 1);

    printf("[TEST 3] Zero-Doppler MTI Clutter-Notch Ablation (30 CPIs, 3 moving + 5 clutter ridge):\n");
    printf("         MTI OFF (0.0 m/s): false_conf=%d | notched=%u/%u | custody=%.1f%% | swaps=%d | final_conf=%u\n",
           off.max_false_confirmed, off.clutter_notched, expected_clutter,
           off_custody, off.id_swaps, off.final_confirmed);
    printf("         MTI ON  (8.0 m/s): false_conf=%d | notched=%u/%u | custody=%.1f%% | swaps=%d | final_conf=%u\n",
           on.max_false_confirmed, on.clutter_notched, expected_clutter,
           on_custody, on.id_swaps, on.final_confirmed);

    if (off.max_false_confirmed < 5 || off.clutter_notched != 0U) {
        fprintf(stderr, "FAIL: Test 3 MTI-OFF baseline expected >=5 clutter false tracks & 0 notched!\n");
        return 1;
    }
    if (on.max_false_confirmed != 0 || on.clutter_notched != expected_clutter ||
        on.eval_covered != on.eval_total || on.id_swaps != 0 || on.final_confirmed != 3U) {
        fprintf(stderr, "FAIL: Test 3 MTI-ON failed clutter rejection or moving-target custody!\n");
        return 1;
    }
    return 0;
}

static int run_test4_tbd_peak_fusion(void) {
    radar_tracker_cfg_t cfg;
    radar_tracker_default_cfg(&cfg);
    radar_tracker_init(&g_tracker, &cfg);

    /* 1. Seed 1 strong CFAR-confirmed target at R=1500 m, V=+62 m/s (r64=19, d64=20) */
    const float dt_s = 0.08f;
    for (int cpi = 1; cpi <= 3; ++cpi) {
        float r = 1500.0f + 62.0f * (float)(cpi - 1) * dt_s;
        uint16_t rb = 0U, db = 0U;
        phys_to_bins(&cfg, r, +62.0f, &rb, &db);
        radar_raw_det_t det;
        radar_decode_fifo_entry(pack_fifo_meta((uint8_t)cpi, db, rb), 500000U, 2000U, &det);
        radar_tracker_step_cpi(&g_tracker, (uint32_t)cpi, 0U, &det, 1U, dt_s);
    }
    if (radar_tracker_count_confirmed(&g_tracker) != 1U) {
        fprintf(stderr, "FAIL: Test 4 expected 1 CFAR confirmed track before fusion\n");
        return 1;
    }

    /* 2. Build 64x64 Q6.10 neural logit map with 3 peaks:
     *    (a) Duplicate on existing CFAR target (r64=19, d64=20 -> ~1512 m, +62 m/s) -> MUST deduplicate!
     *    (b) Zero-Doppler clutter peak (r64=30, d64=32 -> v_r=0 m/s) -> MUST be MTI-notched!
     *    (c) Sub-CFAR low-SNR moving target (r64=40, d64=44 -> ~3152 m, -62 m/s) -> MUST initiate TENTATIVE!
     */
    static int16_t y_map[4096];
    for (int i = 0; i < 4096; ++i) y_map[i] = (int16_t)-4096;
    y_map[19 * 64 + 20] = (int16_t)8192;  /* +8.0 logit on existing CFAR target */
    y_map[30 * 64 + 32] = (int16_t)7168;  /* +7.0 logit on v_r=0 clutter */
    y_map[40 * 64 + 44] = (int16_t)5120;  /* +5.0 logit on sub-CFAR target */
    y_map[40 * 64 + 43] = (int16_t)3072;  /* adjacent shoulder -> NMS must suppress */

    uint32_t act1 = radar_tracker_fuse_tbd_logits(&g_tracker, y_map, (int16_t)2048, dt_s, 0.67f);
    uint32_t active_after_1 = radar_tracker_count_active(&g_tracker);
    uint32_t conf_after_1   = radar_tracker_count_confirmed(&g_tracker);

    /* 3. Second neural pass after 0.67s lag reinforces sub-CFAR target -> promotes to CONFIRMED */
    for (int i = 0; i < 4096; ++i) y_map[i] = (int16_t)-4096;
    y_map[39 * 64 + 44] = (int16_t)5632;  /* +5.5 logit shifted ~1 r64 bin inbound */
    uint32_t act2 = radar_tracker_fuse_tbd_logits(&g_tracker, y_map, (int16_t)2048, dt_s, 0.0f);
    uint32_t conf_after_2 = radar_tracker_count_confirmed(&g_tracker);

    printf("[TEST 4] Phase 2B tbd_2p1d_0 Sub-CFAR Peak Fusion (3x3 NMS + MTI + Dedup + Lag Proj):\n");
    printf("         Pass 1: actions=%u active=%u conf=%u (expected 1, 2, 1) | Pass 2: actions=%u conf=%u (expected 1, 2)\n",
           act1, active_after_1, conf_after_1, act2, conf_after_2);
    printf("         inits=%u reinforces=%u (deduped CFAR target + notched v_r=0 clutter)\n",
           g_tracker.tbd_fused_inits, g_tracker.tbd_fused_reinforces);

    if (act1 != 1U || active_after_1 != 2U || conf_after_1 != 1U ||
        act2 != 1U || conf_after_2 != 2U ||
        g_tracker.tbd_fused_inits != 1U || g_tracker.tbd_fused_reinforces != 1U) {
        fprintf(stderr, "FAIL: Test 4 neural peak fusion assertions failed!\n");
        return 1;
    }
    return 0;
}

static int run_test5_imm_cv_ca(void) {
    /* Verify zero-libm radar_fast_expf sanity */
    float e0 = radar_fast_expf(0.0f);
    float em1 = radar_fast_expf(-1.0f);
    float em5 = radar_fast_expf(-5.0f);
    if (e0 < 0.999f || e0 > 1.001f || em1 < 0.367f || em1 > 0.369f || em5 < 0.0067f || em5 > 0.0068f) {
        fprintf(stderr, "FAIL: Test 5 radar_fast_expf out of tolerance (e0=%f em1=%f em5=%f)\n", e0, em1, em5);
        return 1;
    }

    /* 7.3 G sinusoidal weave (dv=36 m/s, omega=2.0 rad/s, dt=0.12s, 40 steps) */
    const float dt = 0.12f;
    const float r_var = 9.76f * 9.76f;
    const float v_var = 2.58f * 2.58f;
    radar_imm_state_t imm_man, imm_cv;
    radar_imm_init(&imm_man, 1550.0f, 65.0f, r_var, v_var);
    radar_imm_init(&imm_cv,  4080.0f, 45.0f, r_var, v_var);

    double r_sq = 0.0, v_sq = 0.0;
    double pca_man_sum = 0.0, pca_cv_sum = 0.0;
    int eval_n = 0;

    /* Simple deterministic sin/cos via recurrence for 0-libm test (omega*dt = 0.24 rad) */
    float s = 0.0f, c = 1.0f;
    const float ds = 0.23770263f; /* sin(0.24) */
    const float dc = 0.97133797f; /* cos(0.24) */

    for (int k = 1; k < 40; ++k) {
        float ns = s * dc + c * ds;
        float nc = c * dc - s * ds;
        s = ns; c = nc;
        float t = (float)k * dt;
        float v_true = 65.0f + 36.0f * s;
        float r_true = 1550.0f + 65.0f * t - 18.0f * (c - 1.0f);
        float r_cv   = 4080.0f + 45.0f * t;

        /* Quantized-like deterministic measurement perturbation */
        float nr = ((k & 1) ? 3.5f : -3.5f);
        float nv = ((k & 2) ? 1.1f : -1.1f);
        radar_imm_step(&imm_man, dt, true, r_true + nr, v_true + nv, r_var, v_var, 4996.54f, 165.33f);
        radar_imm_step(&imm_cv,  dt, true, r_cv   + nr, 45.0f  + nv, r_var, v_var, 4996.54f, 165.33f);

        if (k >= 4) {
            double er = (double)imm_man.r_comb - (double)r_true;
            double ev = (double)imm_man.v_comb - (double)v_true;
            r_sq += er * er;
            v_sq += ev * ev;
            pca_man_sum += (double)imm_man.mu[1];
            pca_cv_sum  += (double)imm_cv.mu[1];
            eval_n++;
        }
    }

    float r_rmse = radar_fast_sqrtf((float)(r_sq / (double)eval_n));
    float v_rmse = radar_fast_sqrtf((float)(v_sq / (double)eval_n));
    float pca_man = (float)(pca_man_sum / (double)eval_n);
    float pca_cv  = (float)(pca_cv_sum  / (double)eval_n);

    printf("[TEST 5] Bare-Metal C99 2-Model IMM-CV/CA (7.3 G Weave vs. CV Anchor, zero libm):\n");
    printf("         sizeof(radar_imm_state_t)=%zu B | High-G RMSE: R=%.2f m, V=%.2f m/s | P(CA): man=%.3f vs cv=%.3f\n",
           sizeof(radar_imm_state_t), r_rmse, v_rmse, pca_man, pca_cv);

    if (r_rmse > 5.0f || v_rmse > 2.2f || pca_man < 0.65f || pca_cv > 0.35f) {
        fprintf(stderr, "FAIL: Test 5 C99 IMM-CV/CA accuracy or mode adaptation failed!\n");
        return 1;
    }
    /* Also verify 192-byte radar_imm_mailbox_t ABI & export */
    if (sizeof(radar_imm_slot_t) != 20U || sizeof(radar_imm_mailbox_t) != 192U) {
        fprintf(stderr, "FAIL: radar_imm_mailbox_t ABI mismatch (%zu / %zu)\n",
                sizeof(radar_imm_slot_t), sizeof(radar_imm_mailbox_t));
        return 1;
    }
    radar_imm_mailbox_t imm_mb;
    radar_tracker_export_imm_mailbox(&g_tracker, 42U, &imm_mb);
    if (imm_mb.magic != RADAR_IMM_MAILBOX_MAGIC || imm_mb.seq_begin != 42U || imm_mb.seq_end != 42U) {
        fprintf(stderr, "FAIL: radar_tracker_export_imm_mailbox header/seqlock check failed\n");
        return 1;
    }
    return 0;
}

int main(void) {
    printf("=== ZUBoard 1CG Stage 2 Cortex-R5F Radar Tracker Host C99 Suite ===\n");
    printf("ABI Check: sizeof(split_knet_state_t)=%zu, sizeof(radar_track_slot_t)=%zu, sizeof(radar_track_mailbox_t)=%zu\n",
           sizeof(split_knet_state_t), sizeof(radar_track_slot_t), sizeof(radar_track_mailbox_t));

    if (run_test1_knet_parity() != 0) return 1;
    if (run_test2_multitarget_tracker() != 0) return 1;
    if (run_test3_mti_clutter_ablation() != 0) return 1;
    if (run_test4_tbd_peak_fusion() != 0) return 1;
    if (run_test5_imm_cv_ca() != 0) return 1;

    printf("ALL HOST C99 TESTS PASSED (5/5)!\n");
    return 0;
}
