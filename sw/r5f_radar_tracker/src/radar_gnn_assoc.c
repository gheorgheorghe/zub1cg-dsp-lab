/*
 * ZUBoard 1CG Stage 2 Radar — CFAR Peak Clustering & Exact Rectangular
 * Kuhn-Munkres (Hungarian) GNN Data Association (n <= 8, m <= 32, Zero Heap).
 */

#include "radar_tracker_internal.h"

#include <string.h>

/* ============================================================================
 * 3. Peak-Seeded Adjacent-Hit Clustering (Zero Heap)
 * ============================================================================ */

static inline int32_t circ_diff_i32(int32_t a, int32_t b, int32_t mod) {
    int32_t d = a - b;
    int32_t half = mod >> 1;
    if (d > half)  d -= mod;
    if (d < -half) d += mod;
    return d;
}

uint32_t radar_cluster_detections(
    const radar_tracker_cfg_t *cfg,
    const radar_raw_det_t *raw_dets,
    uint32_t n_raw,
    radar_meas_t *out_meas,
    uint32_t max_out
) {
    if (!cfg || !raw_dets || !out_meas || n_raw == 0U || max_out == 0U) {
        return 0U;
    }
    if (n_raw > RADAR_MAX_RAW_DETS) {
        n_raw = RADAR_MAX_RAW_DETS;
    }

    uint8_t used[RADAR_MAX_RAW_DETS];
    memset(used, 0, n_raw);

    int32_t n_range  = (cfg->n_range  > 0U) ? (int32_t)cfg->n_range  : (int32_t)RADAR_DEFAULT_N_RANGE;
    int32_t m_pulses = (cfg->m_pulses > 0U) ? (int32_t)cfg->m_pulses : (int32_t)RADAR_DEFAULT_M_PULSES;
    int32_t radius   = (int32_t)cfg->cluster_radius;

    uint32_t n_out = 0U;
    while (n_out < max_out) {
        /* Pick strongest remaining unclustered raw hit as cluster peak */
        int32_t seed = -1;
        uint32_t best_pow = 0U;
        for (uint32_t i = 0U; i < n_raw; ++i) {
            if (!used[i]) {
                if (seed < 0 || raw_dets[i].cut_power > best_pow) {
                    seed = (int32_t)i;
                    best_pow = raw_dets[i].cut_power;
                }
            }
        }
        if (seed < 0) {
            break;
        }

        used[seed] = 1U;
        int32_t r0 = (int32_t)(raw_dets[seed].range_bin % (uint16_t)n_range);
        int32_t d0 = (int32_t)(raw_dets[seed].doppler_bin % (uint16_t)m_pulses);

        float w_sum  = (raw_dets[seed].cut_power > 0U) ? (float)raw_dets[seed].cut_power : 1.0f;
        float dr_sum = 0.0f;
        float dd_sum = 0.0f;

        if (radius > 0) {
            for (uint32_t j = 0U; j < n_raw; ++j) {
                if (used[j]) continue;
                int32_t rj = (int32_t)(raw_dets[j].range_bin % (uint16_t)n_range);
                int32_t dj = (int32_t)(raw_dets[j].doppler_bin % (uint16_t)m_pulses);
                int32_t dr = rj - r0;
                int32_t dd = circ_diff_i32(dj, d0, m_pulses);
                int32_t adr = (dr < 0) ? -dr : dr;
                int32_t add = (dd < 0) ? -dd : dd;
                if (adr <= radius && add <= radius) {
                    used[j] = 1U;
                    float wj = (raw_dets[j].cut_power > 0U) ? (float)raw_dets[j].cut_power : 1.0f;
                    w_sum  += wj;
                    dr_sum += wj * (float)dr;
                    dd_sum += wj * (float)dd;
                }
            }
        }

        float r_cent = (float)r0 + dr_sum / w_sum;
        float d_cent = (float)d0 + dd_sum / w_sum;

        radar_meas_t *m = &out_meas[n_out];
        radar_bin_to_phys(cfg, r_cent, d_cent, &m->range_m, &m->vel_mps);

        float p_num = (raw_dets[seed].cut_power > 0U) ? (float)raw_dets[seed].cut_power : 1.0f;
        float p_den = (raw_dets[seed].noise_est > 0U) ? (float)raw_dets[seed].noise_est : 1.0f;
        m->snr_db           = 10.0f * radar_fast_logf(p_num / p_den) * RT_INV_LN10;
        m->peak_range_bin   = (uint16_t)r0;
        m->peak_doppler_bin = (uint16_t)d0;
        m->peak_power       = raw_dets[seed].cut_power;
        m->noise_est        = raw_dets[seed].noise_est;
        n_out++;
    }

    return n_out;
}

/* ============================================================================
 * 4. Exact Rectangular Kuhn-Munkres GNN Solver (n <= 8, m <= 32, Zero Heap)
 * ============================================================================ */

#define GNN_INF_COST  1.0e9f
#define GNN_MAX_ROWS  RADAR_MAX_TRACKS
#define GNN_MAX_COLS  RADAR_MAX_CLUST_DETS

static void solve_hungarian_rect(
    int n_rows,
    int n_cols,
    const float cost_mat[GNN_MAX_ROWS][GNN_MAX_COLS],
    int transposed,
    float gate_max,
    int row_to_col[GNN_MAX_COLS]
) {
    float   u[GNN_MAX_COLS + 1];
    float   v[GNN_MAX_COLS + 1];
    float   minv[GNN_MAX_COLS + 1];
    int     p[GNN_MAX_COLS + 1];
    int     way[GNN_MAX_COLS + 1];
    uint8_t used[GNN_MAX_COLS + 1];

    for (int i = 0; i <= n_rows; ++i) u[i] = 0.0f;
    for (int j = 0; j <= n_cols; ++j) {
        v[j]   = 0.0f;
        p[j]   = 0;
        way[j] = 0;
    }

    for (int i = 1; i <= n_rows; ++i) {
        p[0] = i;
        int j0 = 0;
        for (int j = 0; j <= n_cols; ++j) {
            minv[j] = 1.0e30f;
            used[j] = 0U;
        }
        do {
            used[j0] = 1U;
            int i0 = p[j0];
            float delta = 1.0e30f;
            int j1 = 0;
            for (int j = 1; j <= n_cols; ++j) {
                if (!used[j]) {
                    float cij = transposed ? cost_mat[j - 1][i0 - 1] : cost_mat[i0 - 1][j - 1];
                    float cur = cij - u[i0] - v[j];
                    if (cur < minv[j]) {
                        minv[j] = cur;
                        way[j]  = j0;
                    }
                    if (minv[j] < delta) {
                        delta = minv[j];
                        j1    = j;
                    }
                }
            }
            for (int j = 0; j <= n_cols; ++j) {
                if (used[j]) {
                    u[p[j]] += delta;
                    v[j]    -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
        } while (p[j0] != 0);

        do {
            int j1 = way[j0];
            p[j0] = p[j1];
            j0    = j1;
        } while (j0 != 0);
    }

    for (int i = 0; i < n_rows; ++i) {
        row_to_col[i] = -1;
    }
    for (int j = 1; j <= n_cols; ++j) {
        if (p[j] > 0 && p[j] <= n_rows) {
            int r = p[j] - 1;
            int c = j - 1;
            float cij = transposed ? cost_mat[c][r] : cost_mat[r][c];
            if (cij <= gate_max) {
                row_to_col[r] = c;
            }
        }
    }
}


void radar_associate_subset_gnn(
    const radar_tracker_ctx_t *ctx,
    const track_pred_t preds[RADAR_MAX_TRACKS],
    const int trk_idx[RADAR_MAX_TRACKS],
    int n_t,
    const radar_meas_t *meas,
    uint32_t n_meas,
    uint8_t meas_used[RADAR_MAX_CLUST_DETS],
    int matched_meas[RADAR_MAX_TRACKS],
    float matched_d2[RADAR_MAX_TRACKS]
) {
    if (n_t <= 0 || n_meas == 0U) {
        return;
    }

    int free_m[RADAR_MAX_CLUST_DETS];
    int n_m = 0;
    for (uint32_t j = 0U; j < n_meas; ++j) {
        if (!meas_used[j]) {
            free_m[n_m++] = (int)j;
        }
    }
    if (n_m == 0) {
        return;
    }

    const float gate_chi2 = ctx->cfg.gate_chi2;
    float cost_mat[GNN_MAX_ROWS][GNN_MAX_COLS];

    for (int i = 0; i < n_t; ++i) {
        int s = trk_idx[i];
        const track_pred_t *pr = &preds[s];
        float inv_det = 1.0f / ((pr->s_det > 1.0e-6f) ? pr->s_det : 1.0e-6f);

        for (int j = 0; j < n_m; ++j) {
            const radar_meas_t *m = &meas[free_m[j]];
            float dr = m->range_m - pr->knet_r_pred;
            float dv = m->vel_mps - pr->knet_v_pred;
            float d2 = (pr->s11 * dr * dr - 2.0f * pr->s01 * dr * dv + pr->s00 * dv * dv) * inv_det;
            if (d2 < 0.0f) d2 = 0.0f;
            cost_mat[i][j] = (d2 <= gate_chi2) ? d2 : GNN_INF_COST;
        }
    }

    int assign[GNN_MAX_COLS];
    if (n_t <= n_m) {
        solve_hungarian_rect(n_t, n_m, cost_mat, 0, gate_chi2, assign);
        for (int i = 0; i < n_t; ++i) {
            if (assign[i] >= 0) {
                int s = trk_idx[i];
                int m_i = free_m[assign[i]];
                matched_meas[s] = m_i;
                matched_d2[s]   = cost_mat[i][assign[i]];
                meas_used[m_i]  = 1U;
            }
        }
    } else {
        solve_hungarian_rect(n_m, n_t, cost_mat, 1, gate_chi2, assign);
        for (int j = 0; j < n_m; ++j) {
            if (assign[j] >= 0) {
                int i = assign[j];
                int s = trk_idx[i];
                int m_i = free_m[j];
                matched_meas[s] = m_i;
                matched_d2[s]   = cost_mat[i][j];
                meas_used[m_i]  = 1U;
            }
        }
    }
}

