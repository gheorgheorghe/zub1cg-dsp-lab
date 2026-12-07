/*
 * ZUBoard 1CG Stage 2 Radar — Internal Shared Helpers Across Tracker Modules
 *
 * Shared between:
 *   - radar_tracker_core.c (lifecycle, Split-KalmanNet + CV-KF update, TBD, mailbox)
 *   - radar_imm_filter.c   (2-model IMM-CV/CA filter)
 *   - radar_gnn_assoc.c    (CFAR clustering + rectangular Hungarian GNN)
 */

#ifndef RADAR_TRACKER_INTERNAL_H
#define RADAR_TRACKER_INTERNAL_H

#include "radar_tracker_core.h"

#ifdef __cplusplus
extern "C" {
#endif

#define RT_LN2      0.6931471805599453f
#define RT_INV_LN10 0.4342944819032518f
#define RT_SQRT2    1.4142135623730951f

static inline float rt_fabsf(float x) {
    return (x < 0.0f) ? -x : x;
}

static inline float rt_clampf(float x, float lo, float hi) {
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

typedef struct {
    float ref_r_pred;
    float ref_v_pred;
    float knet_r_pred;
    float knet_v_pred;
    float p00_pred;
    float p01_pred;
    float p11_pred;
    float s00;
    float s01;
    float s11;
    float s_det;
} track_pred_t;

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
);

#ifdef __cplusplus
}
#endif

#endif /* RADAR_TRACKER_INTERNAL_H */
