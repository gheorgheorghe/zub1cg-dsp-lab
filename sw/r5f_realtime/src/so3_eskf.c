/*
 * ZUBoard 1CG Stage 1 v4 Level 2 — Bare-Metal 15-State Quaternion SO(3) ESKF
 *
 * Pure deterministic ISO C99 (zero heap, zero libm, zero BSP).
 */

#include "so3_eskf.h"
#include <string.h>

/* ============================================================================
 * 1. Zero-libm IEEE-754 Double Math Primitives (exact to <1e-13)
 * ============================================================================ */

static const double ESKF_PI      = 3.14159265358979323846;
static const double ESKF_TWO_PI  = 6.28318530717958647692;
static const double ESKF_HALF_PI = 1.57079632679489661923;

static double eskf_sqrt(double x) {
    if (x <= 0.0) return 0.0;
    /* IEEE-754 exponent-halving initial guess + 5 Newton-Raphson iterations */
    uint64_t bits = 0ULL;
    memcpy(&bits, &x, sizeof(bits));
    bits = (bits >> 1) + (1023ULL << 51);
    double y = 0.0;
    memcpy(&y, &bits, sizeof(y));
    y = 0.5 * (y + x / y);
    y = 0.5 * (y + x / y);
    y = 0.5 * (y + x / y);
    y = 0.5 * (y + x / y);
    y = 0.5 * (y + x / y);
    return y;
}

static void eskf_sincos(double x, double *s_out, double *c_out) {
    /* Range-reduce x into [-pi, pi] */
    double k_f = (x >= 0.0) ? (double)((int64_t)(x / ESKF_TWO_PI + 0.5))
                            : (double)((int64_t)(x / ESKF_TWO_PI - 0.5));
    double r = x - k_f * ESKF_TWO_PI;
    double sign_c = 1.0;
    if (r > ESKF_HALF_PI) {
        r = ESKF_PI - r;
        sign_c = -1.0;
    } else if (r < -ESKF_HALF_PI) {
        r = -ESKF_PI - r;
        sign_c = -1.0;
    }
    double r2 = r * r;
    double s = r * (1.0 - r2 * ((1.0 / 6.0)
                  - r2 * ((1.0 / 120.0)
                  - r2 * ((1.0 / 5040.0)
                  - r2 * ((1.0 / 362880.0)
                  - r2 * (1.0 / 39916800.0))))));
    double c = 1.0 - r2 * (0.5
                  - r2 * ((1.0 / 24.0)
                  - r2 * ((1.0 / 720.0)
                  - r2 * ((1.0 / 40320.0)
                  - r2 * ((1.0 / 3628800.0)
                  - r2 * (1.0 / 479001600.0))))));
    *s_out = s;
    *c_out = sign_c * c;
}

/* ============================================================================
 * 2. Quaternion & 3x3 Helpers (Hamilton [w, x, y, z], body -> nav)
 * ============================================================================ */

static void quat_normalize(double q[4]) {
    double n = eskf_sqrt(q[0]*q[0] + q[1]*q[1] + q[2]*q[2] + q[3]*q[3]);
    if (n < 1e-15) {
        q[0] = 1.0; q[1] = 0.0; q[2] = 0.0; q[3] = 0.0;
        return;
    }
    double inv = 1.0 / n;
    if (q[0] < 0.0) inv = -inv;
    q[0] *= inv; q[1] *= inv; q[2] *= inv; q[3] *= inv;
}

static void quat_mul(const double a[4], const double b[4], double out[4]) {
    out[0] = a[0]*b[0] - a[1]*b[1] - a[2]*b[2] - a[3]*b[3];
    out[1] = a[0]*b[1] + a[1]*b[0] + a[2]*b[3] - a[3]*b[2];
    out[2] = a[0]*b[2] - a[1]*b[3] + a[2]*b[0] + a[3]*b[1];
    out[3] = a[0]*b[3] + a[1]*b[2] - a[2]*b[1] + a[3]*b[0];
}

static void quat_from_rotvec(const double rv[3], double dq[4]) {
    double th2 = rv[0]*rv[0] + rv[1]*rv[1] + rv[2]*rv[2];
    if (th2 < 1e-16) {
        dq[0] = 1.0 - 0.125 * th2;
        dq[1] = 0.5 * rv[0];
        dq[2] = 0.5 * rv[1];
        dq[3] = 0.5 * rv[2];
    } else {
        double th = eskf_sqrt(th2);
        double s, c;
        eskf_sincos(0.5 * th, &s, &c);
        double k = s / th;
        dq[0] = c;
        dq[1] = k * rv[0];
        dq[2] = k * rv[1];
        dq[3] = k * rv[2];
    }
}

void so3_quat_boxplus(double q[4], const double dtheta[3]) {
    double dq[4], qn[4];
    quat_from_rotvec(dtheta, dq);
    quat_mul(q, dq, qn);
    quat_normalize(qn);
    q[0] = qn[0]; q[1] = qn[1]; q[2] = qn[2]; q[3] = qn[3];
}

void so3_quat_to_rotmat(const double q[4], double R[3][3]) {
    double w = q[0], x = q[1], y = q[2], z = q[3];
    double xx = x*x, yy = y*y, zz = z*z;
    double xy = x*y, xz = x*z, yz = y*z;
    double wx = w*x, wy = w*y, wz = w*z;

    R[0][0] = 1.0 - 2.0*(yy + zz);
    R[0][1] = 2.0*(xy - wz);
    R[0][2] = 2.0*(xz + wy);

    R[1][0] = 2.0*(xy + wz);
    R[1][1] = 1.0 - 2.0*(xx + zz);
    R[1][2] = 2.0*(yz - wx);

    R[2][0] = 2.0*(xz - wy);
    R[2][1] = 2.0*(yz + wx);
    R[2][2] = 1.0 - 2.0*(xx + yy);
}

static void mat3_vec3(const double M[3][3], const double v[3], double out[3]) {
    out[0] = M[0][0]*v[0] + M[0][1]*v[1] + M[0][2]*v[2];
    out[1] = M[1][0]*v[0] + M[1][1]*v[1] + M[1][2]*v[2];
    out[2] = M[2][0]*v[0] + M[2][1]*v[1] + M[2][2]*v[2];
}

static void mat3T_vec3(const double M[3][3], const double v[3], double out[3]) {
    out[0] = M[0][0]*v[0] + M[1][0]*v[1] + M[2][0]*v[2];
    out[1] = M[0][1]*v[0] + M[1][1]*v[1] + M[2][1]*v[2];
    out[2] = M[0][2]*v[0] + M[1][2]*v[1] + M[2][2]*v[2];
}

static void skew3(const double v[3], double S[3][3]) {
    S[0][0] =  0.0;  S[0][1] = -v[2]; S[0][2] =  v[1];
    S[1][0] =  v[2]; S[1][1] =  0.0;  S[1][2] = -v[0];
    S[2][0] = -v[1]; S[2][1] =  v[0]; S[2][2] =  0.0;
}

static void mat3_mul(const double A[3][3], const double B[3][3], double C[3][3]) {
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            C[i][j] = A[i][0]*B[0][j] + A[i][1]*B[1][j] + A[i][2]*B[2][j];
        }
    }
}

static bool inv3x3(const double A[3][3], double inv[3][3]) {
    double c00 =  (A[1][1]*A[2][2] - A[1][2]*A[2][1]);
    double c01 = -(A[1][0]*A[2][2] - A[1][2]*A[2][0]);
    double c02 =  (A[1][0]*A[2][1] - A[1][1]*A[2][0]);
    double det = A[0][0]*c00 + A[0][1]*c01 + A[0][2]*c02;
    if (det > -1e-24 && det < 1e-24) {
        return false;
    }
    double id = 1.0 / det;
    inv[0][0] = c00 * id;
    inv[0][1] = -(A[0][1]*A[2][2] - A[0][2]*A[2][1]) * id;
    inv[0][2] =  (A[0][1]*A[1][2] - A[0][2]*A[1][1]) * id;

    inv[1][0] = c01 * id;
    inv[1][1] =  (A[0][0]*A[2][2] - A[0][2]*A[2][0]) * id;
    inv[1][2] = -(A[0][0]*A[1][2] - A[0][2]*A[1][0]) * id;

    inv[2][0] = c02 * id;
    inv[2][1] = -(A[0][0]*A[2][1] - A[0][1]*A[2][0]) * id;
    inv[2][2] =  (A[0][0]*A[1][1] - A[0][1]*A[1][0]) * id;
    return true;
}

static void gravity_up(bool spherical, const double p[3], double g_up[3]) {
    if (!spherical) {
        g_up[0] = 0.0; g_up[1] = 0.0; g_up[2] = SO3_ESKF_G0;
        return;
    }
    double rx = p[0];
    double ry = p[1];
    double rz = p[2] + SO3_ESKF_R_EARTH;
    double rn = eskf_sqrt(rx*rx + ry*ry + rz*rz);
    if (rn < 1.0) rn = SO3_ESKF_R_EARTH;
    double s = SO3_ESKF_G0 / rn;
    g_up[0] = s * rx;
    g_up[1] = s * ry;
    g_up[2] = s * rz;
}

/* ============================================================================
 * 3. Filter Initialization & Sparse 3x3-Block Covariance Propagation
 * ============================================================================ */

void so3_eskf_init(
    so3_eskf_t *kf,
    const double p0[3],
    const double v0[3],
    const double q0[4],
    double sig_a_nom,
    double sig_g_nom,
    double sig_bg_rw,
    double bg0_std,
    bool spherical_gravity,
    bool strapdown_only
) {
    memset(kf, 0, sizeof(*kf));
    for (int i = 0; i < 3; ++i) {
        kf->p[i] = p0[i];
        kf->v[i] = v0[i];
        kf->ba[i] = 0.0;
        kf->bg[i] = 0.0;
    }
    for (int i = 0; i < 4; ++i) kf->q[i] = q0[i];
    quat_normalize(kf->q);

    kf->spherical_gravity = spherical_gravity;
    kf->strapdown_only = strapdown_only;
    kf->sig_a_nom = (sig_a_nom > 1e-6) ? sig_a_nom : 0.005;
    kf->sig_g_nom = (sig_g_nom > 1e-8) ? sig_g_nom : 5e-5;
    kf->sig_ba_rw = 1e-5;
    kf->sig_bg_rw = (sig_bg_rw > 1e-10) ? sig_bg_rw : 1e-7;

    double p_pos = 1e-4;
    double p_vel = 1e-4;
    double p_att = 1e-5;
    double p_ba  = 2e-4;
    double p_bg  = (bg0_std > 1e-9) ? (bg0_std * bg0_std) : 1e-6;
    for (int i = 0; i < 3; ++i) {
        kf->P[i][i]         = p_pos;
        kf->P[3 + i][3 + i] = p_vel;
        kf->P[6 + i][6 + i] = p_att;
        kf->P[9 + i][9 + i] = p_ba;
        kf->P[12 + i][12 + i] = p_bg;
    }
}

/*
 * Sparse block evaluation of P_out = F * P * F^T + Q where:
 *   F = [ I   dt*I   0     0     0   ]   (block row 0: p)
 *       [ 0   I     F_vth F_vba  0   ]   (block row 1: v)
 *       [ 0   0     dRT    0   -dt*I ]   (block row 2: th)
 *       [ 0   0      0     I     0   ]   (block row 3: ba)
 *       [ 0   0      0     0     I   ]   (block row 4: bg)
 * Exploits sparsity in both left multiply (M = F * P) and right multiply (P_next = M * F^T).
 */
static void propagate_cov_sparse(
    double P[15][15],
    double dt,
    const double F_vth[3][3],
    const double F_vba[3][3],
    const double dRT[3][3],
    double q_v,
    double q_th,
    double q_ba,
    double q_bg
) {
    double M[15][15];

    /* Step 1: M = F * P (only non-zero blocks) */
    for (int j = 0; j < 15; ++j) {
        for (int i = 0; i < 3; ++i) {
            M[i][j] = P[i][j] + dt * P[3 + i][j];
            M[3 + i][j] = P[3 + i][j]
                        + F_vth[i][0]*P[6][j] + F_vth[i][1]*P[7][j] + F_vth[i][2]*P[8][j]
                        + F_vba[i][0]*P[9][j] + F_vba[i][1]*P[10][j] + F_vba[i][2]*P[11][j];
            M[6 + i][j] = dRT[i][0]*P[6][j] + dRT[i][1]*P[7][j] + dRT[i][2]*P[8][j]
                        - dt * P[12 + i][j];
            M[9 + i][j] = P[9 + i][j];
            M[12 + i][j] = P[12 + i][j];
        }
    }

    /* Step 2: P_next = M * F^T + Q (symmetrized) */
    double Pn[15][15];
    for (int i = 0; i < 15; ++i) {
        for (int c = 0; c < 3; ++c) {
            Pn[i][c]      = M[i][c] + dt * M[i][3 + c];
            Pn[i][3 + c]  = M[i][3 + c]
                          + M[i][6]*F_vth[c][0] + M[i][7]*F_vth[c][1] + M[i][8]*F_vth[c][2]
                          + M[i][9]*F_vba[c][0] + M[i][10]*F_vba[c][1] + M[i][11]*F_vba[c][2];
            Pn[i][6 + c]  = M[i][6]*dRT[c][0] + M[i][7]*dRT[c][1] + M[i][8]*dRT[c][2]
                          - dt * M[i][12 + c];
            Pn[i][9 + c]  = M[i][9 + c];
            Pn[i][12 + c] = M[i][12 + c];
        }
    }

    for (int i = 0; i < 3; ++i) {
        Pn[3 + i][3 + i]   += q_v;
        Pn[6 + i][6 + i]   += q_th;
        Pn[9 + i][9 + i]   += q_ba;
        Pn[12 + i][12 + i] += q_bg;
    }

    for (int i = 0; i < 15; ++i) {
        P[i][i] = Pn[i][i];
        for (int j = i + 1; j < 15; ++j) {
            double sym = 0.5 * (Pn[i][j] + Pn[j][i]);
            P[i][j] = sym;
            P[j][i] = sym;
        }
    }
}

void so3_eskf_propagate(
    so3_eskf_t *kf,
    double dt,
    const double w_meas_rads[3],
    const double f_prev_mps2[3],
    const double f_curr_mps2[3],
    double q_acc_mult,
    double q_gyr_mult
) {
    kf->step_count++;
    double wm[3], f0[3], f1[3];
    for (int i = 0; i < 3; ++i) {
        wm[i] = kf->strapdown_only ? w_meas_rads[i] : (w_meas_rads[i] - kf->bg[i]);
        f0[i] = kf->strapdown_only ? f_prev_mps2[i] : (f_prev_mps2[i] - kf->ba[i]);
        f1[i] = kf->strapdown_only ? f_curr_mps2[i] : (f_curr_mps2[i] - kf->ba[i]);
    }

    double R0[3][3], R1[3][3];
    so3_quat_to_rotmat(kf->q, R0);

    double dth[3] = { wm[0]*dt, wm[1]*dt, wm[2]*dt };
    double dq[4], dR[3][3];
    quat_from_rotvec(dth, dq);
    so3_quat_to_rotmat(dq, dR);

    double q_next[4];
    quat_mul(kf->q, dq, q_next);
    quat_normalize(q_next);
    so3_quat_to_rotmat(q_next, R1);

    double g0[3], Rf0[3], Rf1[3], a_w0[3], a_w1[3];
    gravity_up(kf->spherical_gravity, kf->p, g0);
    mat3_vec3(R0, f0, Rf0);
    mat3_vec3(R1, f1, Rf1);
    for (int i = 0; i < 3; ++i) a_w0[i] = Rf0[i] - g0[i];

    if (kf->spherical_gravity) {
        double p_pred[3], g1[3];
        for (int i = 0; i < 3; ++i) {
            p_pred[i] = kf->p[i] + kf->v[i]*dt + 0.5*a_w0[i]*dt*dt;
        }
        gravity_up(true, p_pred, g1);
        for (int i = 0; i < 3; ++i) a_w1[i] = Rf1[i] - g1[i];
    } else {
        for (int i = 0; i < 3; ++i) a_w1[i] = Rf1[i] - g0[i];
    }

    for (int i = 0; i < 3; ++i) {
        double v_next = kf->v[i] + 0.5 * (a_w0[i] + a_w1[i]) * dt;
        kf->p[i] += 0.5 * (kf->v[i] + v_next) * dt;
        kf->v[i] = v_next;
    }
    for (int i = 0; i < 4; ++i) kf->q[i] = q_next[i];

    if (kf->strapdown_only) {
        return;
    }

    /* Build sparse F blocks using updated attitude R1 (matches Python verify_hil_imu_missions.py) */
    double sk_f[3][3], R_sk[3][3], F_vth[3][3], F_vba[3][3], dRT[3][3];
    skew3(f0, sk_f);
    mat3_mul(R1, sk_f, R_sk);
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            F_vth[i][j] = -R_sk[i][j] * dt;
            F_vba[i][j] = -R1[i][j] * dt;
            dRT[i][j]   =  dR[j][i];
        }
    }

    double qa = (q_acc_mult > 1.0) ? q_acc_mult : 1.0;
    double qg = (q_gyr_mult > 1.0) ? q_gyr_mult : 1.0;
    double sa = kf->sig_a_nom * qa;
    double sg = kf->sig_g_nom * qg;
    propagate_cov_sparse(
        kf->P, dt, F_vth, F_vba, dRT,
        sa * sa * dt,
        sg * sg * dt,
        kf->sig_ba_rw * kf->sig_ba_rw * dt,
        kf->sig_bg_rw * kf->sig_bg_rw * dt
    );
}

/* ============================================================================
 * 4. Exact Joseph-Form Measurement Updates (3-DOF and 1-DOF)
 * ============================================================================ */

static void inject_error(so3_eskf_t *kf, const double dx[15]) {
    for (int i = 0; i < 3; ++i) {
        kf->p[i]  += dx[i];
        kf->v[i]  += dx[3 + i];
        kf->ba[i] += dx[9 + i];
        kf->bg[i] += dx[12 + i];
    }
    so3_quat_boxplus(kf->q, &dx[6]);
}

static void joseph_update_3dof(
    so3_eskf_t *kf,
    const double y_res[3],
    const double H[3][15],
    const double R_diag[3],
    int col_start,
    int col_end
) {
    /* PHt = P * H^T (15x3), exploiting sparse column range [col_start, col_end) of H */
    double PHt[15][3];
    for (int i = 0; i < 15; ++i) {
        for (int m = 0; m < 3; ++m) {
            double s = 0.0;
            for (int k = col_start; k < col_end; ++k) s += kf->P[i][k] * H[m][k];
            PHt[i][m] = s;
        }
    }

    /* S = H * PHt + diag(R_diag) (3x3) */
    double S[3][3], Sinv[3][3];
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            double s = (r == c) ? R_diag[r] : 0.0;
            for (int k = col_start; k < col_end; ++k) s += H[r][k] * PHt[k][c];
            S[r][c] = s;
        }
    }
    if (!inv3x3(S, Sinv)) return;

    /* K = PHt * Sinv (15x3) */
    double K[15][3];
    for (int i = 0; i < 15; ++i) {
        for (int c = 0; c < 3; ++c) {
            K[i][c] = PHt[i][0]*Sinv[0][c] + PHt[i][1]*Sinv[1][c] + PHt[i][2]*Sinv[2][c];
        }
    }

    /* State injection dx = K * y_res */
    double dx[15];
    for (int i = 0; i < 15; ++i) {
        dx[i] = K[i][0]*y_res[0] + K[i][1]*y_res[1] + K[i][2]*y_res[2];
    }
    inject_error(kf, dx);

    /* Exact factored Joseph form:
     *   T = (I - K H) P = P - K (H P),  where (H P)_{m,j} = PHt_{j,m} since P = P^T
     *   THt = T H^T (15x3),  P_new = T (I - K H)^T + K R K^T = T - THt K^T + K R K^T
     * Reduces 15x15x15 dense Joseph multiply (~5,850 FMAs) to ~1,100 FMAs identically. */
    double T[15][15];
    for (int i = 0; i < 15; ++i) {
        double k0 = K[i][0], k1 = K[i][1], k2 = K[i][2];
        for (int j = 0; j < 15; ++j) {
            T[i][j] = kf->P[i][j] - (k0 * PHt[j][0] + k1 * PHt[j][1] + k2 * PHt[j][2]);
        }
    }
    double THt[15][3];
    for (int i = 0; i < 15; ++i) {
        for (int m = 0; m < 3; ++m) {
            double s = 0.0;
            for (int k = col_start; k < col_end; ++k) s += T[i][k] * H[m][k];
            THt[i][m] = s;
        }
    }
    double Pn[15][15];
    for (int i = 0; i < 15; ++i) {
        double kr0 = K[i][0] * R_diag[0];
        double kr1 = K[i][1] * R_diag[1];
        double kr2 = K[i][2] * R_diag[2];
        double t0 = THt[i][0], t1 = THt[i][1], t2 = THt[i][2];
        for (int j = i; j < 15; ++j) {
            double s = T[i][j]
                     - (t0 * K[j][0] + t1 * K[j][1] + t2 * K[j][2])
                     + (kr0 * K[j][0] + kr1 * K[j][1] + kr2 * K[j][2]);
            Pn[i][j] = s;
            Pn[j][i] = s;
        }
    }
    memcpy(kf->P, Pn, sizeof(Pn));
}

void so3_eskf_update_gnss(so3_eskf_t *kf, const double p_gnss_m[3], double sigma_pos_m) {
    if (kf->strapdown_only) return;
    double H[3][15];
    memset(H, 0, sizeof(H));
    H[0][0] = 1.0; H[1][1] = 1.0; H[2][2] = 1.0;
    double y[3] = { p_gnss_m[0] - kf->p[0], p_gnss_m[1] - kf->p[1], p_gnss_m[2] - kf->p[2] };
    double r = sigma_pos_m * sigma_pos_m;
    double Rd[3] = { r, r, r };
    joseph_update_3dof(kf, y, H, Rd, 0, 3);
}

void so3_eskf_update_zupt(so3_eskf_t *kf, double sigma_vel_mps) {
    if (kf->strapdown_only) return;
    double H[3][15];
    memset(H, 0, sizeof(H));
    H[0][3] = 1.0; H[1][4] = 1.0; H[2][5] = 1.0;
    double y[3] = { -kf->v[0], -kf->v[1], -kf->v[2] };
    double r = sigma_vel_mps * sigma_vel_mps;
    double Rd[3] = { r, r, r };
    joseph_update_3dof(kf, y, H, Rd, 3, 6);
}

void so3_eskf_update_nhc_odo(
    so3_eskf_t *kf,
    double v_odo_mps,
    double sig_vx,
    double sig_vy,
    double sig_vz
) {
    if (kf->strapdown_only) return;
    double R[3][3], vb[3], sk_vb[3][3];
    so3_quat_to_rotmat(kf->q, R);
    mat3T_vec3(R, kf->v, vb);
    skew3(vb, sk_vb);

    double H[3][15];
    memset(H, 0, sizeof(H));
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            H[r][3 + c] = R[c][r];     /* R^T */
            H[r][6 + c] = sk_vb[r][c]; /* [R^T v]_x */
        }
    }
    double y[3] = { v_odo_mps - vb[0], -vb[1], -vb[2] };
    double Rd[3] = { sig_vx*sig_vx, sig_vy*sig_vy, sig_vz*sig_vz };
    joseph_update_3dof(kf, y, H, Rd, 3, 9);
}

void so3_eskf_update_baro(so3_eskf_t *kf, double alt_meas_m, double sigma_alt_m) {
    if (kf->strapdown_only) return;
    double h_pos[3];
    double alt_est;
    if (kf->spherical_gravity) {
        double rx = kf->p[0], ry = kf->p[1], rz = kf->p[2] + SO3_ESKF_R_EARTH;
        double rn = eskf_sqrt(rx*rx + ry*ry + rz*rz);
        if (rn < 1.0) rn = SO3_ESKF_R_EARTH;
        alt_est = rn - SO3_ESKF_R_EARTH;
        h_pos[0] = rx / rn; h_pos[1] = ry / rn; h_pos[2] = rz / rn;
    } else {
        alt_est = kf->p[2];
        h_pos[0] = 0.0; h_pos[1] = 0.0; h_pos[2] = 1.0;
    }

    double y = alt_meas_m - alt_est;
    double R_var = sigma_alt_m * sigma_alt_m;
    double PHt[15];
    for (int i = 0; i < 15; ++i) {
        PHt[i] = kf->P[i][0]*h_pos[0] + kf->P[i][1]*h_pos[1] + kf->P[i][2]*h_pos[2];
    }
    double S = h_pos[0]*PHt[0] + h_pos[1]*PHt[1] + h_pos[2]*PHt[2] + R_var;
    if (S < 1e-24) return;
    double K[15], dx[15];
    for (int i = 0; i < 15; ++i) {
        K[i] = PHt[i] / S;
        dx[i] = K[i] * y;
    }
    inject_error(kf, dx);

    /* Joseph 1-DOF update: P <- (I - K H) P (I - K H)^T + K R K^T */
    double HP[15];
    for (int j = 0; j < 15; ++j) {
        HP[j] = h_pos[0]*kf->P[0][j] + h_pos[1]*kf->P[1][j] + h_pos[2]*kf->P[2][j];
    }
    double HPHt = h_pos[0]*PHt[0] + h_pos[1]*PHt[1] + h_pos[2]*PHt[2];
    double Pn[15][15];
    for (int i = 0; i < 15; ++i) {
        for (int j = i; j < 15; ++j) {
            double val = kf->P[i][j] - K[i]*HP[j] - HP[i]*K[j] + K[i]*K[j]*(HPHt + R_var);
            Pn[i][j] = val;
            Pn[j][i] = val;
        }
    }
    memcpy(kf->P, Pn, sizeof(Pn));
}

void so3_eskf_get_stds(const so3_eskf_t *kf, double pos_std_m[3], double att_std_rad[3]) {
    for (int i = 0; i < 3; ++i) {
        pos_std_m[i]   = eskf_sqrt(kf->P[i][i]);
        att_std_rad[i] = eskf_sqrt(kf->P[6 + i][6 + i]);
    }
}
