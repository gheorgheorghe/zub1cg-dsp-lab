/*
 * ZUBoard 1CG (AMD XCZU1CG) Distilled (2+1)D Depthwise-Separable Radar TBD Engine
 * Vitis HLS 2024.2 Native 64-Bit Packed AXI-HP1 Kernel (ISO C99, zero float, zero libm).
 *
 * Explicit 64-bit packed `uint64_t` (4 x int16_t little-endian) m_axi interfaces eliminate
 * Vitis HLS's 16-bit runtime-offset auto-widening failure, turning every 64-element row
 * transfer into a single 16-beat x 64-bit (128-byte) AXI burst directly into 64-bit HP1.
 * Memory layout is 100% bit-identical to `int16_t` Q6.10 buffers (0/12,288 LSB mismatch).
 */

#include <stdint.h>
#include <stddef.h>

#include "zu1cg_tbd_2p1d.h"
#include "zu1cg_tbd_2p1d_weights_flat.h"

#ifndef TBD_HLS_UNROLL
#define TBD_HLS_UNROLL 16
#endif

#define TBD_PW_TILE_N    64
#define TBD_PW_TILE_W64  16
#define TBD_PW_MAX_CIN   96

/* Flat workspace offsets in int16_t elements (all exact multiples of 256 -> 64-bit word aligned) */
#define OFF_E1       0
#define OFF_T1A      (OFF_E1      + (TBD_C1 * 8 * 64 * 64))
#define OFF_T1B      (OFF_T1A     + (TBD_C1 * 8 * 64 * 64))
#define OFF_E2       (OFF_T1B     + (TBD_C1 * 8 * 64 * 64))
#define OFF_T2A      (OFF_E2      + (TBD_C2 * 4 * 32 * 32))
#define OFF_T2B      (OFF_T2A     + (TBD_C2 * 4 * 32 * 32))
#define OFF_E3       (OFF_T2B     + (TBD_C2 * 4 * 32 * 32))
#define OFF_T3A      (OFF_E3      + (TBD_C3 * 2 * 16 * 16))
#define OFF_T3B      (OFF_T3A     + (TBD_C3 * 2 * 16 * 16))
#define OFF_B2D      (OFF_T3B     + (TBD_C3 * 2 * 16 * 16))
#define OFF_B2D_TMP  (OFF_B2D     + (TBD_C3 * 16 * 16))
#define OFF_S2       (OFF_B2D_TMP + (TBD_C3 * 16 * 16))
#define OFF_S2_TMP   (OFF_S2      + (TBD_C2 * 32 * 32))
#define OFF_S1       (OFF_S2_TMP  + (TBD_C2 * 32 * 32))
#define OFF_S1_TMP   (OFF_S1      + (TBD_C1 * 64 * 64))
#define OFF_CAT2     (OFF_S1_TMP  + (TBD_C1 * 64 * 64))
#define OFF_D2       (OFF_CAT2    + ((TBD_C3 + TBD_C2) * 32 * 32))
#define OFF_D2_TMP   (OFF_D2      + (TBD_C2 * 32 * 32))
#define OFF_CAT1     (OFF_D2_TMP  + (TBD_C2 * 32 * 32))
#define OFF_D1       (OFF_CAT1    + ((TBD_C2 + TBD_C1 + TBD_C1) * 64 * 64))
#define OFF_D1_TMP   (OFF_D1      + (TBD_C1 * 64 * 64))
#define TBD_WS_ELEMS (OFF_D1_TMP  + (TBD_C1 * 64 * 64))

static inline int16_t unpack_i16(uint64_t w, int lane) {
    return (int16_t)((w >> (lane * 16)) & 0xFFFFULL);
}

static inline uint64_t pack4_i16(int16_t a0, int16_t a1, int16_t a2, int16_t a3) {
    return ((uint64_t)(uint16_t)a0)
         | (((uint64_t)(uint16_t)a1) << 16)
         | (((uint64_t)(uint16_t)a2) << 32)
         | (((uint64_t)(uint16_t)a3) << 48);
}

static inline int16_t clamp_i16_hls(int64_t x) {
    if (x > 32767LL)  return 32767;
    if (x < -32768LL) return -32768;
    return (int16_t)x;
}

static inline int16_t relu16_q10_hls(int16_t x) {
    if (x <= 0) return 0;
    if (x >= TBD_RELU_MAX_Q) return TBD_RELU_MAX_Q;
    return x;
}

static inline int64_t rshift_round_i64_hls(int64_t val, int shift) {
    int64_t half = (int64_t)1 << (shift - 1);
    if (val >= 0) {
        return (val + half) >> shift;
    } else {
        return -(((-val) + half) >> shift);
    }
}

static inline int16_t rescale_q10_i32(int32_t acc, uint32_t mult_u32, int32_t bias_i32) {
    int64_t prod = (int64_t)acc * (int64_t)mult_u32;
    return clamp_i16_hls(rshift_round_i64_hls(prod, TBD_RSHIFT) + (int64_t)bias_i32);
}

static void burst_copy_i16(uint64_t *ws_ddr, int dst_off, int src_off, int count) {
#ifdef __SYNTHESIS__
#pragma HLS INLINE off
#endif
    uint64_t buf[16];
    const int src_w = src_off >> 2;
    const int dst_w = dst_off >> 2;
    const int cnt_w = count >> 2;
    for (int i = 0; i < cnt_w; i += 16) {
#ifdef __SYNTHESIS__
#pragma HLS LOOP_TRIPCOUNT min=64 max=8192 avg=1024
#endif
        for (int k = 0; k < 16; ++k) {
#ifdef __SYNTHESIS__
#pragma HLS PIPELINE II=1
#endif
            buf[k] = ws_ddr[src_w + i + k];
        }
        for (int k = 0; k < 16; ++k) {
#ifdef __SYNTHESIS__
#pragma HLS PIPELINE II=1
#endif
            ws_ddr[dst_w + i + k] = buf[k];
        }
    }
}

static void dw_spatial_hls(
    const uint64_t *x_in_q10,
    uint64_t *ws_ddr,
    int from_x_in,
    int x_off,
    int y_off,
    int C, int T, int H_in, int W_in, int stride_hw,
    int w_off, int m_off, int b_off
) {
#ifdef __SYNTHESIS__
#pragma HLS INLINE off
#endif
    int16_t row0[64];
    int16_t row1[64];
    int16_t row2[64];
    int16_t out_row[64];
#ifdef __SYNTHESIS__
#pragma HLS ARRAY_PARTITION variable=row0    cyclic factor=4 dim=1
#pragma HLS ARRAY_PARTITION variable=row1    cyclic factor=4 dim=1
#pragma HLS ARRAY_PARTITION variable=row2    cyclic factor=4 dim=1
#pragma HLS ARRAY_PARTITION variable=out_row cyclic factor=4 dim=1
#endif

    const int H_out   = H_in / stride_hw;
    const int W_out   = W_in / stride_hw;
    const int W_in_w  = W_in >> 2;
    const int W_out_w = W_out >> 2;
    const int HW_in_w  = (H_in * W_in) >> 2;
    const int HW_out_w = (H_out * W_out) >> 2;
    const int THW_in_w  = T * HW_in_w;
    const int THW_out_w = T * HW_out_w;
    const int x_off_w = x_off >> 2;
    const int y_off_w = y_off >> 2;

    for (int c = 0; c < C; ++c) {
#ifdef __SYNTHESIS__
#pragma HLS LOOP_TRIPCOUNT min=16 max=64 avg=32
#endif
        int8_t w_loc[9];
#ifdef __SYNTHESIS__
#pragma HLS ARRAY_PARTITION variable=w_loc complete dim=1
#endif
        for (int k = 0; k < 9; ++k) {
#ifdef __SYNTHESIS__
#pragma HLS PIPELINE II=1
#endif
            w_loc[k] = TBD_W_ROM[w_off + c * 9 + k];
        }
        const uint32_t m_c = TBD_M_ROM[m_off + c];
        const int32_t  b_c = TBD_B_ROM[b_off + c];

        for (int t = 0; t < T; ++t) {
#ifdef __SYNTHESIS__
#pragma HLS LOOP_TRIPCOUNT min=1 max=8 avg=4
#endif
            const int x_plane_w = from_x_in ? (t * HW_in_w) : (x_off_w + c * THW_in_w + t * HW_in_w);
            const int y_plane_w = y_off_w + c * THW_out_w + t * HW_out_w;

            for (int r = 0; r < H_out; ++r) {
#ifdef __SYNTHESIS__
#pragma HLS LOOP_TRIPCOUNT min=16 max=64 avg=32
#endif
                const int ir0 = r * stride_hw - 1;
                const int ir1 = ir0 + 1;
                const int ir2 = ir0 + 2;

                /* 64-bit packed burst-load of 3 input rows (4..16 beats/row, II=1) */
                if (ir0 >= 0 && ir0 < H_in) {
                    const int base = x_plane_w + ir0 * W_in_w;
                    for (int k = 0; k < W_in_w; ++k) {
#ifdef __SYNTHESIS__
#pragma HLS LOOP_TRIPCOUNT min=4 max=16 avg=8
#pragma HLS PIPELINE II=1
#endif
                        uint64_t w = from_x_in ? x_in_q10[base + k] : ws_ddr[base + k];
                        row0[4 * k + 0] = unpack_i16(w, 0);
                        row0[4 * k + 1] = unpack_i16(w, 1);
                        row0[4 * k + 2] = unpack_i16(w, 2);
                        row0[4 * k + 3] = unpack_i16(w, 3);
                    }
                } else {
                    for (int k = 0; k < W_in_w; ++k) {
#ifdef __SYNTHESIS__
#pragma HLS LOOP_TRIPCOUNT min=4 max=16 avg=8
#pragma HLS PIPELINE II=1
#endif
                        row0[4 * k + 0] = 0; row0[4 * k + 1] = 0;
                        row0[4 * k + 2] = 0; row0[4 * k + 3] = 0;
                    }
                }

                if (ir1 >= 0 && ir1 < H_in) {
                    const int base = x_plane_w + ir1 * W_in_w;
                    for (int k = 0; k < W_in_w; ++k) {
#ifdef __SYNTHESIS__
#pragma HLS LOOP_TRIPCOUNT min=4 max=16 avg=8
#pragma HLS PIPELINE II=1
#endif
                        uint64_t w = from_x_in ? x_in_q10[base + k] : ws_ddr[base + k];
                        row1[4 * k + 0] = unpack_i16(w, 0);
                        row1[4 * k + 1] = unpack_i16(w, 1);
                        row1[4 * k + 2] = unpack_i16(w, 2);
                        row1[4 * k + 3] = unpack_i16(w, 3);
                    }
                } else {
                    for (int k = 0; k < W_in_w; ++k) {
#ifdef __SYNTHESIS__
#pragma HLS LOOP_TRIPCOUNT min=4 max=16 avg=8
#pragma HLS PIPELINE II=1
#endif
                        row1[4 * k + 0] = 0; row1[4 * k + 1] = 0;
                        row1[4 * k + 2] = 0; row1[4 * k + 3] = 0;
                    }
                }

                if (ir2 >= 0 && ir2 < H_in) {
                    const int base = x_plane_w + ir2 * W_in_w;
                    for (int k = 0; k < W_in_w; ++k) {
#ifdef __SYNTHESIS__
#pragma HLS LOOP_TRIPCOUNT min=4 max=16 avg=8
#pragma HLS PIPELINE II=1
#endif
                        uint64_t w = from_x_in ? x_in_q10[base + k] : ws_ddr[base + k];
                        row2[4 * k + 0] = unpack_i16(w, 0);
                        row2[4 * k + 1] = unpack_i16(w, 1);
                        row2[4 * k + 2] = unpack_i16(w, 2);
                        row2[4 * k + 3] = unpack_i16(w, 3);
                    }
                } else {
                    for (int k = 0; k < W_in_w; ++k) {
#ifdef __SYNTHESIS__
#pragma HLS LOOP_TRIPCOUNT min=4 max=16 avg=8
#pragma HLS PIPELINE II=1
#endif
                        row2[4 * k + 0] = 0; row2[4 * k + 1] = 0;
                        row2[4 * k + 2] = 0; row2[4 * k + 3] = 0;
                    }
                }

                /* Zero-address-multiply 3x3 conv at II=1 */
                for (int d = 0; d < W_out; ++d) {
#ifdef __SYNTHESIS__
#pragma HLS LOOP_TRIPCOUNT min=16 max=64 avg=32
#pragma HLS PIPELINE II=1
#endif
                    const int d1 = d * stride_hw;
                    const int d0 = d1 - 1;
                    const int d2 = d1 + 1;

                    int16_t a00 = (d0 >= 0)   ? row0[d0] : (int16_t)0;
                    int16_t a01 =               row0[d1];
                    int16_t a02 = (d2 < W_in) ? row0[d2] : (int16_t)0;

                    int16_t a10 = (d0 >= 0)   ? row1[d0] : (int16_t)0;
                    int16_t a11 =               row1[d1];
                    int16_t a12 = (d2 < W_in) ? row1[d2] : (int16_t)0;

                    int16_t a20 = (d0 >= 0)   ? row2[d0] : (int16_t)0;
                    int16_t a21 =               row2[d1];
                    int16_t a22 = (d2 < W_in) ? row2[d2] : (int16_t)0;

                    int32_t acc = 0;
                    acc += (int32_t)a00 * (int32_t)w_loc[0] + (int32_t)a01 * (int32_t)w_loc[1] + (int32_t)a02 * (int32_t)w_loc[2];
                    acc += (int32_t)a10 * (int32_t)w_loc[3] + (int32_t)a11 * (int32_t)w_loc[4] + (int32_t)a12 * (int32_t)w_loc[5];
                    acc += (int32_t)a20 * (int32_t)w_loc[6] + (int32_t)a21 * (int32_t)w_loc[7] + (int32_t)a22 * (int32_t)w_loc[8];

                    out_row[d] = relu16_q10_hls(rescale_q10_i32(acc, m_c, b_c));
                }

                const int yb_w = y_plane_w + r * W_out_w;
                for (int k = 0; k < W_out_w; ++k) {
#ifdef __SYNTHESIS__
#pragma HLS LOOP_TRIPCOUNT min=4 max=16 avg=8
#pragma HLS PIPELINE II=1
#endif
                    ws_ddr[yb_w + k] = pack4_i16(
                        out_row[4 * k + 0], out_row[4 * k + 1],
                        out_row[4 * k + 2], out_row[4 * k + 3]
                    );
                }
            }
        }
    }
}

static void dw_temporal_hls(
    uint64_t *ws_ddr,
    int x_off,
    int y_off,
    int C, int T_in, int H, int W, int Kt, int stride_t, int pad_t,
    int w_off, int m_off, int b_off
) {
#ifdef __SYNTHESIS__
#pragma HLS INLINE off
#endif
    int16_t t_row[8][64];
    int16_t out_row[64];
#ifdef __SYNTHESIS__
#pragma HLS ARRAY_PARTITION variable=t_row   complete dim=1
#pragma HLS ARRAY_PARTITION variable=t_row   cyclic factor=4 dim=2
#pragma HLS ARRAY_PARTITION variable=out_row cyclic factor=4 dim=1
#endif

    const int T_out    = (T_in + 2 * pad_t - Kt) / stride_t + 1;
    const int W_w      = W >> 2;
    const int HW_w     = (H * W) >> 2;
    const int THW_in_w = T_in * HW_w;
    const int THW_out_w = T_out * HW_w;
    const int x_off_w  = x_off >> 2;
    const int y_off_w  = y_off >> 2;

    for (int c = 0; c < C; ++c) {
#ifdef __SYNTHESIS__
#pragma HLS LOOP_TRIPCOUNT min=16 max=64 avg=32
#endif
        int8_t w_loc[8];
#ifdef __SYNTHESIS__
#pragma HLS ARRAY_PARTITION variable=w_loc complete dim=1
#endif
        for (int k = 0; k < 8; ++k) {
#ifdef __SYNTHESIS__
#pragma HLS PIPELINE II=1
#endif
            w_loc[k] = (k < Kt) ? TBD_W_ROM[w_off + c * Kt + k] : (int8_t)0;
        }
        const uint32_t m_c = TBD_M_ROM[m_off + c];
        const int32_t  b_c = TBD_B_ROM[b_off + c];

        for (int r = 0; r < H; ++r) {
#ifdef __SYNTHESIS__
#pragma HLS LOOP_TRIPCOUNT min=16 max=64 avg=32
#endif
            for (int ti = 0; ti < T_in; ++ti) {
#ifdef __SYNTHESIS__
#pragma HLS LOOP_TRIPCOUNT min=2 max=8 avg=4
#endif
                const int xb_w = x_off_w + c * THW_in_w + ti * HW_w + r * W_w;
                for (int k = 0; k < W_w; ++k) {
#ifdef __SYNTHESIS__
#pragma HLS LOOP_TRIPCOUNT min=4 max=16 avg=8
#pragma HLS PIPELINE II=1
#endif
                    uint64_t w = ws_ddr[xb_w + k];
                    t_row[ti][4 * k + 0] = unpack_i16(w, 0);
                    t_row[ti][4 * k + 1] = unpack_i16(w, 1);
                    t_row[ti][4 * k + 2] = unpack_i16(w, 2);
                    t_row[ti][4 * k + 3] = unpack_i16(w, 3);
                }
            }

            for (int to = 0; to < T_out; ++to) {
#ifdef __SYNTHESIS__
#pragma HLS LOOP_TRIPCOUNT min=1 max=8 avg=4
#endif
                const int t_base = to * stride_t - pad_t;
                for (int d = 0; d < W; ++d) {
#ifdef __SYNTHESIS__
#pragma HLS LOOP_TRIPCOUNT min=16 max=64 avg=32
#pragma HLS PIPELINE II=1
#endif
                    int32_t acc = 0;
                    for (int kt = 0; kt < 8; ++kt) {
#ifdef __SYNTHESIS__
#pragma HLS UNROLL
#endif
                        if (kt < Kt) {
                            int ti = t_base + kt;
                            if (ti >= 0 && ti < T_in) {
                                acc += (int32_t)t_row[ti][d] * (int32_t)w_loc[kt];
                            }
                        }
                    }
                    out_row[d] = relu16_q10_hls(rescale_q10_i32(acc, m_c, b_c));
                }

                const int yb_w = y_off_w + c * THW_out_w + to * HW_w + r * W_w;
                for (int k = 0; k < W_w; ++k) {
#ifdef __SYNTHESIS__
#pragma HLS LOOP_TRIPCOUNT min=4 max=16 avg=8
#pragma HLS PIPELINE II=1
#endif
                    ws_ddr[yb_w + k] = pack4_i16(
                        out_row[4 * k + 0], out_row[4 * k + 1],
                        out_row[4 * k + 2], out_row[4 * k + 3]
                    );
                }
            }
        }
    }
}

static void pw_conv_hls(
    uint64_t *ws_ddr,
    uint64_t *y_out_q10,
    int to_y_out,
    int x_off,
    int res_off,
    int has_res,
    int y_off,
    int C_in, int C_out, int N,
    int w_off, int m_off, int b_off,
    int apply_relu
) {
#ifdef __SYNTHESIS__
#pragma HLS INLINE off
#endif
    uint64_t x_tile[TBD_PW_MAX_CIN][TBD_PW_TILE_W64];
    int16_t  res_tile[TBD_PW_TILE_N];
    int16_t  y_tile[TBD_PW_TILE_N];
    int8_t   w_loc[TBD_PW_MAX_CIN];

#ifdef __SYNTHESIS__
#pragma HLS ARRAY_PARTITION variable=x_tile   cyclic factor=TBD_HLS_UNROLL dim=1
#pragma HLS BIND_STORAGE    variable=x_tile   type=ram_2p impl=bram
#pragma HLS ARRAY_PARTITION variable=res_tile cyclic factor=4 dim=1
#pragma HLS ARRAY_PARTITION variable=y_tile   cyclic factor=4 dim=1
#pragma HLS ARRAY_PARTITION variable=w_loc    cyclic factor=TBD_HLS_UNROLL dim=1
#endif

    const int N_w     = N >> 2;
    const int x_off_w = x_off >> 2;
    const int r_off_w = res_off >> 2;
    const int y_off_w = y_off >> 2;

    for (int n0 = 0; n0 < N; n0 += TBD_PW_TILE_N) {
#ifdef __SYNTHESIS__
#pragma HLS LOOP_TRIPCOUNT min=4 max=512 avg=64
#endif
        const int n0_w = n0 >> 2;
        for (int ic = 0; ic < C_in; ++ic) {
#ifdef __SYNTHESIS__
#pragma HLS LOOP_TRIPCOUNT min=16 max=96 avg=32
#endif
            const int xb_w = x_off_w + ic * N_w + n0_w;
            for (int k = 0; k < TBD_PW_TILE_W64; ++k) {
#ifdef __SYNTHESIS__
#pragma HLS PIPELINE II=1
#endif
                x_tile[ic][k] = ws_ddr[xb_w + k];
            }
        }

        for (int oc = 0; oc < C_out; ++oc) {
#ifdef __SYNTHESIS__
#pragma HLS LOOP_TRIPCOUNT min=1 max=64 avg=32
#endif
            const int wb = w_off + oc * C_in;
            for (int ic = 0; ic < C_in; ++ic) {
#ifdef __SYNTHESIS__
#pragma HLS LOOP_TRIPCOUNT min=16 max=96 avg=32
#pragma HLS PIPELINE II=1
#endif
                w_loc[ic] = TBD_W_ROM[wb + ic];
            }
            const uint32_t m_oc = TBD_M_ROM[m_off + oc];
            const int32_t  b_oc = TBD_B_ROM[b_off + oc];

            if (has_res) {
                const int rb_w = r_off_w + oc * N_w + n0_w;
                for (int k = 0; k < TBD_PW_TILE_W64; ++k) {
#ifdef __SYNTHESIS__
#pragma HLS PIPELINE II=1
#endif
                    uint64_t w = ws_ddr[rb_w + k];
                    res_tile[4 * k + 0] = unpack_i16(w, 0);
                    res_tile[4 * k + 1] = unpack_i16(w, 1);
                    res_tile[4 * k + 2] = unpack_i16(w, 2);
                    res_tile[4 * k + 3] = unpack_i16(w, 3);
                }
            }

            int32_t acc_tile[TBD_PW_TILE_N];
            for (int tn = 0; tn < TBD_PW_TILE_N; ++tn) {
#ifdef __SYNTHESIS__
#pragma HLS PIPELINE II=1
#endif
                acc_tile[tn] = 0;
            }

            for (int ic0 = 0; ic0 < C_in; ic0 += TBD_HLS_UNROLL) {
#ifdef __SYNTHESIS__
#pragma HLS LOOP_TRIPCOUNT min=1 max=6 avg=2
#endif
                for (int tn = 0; tn < TBD_PW_TILE_N; ++tn) {
#ifdef __SYNTHESIS__
#pragma HLS PIPELINE II=1
#endif
                    int32_t lane_sum = 0;
                    for (int u = 0; u < TBD_HLS_UNROLL; ++u) {
#ifdef __SYNTHESIS__
#pragma HLS UNROLL
#endif
                        int ic = ic0 + u;
                        if (ic < C_in) {
                            lane_sum += (int32_t)unpack_i16(x_tile[ic][tn >> 2], tn & 3) * (int32_t)w_loc[ic];
                        }
                    }
                    acc_tile[tn] += lane_sum;
                }
            }

            for (int tn = 0; tn < TBD_PW_TILE_N; ++tn) {
#ifdef __SYNTHESIS__
#pragma HLS PIPELINE II=1
#endif
                int16_t v = rescale_q10_i32(acc_tile[tn], m_oc, b_oc);
                if (has_res) {
                    v = clamp_i16_hls((int64_t)v + (int64_t)res_tile[tn]);
                }
                y_tile[tn] = apply_relu ? relu16_q10_hls(v) : v;
            }

            if (to_y_out) {
                for (int k = 0; k < TBD_PW_TILE_W64; ++k) {
#ifdef __SYNTHESIS__
#pragma HLS PIPELINE II=1
#endif
                    y_out_q10[n0_w + k] = pack4_i16(
                        y_tile[4 * k + 0], y_tile[4 * k + 1],
                        y_tile[4 * k + 2], y_tile[4 * k + 3]
                    );
                }
            } else {
                const int yb_w = y_off_w + oc * N_w + n0_w;
                for (int k = 0; k < TBD_PW_TILE_W64; ++k) {
#ifdef __SYNTHESIS__
#pragma HLS PIPELINE II=1
#endif
                    ws_ddr[yb_w + k] = pack4_i16(
                        y_tile[4 * k + 0], y_tile[4 * k + 1],
                        y_tile[4 * k + 2], y_tile[4 * k + 3]
                    );
                }
            }
        }
    }
}

static void upsample2x_nearest_hls(
    uint64_t *ws_ddr,
    int x_off,
    int y_off,
    int C, int H_in, int W_in
) {
#ifdef __SYNTHESIS__
#pragma HLS INLINE off
#endif
    uint64_t out_row[16];

    const int W_in_w   = W_in >> 2;
    const int W_out_w  = (W_in * 2) >> 2;
    const int HW_in_w  = (H_in * W_in) >> 2;
    const int HW_out_w = (H_in * 2 * W_in * 2) >> 2;
    const int x_off_w  = x_off >> 2;
    const int y_off_w  = y_off >> 2;

    for (int c = 0; c < C; ++c) {
#ifdef __SYNTHESIS__
#pragma HLS LOOP_TRIPCOUNT min=32 max=64 avg=48
#endif
        for (int r = 0; r < H_in; ++r) {
#ifdef __SYNTHESIS__
#pragma HLS LOOP_TRIPCOUNT min=16 max=32 avg=24
#endif
            const int xb_w = x_off_w + c * HW_in_w + r * W_in_w;
            for (int k = 0; k < W_in_w; ++k) {
#ifdef __SYNTHESIS__
#pragma HLS LOOP_TRIPCOUNT min=4 max=8 avg=6
#pragma HLS PIPELINE II=1
#endif
                uint64_t w = ws_ddr[xb_w + k];
                int16_t a0 = unpack_i16(w, 0);
                int16_t a1 = unpack_i16(w, 1);
                int16_t a2 = unpack_i16(w, 2);
                int16_t a3 = unpack_i16(w, 3);
                out_row[2 * k + 0] = pack4_i16(a0, a0, a1, a1);
                out_row[2 * k + 1] = pack4_i16(a2, a2, a3, a3);
            }
            const int y0_w = y_off_w + c * HW_out_w + (2 * r) * W_out_w;
            const int y1_w = y_off_w + c * HW_out_w + (2 * r + 1) * W_out_w;
            for (int k = 0; k < W_out_w; ++k) {
#ifdef __SYNTHESIS__
#pragma HLS LOOP_TRIPCOUNT min=8 max=16 avg=12
#pragma HLS PIPELINE II=1
#endif
                ws_ddr[y0_w + k] = out_row[k];
            }
            for (int k = 0; k < W_out_w; ++k) {
#ifdef __SYNTHESIS__
#pragma HLS LOOP_TRIPCOUNT min=8 max=16 avg=12
#pragma HLS PIPELINE II=1
#endif
                ws_ddr[y1_w + k] = out_row[k];
            }
        }
    }
}

void tbd_2p1d_infer_q10_hls(
    const uint64_t x_in_q10[(TBD_N_CPI * TBD_H * TBD_W) / 4],
    uint64_t y_out_q10[(TBD_H * TBD_W) / 4],
    uint64_t ws_ddr[TBD_WS_ELEMS / 4]
) {
#ifdef __SYNTHESIS__
#pragma HLS INTERFACE mode=s_axilite port=return bundle=CTRL
#pragma HLS INTERFACE mode=m_axi port=x_in_q10  bundle=GMEM_IO depth=8192   offset=slave max_read_burst_length=64 max_write_burst_length=64 num_read_outstanding=16 num_write_outstanding=16
#pragma HLS INTERFACE mode=m_axi port=y_out_q10 bundle=GMEM_IO depth=1024   offset=slave max_read_burst_length=64 max_write_burst_length=64 num_read_outstanding=16 num_write_outstanding=16
#pragma HLS INTERFACE mode=m_axi port=ws_ddr    bundle=GMEM_WS depth=712704 offset=slave max_read_burst_length=64 max_write_burst_length=64 num_read_outstanding=16 num_write_outstanding=16
#pragma HLS BIND_STORAGE variable=TBD_W_ROM type=rom_1p impl=bram
#pragma HLS BIND_STORAGE variable=TBD_M_ROM type=rom_1p impl=bram
#pragma HLS BIND_STORAGE variable=TBD_B_ROM type=rom_1p impl=bram
#pragma HLS ALLOCATION function instances=dw_spatial_hls limit=1
#pragma HLS ALLOCATION function instances=dw_temporal_hls limit=1
#pragma HLS ALLOCATION function instances=pw_conv_hls limit=1
#pragma HLS ALLOCATION function instances=upsample2x_nearest_hls limit=1
#pragma HLS ALLOCATION function instances=burst_copy_i16 limit=1
#endif

    /* 1. (2+1)D Stem: (1, 8, 64, 64) -> (C1, 8, 64, 64) */
    dw_spatial_hls(x_in_q10, ws_ddr, 1, 0, OFF_T1A, TBD_C1, 8, 64, 64, 1, OFF_STEM_S_W, OFF_STEM_S_M, OFF_STEM_S_B);
    dw_temporal_hls(ws_ddr, OFF_T1A, OFF_T1B, TBD_C1, 8, 64, 64, 3, 1, 1, OFF_STEM_T_W, OFF_STEM_T_M, OFF_STEM_T_B);
    pw_conv_hls(ws_ddr, y_out_q10, 0, OFF_T1B, 0, 0, OFF_E1, TBD_C1, TBD_C1, 8 * 64 * 64, OFF_STEM_P_W, OFF_STEM_P_M, OFF_STEM_P_B, 1);

    /* 2. Enc1 */
    dw_spatial_hls(x_in_q10, ws_ddr, 0, OFF_E1, OFF_T1A, TBD_C1, 8, 64, 64, 1, OFF_ENC1_0_DW_S_W, OFF_ENC1_0_DW_S_M, OFF_ENC1_0_DW_S_B);
    dw_temporal_hls(ws_ddr, OFF_T1A, OFF_T1B, TBD_C1, 8, 64, 64, 3, 1, 1, OFF_ENC1_0_DW_T_W, OFF_ENC1_0_DW_T_M, OFF_ENC1_0_DW_T_B);
    pw_conv_hls(ws_ddr, y_out_q10, 0, OFF_T1B, OFF_E1, 1, OFF_T1A, TBD_C1, TBD_C1, 8 * 64 * 64, OFF_ENC1_0_PW_W, OFF_ENC1_0_PW_M, OFF_ENC1_0_PW_B, 1);

    dw_spatial_hls(x_in_q10, ws_ddr, 0, OFF_T1A, OFF_T1B, TBD_C1, 8, 64, 64, 1, OFF_ENC1_1_DW_S_W, OFF_ENC1_1_DW_S_M, OFF_ENC1_1_DW_S_B);
    dw_temporal_hls(ws_ddr, OFF_T1B, OFF_E1, TBD_C1, 8, 64, 64, 3, 1, 1, OFF_ENC1_1_DW_T_W, OFF_ENC1_1_DW_T_M, OFF_ENC1_1_DW_T_B);
    pw_conv_hls(ws_ddr, y_out_q10, 0, OFF_E1, OFF_T1A, 1, OFF_T1B, TBD_C1, TBD_C1, 8 * 64 * 64, OFF_ENC1_1_PW_W, OFF_ENC1_1_PW_M, OFF_ENC1_1_PW_B, 1);
    burst_copy_i16(ws_ddr, OFF_E1, OFF_T1B, TBD_C1 * 8 * 64 * 64);

    /* 3. Down1 */
    dw_spatial_hls(x_in_q10, ws_ddr, 0, OFF_E1, OFF_T1A, TBD_C1, 8, 64, 64, 2, OFF_DOWN1_DW_S_W, OFF_DOWN1_DW_S_M, OFF_DOWN1_DW_S_B);
    dw_temporal_hls(ws_ddr, OFF_T1A, OFF_T1B, TBD_C1, 8, 32, 32, 3, 2, 1, OFF_DOWN1_DW_T_W, OFF_DOWN1_DW_T_M, OFF_DOWN1_DW_T_B);
    pw_conv_hls(ws_ddr, y_out_q10, 0, OFF_T1B, 0, 0, OFF_E2, TBD_C1, TBD_C2, 4 * 32 * 32, OFF_DOWN1_PW_W, OFF_DOWN1_PW_M, OFF_DOWN1_PW_B, 1);

    /* 4. Enc2 */
    dw_spatial_hls(x_in_q10, ws_ddr, 0, OFF_E2, OFF_T2A, TBD_C2, 4, 32, 32, 1, OFF_ENC2_0_DW_S_W, OFF_ENC2_0_DW_S_M, OFF_ENC2_0_DW_S_B);
    dw_temporal_hls(ws_ddr, OFF_T2A, OFF_T2B, TBD_C2, 4, 32, 32, 3, 1, 1, OFF_ENC2_0_DW_T_W, OFF_ENC2_0_DW_T_M, OFF_ENC2_0_DW_T_B);
    pw_conv_hls(ws_ddr, y_out_q10, 0, OFF_T2B, OFF_E2, 1, OFF_T2A, TBD_C2, TBD_C2, 4 * 32 * 32, OFF_ENC2_0_PW_W, OFF_ENC2_0_PW_M, OFF_ENC2_0_PW_B, 1);

    dw_spatial_hls(x_in_q10, ws_ddr, 0, OFF_T2A, OFF_T2B, TBD_C2, 4, 32, 32, 1, OFF_ENC2_1_DW_S_W, OFF_ENC2_1_DW_S_M, OFF_ENC2_1_DW_S_B);
    dw_temporal_hls(ws_ddr, OFF_T2B, OFF_E2, TBD_C2, 4, 32, 32, 3, 1, 1, OFF_ENC2_1_DW_T_W, OFF_ENC2_1_DW_T_M, OFF_ENC2_1_DW_T_B);
    pw_conv_hls(ws_ddr, y_out_q10, 0, OFF_E2, OFF_T2A, 1, OFF_T2B, TBD_C2, TBD_C2, 4 * 32 * 32, OFF_ENC2_1_PW_W, OFF_ENC2_1_PW_M, OFF_ENC2_1_PW_B, 1);
    burst_copy_i16(ws_ddr, OFF_E2, OFF_T2B, TBD_C2 * 4 * 32 * 32);

    /* 5. Down2 */
    dw_spatial_hls(x_in_q10, ws_ddr, 0, OFF_E2, OFF_T2A, TBD_C2, 4, 32, 32, 2, OFF_DOWN2_DW_S_W, OFF_DOWN2_DW_S_M, OFF_DOWN2_DW_S_B);
    dw_temporal_hls(ws_ddr, OFF_T2A, OFF_T2B, TBD_C2, 4, 16, 16, 3, 2, 1, OFF_DOWN2_DW_T_W, OFF_DOWN2_DW_T_M, OFF_DOWN2_DW_T_B);
    pw_conv_hls(ws_ddr, y_out_q10, 0, OFF_T2B, 0, 0, OFF_E3, TBD_C2, TBD_C3, 2 * 16 * 16, OFF_DOWN2_PW_W, OFF_DOWN2_PW_M, OFF_DOWN2_PW_B, 1);

    /* 6. Enc3 */
    dw_spatial_hls(x_in_q10, ws_ddr, 0, OFF_E3, OFF_T3A, TBD_C3, 2, 16, 16, 1, OFF_ENC3_0_DW_S_W, OFF_ENC3_0_DW_S_M, OFF_ENC3_0_DW_S_B);
    dw_temporal_hls(ws_ddr, OFF_T3A, OFF_T3B, TBD_C3, 2, 16, 16, 3, 1, 1, OFF_ENC3_0_DW_T_W, OFF_ENC3_0_DW_T_M, OFF_ENC3_0_DW_T_B);
    pw_conv_hls(ws_ddr, y_out_q10, 0, OFF_T3B, OFF_E3, 1, OFF_T3A, TBD_C3, TBD_C3, 2 * 16 * 16, OFF_ENC3_0_PW_W, OFF_ENC3_0_PW_M, OFF_ENC3_0_PW_B, 1);

    dw_spatial_hls(x_in_q10, ws_ddr, 0, OFF_T3A, OFF_T3B, TBD_C3, 2, 16, 16, 1, OFF_ENC3_1_DW_S_W, OFF_ENC3_1_DW_S_M, OFF_ENC3_1_DW_S_B);
    dw_temporal_hls(ws_ddr, OFF_T3B, OFF_E3, TBD_C3, 2, 16, 16, 3, 1, 1, OFF_ENC3_1_DW_T_W, OFF_ENC3_1_DW_T_M, OFF_ENC3_1_DW_T_B);
    pw_conv_hls(ws_ddr, y_out_q10, 0, OFF_E3, OFF_T3A, 1, OFF_T3B, TBD_C3, TBD_C3, 2 * 16 * 16, OFF_ENC3_1_PW_W, OFF_ENC3_1_PW_M, OFF_ENC3_1_PW_B, 1);
    burst_copy_i16(ws_ddr, OFF_E3, OFF_T3B, TBD_C3 * 2 * 16 * 16);

    /* 7. Factorized Temporal Collapses */
    dw_temporal_hls(ws_ddr, OFF_E3, OFF_B2D_TMP, TBD_C3, 2, 16, 16, 2, 1, 0, OFF_BOT_T_W, OFF_BOT_T_M, OFF_BOT_T_B);
    dw_spatial_hls(x_in_q10, ws_ddr, 0, OFF_B2D_TMP, OFF_B2D, TBD_C3, 1, 16, 16, 1, OFF_BOT_S_W, OFF_BOT_S_M, OFF_BOT_S_B);
    pw_conv_hls(ws_ddr, y_out_q10, 0, OFF_B2D, 0, 0, OFF_B2D_TMP, TBD_C3, TBD_C3, 16 * 16, OFF_BOT_P_W, OFF_BOT_P_M, OFF_BOT_P_B, 1);

    dw_temporal_hls(ws_ddr, OFF_E2, OFF_S2_TMP, TBD_C2, 4, 32, 32, 4, 1, 0, OFF_SKIP2_T_W, OFF_SKIP2_T_M, OFF_SKIP2_T_B);
    pw_conv_hls(ws_ddr, y_out_q10, 0, OFF_S2_TMP, 0, 0, OFF_S2, TBD_C2, TBD_C2, 32 * 32, OFF_SKIP2_P_W, OFF_SKIP2_P_M, OFF_SKIP2_P_B, 1);

    dw_temporal_hls(ws_ddr, OFF_E1, OFF_S1_TMP, TBD_C1, 8, 64, 64, 8, 1, 0, OFF_SKIP1_T_W, OFF_SKIP1_T_M, OFF_SKIP1_T_B);
    pw_conv_hls(ws_ddr, y_out_q10, 0, OFF_S1_TMP, 0, 0, OFF_S1, TBD_C1, TBD_C1, 64 * 64, OFF_SKIP1_P_W, OFF_SKIP1_P_M, OFF_SKIP1_P_B, 1);

    /* 8. Decoder Stage 2 */
    upsample2x_nearest_hls(ws_ddr, OFF_B2D_TMP, OFF_CAT2, TBD_C3, 16, 16);
    burst_copy_i16(ws_ddr, OFF_CAT2 + TBD_C3 * 32 * 32, OFF_S2, TBD_C2 * 32 * 32);
    pw_conv_hls(ws_ddr, y_out_q10, 0, OFF_CAT2, 0, 0, OFF_D2, TBD_C3 + TBD_C2, TBD_C2, 32 * 32, OFF_DEC2_PROJ_W, OFF_DEC2_PROJ_M, OFF_DEC2_PROJ_B, 1);

    dw_spatial_hls(x_in_q10, ws_ddr, 0, OFF_D2, OFF_D2_TMP, TBD_C2, 1, 32, 32, 1, OFF_DEC2_0_DW_W, OFF_DEC2_0_DW_M, OFF_DEC2_0_DW_B);
    pw_conv_hls(ws_ddr, y_out_q10, 0, OFF_D2_TMP, OFF_D2, 1, OFF_S2_TMP, TBD_C2, TBD_C2, 32 * 32, OFF_DEC2_0_PW_W, OFF_DEC2_0_PW_M, OFF_DEC2_0_PW_B, 1);

    dw_spatial_hls(x_in_q10, ws_ddr, 0, OFF_S2_TMP, OFF_D2_TMP, TBD_C2, 1, 32, 32, 1, OFF_DEC2_1_DW_W, OFF_DEC2_1_DW_M, OFF_DEC2_1_DW_B);
    pw_conv_hls(ws_ddr, y_out_q10, 0, OFF_D2_TMP, OFF_S2_TMP, 1, OFF_D2, TBD_C2, TBD_C2, 32 * 32, OFF_DEC2_1_PW_W, OFF_DEC2_1_PW_M, OFF_DEC2_1_PW_B, 1);

    /* 9. Decoder Stage 1 */
    upsample2x_nearest_hls(ws_ddr, OFF_D2, OFF_CAT1, TBD_C2, 32, 32);
    burst_copy_i16(ws_ddr, OFF_CAT1 + TBD_C2 * 64 * 64, OFF_S1, TBD_C1 * 64 * 64);
    for (int c = 0; c < TBD_C1; ++c) {
        burst_copy_i16(
            ws_ddr,
            OFF_CAT1 + (TBD_C2 + TBD_C1 + c) * 64 * 64,
            OFF_E1 + (c * 8 + 7) * 64 * 64,
            64 * 64
        );
    }
    pw_conv_hls(ws_ddr, y_out_q10, 0, OFF_CAT1, 0, 0, OFF_D1, TBD_C2 + TBD_C1 + TBD_C1, TBD_C1, 64 * 64, OFF_DEC1_PROJ_W, OFF_DEC1_PROJ_M, OFF_DEC1_PROJ_B, 1);

    dw_spatial_hls(x_in_q10, ws_ddr, 0, OFF_D1, OFF_D1_TMP, TBD_C1, 1, 64, 64, 1, OFF_DEC1_0_DW_W, OFF_DEC1_0_DW_M, OFF_DEC1_0_DW_B);
    pw_conv_hls(ws_ddr, y_out_q10, 0, OFF_D1_TMP, OFF_D1, 1, OFF_S1_TMP, TBD_C1, TBD_C1, 64 * 64, OFF_DEC1_0_PW_W, OFF_DEC1_0_PW_M, OFF_DEC1_0_PW_B, 1);

    dw_spatial_hls(x_in_q10, ws_ddr, 0, OFF_S1_TMP, OFF_D1_TMP, TBD_C1, 1, 64, 64, 1, OFF_DEC1_1_DW_W, OFF_DEC1_1_DW_M, OFF_DEC1_1_DW_B);
    pw_conv_hls(ws_ddr, y_out_q10, 0, OFF_D1_TMP, OFF_S1_TMP, 1, OFF_D1, TBD_C1, TBD_C1, 64 * 64, OFF_DEC1_1_PW_W, OFF_DEC1_1_PW_M, OFF_DEC1_1_PW_B, 1);

    /* 10. Detection Head */
    dw_spatial_hls(x_in_q10, ws_ddr, 0, OFF_D1, OFF_D1_TMP, TBD_C1, 1, 64, 64, 1, OFF_HEAD_DW_W, OFF_HEAD_DW_M, OFF_HEAD_DW_B);
    pw_conv_hls(ws_ddr, y_out_q10, 0, OFF_D1_TMP, 0, 0, OFF_S1_TMP, TBD_C1, TBD_C1, 64 * 64, OFF_HEAD_PW_W, OFF_HEAD_PW_M, OFF_HEAD_PW_B, 1);
    pw_conv_hls(ws_ddr, y_out_q10, 1, OFF_S1_TMP, 0, 0, 0, TBD_C1, 1, 64 * 64, OFF_HEAD_OUT_W, OFF_HEAD_OUT_M, OFF_HEAD_OUT_B, 0);
}
