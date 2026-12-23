/*
 * ZUBoard 1CG Stage 1 v4 Level 2/3 — Cortex-R5F SO(3) ESKF + Causal INT8 AI-IMU
 * 1D-CNN + MikroE 6DOF IMU Click SPI Master Real-Time Runner.
 */

#include "imu_nav_runner.h"
#include "ipc_seqlock.h"
#include "r5f_gnc_flight_computer.h"
#if defined(__arm__) && !defined(R5F_GNC_HOST_TEST)
#include "r5f_hal.h"
#endif
#include <math.h>
#include <stddef.h>
#include <string.h>

/* Static zero-malloc Stage 1 v6 GNC flight computer instance (used when IMU_NAV_FLAG_GNC_FC_EN set) */
static r5f_gnc_fc_t             g_gnc_fc;
static r5f_gnc_fc_output_t      g_gnc_out;
static r5f_booster_plant_6dof_t g_plant_6dof;
static uint32_t                 g_gnc_step_d10us_last;
static uint32_t                 g_gnc_step_d10us_max;
static bool                     g_gnc_active;

static inline float u32_bits_to_f32(uint32_t bits) {
    float val;
    memcpy(&val, &bits, sizeof(val));
    return val;
}

static inline uint32_t f32_to_u32_bits(float val) {
    uint32_t bits;
    memcpy(&bits, &val, sizeof(bits));
    return bits;
}

/* Singularity-free Shepperd extraction of Hamilton quaternion [w, x, y, z] from row-major 3x3 SO(3) matrix */
static void rotmat_f32_to_quat_f64(const float R[9], double q_out[4]) {
    const float r00 = R[0], r01 = R[1], r02 = R[2];
    const float r10 = R[3], r11 = R[4], r12 = R[5];
    const float r20 = R[6], r21 = R[7], r22 = R[8];
    const float tr  = r00 + r11 + r22;
    float qw, qx, qy, qz;

    if (tr > 0.0f) {
        float s = 2.0f * sqrtf(tr + 1.0f);
        float inv_s = 1.0f / s;
        qw = 0.25f * s;
        qx = (r21 - r12) * inv_s;
        qy = (r02 - r20) * inv_s;
        qz = (r10 - r01) * inv_s;
    } else if (r00 >= r11 && r00 >= r22) {
        float s = 2.0f * sqrtf(fmaxf(1.0f + r00 - r11 - r22, 1e-12f));
        float inv_s = 1.0f / s;
        qw = (r21 - r12) * inv_s;
        qx = 0.25f * s;
        qy = (r01 + r10) * inv_s;
        qz = (r02 + r20) * inv_s;
    } else if (r11 >= r22) {
        float s = 2.0f * sqrtf(fmaxf(1.0f + r11 - r00 - r22, 1e-12f));
        float inv_s = 1.0f / s;
        qw = (r02 - r20) * inv_s;
        qx = (r01 + r10) * inv_s;
        qy = 0.25f * s;
        qz = (r12 + r21) * inv_s;
    } else {
        float s = 2.0f * sqrtf(fmaxf(1.0f + r22 - r00 - r11, 1e-12f));
        float inv_s = 1.0f / s;
        qw = (r10 - r01) * inv_s;
        qx = (r02 + r20) * inv_s;
        qy = (r12 + r21) * inv_s;
        qz = 0.25f * s;
    }
    if (qw < 0.0f) {
        qw = -qw; qx = -qx; qy = -qy; qz = -qz;
    }
    float n = sqrtf(qw * qw + qx * qx + qy * qy + qz * qz);
    if (n > 1e-9f) {
        float inv_n = 1.0f / n;
        q_out[0] = (double)(qw * inv_n);
        q_out[1] = (double)(qx * inv_n);
        q_out[2] = (double)(qy * inv_n);
        q_out[3] = (double)(qz * inv_n);
    } else {
        q_out[0] = 1.0; q_out[1] = 0.0; q_out[2] = 0.0; q_out[3] = 0.0;
    }
}

static inline uint32_t gnc_timer_ticks_u32(const imu_nav_runner_t *r) {
#if defined(__arm__) && !defined(R5F_GNC_HOST_TEST)
    (void)r;
    return r5f_get_time_u32(); /* 100 MHz TTC (10 ns/tick) */
#else
    return (r->time_us_fn != NULL) ? (r->time_us_fn() * 100U) : 0U; /* Host us -> 10 ns ticks */
#endif
}

#define IMU_PI_F64               3.14159265358979323846
#define IMU_AI_ZUPT_THRESH       0.65
#define IMU_SPI_POLL_ITERS       20000U

/* ICM-42688-P (MikroE 6DOF IMU 14 Click) registers */
#define ICM_REG_INT_CONFIG       0x14U
#define ICM_REG_PWR_MGMT0        0x4EU
#define ICM_REG_GYRO_CONFIG0     0x4FU
#define ICM_REG_ACCEL_CONFIG0    0x50U
#define ICM_REG_INT_SOURCE0      0x65U
#define ICM_REG_WHO_AM_I         0x75U
#define ICM_WHO_AM_I_VAL         0x47U
#define ICM_BURST_CMD_TEMP_GYRO  0x9DU /* 0x1D | 0x80: TEMP, AX, AY, AZ, GX, GY, GZ (BE) */

/* LSM6DSO (MikroE 6DOF IMU 11 Click) registers */
#define LSM_REG_INT1_CTRL        0x0DU
#define LSM_REG_WHO_AM_I         0x0FU
#define LSM_REG_CTRL1_XL         0x10U
#define LSM_REG_CTRL2_G          0x11U
#define LSM_REG_CTRL3_C          0x12U
#define LSM_WHO_AM_I_VAL         0x6CU
#define LSM_BURST_CMD_OUT_TEMP   0xA0U /* 0x20 | 0x80: TEMP, GX, GY, GZ, AX, AY, AZ (LE) */

static inline uint32_t now_us(const imu_nav_runner_t *r) {
    return (r->time_us_fn != NULL) ? r->time_us_fn() : 0U;
}

static inline int16_t unpack_s16_lo(uint32_t w) {
    return (int16_t)(uint16_t)(w & 0xFFFFU);
}

static inline int16_t unpack_s16_hi(uint32_t w) {
    return (int16_t)(uint16_t)((w >> 16) & 0xFFFFU);
}

static void ai_reset_defaults(ai_imu_cnn_out_t *out) {
    out->q_acc_mult  = 1.0;
    out->q_gyr_mult  = 1.0;
    out->r_nhc_mult  = 1.0;
    out->r_grav_mult = 1.0;
    out->p_zupt      = 0.0;
    for (int k = 0; k < AI_IMU_OUT_CH; ++k) {
        out->raw_q10[k] = 0;
    }
}

/* Manual 16-bit SPI register transaction via sv_imu_spi_master */
static uint8_t spi_manual_xfer(const imu_nav_runner_t *r, uint8_t cmd_byte, uint8_t tx_data) {
    if (!r->spi_hw_present || r->mmio_rd_fn == NULL || r->mmio_wr_fn == NULL) {
        return 0xFFU;
    }
    uint32_t tx_word = (((uint32_t)cmd_byte) << 8) | (uint32_t)tx_data;
    r->mmio_wr_fn(r->spi_base_addr, IMU_SPI_REG_TX_CMD, tx_word);

    for (uint32_t i = 0U; i < IMU_SPI_POLL_ITERS; ++i) {
        uint32_t st = r->mmio_rd_fn(r->spi_base_addr, IMU_SPI_REG_STATUS);
        if ((st & 0x01U) == 0U && (st & 0x02U) != 0U) {
            break;
        }
    }
    return (uint8_t)(r->mmio_rd_fn(r->spi_base_addr, IMU_SPI_REG_RX_DATA) & 0xFFU);
}

static uint8_t spi_reg_read8(const imu_nav_runner_t *r, uint8_t reg_addr) {
    return spi_manual_xfer(r, (uint8_t)(reg_addr | 0x80U), 0x00U);
}

static void spi_reg_write8(const imu_nav_runner_t *r, uint8_t reg_addr, uint8_t val) {
    (void)spi_manual_xfer(r, (uint8_t)(reg_addr & 0x7FU), val);
}

static void spi_probe_and_configure(imu_nav_runner_t *r) {
    r->spi_hw_present  = false;
    r->spi_chip_online = false;
    r->spi_chip_type   = IMU_CHIP_NONE;
    r->spi_whoami_icm  = 0x00U;
    r->spi_whoami_lsm  = 0x00U;

    if (r->mmio_rd_fn == NULL || r->mmio_wr_fn == NULL) {
        return;
    }

    uint32_t ver = r->mmio_rd_fn(r->spi_base_addr, IMU_SPI_REG_VERSION);
    if (ver != IMU_SPI_EXPECTED_VER) {
        return;
    }
    r->spi_hw_present = true;

    /* Enable SPI Mode 3 (CPOL=1, CPHA=1), rst_n=1, clk_div=19 (~5 MHz @ 200 MHz aclk) */
    uint32_t ctrl_base = (1U << 0)      /* en */
                       | (1U << 2)      /* cpol = 1 */
                       | (1U << 3)      /* cpha = 1 */
                       | (1U << 6)      /* imu_rst_n_o = 1 (out of reset) */
                       | (19U << 8)     /* clk_div = 19 -> 200 MHz / 40 = 5 MHz */
                       | ((uint32_t)ICM_BURST_CMD_TEMP_GYRO << 16);
    r->mmio_wr_fn(r->spi_base_addr, IMU_SPI_REG_CTRL, ctrl_base);

    /* Probe ICM-42688-P (MikroE 6DOF IMU 14 Click) */
    uint8_t who_icm = spi_reg_read8(r, ICM_REG_WHO_AM_I);
    r->spi_whoami_icm = who_icm;
    if (who_icm == ICM_WHO_AM_I_VAL) {
        /* Low-noise Accel + Gyro, +-16g / +-2000 dps @ 100 Hz ODR, DRDY push-pull INT1 */
        spi_reg_write8(r, ICM_REG_PWR_MGMT0,    0x0FU);
        spi_reg_write8(r, ICM_REG_GYRO_CONFIG0, 0x08U); /* +-2000 dps, 100 Hz */
        spi_reg_write8(r, ICM_REG_ACCEL_CONFIG0,0x08U); /* +-16 g, 100 Hz */
        spi_reg_write8(r, ICM_REG_INT_CONFIG,   0x03U); /* INT1 active-high push-pull */
        spi_reg_write8(r, ICM_REG_INT_SOURCE0,  0x08U); /* UI_DRDY_INT1_EN */

        /* Enable autonomous DRDY-triggered big-endian 15-byte burst */
        r->mmio_wr_fn(r->spi_base_addr, IMU_SPI_REG_CTRL, ctrl_base | (1U << 1));
        r->spi_chip_type   = IMU_CHIP_ICM42688P;
        r->spi_chip_online = true;
        r->spi_acc_scale   = (16.0 * SO3_ESKF_G0) / 32768.0;
        r->spi_gyr_scale   = (2000.0 * (IMU_PI_F64 / 180.0)) / 32768.0;
        return;
    }

    /* Fallback probe: LSM6DSO (MikroE 6DOF IMU 11 Click) */
    uint8_t who_lsm = spi_reg_read8(r, LSM_REG_WHO_AM_I);
    r->spi_whoami_lsm = who_lsm;
    if (who_lsm == LSM_WHO_AM_I_VAL) {
        spi_reg_write8(r, LSM_REG_CTRL3_C,  0x44U); /* BDU=1, IF_INC=1 */
        spi_reg_write8(r, LSM_REG_CTRL1_XL, 0x44U); /* 104 Hz, +-16 g */
        spi_reg_write8(r, LSM_REG_CTRL2_G,  0x4CU); /* 104 Hz, +-2000 dps */
        spi_reg_write8(r, LSM_REG_INT1_CTRL,0x03U); /* INT1_DRDY_XL | INT1_DRDY_G */

        uint32_t ctrl_lsm = (1U << 0)
                          | (1U << 1)   /* auto_burst_en */
                          | (1U << 2)   /* cpol */
                          | (1U << 3)   /* cpha */
                          | (1U << 5)   /* little_endian = 1 */
                          | (1U << 6)   /* imu_rst_n_o = 1 */
                          | (19U << 8)
                          | ((uint32_t)LSM_BURST_CMD_OUT_TEMP << 16);
        r->mmio_wr_fn(r->spi_base_addr, IMU_SPI_REG_CTRL, ctrl_lsm);
        r->spi_chip_type   = IMU_CHIP_LSM6DSO;
        r->spi_chip_online = true;
        r->spi_acc_scale   = (16.0 * SO3_ESKF_G0) / 32768.0;
        r->spi_gyr_scale   = (2000.0 * (IMU_PI_F64 / 180.0)) / 32768.0;
    }
}

static void record_ai_slice_time(imu_nav_runner_t *r, uint32_t t0_us) {
    uint32_t dt = now_us(r) - t0_us;
    r->ai_slice_last_us = dt;
    if (dt > r->ai_slice_max_us) {
        r->ai_slice_max_us = dt;
    }
}

/* Execute exactly ONE pending AI-IMU CNN slice (keeps per-tick WCET <250 us). */
static void run_one_ai_slice(imu_nav_runner_t *r) {
    if (r->ai_slice_stage == 0U) {
        return;
    }
    uint32_t t0 = now_us(r);
    switch (r->ai_slice_stage) {
        case 1U:
            ai_imu_cnn_layer1_q10(&r->cnn);
            r->ai_slice_stage = 2U;
            break;
        case 2U:
            ai_imu_cnn_layer2_q10(&r->cnn);
            r->ai_slice_stage = 3U;
            break;
        case 3U:
            ai_imu_cnn_layer3_q10(&r->cnn);
            r->ai_slice_stage = 4U;
            break;
        case 4U:
            ai_imu_cnn_layer4_part_q10(&r->cnn, 0U);
            r->ai_slice_stage = 5U;
            break;
        case 5U:
            ai_imu_cnn_layer4_part_q10(&r->cnn, 1U);
            r->ai_slice_stage = r->ai_head_pending ? 6U : 0U;
            break;
        case 6U: {
            int16_t raw_q10[AI_IMU_OUT_CH];
            ai_imu_cnn_head_q10(&r->cnn, raw_q10);
            ai_imu_cnn_decode_outputs(raw_q10, &r->cnn_out);
            r->ai_eval_count++;
            r->ai_head_pending = false;
            r->ai_slice_stage  = 0U;
            break;
        }
        default:
            r->ai_slice_stage = 0U;
            break;
    }
    record_ai_slice_time(r, t0);
}

/* Drain any unfinished AI-IMU slices before pushing a new IMU sample. */
static void flush_pending_ai_slices(imu_nav_runner_t *r) {
    while (r->ai_slice_stage != 0U) {
        run_one_ai_slice(r);
    }
}

static void start_ai_sample(imu_nav_runner_t *r, const double f_curr[3], const double w_curr[3], bool eval_now) {
    flush_pending_ai_slices(r);

    uint32_t t0 = now_us(r);
    int16_t x_q10[AI_IMU_IN_CH];
    ai_imu_cnn_pack_features_q10(f_curr, w_curr, x_q10);
    ai_imu_cnn_push_input_q10(&r->cnn, x_q10);
    r->ai_head_pending = ((r->ai_sample_count % 5U) == 0U);
    r->ai_sample_count++;
    r->ai_slice_stage = 1U;
    record_ai_slice_time(r, t0);

    if (eval_now) {
        flush_pending_ai_slices(r);
    }
}

static void fill_mailbox_stage(
    imu_nav_runner_t *r,
    uint32_t          flags_cmd,
    int32_t           tcn_bias_mdph,
    int32_t           selfcal_bias_mdph,
    uint32_t          tcn_slice_max_us,
    uint32_t          loop_wcet_us,
    uint32_t          pl_status,
    bool              tcn_active,
    bool              slew_hold,
    bool              zupt_applied,
    int16_t           spi_temp_raw
) {
    double pos_std[3], att_std[3];
    so3_eskf_get_stds(&r->eskf, pos_std, att_std);

    uint32_t sts = 0U;
    if (r->eskf_initialized)                   sts |= IMU_STS_ESKF_LOCKED;
    if (flags_cmd & IMU_CMD_FLAG_AI_ADAPT)     sts |= IMU_STS_AI_ACTIVE;
    if (tcn_active)                            sts |= IMU_STS_TCN_ACTIVE;
    if (r->spi_chip_online)                    sts |= IMU_STS_SPI_ONLINE;
    if (zupt_applied)                          sts |= IMU_STS_ZUPT_ACTIVE;
    if (slew_hold)                             sts |= IMU_STS_SLEW_HOLD;

    imu_nav_mailbox_t *m = &r->mb_stage;
    memset(m, 0, sizeof(*m));
    m->magic             = IMU_NAV_MAILBOX_MAGIC;
    m->version           = IMU_NAV_MAILBOX_VERSION;
    m->last_step_id      = r->last_cmd_step_id;
    m->status_flags      = sts;
    m->total_steps       = r->eskf.step_count;

    for (int i = 0; i < 3; ++i) {
        m->pos_m[i]       = (float)r->eskf.p[i];
        m->vel_mps[i]     = (float)r->eskf.v[i];
        m->ba_mps2[i]     = (float)r->eskf.ba[i];
        m->bg_rads[i]     = (float)r->eskf.bg[i];
        m->pos_std_m[i]   = (float)pos_std[i];
        m->att_std_rad[i] = (float)att_std[i];
    }
    for (int i = 0; i < 4; ++i) {
        m->quat[i] = (float)r->eskf.q[i];
    }

    m->q_acc_mult        = (float)r->cnn_out.q_acc_mult;
    m->q_gyr_mult        = (float)r->cnn_out.q_gyr_mult;
    m->r_nhc_mult        = (float)r->cnn_out.r_nhc_mult;
    m->r_grav_mult       = (float)r->cnn_out.r_grav_mult;
    m->p_zupt            = (float)r->cnn_out.p_zupt;

    m->tcn_bias_mdph     = tcn_bias_mdph;
    m->selfcal_bias_mdph = selfcal_bias_mdph;
    m->eskf_last_us      = r->eskf_last_us;
    m->eskf_max_us       = r->eskf_max_us;
    m->ai_slice_last_us  = r->ai_slice_last_us;
    m->ai_slice_max_us   = r->ai_slice_max_us;
    m->tcn_slice_max_us  = tcn_slice_max_us;
    m->loop_wcet_us      = loop_wcet_us;
    m->ai_eval_count     = r->ai_eval_count;

    m->spi_sample_seq    = (uint32_t)r->spi_last_seq;
    m->spi_ts_lo         = (uint32_t)(r->spi_last_ts & 0xFFFFFFFFULL);
    m->spi_ts_hi         = (uint32_t)((r->spi_last_ts >> 32) & 0xFFFFFFFFULL);
    m->spi_temp_raw      = spi_temp_raw;
    m->spi_pad           = (int16_t)r->spi_chip_type;
    m->reserved_mid[0]   = r->spi_hw_present ? IMU_SPI_EXPECTED_VER : 0U;
    m->reserved_mid[1]   = ((uint32_t)r->spi_whoami_lsm << 8) | (uint32_t)r->spi_whoami_icm;

    for (int k = 0; k < AI_IMU_OUT_CH; ++k) {
        m->ai_raw_q10[k] = r->cnn_out.raw_q10[k];
    }
    m->pl_status = pl_status;

    if (g_gnc_active) {
        m->gnc_magic         = IMU_GNC_MAGIC;
        m->gnc_step_us_last  = g_gnc_step_d10us_last;
        m->gnc_step_us_max   = g_gnc_step_d10us_max;
        m->gnc_throttle      = g_gnc_out.throttle;
        m->gnc_gimbal_y_rad  = g_gnc_out.gimbal_y_rad;
        m->gnc_gimbal_z_rad  = g_gnc_out.gimbal_z_rad;
        m->gnc_gridfin_y_rad = g_gnc_out.gridfin_y_rad;
        m->gnc_gridfin_z_rad = g_gnc_out.gridfin_z_rad;
        m->gnc_mahalanobis_d = g_gnc_out.mahalanobis_d;
        uint32_t pflags      = g_gnc_out.phase_flags;
        if (g_plant_6dof.active) {
            pflags |= R5F_GNC_PFLAG_CLOSED_6DOF;
            float tilt_rep = g_plant_6dof.tilt_true_deg;
            float spd_rep  = sqrtf(
                g_plant_6dof.v[0] * g_plant_6dof.v[0] +
                g_plant_6dof.v[1] * g_plant_6dof.v[1] +
                g_plant_6dof.v[2] * g_plant_6dof.v[2]
            );
            if (g_plant_6dof.landed != 0U) {
                pflags  |= R5F_GNC_PFLAG_PLANT_LANDED;
                tilt_rep = g_plant_6dof.impact_tilt_deg;
                spd_rep  = g_plant_6dof.impact_speed_mps;
            }
            if (g_plant_6dof.prop_depleted != 0U) {
                pflags |= R5F_GNC_PFLAG_PROP_DEPLETED;
            }
            float tilt_q = tilt_rep * 2.5f + 0.5f; /* 0.4 deg LSB up to 102.0 deg */
            float spd_q  = spd_rep * 4.0f + 0.5f;  /* 0.25 m/s LSB up to 63.75 m/s */
            uint32_t tilt_u8 = (tilt_q <= 0.0f) ? 0U : ((tilt_q >= 255.0f) ? 255U : (uint32_t)tilt_q);
            uint32_t spd_u8  = (spd_q  <= 0.0f) ? 0U : ((spd_q  >= 255.0f) ? 255U : (uint32_t)spd_q);
            pflags = (pflags & 0x0000FFFFU) | (tilt_u8 << 16) | (spd_u8 << 24);
            m->reserved_mid[0]      = f32_to_u32_bits(g_plant_6dof.p[0]);
            m->reserved_mid[1]      = f32_to_u32_bits(g_plant_6dof.p[1]);
            m->reserved_tail_rem[0] = f32_to_u32_bits(g_plant_6dof.p[2]);
        }
        m->gnc_phase_flags = pflags;
    }

    r->mb_seq_even += 2U;
    m->seq_begin = r->mb_seq_even;
    m->seq_end   = r->mb_seq_even;
}

static void publish_mailbox(
    imu_nav_runner_t *r,
    uint32_t          flags_cmd,
    int32_t           tcn_bias_mdph,
    int32_t           selfcal_bias_mdph,
    uint32_t          tcn_slice_max_us,
    uint32_t          loop_wcet_us,
    uint32_t          pl_status,
    bool              tcn_active,
    bool              slew_hold,
    bool              zupt_applied,
    int16_t           spi_temp_raw
) {
    fill_mailbox_stage(
        r, flags_cmd, tcn_bias_mdph, selfcal_bias_mdph,
        tcn_slice_max_us, loop_wcet_us, pl_status,
        tcn_active, slew_hold, zupt_applied, spi_temp_raw
    );
    ipc_seqlock_publish(
        r->mb_addr,
        &r->mb_stage,
        sizeof(r->mb_stage),
        offsetof(imu_nav_mailbox_t, seq_begin),
        offsetof(imu_nav_mailbox_t, seq_end),
        r->mb_seq_even
    );
}

void imu_nav_runner_init(
    imu_nav_runner_t *r,
    uintptr_t         cmd_addr,
    uintptr_t         mb_addr,
    uintptr_t         spi_base_addr,
    bool              probe_spi,
    double            spi_clk_hz,
    imu_time_us_fn    time_us_fn,
    imu_mmio_rd_fn    mmio_rd_fn,
    imu_mmio_wr_fn    mmio_wr_fn
) {
    memset(r, 0, sizeof(*r));
    r->cmd_addr      = cmd_addr;
    r->mb_addr       = mb_addr;
    r->spi_base_addr = spi_base_addr;
    r->spi_clk_hz    = (spi_clk_hz > 0.0) ? spi_clk_hz : 200000000.0;
    r->time_us_fn    = time_us_fn;
    r->mmio_rd_fn    = mmio_rd_fn;
    r->mmio_wr_fn    = mmio_wr_fn;

    const double p0[3] = {0.0, 0.0, 0.0};
    const double v0[3] = {0.0, 0.0, 0.0};
    const double q0[4] = {1.0, 0.0, 0.0, 0.0};
    so3_eskf_init(&r->eskf, p0, v0, q0, 0.05, 0.005, 1e-5, 0.01, false, false);
    ai_imu_cnn_reset(&r->cnn);
    ai_reset_defaults(&r->cnn_out);

    {
        const float p0_f[3] = {0.0f, 0.0f, 0.0f};
        const float v0_f[3] = {0.0f, 0.0f, 0.0f};
        const float R0_f[9] = {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f};
        r5f_gnc_fc_init(&g_gnc_fc, NULL, p0_f, v0_f, R0_f);
        memset(&g_gnc_out, 0, sizeof(g_gnc_out));
        memset(&g_plant_6dof, 0, sizeof(g_plant_6dof));
        g_gnc_step_d10us_last = 0U;
        g_gnc_step_d10us_max  = 0U;
        g_gnc_active          = false;
    }

    r->f_prev[0] = 0.0;
    r->f_prev[1] = 0.0;
    r->f_prev[2] = SO3_ESKF_G0;
    r->eskf_initialized = true;

    if (probe_spi) {
        spi_probe_and_configure(r);
    }

    publish_mailbox(r, 0U, 0, 0, 0U, 0U, 0U, false, false, false, 0);
}

static bool poll_spi_sample(
    imu_nav_runner_t *r,
    double            w_out[3],
    double            f_out[3],
    double           *dt_out,
    int16_t          *temp_out
) {
    if (!r->spi_hw_present || r->mmio_rd_fn == NULL) {
        return false;
    }
    uint32_t st = r->mmio_rd_fn(r->spi_base_addr, IMU_SPI_REG_STATUS);
    if ((st & 0x04U) == 0U) {
        return false; /* burst_valid == 0 */
    }
    uint16_t seq = (uint16_t)((st >> 16) & 0xFFFFU);
    if (seq == r->spi_last_seq) {
        return false;
    }

    /* Atomic 6-word zero-tear snapshot: reading TS_LO (0x10) freezes 0x10..0x24 */
    uint32_t ts_lo   = r->mmio_rd_fn(r->spi_base_addr, IMU_SPI_REG_TS_LO);
    uint32_t ts_hi   = r->mmio_rd_fn(r->spi_base_addr, IMU_SPI_REG_TS_HI);
    uint32_t temp_w0 = r->mmio_rd_fn(r->spi_base_addr, IMU_SPI_REG_TEMP_AX);
    uint32_t w1_w2   = r->mmio_rd_fn(r->spi_base_addr, IMU_SPI_REG_AY_AZ);
    uint32_t w3_w4   = r->mmio_rd_fn(r->spi_base_addr, IMU_SPI_REG_GX_GY);
    uint32_t w5_seq  = r->mmio_rd_fn(r->spi_base_addr, IMU_SPI_REG_GZ_SEQ);

    uint64_t ts = (((uint64_t)ts_hi) << 32) | (uint64_t)ts_lo;
    double dt = 0.01;
    if (r->spi_last_ts != 0ULL && ts > r->spi_last_ts) {
        double dt_hw = (double)(ts - r->spi_last_ts) / r->spi_clk_hz;
        if (dt_hw > 1e-4 && dt_hw < 0.25) {
            dt = dt_hw;
        }
    }
    r->spi_last_ts  = ts;
    r->spi_last_seq = (uint16_t)(w5_seq & 0xFFFFU);
    *temp_out       = unpack_s16_hi(temp_w0);
    *dt_out         = dt;

    int16_t v0 = unpack_s16_lo(temp_w0);
    int16_t v1 = unpack_s16_hi(w1_w2);
    int16_t v2 = unpack_s16_lo(w1_w2);
    int16_t v3 = unpack_s16_hi(w3_w4);
    int16_t v4 = unpack_s16_lo(w3_w4);
    int16_t v5 = unpack_s16_hi(w5_seq);

    if (r->spi_chip_type == IMU_CHIP_LSM6DSO) {
        /* LSM6DSO burst order: TEMP, GX, GY, GZ, AX, AY, AZ */
        w_out[0] = (double)v0 * r->spi_gyr_scale;
        w_out[1] = (double)v1 * r->spi_gyr_scale;
        w_out[2] = (double)v2 * r->spi_gyr_scale;
        f_out[0] = (double)v3 * r->spi_acc_scale;
        f_out[1] = (double)v4 * r->spi_acc_scale;
        f_out[2] = (double)v5 * r->spi_acc_scale;
    } else {
        /* ICM-42688-P burst order: TEMP, AX, AY, AZ, GX, GY, GZ */
        f_out[0] = (double)v0 * r->spi_acc_scale;
        f_out[1] = (double)v1 * r->spi_acc_scale;
        f_out[2] = (double)v2 * r->spi_acc_scale;
        w_out[0] = (double)v3 * r->spi_gyr_scale;
        w_out[1] = (double)v4 * r->spi_gyr_scale;
        w_out[2] = (double)v5 * r->spi_gyr_scale;
    }
    return true;
}

static void execute_nav_step_core(
    imu_nav_runner_t    *r,
    const imu_nav_cmd_t *cmd_opt,
    const double         w_curr[3],
    const double         f_curr[3],
    double               dt_s,
    int16_t              temp_raw,
    bool                 flush_ai,
    int32_t              tcn_bias_mdph,
    int32_t              selfcal_bias_mdph,
    uint32_t             tcn_slice_max_us,
    uint32_t             loop_wcet_us,
    uint32_t             pl_status,
    bool                 tcn_active,
    bool                 slew_hold,
    bool                 publish_to_single_mb,
    bool                 emit_mb
) {
    const bool     have_cmd       = (cmd_opt != NULL);
    const uint32_t flags          = have_cmd ? cmd_opt->flags : 0U;
    const bool     gnc_en         = have_cmd && ((flags & IMU_NAV_FLAG_GNC_FC_EN) != 0U);
    const bool     gnc_closed_6d  = gnc_en && g_plant_6dof.active && ((flags & IMU_NAV_FLAG_GNC_CLOSED_6DOF) != 0U);
    const bool     gnc_ext_nav    = gnc_en && ((flags & IMU_NAV_FLAG_GNC_EXT_NAV) != 0U);
    const bool     gnc_single_f32 = gnc_en && !gnc_ext_nav && ((flags & IMU_NAV_FLAG_GNC_SINGLE_F32) != 0U);

    /* Fast post-touchdown latch in closed-loop 6-DOF mode: preserve exact landing pose & plant metrics */
    if (gnc_closed_6d && g_plant_6dof.landed != 0U) {
        g_gnc_out.throttle      = 0.0f;
        g_gnc_out.t_cmd_mps2    = 0.0f;
        g_gnc_out.gimbal_y_rad  = 0.0f;
        g_gnc_out.gimbal_z_rad  = 0.0f;
        g_gnc_out.gridfin_y_rad = 0.0f;
        g_gnc_out.gridfin_z_rad = 0.0f;
        g_gnc_active            = true;
        r->eskf.step_count++;
        if (!emit_mb) {
            r->mb_seq_even += 2U;
            return;
        }
        if (!gnc_single_f32) {
            /* r->eskf already holds latched touchdown pose */
        } else {
            for (int a = 0; a < 3; ++a) {
                r->eskf.p[a]            = (double)g_gnc_fc.nav.p[a];
                r->eskf.v[a]            = (double)g_gnc_fc.nav.v[a];
                r->eskf.ba[a]           = (double)g_gnc_fc.nav.ba[a];
                r->eskf.bg[a]           = (double)g_gnc_fc.nav.bg[a];
                r->eskf.P[a][a]         = (double)g_gnc_fc.nav.P[a][a];
                r->eskf.P[a + 6][a + 6] = (double)g_gnc_fc.nav.P[a + 6][a + 6];
            }
            rotmat_f32_to_quat_f64(g_gnc_fc.nav.R, r->eskf.q);
        }
        uint32_t eff_latched = flags | (((flags & IMU_CMD_FLAG_AI_ADAPT) != 0U) ? IMU_CMD_FLAG_AI_ADAPT : 0U);
        if (publish_to_single_mb) {
            publish_mailbox(
                r, eff_latched, tcn_bias_mdph, selfcal_bias_mdph,
                tcn_slice_max_us, loop_wcet_us, pl_status,
                tcn_active, slew_hold, false, temp_raw
            );
        } else {
            fill_mailbox_stage(
                r, eff_latched, tcn_bias_mdph, selfcal_bias_mdph,
                tcn_slice_max_us, loop_wcet_us, pl_status,
                tcn_active, slew_hold, false, temp_raw
            );
        }
        return;
    }

    /* In closed-loop 6-DOF mode, w_curr/f_curr hold pure sensor noise+bias perturbations around g_plant_6dof */
    double w_eff[3] = { w_curr[0], w_curr[1], w_curr[2] };
    double f_eff[3] = { f_curr[0], f_curr[1], f_curr[2] };
    float  gnss_eff[3] = { 0.0f, 0.0f, 0.0f };
    float  radalt_eff  = 0.0f;
    float  raddop_eff  = 0.0f;
    bool   radalt_ok   = false;
    bool   raddop_ok   = false;
    if (have_cmd) {
        if (gnc_closed_6d) {
            for (int a = 0; a < 3; ++a) {
                w_eff[a]    = (double)g_plant_6dof.w[a]   + w_curr[a];
                f_eff[a]    = (double)g_plant_6dof.f_b[a] + f_curr[a];
                gnss_eff[a] = g_plant_6dof.p[a] + cmd_opt->gnss_pos_m[a];
            }
            float agl_true = g_plant_6dof.p[2] - g_plant_6dof.pad_pos[2];
            radalt_ok = ((flags & IMU_CMD_FLAG_BARO_VALID) != 0U) && (agl_true <= g_plant_6dof.radalt_lock_m);
            radalt_eff = radalt_ok ? fmaxf(0.0f, agl_true + cmd_opt->alt_baro_m) : 0.0f;
            raddop_ok  = radalt_ok;
            raddop_eff = radalt_ok ? (g_plant_6dof.v[2] + u32_bits_to_f32(cmd_opt->reserved_cmd[1])) : 0.0f;
        } else {
            gnss_eff[0] = cmd_opt->gnss_pos_m[0];
            gnss_eff[1] = cmd_opt->gnss_pos_m[1];
            gnss_eff[2] = cmd_opt->gnss_pos_m[2];
            radalt_ok   = ((flags & IMU_CMD_FLAG_BARO_VALID) != 0U);
            radalt_eff  = (cmd_opt->reserved_cmd[0] != 0U)
                ? u32_bits_to_f32(cmd_opt->reserved_cmd[0])
                : cmd_opt->alt_baro_m;
            raddop_ok   = (cmd_opt->reserved_cmd[1] != 0U);
            raddop_eff  = u32_bits_to_f32(cmd_opt->reserved_cmd[1]);
        }
    }

    /* 1. Feed AI-IMU causal INT8 1D-CNN (time-sliced @ 1 kHz, or flushed in batch mode) */
    bool ai_en = ((flags & IMU_CMD_FLAG_AI_ADAPT) != 0U) || (!have_cmd && r->spi_chip_online);
    if (ai_en) {
        start_ai_sample(r, f_eff, w_eff, flush_ai);
    }

    /* 2. Propagate & update 15-state float64 SO(3) ESKF (skipped in single-nav float32 GNC FTRT mode) */
    bool zupt_applied = false;
    if (!gnc_single_f32) {
        uint32_t t_eskf0 = now_us(r);
        double q_acc_m = ai_en ? r->cnn_out.q_acc_mult : 1.0;
        double q_gyr_m = ai_en ? r->cnn_out.q_gyr_mult : 1.0;
        double r_nhc_m = ai_en ? r->cnn_out.r_nhc_mult : 1.0;
        double r_grv_m = ai_en ? r->cnn_out.r_grav_mult : 1.0;

        so3_eskf_propagate(&r->eskf, dt_s, w_eff, r->f_prev, f_eff, q_acc_m, q_gyr_m);
        r->f_prev[0] = f_eff[0];
        r->f_prev[1] = f_eff[1];
        r->f_prev[2] = f_eff[2];

        if (!r->eskf.strapdown_only) {
            if (have_cmd && (flags & IMU_CMD_FLAG_GNSS_VALID)) {
                double p_gnss[3] = {
                    (double)gnss_eff[0],
                    (double)gnss_eff[1],
                    (double)gnss_eff[2]
                };
                so3_eskf_update_gnss(&r->eskf, p_gnss, 0.45);
            }
            bool ai_zupt = ai_en && (r->ai_eval_count > 0U) && (r->cnn_out.p_zupt >= IMU_AI_ZUPT_THRESH);
            if ((have_cmd && (flags & IMU_CMD_FLAG_ZUPT_HINT)) || ai_zupt) {
                double sig_z = ai_en ? (0.015 * r_grv_m) : 0.015;
                if (sig_z > 0.25) sig_z = 0.25;
                so3_eskf_update_zupt(&r->eskf, sig_z);
                zupt_applied = true;
            } else if (have_cmd && (flags & IMU_CMD_FLAG_ODO_VALID)) {
                so3_eskf_update_nhc_odo(
                    &r->eskf,
                    (double)cmd_opt->v_odo_mps,
                    0.12,
                    0.25 * r_nhc_m,
                    0.15 * r_nhc_m
                );
            }
            if (have_cmd && radalt_ok) {
                so3_eskf_update_baro(&r->eskf, (double)(gnc_closed_6d ? (g_plant_6dof.pad_pos[2] + radalt_eff) : radalt_eff), 0.75 * r_grv_m);
            }
        }

        uint32_t dt_eskf = now_us(r) - t_eskf0;
        r->eskf_last_us = dt_eskf;
        if (dt_eskf > r->eskf_max_us) {
            r->eskf_max_us = dt_eskf;
        }
    } else {
        r->f_prev[0] = f_eff[0];
        r->f_prev[1] = f_eff[1];
        r->f_prev[2] = f_eff[2];
    }

    /* 3. Optional Stage 1 v6 bare-metal GNC Flight Computer step (bit 9) */
    if (gnc_en) {
        r5f_gnc_fc_input_t gnc_in;
        memset(&gnc_in, 0, sizeof(gnc_in));
        gnc_in.dt_s = (float)dt_s;
        gnc_in.t_cur_s = u32_bits_to_f32(cmd_opt->reserved_cmd[2]);
        gnc_in.mass_prop_kg = gnc_closed_6d ? g_plant_6dof.mass_prop_kg : g_gnc_fc.cfg.mass_prop0_kg;
        gnc_in.w_meas_rads[0] = (float)w_eff[0];
        gnc_in.w_meas_rads[1] = (float)w_eff[1];
        gnc_in.w_meas_rads[2] = (float)w_eff[2];
        gnc_in.f_meas_mps2[0] = (float)f_eff[0];
        gnc_in.f_meas_mps2[1] = (float)f_eff[1];
        gnc_in.f_meas_mps2[2] = (float)f_eff[2];
        gnc_in.gnss_valid = ((flags & IMU_CMD_FLAG_GNSS_VALID) != 0U) ? 1U : 0U;
        gnc_in.gnss_pos_m[0] = gnss_eff[0];
        gnc_in.gnss_pos_m[1] = gnss_eff[1];
        gnc_in.gnss_pos_m[2] = gnss_eff[2];
        gnc_in.radalt_valid = radalt_ok ? 1U : 0U;
        gnc_in.radalt_m = radalt_eff;
        gnc_in.raddop_valid = raddop_ok ? 1U : 0U;
        gnc_in.raddop_vz_mps = raddop_eff;
        gnc_in.use_external_nav = gnc_ext_nav ? 1U : 0U;
        if (gnc_single_f32) {
            for (int k = 0; k < 9; ++k) {
                gnc_in.R_ref[k]     = g_gnc_fc.nav.R[k];
                gnc_in.ext_R_hat[k] = g_gnc_fc.nav.R[k];
            }
        } else {
            double Rd[3][3];
            so3_quat_to_rotmat(r->eskf.q, Rd);
            gnc_in.ext_p_hat[0] = (float)r->eskf.p[0];
            gnc_in.ext_p_hat[1] = (float)r->eskf.p[1];
            gnc_in.ext_p_hat[2] = (float)r->eskf.p[2];
            gnc_in.ext_v_hat[0] = (float)r->eskf.v[0];
            gnc_in.ext_v_hat[1] = (float)r->eskf.v[1];
            gnc_in.ext_v_hat[2] = (float)r->eskf.v[2];
            for (int rr = 0; rr < 3; ++rr) {
                for (int cc = 0; cc < 3; ++cc) {
                    gnc_in.ext_R_hat[rr * 3 + cc] = (float)Rd[rr][cc];
                    gnc_in.R_ref[rr * 3 + cc]     = (float)Rd[rr][cc];
                }
            }
        }
        gnc_in.notch_enabled = ((flags & IMU_NAV_FLAG_FLEX_NOTCH_EN) != 0U) ? 1U : 0U;

        uint32_t t_gnc0 = gnc_timer_ticks_u32(r);
        r5f_gnc_fc_step(&g_gnc_fc, &gnc_in, &g_gnc_out);
        if (gnc_closed_6d) {
            r5f_booster_plant_6dof_step(
                &g_plant_6dof,
                (float)dt_s,
                gnc_in.t_cur_s,
                g_gnc_out.t_cmd_mps2,
                g_gnc_out.alpha_cmd
            );
        }
        uint32_t dt_ticks = (uint32_t)(gnc_timer_ticks_u32(r) - t_gnc0);
        uint32_t dt_d10us = dt_ticks / 10U; /* 100 MHz (10 ns) -> 0.1 us units */
        g_gnc_step_d10us_last = dt_d10us;
        if (dt_d10us > g_gnc_step_d10us_max) {
            g_gnc_step_d10us_max = dt_d10us;
        }
        g_gnc_active = true;

        /* Mirror float32 clamped GNC nav pose & covariance diagonal into eskf state for unified telemetry */
        if (gnc_single_f32) {
            r->eskf.step_count++;
            uint32_t gnc_us = dt_d10us / 10U;
            r->eskf_last_us = gnc_us;
            if (gnc_us > r->eskf_max_us) {
                r->eskf_max_us = gnc_us;
            }
            if (emit_mb) {
                for (int a = 0; a < 3; ++a) {
                    r->eskf.p[a]            = (double)g_gnc_fc.nav.p[a];
                    r->eskf.v[a]            = (double)g_gnc_fc.nav.v[a];
                    r->eskf.ba[a]           = (double)g_gnc_fc.nav.ba[a];
                    r->eskf.bg[a]           = (double)g_gnc_fc.nav.bg[a];
                    r->eskf.P[a][a]         = (double)g_gnc_fc.nav.P[a][a];
                    r->eskf.P[a + 6][a + 6] = (double)g_gnc_fc.nav.P[a + 6][a + 6];
                }
                rotmat_f32_to_quat_f64(g_gnc_fc.nav.R, r->eskf.q);
            }
        }
    } else {
        g_gnc_active = false;
    }

    /* 4. Stage or publish tear-free 256-byte telemetry snapshot (skipped on intermediate LAST_ONLY steps) */
    if (!emit_mb) {
        r->mb_seq_even += 2U;
        return;
    }
    uint32_t eff_flags = flags | (ai_en ? IMU_CMD_FLAG_AI_ADAPT : 0U);
    if (publish_to_single_mb) {
        publish_mailbox(
            r, eff_flags, tcn_bias_mdph, selfcal_bias_mdph,
            tcn_slice_max_us, loop_wcet_us, pl_status,
            tcn_active, slew_hold, zupt_applied, temp_raw
        );
    } else {
        fill_mailbox_stage(
            r, eff_flags, tcn_bias_mdph, selfcal_bias_mdph,
            tcn_slice_max_us, loop_wcet_us, pl_status,
            tcn_active, slew_hold, zupt_applied, temp_raw
        );
    }
}

static void execute_ipc_cmd_step(
    imu_nav_runner_t    *r,
    const imu_nav_cmd_t *cmd,
    bool                 flush_ai,
    int32_t              tcn_bias_mdph,
    int32_t              selfcal_bias_mdph,
    uint32_t             tcn_slice_max_us,
    uint32_t             loop_wcet_us,
    uint32_t             pl_status,
    bool                 tcn_active,
    bool                 slew_hold,
    bool                 publish_to_single_mb,
    bool                 emit_mb
) {
    r->last_cmd         = *cmd;
    r->last_cmd_step_id = cmd->step_id;
    uint32_t flags      = cmd->flags;

    if (flags & IMU_CMD_FLAG_RESET) {
        const bool closed_6dof = ((flags & IMU_NAV_FLAG_GNC_FC_EN) != 0U) &&
                                 ((flags & IMU_NAV_FLAG_GNC_CLOSED_6DOF) != 0U);
        const bool packed_disp = closed_6dof && ((flags & IMU_NAV_FLAG_GNC_PLANT_DISP) != 0U);
        double p_true0[3] = {
            (double)cmd->gnss_pos_m[0],
            (double)cmd->gnss_pos_m[1],
            (double)cmd->gnss_pos_m[2]
        };
        double p0[3] = { p_true0[0], p_true0[1], p_true0[2] };
        float disp_wind_e_mps = 0.0f;
        float disp_wind_n_mps = 0.0f;
        float disp_thr_scale  = 1.0f;
        float disp_isp_scale  = 1.0f;
        float disp_prop_res   = 0.0f;
        if (packed_disp) {
            int16_t dp_e_cm = (int16_t)(cmd->reserved_cmd[0] & 0xFFFFU);
            int16_t dp_n_cm = (int16_t)((cmd->reserved_cmd[0] >> 16) & 0xFFFFU);
            int16_t dp_u_cm = (int16_t)(cmd->reserved_cmd[1] & 0xFFFFU);
            int16_t w_e_cms = (int16_t)((cmd->reserved_cmd[1] >> 16) & 0xFFFFU);
            int16_t w_n_cms = (int16_t)(cmd->reserved_cmd[2] & 0xFFFFU);
            int8_t  d_thr_q = (int8_t)((cmd->reserved_cmd[2] >> 16) & 0xFFU);
            int8_t  d_isp_q = (int8_t)((cmd->reserved_cmd[2] >> 24) & 0xFFU);
            p0[0] += 0.01 * (double)dp_e_cm;
            p0[1] += 0.01 * (double)dp_n_cm;
            p0[2] += 0.01 * (double)dp_u_cm;
            disp_wind_e_mps = 0.01f * (float)w_e_cms;
            disp_wind_n_mps = 0.01f * (float)w_n_cms;
            disp_thr_scale  = 1.0f + 0.002f * (float)d_thr_q;
            disp_isp_scale  = 1.0f + 0.002f * (float)d_isp_q;
            disp_prop_res   = (d_thr_q != 0 || d_isp_q != 0) ? 5820.0f : 0.0f;
        } else if (closed_6dof) {
            for (int a = 0; a < 3; ++a) {
                float dp_a = u32_bits_to_f32(cmd->reserved_cmd[a]);
                if (isfinite(dp_a)) {
                    p0[a] += (double)dp_a;
                }
            }
        }
        double v0[3] = {(double)cmd->init_vel_mps[0], (double)cmd->init_vel_mps[1], (double)cmd->init_vel_mps[2]};
        double q0[4] = {
            (double)cmd->init_quat[0], (double)cmd->init_quat[1],
            (double)cmd->init_quat[2], (double)cmd->init_quat[3]
        };
        double qn2 = q0[0]*q0[0] + q0[1]*q0[1] + q0[2]*q0[2] + q0[3]*q0[3];
        if (qn2 < 1e-12) {
            q0[0] = 1.0; q0[1] = 0.0; q0[2] = 0.0; q0[3] = 0.0;
        }
        double sig_a     = (cmd->sig_a_nom > 1e-6f) ? (double)cmd->sig_a_nom : 0.05;
        double sig_g     = (cmd->sig_g_nom > 1e-7f) ? (double)cmd->sig_g_nom : 0.005;
        double sig_bg_rw = (cmd->sig_bg_rw > 1e-9f) ? (double)cmd->sig_bg_rw : 1e-5;
        double bg0_std   = (cmd->bg0_std   > 1e-7f) ? (double)cmd->bg0_std   : 0.01;

        so3_eskf_init(
            &r->eskf,
            p0, v0, q0,
            sig_a, sig_g, sig_bg_rw, bg0_std,
            (flags & IMU_CMD_FLAG_SPHERICAL) != 0U,
            (flags & IMU_CMD_FLAG_STRAPDOWN) != 0U
        );
        ai_imu_cnn_reset(&r->cnn);
        ai_reset_defaults(&r->cnn_out);
        r->ai_sample_count  = 0U;
        r->ai_eval_count    = 0U;
        r->ai_slice_stage   = 0U;
        r->ai_head_pending  = false;
        r->eskf_max_us      = 0U;
        r->ai_slice_max_us  = 0U;
        {
            double Rd[3][3];
            so3_quat_to_rotmat(q0, Rd);
            float p0_f[3] = {(float)p0[0], (float)p0[1], (float)p0[2]};
            float v0_f[3] = {(float)v0[0], (float)v0[1], (float)v0[2]};
            float R0_f[9] = {
                (float)Rd[0][0], (float)Rd[0][1], (float)Rd[0][2],
                (float)Rd[1][0], (float)Rd[1][1], (float)Rd[1][2],
                (float)Rd[2][0], (float)Rd[2][1], (float)Rd[2][2]
            };
            if (closed_6dof) {
                r5f_gnc_fc_config_t cfg_6d;
                r5f_gnc_fc_default_config(&cfg_6d);
                cfg_6d.pad_pos[0] = R5F_BOOSTER_LZ1_EAST_M;
                cfg_6d.pad_pos[1] = R5F_BOOSTER_LZ1_NORTH_M;
                cfg_6d.pad_pos[2] = R5F_BOOSTER_LZ1_UP_M;
                if (cmd->sig_a_nom > 1e-6f) {
                    cfg_6d.nav.accel_noise_mps2 = cmd->sig_a_nom;
                }
                if (cmd->sig_g_nom > 1e-7f) {
                    cfg_6d.nav.arw_dps_sqrt_hz = (cmd->sig_g_nom * R5F_GNC_RAD2DEG) / 3.0f;
                }
                if (cmd->sig_bg_rw > 1e-9f) {
                    cfg_6d.nav.rrw_dps_sqrt_s = cmd->sig_bg_rw * R5F_GNC_RAD2DEG;
                }
                if (cmd->bg0_std > 1e-7f) {
                    cfg_6d.nav.bg0_std = cmd->bg0_std;
                }
                r5f_gnc_fc_init(&g_gnc_fc, &cfg_6d, p0_f, v0_f, R0_f);
                const float p_true0_f[3] = {(float)p_true0[0], (float)p_true0[1], (float)p_true0[2]};
                r5f_booster_plant_6dof_init(
                    &g_plant_6dof,
                    &cfg_6d,
                    p_true0_f,
                    v0_f,
                    R0_f,
                    cmd->w_meas_rads,
                    cmd->f_meas_mps2,
                    cmd->v_odo_mps,
                    cmd->alt_baro_m
                );
                if (packed_disp) {
                    r5f_booster_plant_6dof_set_dispersions(
                        &g_plant_6dof,
                        disp_wind_e_mps,
                        disp_wind_n_mps,
                        disp_thr_scale,
                        disp_isp_scale,
                        disp_prop_res
                    );
                }
            } else {
                r5f_gnc_fc_init(&g_gnc_fc, NULL, p0_f, v0_f, R0_f);
                memset(&g_plant_6dof, 0, sizeof(g_plant_6dof));
            }
            memset(&g_gnc_out, 0, sizeof(g_gnc_out));
            g_gnc_step_d10us_last = 0U;
            g_gnc_step_d10us_max  = 0U;
            g_gnc_active          = ((flags & IMU_NAV_FLAG_GNC_FC_EN) != 0U);
        }
        r->f_prev[0] = (double)cmd->f_meas_mps2[0];
        r->f_prev[1] = (double)cmd->f_meas_mps2[1];
        r->f_prev[2] = (double)cmd->f_meas_mps2[2];
        if (r->f_prev[0]*r->f_prev[0] + r->f_prev[1]*r->f_prev[1] + r->f_prev[2]*r->f_prev[2] < 1e-6) {
            r->f_prev[2] = SO3_ESKF_G0;
        }
        r->eskf_initialized = true;

        if (!emit_mb) {
            r->mb_seq_even += 2U;
            return;
        }
        if (publish_to_single_mb) {
            publish_mailbox(
                r, flags, tcn_bias_mdph, selfcal_bias_mdph,
                tcn_slice_max_us, loop_wcet_us, pl_status,
                tcn_active, slew_hold, false, r->mb_stage.spi_temp_raw
            );
        } else {
            fill_mailbox_stage(
                r, flags, tcn_bias_mdph, selfcal_bias_mdph,
                tcn_slice_max_us, loop_wcet_us, pl_status,
                tcn_active, slew_hold, false, r->mb_stage.spi_temp_raw
            );
        }
        return;
    }

    double w_curr[3] = {(double)cmd->w_meas_rads[0], (double)cmd->w_meas_rads[1], (double)cmd->w_meas_rads[2]};
    double f_curr[3] = {(double)cmd->f_meas_mps2[0], (double)cmd->f_meas_mps2[1], (double)cmd->f_meas_mps2[2]};
    double dt_s      = (cmd->dt_s > 1e-5f && cmd->dt_s < 1.0f) ? (double)cmd->dt_s : 0.01;
    execute_nav_step_core(
        r, cmd, w_curr, f_curr, dt_s, r->mb_stage.spi_temp_raw, flush_ai,
        tcn_bias_mdph, selfcal_bias_mdph, tcn_slice_max_us, loop_wcet_us,
        pl_status, tcn_active, slew_hold, publish_to_single_mb, emit_mb
    );
}

bool imu_nav_runner_tick_1khz(
    imu_nav_runner_t *r,
    int32_t           tcn_bias_mdph,
    int32_t           selfcal_bias_mdph,
    uint32_t          tcn_slice_max_us,
    uint32_t          loop_wcet_us,
    uint32_t          pl_status,
    bool              tcn_active,
    bool              slew_hold
) {
    /* 1. Advance at most one pending AI-IMU CNN time-slice (L2/L3/L4/head).
     *    If a CNN slice executed on this tick, return immediately so the heavy
     *    CNN layer (~720 us max) and SO(3) ESKF (~175 us max) NEVER share the
     *    same 1 kHz tick (guarantees strict < 1000 us 1 kHz WCET on R5F). */
    bool ran_ai_slice = (r->ai_slice_stage != 0U);
    uint32_t prev_ai_evals = r->ai_eval_count;
    run_one_ai_slice(r);
    if (ran_ai_slice) {
        if (r->ai_eval_count != prev_ai_evals) {
            publish_mailbox(
                r,
                r->last_cmd.flags | IMU_CMD_FLAG_AI_ADAPT,
                tcn_bias_mdph,
                selfcal_bias_mdph,
                tcn_slice_max_us,
                loop_wcet_us,
                pl_status,
                tcn_active,
                slew_hold,
                false,
                0
            );
        }
        return false;
    }

    /* 2. Check A53 -> R5F single-step command mailbox via tear-free seqlock */
    imu_nav_cmd_t cmd;
    bool have_cmd = (ipc_seqlock_read(
        r->cmd_addr,
        &cmd,
        sizeof(cmd),
        IMU_NAV_CMD_MAGIC,
        offsetof(imu_nav_cmd_t, seq_begin),
        offsetof(imu_nav_cmd_t, seq_end),
        2
    ) != 0);

    bool new_ipc_step = have_cmd && (cmd.step_id != r->last_single_cmd_step_id);
    uint32_t flags = have_cmd ? cmd.flags : 0U;
    bool use_spi = r->spi_chip_online && (!have_cmd || ((flags & IMU_CMD_FLAG_USE_SPI) != 0U));

    if (new_ipc_step) {
        r->last_single_cmd_step_id = cmd.step_id;
        if (((flags & IMU_CMD_FLAG_RESET) != 0U) || !use_spi) {
            execute_ipc_cmd_step(
                r, &cmd, false,
                tcn_bias_mdph, selfcal_bias_mdph, tcn_slice_max_us, loop_wcet_us,
                pl_status, tcn_active, slew_hold, true, true
            );
            return true;
        }
        r->last_cmd = cmd;
        r->last_cmd_step_id = cmd.step_id;
    }

    if (!use_spi) {
        return false;
    }

    /* 3. Level 3 physical PL SPI IMU burst path */
    double w_curr[3] = {0.0, 0.0, 0.0};
    double f_curr[3] = {0.0, 0.0, SO3_ESKF_G0};
    double dt_s      = 0.01;
    int16_t temp_raw = r->mb_stage.spi_temp_raw;
    if (!poll_spi_sample(r, w_curr, f_curr, &dt_s, &temp_raw)) {
        return false;
    }

    execute_nav_step_core(
        r, have_cmd ? &cmd : NULL, w_curr, f_curr, dt_s, temp_raw, false,
        tcn_bias_mdph, selfcal_bias_mdph, tcn_slice_max_us, loop_wcet_us,
        pl_status, tcn_active, slew_hold, true, true
    );
    return true;
}

void imu_nav_runner_init_batch(uintptr_t batch_addr) {
    if (batch_addr == 0U) {
        return;
    }
    imu_nav_batch_t *b = (imu_nav_batch_t *)batch_addr;
    memset(b, 0, IPC_CACHE_LINE_BYTES);
    b->magic = IMU_NAV_BATCH_MAGIC;
    ipc_dsb();
    ipc_cache_flush(batch_addr, IPC_CACHE_LINE_BYTES);
}

uint32_t imu_nav_runner_service_batch(
    imu_nav_runner_t *r,
    uintptr_t         batch_addr,
    int32_t           tcn_bias_mdph,
    int32_t           selfcal_bias_mdph,
    uint32_t          tcn_slice_max_us,
    uint32_t          loop_wcet_us,
    uint32_t          pl_status,
    bool              tcn_active,
    bool              slew_hold
) {
    if (batch_addr == 0U) {
        return 0U;
    }
    ipc_cache_invalidate(batch_addr, IPC_CACHE_LINE_BYTES);
    ipc_dsb();
    volatile imu_nav_batch_t *bv = (volatile imu_nav_batch_t *)batch_addr;
    uint32_t magic   = bv->magic;
    uint32_t req_seq = bv->req_seq;
    uint32_t ack_seq = bv->ack_seq;
    if (magic != IMU_NAV_BATCH_MAGIC || req_seq == 0U || req_seq == ack_seq) {
        return 0U;
    }

    uint32_t count = bv->count;
    uint32_t bflags = bv->flags;
    if (count == 0U) {
        bv->r5f_batch_us = 0U;
        bv->ack_seq = req_seq;
        ipc_dsb();
        ipc_cache_flush(batch_addr, IPC_CACHE_LINE_BYTES);
        return 0U;
    }
    if (count > IMU_NAV_BATCH_MAX_CMDS) {
        count = IMU_NAV_BATCH_MAX_CMDS;
    }

    imu_nav_batch_t *b = (imu_nav_batch_t *)batch_addr;
    ipc_cache_invalidate((uintptr_t)&b->cmds[0], count * sizeof(imu_nav_cmd_t));
    ipc_dsb();

    uint32_t t_batch0 = now_us(r);
    bool flush_ai  = ((bflags & IMU_BATCH_FLAG_FLUSH_AI) != 0U);
    bool last_only = ((bflags & IMU_BATCH_FLAG_LAST_ONLY) != 0U);
    for (uint32_t i = 0U; i < count; ++i) {
        imu_nav_cmd_t cmd_local;
        memcpy(&cmd_local, &b->cmds[i], sizeof(cmd_local));
        bool emit_i = (!last_only) || ((i + 1U) == count);
        execute_ipc_cmd_step(
            r, &cmd_local, flush_ai,
            tcn_bias_mdph, selfcal_bias_mdph, tcn_slice_max_us, loop_wcet_us,
            pl_status, tcn_active, slew_hold, false, emit_i
        );
        if (emit_i) {
            memcpy(&b->outs[i], &r->mb_stage, sizeof(imu_nav_mailbox_t));
        }
    }
    uint32_t dt_batch = now_us(r) - t_batch0;

    /* Flush emitted batch output(s) & mirror final snapshot into legacy single mailbox */
    ipc_dsb();
    if (last_only) {
        ipc_cache_flush((uintptr_t)&b->outs[count - 1U], sizeof(imu_nav_mailbox_t));
    } else {
        ipc_cache_flush((uintptr_t)&b->outs[0], count * sizeof(imu_nav_mailbox_t));
    }
    ipc_seqlock_publish(
        r->mb_addr,
        &r->mb_stage,
        sizeof(r->mb_stage),
        offsetof(imu_nav_mailbox_t, seq_begin),
        offsetof(imu_nav_mailbox_t, seq_end),
        r->mb_seq_even
    );

    bv->r5f_batch_us = dt_batch;
    ipc_dsb();
    bv->ack_seq = req_seq;
    ipc_dsb();
    ipc_cache_flush(batch_addr, IPC_CACHE_LINE_BYTES);
    return count;
}

const char *imu_nav_chip_name(imu_click_chip_t chip) {
    switch (chip) {
        case IMU_CHIP_ICM42688P: return "ICM-42688-P (6DOF IMU 14 Click)";
        case IMU_CHIP_LSM6DSO:   return "LSM6DSO (6DOF IMU 11 Click)";
        default:                 return "NONE (IPC HIL ready)";
    }
}
