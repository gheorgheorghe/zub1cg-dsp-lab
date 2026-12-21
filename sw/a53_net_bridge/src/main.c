/*
 * ZUBoard 1CG — Cortex-A53 lwIP UDP <-> AXI-Lite & AXI-DMA Bridge
 * Build in Vitis 2024.2 Unified IDE (standalone + lwip220 on psu_cortexa53_0).
 *
 * UDP Protocol (Port 5000, little-endian uint32 words):
 *   CMD_REG_READ    (0x01): req = [cmd, byte_offset]          -> rsp = [0x81, value]
 *   CMD_REG_WRITE   (0x02): req = [cmd, byte_offset, value]   -> rsp = [0x82, value]
 *   CMD_DMA_CAP     (0x03): req = [cmd, n_words]              -> rsp = chunked UDP packets
 *                           each packet = [0x83, seq_idx, word_0, ..., word_K]
 *                           - Stage 0: 1 word/sample (sets 0x08 PKT_LEN + CTRL run)
 *                           - Stage 1: 8 words/frame (single) or 24 words/frame (Triad CTRL[12]=1)
 *                           - Stage 2: raw n_words (up to 65536; auto-pulses CTRL[2] echo_start_cpi
 *                                      after arming S2MM when src_sel=0 && echo_cont=0; returns
 *                                      actual S2MM word count on tlast for sparse CFAR mode)
 *   CMD_DMA_TX_LOAD (0x04): req = [cmd, word_off, n_words, w0, ...] -> rsp = [0x84, next_off]
 *                           loads MM2S stimulus words into DDR4 dma_tx_buf (up to 32768 words)
 *   CMD_DMA_STREAM  (0x05): req = [cmd, tx_words, rx_words]   -> rsp = chunked UDP packets
 *                           simultaneous MM2S stimulus + S2MM capture; packets = [0x85, seq, ...]
 *                           (Stage 2 bypasses Stage 1 Triad rounding & 0x08 PKT_FRAMES write)
 *   CMD_TRACK_READ  (0x06): req = [cmd, 0]                    -> rsp = single UDP packet (648 B)
 *   CMD_DMA_RESEND  (0x07): req = [cmd, n_words, first_seq, n_seq] -> re-stream chunks of last
 *                           captured frame (lost-datagram recovery, no PL side effects)
 *                           [0x86, 640, <160 uint32 words of radar_track_mailbox_t>]
 *                           reads R5F shared DDR4 Track Telemetry Mailbox @ 0x3FE0_0000 with
 *                           Xil_DCacheInvalidateRange() + seqlock verification.
 */

#include <stdint.h>
#include <string.h>
#include "xil_printf.h"
#include "xil_io.h"
#include "xil_cache.h"
#include "xil_exception.h"
#include "xiltimer.h"
#include "xaxidma.h"
#include "xparameters.h"

#include "lwip/init.h"
#include "lwip/udp.h"
#include "lwip/etharp.h"
#include "netif/xadapter.h"

#include "ipc_seqlock.h"
#include "radar_track_mailbox.h"
#include "imu_nav_mailbox.h"

/* Must match hw/scripts/create_bd.tcl & sw/common/ipc_seqlock.h */
#define DSP_SLOT_BASEADDR   ZUB1CG_SLOT_DSP_BASE
#define UDP_PORT            5000U
#define MAX_CAPTURE_SAMPLES 262144U /* 1 MB DDR4: 10,922 Triad frames (109 s @ 100 Hz) in ONE DMA burst! */
#define MAX_TX_WORDS        131072U /* 512 KB DDR4: 43,690 Triad rate triples in ONE upload */
#define SAMPLES_PER_UDP_PKT 256U    /* 1024 bytes payload + 8 byte header (< 1500 MTU) */

#define CMD_REG_READ        0x01U
#define CMD_REG_WRITE       0x02U
#define CMD_DMA_CAP         0x03U
#define CMD_DMA_TX_LOAD     0x04U
#define CMD_DMA_STREAM      0x05U
#define CMD_TRACK_READ      0x06U
#define CMD_DMA_RESEND      0x07U
#define CMD_IMM_READ        0x08U
#define CMD_IPC_READ        0x09U  /* Generic seqlock IPC read:  [0x09, slot_id] -> [0x89, bytes, ...] */
#define CMD_IPC_WRITE       0x0AU  /* Generic seqlock IPC write: [0x0A, slot_id, bytes, ...] -> [0x8A, bytes] */
#define CMD_REG_BATCH_WRITE 0x0BU  /* Batched AXI-Lite writes:   [0x0B, n_pairs, off0, val0, ...] -> [0x8B, n_written] */
#define CMD_IPC_BATCH       0x0CU  /* FTRT batched R5F IPC:      [0x0C, n_cmds, flags, <n_cmds*128B>] -> [0x8C, seq, <outs>] */

static XAxiDma axi_dma;
static struct netif server_netif;

/* Cache-line aligned (64-byte) DDR4 DMA buffers */
static uint32_t dma_rx_buf[MAX_CAPTURE_SAMPLES] __attribute__((aligned(64)));
static uint32_t dma_tx_buf[MAX_TX_WORDS]        __attribute__((aligned(64)));

static inline uint32_t detect_ver_stage(void) {
    uint32_t ver_hi = Xil_In32(DSP_SLOT_BASEADDR + 0xECU);
    if (((ver_hi >> 16) & 0xFFFFU) == 0x5A55U) {
        return (ver_hi >> 8) & 0xFFU;
    }
    return 0x00U;
}

static int init_dma(void) {
    XAxiDma_Config *cfg = XAxiDma_LookupConfig(XPAR_AXI_DMA_0_BASEADDR);
    if (!cfg) {
        xil_printf("ERROR: AXI-DMA config lookup failed\r\n");
        return XST_FAILURE;
    }
    if (XAxiDma_CfgInitialize(&axi_dma, cfg) != XST_SUCCESS) {
        xil_printf("ERROR: AXI-DMA init failed\r\n");
        return XST_FAILURE;
    }
    XAxiDma_IntrDisable(&axi_dma, XAXIDMA_IRQ_ALL_MASK, XAXIDMA_DEVICE_TO_DMA);
    XAxiDma_IntrDisable(&axi_dma, XAXIDMA_IRQ_ALL_MASK, XAXIDMA_DMA_TO_DEVICE);
    return XST_SUCCESS;
}

static void reset_dma_s2mm(void) {
    XAxiDma_Reset(&axi_dma);
    XTime t0, now;
    XTime_GetTime(&t0);
    while (!XAxiDma_ResetIsDone(&axi_dma)) {
        XTime_GetTime(&now);
        if ((now - t0) > (XTime)(COUNTS_PER_SECOND / 10U)) break;
    }
    XAxiDma_IntrDisable(&axi_dma, XAXIDMA_IRQ_ALL_MASK, XAXIDMA_DEVICE_TO_DMA);
    XAxiDma_IntrDisable(&axi_dma, XAXIDMA_IRQ_ALL_MASK, XAXIDMA_DMA_TO_DEVICE);
}

static void send_udp_words(struct udp_pcb *pcb, const ip_addr_t *addr, u16_t port,
                           const uint32_t *words, uint32_t n_words) {
    u16_t nbytes = (u16_t)(n_words * sizeof(uint32_t));
    struct pbuf *p = pbuf_alloc(PBUF_TRANSPORT, nbytes, PBUF_RAM);
    if (!p) return;
    memcpy(p->payload, words, nbytes);
    udp_sendto(pcb, p, addr, port);
    pbuf_free(p);
}

static void stream_rx_udp_range(struct udp_pcb *pcb, const ip_addr_t *addr, u16_t port,
                                uint32_t rsp_code, uint32_t n_words,
                                uint32_t first_seq, uint32_t n_seq) {
    uint32_t seq = first_seq;
    uint32_t sent = first_seq * SAMPLES_PER_UDP_PKT;
    while (sent < n_words && (seq - first_seq) < n_seq) {
        uint32_t chunk = n_words - sent;
        if (chunk > SAMPLES_PER_UDP_PKT) chunk = SAMPLES_PER_UDP_PKT;
        u16_t nbytes = (u16_t)((2U + chunk) * sizeof(uint32_t));
        struct pbuf *p = pbuf_alloc(PBUF_TRANSPORT, nbytes, PBUF_RAM);
        if (!p) break;
        uint32_t hdr[2] = {rsp_code, seq++};
        memcpy(p->payload, hdr, sizeof(hdr));
        memcpy((uint8_t *)p->payload + sizeof(hdr), &dma_rx_buf[sent], chunk * sizeof(uint32_t));
        udp_sendto(pcb, p, addr, port);
        pbuf_free(p);
        sent += chunk;
    }
}

static void stream_rx_udp(struct udp_pcb *pcb, const ip_addr_t *addr, u16_t port,
                          uint32_t rsp_code, uint32_t n_words) {
    stream_rx_udp_range(pcb, addr, port, rsp_code, n_words, 0U, 0xFFFFFFFFU);
}

static uint32_t read_s2mm_actual_words(uint32_t max_words) {
    uint32_t actual_bytes = XAxiDma_ReadReg(axi_dma.RegBase + XAXIDMA_RX_OFFSET,
                                            XAXIDMA_BUFFLEN_OFFSET);
    uint32_t actual_words = actual_bytes / (uint32_t)sizeof(uint32_t);
    if (actual_words == 0U || actual_words > max_words) {
        return max_words;
    }
    return actual_words;
}

/* Zero-libm IEEE-754 ln(y) for y >= 1.0f (< 0.02% max error via Padé/atanh series) */
static float fast_ln_ge1(float y) {
    if (y <= 1.0f) return 0.0f;
    uint32_t u = 0U;
    memcpy(&u, &y, sizeof(u));
    int32_t e = (int32_t)((u >> 23) & 0xFFU) - 127;
    uint32_t um = (u & 0x007FFFFFU) | 0x3F800000U;
    float m = 1.0f;
    memcpy(&m, &um, sizeof(m));
    float t = (m - 1.0f) / (m + 1.0f);
    float t2 = t * t;
    float ln_m = 2.0f * t * (1.0f + t2 * (0.33333334f + t2 * 0.2f));
    return (float)e * 0.69314718f + ln_m;
}

/*
 * Downsample a live Stage 2 256x64 linear-power RDM in dma_rx_buf into a 64x64
 * fftshifted Q6.10 log-power slice (matching 02_radar_rdm_tbd_3dcnn.py preprocessing:
 * x = (log1p(P / noise_floor) - 0.85) / 1.2) and publish to shared DDR4 ring
 * RADAR_TBD_RING_ADDR (0x3FE1_0000) for Cortex-R5F + tbd_2p1d_0 HLS inference.
 */
static void reset_tbd_ring(void) {
    volatile radar_tbd_ring_t *ring =
        (volatile radar_tbd_ring_t *)(UINTPTR)RADAR_TBD_RING_ADDR;
    ring->magic     = RADAR_TBD_RING_MAGIC;
    ring->write_seq = 0U;
    ring->last_cpi  = 0U;
    __asm__ __volatile__("dsb sy" ::: "memory");
    Xil_DCacheFlushRange((INTPTR)RADAR_TBD_RING_ADDR, 64U);
}

static void publish_tbd_rdm_slice(uint32_t cpi_count) {
    static uint32_t pool64[RADAR_TBD_RING_FRAME_ELEMS];
    uint64_t sum_all = 0ULL;

    /* 1. 4x1 range max-pool (256 -> 64) + Doppler fftshift (DC bin 0 -> bin 32) */
    for (uint32_t r64 = 0U; r64 < RADAR_TBD_RING_H; ++r64) {
        uint32_t r0 = r64 << 2;
        for (uint32_t d = 0U; d < RADAR_TBD_RING_W; ++d) {
            uint32_t d_raw = (d + 32U) & 63U;
            uint32_t p0 = dma_rx_buf[(r0 + 0U) * 64U + d_raw];
            uint32_t p1 = dma_rx_buf[(r0 + 1U) * 64U + d_raw];
            uint32_t p2 = dma_rx_buf[(r0 + 2U) * 64U + d_raw];
            uint32_t p3 = dma_rx_buf[(r0 + 3U) * 64U + d_raw];
            uint32_t pmax = p0;
            if (p1 > pmax) pmax = p1;
            if (p2 > pmax) pmax = p2;
            if (p3 > pmax) pmax = p3;
            pool64[r64 * RADAR_TBD_RING_W + d] = pmax;
            sum_all += (uint64_t)pmax;
        }
    }

    /* 2. Robust trimmed-mean noise floor (rejects strong targets & clutter spikes) */
    uint32_t mean_all = (uint32_t)(sum_all / (uint64_t)RADAR_TBD_RING_FRAME_ELEMS);
    uint64_t thresh = (uint64_t)mean_all * 2ULL;
    if (thresh < 4ULL) thresh = 4ULL;
    uint64_t sum_bg = 0ULL;
    uint32_t cnt_bg = 0U;
    for (uint32_t i = 0U; i < RADAR_TBD_RING_FRAME_ELEMS; ++i) {
        if ((uint64_t)pool64[i] <= thresh) {
            sum_bg += (uint64_t)pool64[i];
            cnt_bg++;
        }
    }
    float noise_floor = (cnt_bg > 0U) ? ((float)sum_bg / (float)cnt_bg) : (float)mean_all;
    if (noise_floor < 1.0f) noise_floor = 1.0f;
    float inv_noise = 1.0f / noise_floor;

    /* 3. Write Q6.10 log-compressed slice into shared ring slot and flush caches */
    radar_tbd_ring_t *ring = (radar_tbd_ring_t *)(UINTPTR)RADAR_TBD_RING_ADDR;
    if (ring->magic != RADAR_TBD_RING_MAGIC) {
        ring->magic     = RADAR_TBD_RING_MAGIC;
        ring->write_seq = 0U;
    }
    uint32_t seq  = ring->write_seq;
    uint32_t slot = seq & (RADAR_TBD_RING_SLOTS - 1U);
    int16_t *dst  = ring->frames[slot];

    for (uint32_t i = 0U; i < RADAR_TBD_RING_FRAME_ELEMS; ++i) {
        float p_norm = (float)pool64[i] * inv_noise;
        float x = (fast_ln_ge1(1.0f + p_norm) - 0.85f) * (1024.0f / 1.2f);
        int32_t q = (x >= 0.0f) ? (int32_t)(x + 0.5f) : (int32_t)(x - 0.5f);
        if (q > 32767) q = 32767;
        if (q < -32768) q = -32768;
        dst[i] = (int16_t)q;
    }

    __asm__ __volatile__("dsb sy" ::: "memory");
    Xil_DCacheFlushRange((INTPTR)dst, RADAR_TBD_RING_FRAME_ELEMS * sizeof(int16_t));
    ring->last_cpi  = cpi_count;
    ring->write_seq = seq + 1U;
    __asm__ __volatile__("dsb sy" ::: "memory");
    Xil_DCacheFlushRange((INTPTR)RADAR_TBD_RING_ADDR, 64U);
}

typedef struct {
    uintptr_t addr;
    uint32_t  size_bytes;
    uint32_t  magic;
    uint32_t  seq_begin_off;
    uint32_t  seq_end_off;
    uint8_t   writable_from_a53;
} ipc_slot_desc_t;

static const ipc_slot_desc_t g_ipc_slots[IPC_SLOT_COUNT] = {
    [IPC_SLOT_RADAR_TRACK] = {
        (uintptr_t)RADAR_TRACK_MAILBOX_ADDR,
        (uint32_t)sizeof(radar_track_mailbox_t),
        RADAR_TRACK_MAILBOX_MAGIC,
        (uint32_t)offsetof(radar_track_mailbox_t, seq_begin),
        (uint32_t)offsetof(radar_track_mailbox_t, seq_end),
        0U,
    },
    [IPC_SLOT_RADAR_IMM] = {
        (uintptr_t)RADAR_IMM_MAILBOX_ADDR,
        (uint32_t)sizeof(radar_imm_mailbox_t),
        RADAR_IMM_MAILBOX_MAGIC,
        (uint32_t)offsetof(radar_imm_mailbox_t, seq_begin),
        (uint32_t)offsetof(radar_imm_mailbox_t, seq_end),
        0U,
    },
    [IPC_SLOT_IMU_CMD] = {
        (uintptr_t)IMU_NAV_CMD_ADDR,
        (uint32_t)sizeof(imu_nav_cmd_t),
        IMU_NAV_CMD_MAGIC,
        (uint32_t)offsetof(imu_nav_cmd_t, seq_begin),
        (uint32_t)offsetof(imu_nav_cmd_t, seq_end),
        1U,
    },
    [IPC_SLOT_IMU_NAV] = {
        (uintptr_t)IMU_NAV_MAILBOX_ADDR,
        (uint32_t)sizeof(imu_nav_mailbox_t),
        IMU_NAV_MAILBOX_MAGIC,
        (uint32_t)offsetof(imu_nav_mailbox_t, seq_begin),
        (uint32_t)offsetof(imu_nav_mailbox_t, seq_end),
        0U,
    },
};

static uint32_t g_ipc_write_seq[IPC_SLOT_COUNT] = {0U};
static uint32_t g_imu_batch_req_seq = 0U;

/* Resolve legacy 8-bit DSP-slot offset (0x00..0xFC) or multi-slot PL offset (0x00000..0xFFFFC) */
static inline uintptr_t resolve_pl_reg_addr(uint32_t req_off) {
    if (req_off < 0x100U) {
        return (uintptr_t)DSP_SLOT_BASEADDR + (uintptr_t)(req_off & 0xFCU);
    }
    return (uintptr_t)ZUB1CG_PL_BASE_ADDR + (uintptr_t)(req_off & 0x000FFFFCU);
}

static void handle_ipc_read_rsp(struct udp_pcb *pcb, const ip_addr_t *addr, u16_t port,
                                uint32_t slot_id, uint32_t rsp_opcode) {
    if (slot_id >= IPC_SLOT_COUNT) {
        uint32_t err[2] = {rsp_opcode, 0U};
        send_udp_words(pcb, addr, port, err, 2U);
        return;
    }
    const ipc_slot_desc_t *s = &g_ipc_slots[slot_id];
    uint32_t pkt[2U + (sizeof(radar_track_mailbox_t) / sizeof(uint32_t))];
    (void)ipc_seqlock_read(s->addr, &pkt[2], s->size_bytes, s->magic,
                           s->seq_begin_off, s->seq_end_off, 4);
    pkt[0] = rsp_opcode;
    pkt[1] = s->size_bytes;
    send_udp_words(pcb, addr, port, pkt, 2U + (s->size_bytes / (uint32_t)sizeof(uint32_t)));
}

static void handle_track_read(struct udp_pcb *pcb, const ip_addr_t *addr, u16_t port) {
    handle_ipc_read_rsp(pcb, addr, port, IPC_SLOT_RADAR_TRACK, 0x86U);
}

static void handle_imm_read(struct udp_pcb *pcb, const ip_addr_t *addr, u16_t port) {
    handle_ipc_read_rsp(pcb, addr, port, IPC_SLOT_RADAR_IMM, 0x88U);
}

static void udp_recv_cb(void *arg, struct udp_pcb *pcb, struct pbuf *p,
                        const ip_addr_t *addr, u16_t port) {
    (void)arg;
    if (!p || p->tot_len < 8) {
        if (p) pbuf_free(p);
        return;
    }

    uint32_t req[4] = {0};
    u16_t copy_len = (p->tot_len < sizeof(req)) ? p->tot_len : sizeof(req);
    pbuf_copy_partial(p, req, copy_len, 0);

    uint32_t cmd = req[0];

    if (cmd == CMD_DMA_TX_LOAD && p->tot_len >= 12) {
        uint32_t word_off = req[1];
        uint32_t n_words  = req[2];
        u16_t avail_words = (u16_t)((p->tot_len - 12U) / sizeof(uint32_t));
        if (n_words > avail_words) n_words = avail_words;
        if (word_off < MAX_TX_WORDS) {
            if (word_off + n_words > MAX_TX_WORDS) {
                n_words = MAX_TX_WORDS - word_off;
            }
            if (n_words > 0U) {
                pbuf_copy_partial(p, &dma_tx_buf[word_off],
                                  (u16_t)(n_words * sizeof(uint32_t)), 12U);
            }
        } else {
            n_words = 0U;
        }
        pbuf_free(p);
        uint32_t rsp[2] = {0x84U, word_off + n_words};
        send_udp_words(pcb, addr, port, rsp, 2);
        return;
    }

    if (cmd == CMD_REG_BATCH_WRITE && p->tot_len >= 16) {
        uint32_t n_pairs = req[1];
        uint32_t max_pairs = (uint32_t)((p->tot_len - 8U) / 8U);
        if (n_pairs > max_pairs) n_pairs = max_pairs;
        if (n_pairs > 180U) n_pairs = 180U;
        uint32_t pairs[360];
        if (n_pairs > 0U) {
            pbuf_copy_partial(p, pairs, (u16_t)(n_pairs * 8U), 8U);
        }
        pbuf_free(p);

        uint32_t ver_stage = detect_ver_stage();
        uint32_t rst_mask = (ver_stage == 0x02U) ? 0x10U : 0x20U;
        for (uint32_t i = 0U; i < n_pairs; ++i) {
            uintptr_t reg_addr = resolve_pl_reg_addr(pairs[2U * i]);
            uint32_t val       = pairs[2U * i + 1U];
            Xil_Out32(reg_addr, val);
            if (reg_addr == (uintptr_t)DSP_SLOT_BASEADDR && (val & rst_mask)) {
                reset_dma_s2mm();
                if (ver_stage == 0x02U) {
                    reset_tbd_ring();
                }
            }
        }
        uint32_t rsp[2] = {0x8BU, n_pairs};
        send_udp_words(pcb, addr, port, rsp, 2U);
        return;
    }

    if (cmd == CMD_IPC_BATCH && p->tot_len >= 12) {
        uint32_t hdr5[5] = {0};
        u16_t hlen = (p->tot_len < sizeof(hdr5)) ? p->tot_len : sizeof(hdr5);
        pbuf_copy_partial(p, hdr5, hlen, 0);

        uint32_t n_cmds     = hdr5[1];
        uint32_t bflags     = hdr5[2];
        uint32_t cmd_offset = (bflags >> IMU_BATCH_OFFSET_SHIFT) & IMU_BATCH_OFFSET_MASK;
        int      is_compact = ((bflags & IMU_BATCH_FLAG_COMPACT) != 0U);
        uint32_t hdr_bytes  = is_compact ? 20U : 12U;
        uint32_t rec_bytes  = is_compact ? (uint32_t)sizeof(imu_nav_compact_step_t)
                                         : (uint32_t)sizeof(imu_nav_cmd_t);

        if (p->tot_len < hdr_bytes || cmd_offset >= IMU_NAV_BATCH_MAX_CMDS) {
            pbuf_free(p);
            uint32_t err[2] = {0x8CU, 0xFFFFFFFFU};
            send_udp_words(pcb, addr, port, err, 2U);
            return;
        }
        uint32_t max_pkt_cmds = (uint32_t)((p->tot_len - hdr_bytes) / rec_bytes);
        if (n_cmds > max_pkt_cmds) n_cmds = max_pkt_cmds;
        if (cmd_offset + n_cmds > IMU_NAV_BATCH_MAX_CMDS) {
            n_cmds = IMU_NAV_BATCH_MAX_CMDS - cmd_offset;
        }

        imu_nav_batch_t *b = (imu_nav_batch_t *)(UINTPTR)IMU_NAV_BATCH_ADDR;
        if (n_cmds == 0U) {
            pbuf_free(p);
            uint32_t err[2] = {0x8CU, 0xFFFFFFFFU};
            send_udp_words(pcb, addr, port, err, 2U);
            return;
        }

        if (is_compact) {
            imu_nav_compact_step_t csteps[IMU_NAV_BATCH_MAX_CMDS];
            pbuf_copy_partial(p, csteps, (u16_t)(n_cmds * sizeof(imu_nav_compact_step_t)), 20U);
            pbuf_free(p);
            uint32_t base_step_id = hdr5[3];
            uint32_t dt_bits      = hdr5[4];
            float dt_val = 0.01f;
            memcpy(&dt_val, &dt_bits, 4U);
            for (uint32_t i = 0U; i < n_cmds; ++i) {
                imu_nav_cmd_t *dst = &b->cmds[cmd_offset + i];
                const imu_nav_compact_step_t *src = &csteps[i];
                memset(dst, 0, sizeof(*dst));
                dst->magic     = IMU_NAV_CMD_MAGIC;
                dst->version   = IMU_NAV_MAILBOX_VERSION;
                dst->seq_begin = 2U;
                dst->step_id   = base_step_id + i;
                dst->flags     = src->flags;
                dst->dt_s      = dt_val;
                for (int k = 0; k < 3; ++k) {
                    dst->w_meas_rads[k] = src->w_meas_rads[k];
                    dst->f_meas_mps2[k] = src->f_meas_mps2[k];
                    dst->gnss_pos_m[k]  = src->gnss_pos_m[k];
                }
                dst->alt_baro_m = src->alt_baro_m;
                if ((src->flags & IMU_NAV_FLAG_GNC_FC_EN) != 0U) {
                    dst->reserved_cmd[1] = src->aux1_bits;
                    dst->reserved_cmd[2] = src->aux2_bits;
                } else {
                    memcpy(&dst->v_odo_mps, &src->aux1_bits, 4U);
                    dst->reserved_cmd[2] = src->aux2_bits;
                }
                dst->seq_end = 2U;
            }
        } else {
            pbuf_copy_partial(p, &b->cmds[cmd_offset], (u16_t)(n_cmds * sizeof(imu_nav_cmd_t)), 12U);
            pbuf_free(p);
        }

        uint32_t total_cmds = cmd_offset + n_cmds;
        if (bflags & IMU_BATCH_FLAG_STAGE_ONLY) {
            uint32_t ack_stage[2] = {0x8CU, total_cmds};
            send_udp_words(pcb, addr, port, ack_stage, 2U);
            return;
        }

        /* Flush cmds[0..total_cmds-1] before publishing header req_seq so R5F sees clean inputs */
        ipc_dsb();
        Xil_DCacheFlushRange((INTPTR)&b->cmds[0], total_cmds * (uint32_t)sizeof(imu_nav_cmd_t));

        /* Sync req_seq with current ack_seq on first call after reboot */
        Xil_DCacheInvalidateRange((INTPTR)IMU_NAV_BATCH_ADDR, IPC_CACHE_LINE_BYTES);
        ipc_dsb();
        volatile imu_nav_batch_t *bv = (volatile imu_nav_batch_t *)(UINTPTR)IMU_NAV_BATCH_ADDR;
        if (g_imu_batch_req_seq == 0U && bv->magic == IMU_NAV_BATCH_MAGIC) {
            g_imu_batch_req_seq = bv->ack_seq;
        }
        uint32_t next_seq = g_imu_batch_req_seq + 1U;
        if (next_seq == 0U) next_seq = 1U;
        g_imu_batch_req_seq = next_seq;

        bv->magic = IMU_NAV_BATCH_MAGIC;
        bv->count = total_cmds;
        bv->flags = bflags & 0xFFFFU;
        ipc_dsb();
        bv->req_seq = next_seq;
        ipc_dsb();
        Xil_DCacheFlushRange((INTPTR)IMU_NAV_BATCH_ADDR, IPC_CACHE_LINE_BYTES);

        /* Spin-wait for R5F event-driven completion (typically ~0.4-1.5 ms for up to 32 cmds!) */
        XTime t0, now;
        XTime_GetTime(&t0);
        int ok = 0;
        while (1) {
            Xil_DCacheInvalidateRange((INTPTR)IMU_NAV_BATCH_ADDR, IPC_CACHE_LINE_BYTES);
            ipc_dsb();
            if (bv->ack_seq == next_seq) {
                ok = 1;
                break;
            }
            XTime_GetTime(&now);
            if ((now - t0) > (XTime)(2ULL * COUNTS_PER_SECOND)) {
                break;
            }
        }
        if (!ok) {
            uint32_t err[2] = {0x8CU, 0xFFFFFFFEU};
            send_udp_words(pcb, addr, port, err, 2U);
            return;
        }

        if (bflags & IMU_BATCH_FLAG_LAST_ONLY) {
            Xil_DCacheInvalidateRange((INTPTR)&b->outs[total_cmds - 1U], (uint32_t)sizeof(imu_nav_mailbox_t));
            ipc_dsb();
            u16_t nbytes = (u16_t)(8U + sizeof(imu_nav_mailbox_t));
            struct pbuf *rp = pbuf_alloc(PBUF_TRANSPORT, nbytes, PBUF_RAM);
            if (rp) {
                uint32_t hdr[2] = {0x8CU, 0U};
                memcpy(rp->payload, hdr, 8U);
                memcpy((uint8_t *)rp->payload + 8U, &b->outs[total_cmds - 1U], sizeof(imu_nav_mailbox_t));
                udp_sendto(pcb, rp, addr, port);
                pbuf_free(rp);
            }
        } else {
            Xil_DCacheInvalidateRange((INTPTR)&b->outs[0], total_cmds * (uint32_t)sizeof(imu_nav_mailbox_t));
            ipc_dsb();
            /* Stream up to 5 x 256 B = 1,280 B outputs per UDP packet (< 1,472 B MTU) */
            const uint32_t outs_per_pkt = 5U;
            uint32_t seq = 0U;
            for (uint32_t sent = 0U; sent < total_cmds; sent += outs_per_pkt) {
                uint32_t chunk = total_cmds - sent;
                if (chunk > outs_per_pkt) chunk = outs_per_pkt;
                u16_t nbytes = (u16_t)(8U + chunk * sizeof(imu_nav_mailbox_t));
                struct pbuf *rp = pbuf_alloc(PBUF_TRANSPORT, nbytes, PBUF_RAM);
                if (!rp) break;
                uint32_t hdr[2] = {0x8CU, seq++};
                memcpy(rp->payload, hdr, 8U);
                memcpy((uint8_t *)rp->payload + 8U, &b->outs[sent], chunk * sizeof(imu_nav_mailbox_t));
                udp_sendto(pcb, rp, addr, port);
                pbuf_free(rp);
            }
        }
        return;
    }

    if (cmd == CMD_IPC_WRITE && p->tot_len >= 12) {
        uint32_t slot_id  = req[1];
        uint32_t n_bytes  = req[2];
        uint32_t written  = 0U;
        if (slot_id < IPC_SLOT_COUNT) {
            const ipc_slot_desc_t *s = &g_ipc_slots[slot_id];
            if (s->writable_from_a53 && n_bytes == s->size_bytes &&
                (uint32_t)(p->tot_len - 12U) >= s->size_bytes &&
                s->size_bytes <= sizeof(imu_nav_cmd_t)) {
                uint8_t stage[sizeof(imu_nav_cmd_t)] __attribute__((aligned(64)));
                pbuf_copy_partial(p, stage, (u16_t)s->size_bytes, 12U);
                g_ipc_write_seq[slot_id] += 2U;
                ipc_seqlock_publish(s->addr, stage, s->size_bytes,
                                    s->seq_begin_off, s->seq_end_off,
                                    g_ipc_write_seq[slot_id]);
                written = s->size_bytes;
            }
        }
        pbuf_free(p);
        uint32_t rsp[2] = {0x8AU, written};
        send_udp_words(pcb, addr, port, rsp, 2U);
        return;
    }

    pbuf_free(p);

    if (cmd == CMD_REG_READ) {
        uintptr_t reg_addr = resolve_pl_reg_addr(req[1]);
        uint32_t rsp[2] = {0x81U, Xil_In32(reg_addr)};
        send_udp_words(pcb, addr, port, rsp, 2);

    } else if (cmd == CMD_REG_WRITE && copy_len >= 12) {
        uintptr_t reg_addr = resolve_pl_reg_addr(req[1]);
        uint32_t val       = req[2];
        uint32_t ver_stage = detect_ver_stage();
        Xil_Out32(reg_addr, val);
        /* Keep AXI-DMA FIFOs aligned whenever host asserts primary-slot PL soft_reset:
         *   Stage 0/1: CTRL[5] (0x20) = soft_rst
         *   Stage 2  : CTRL[4] (0x10) = soft_reset (CTRL[5] is det_fifo_clear) */
        uint32_t rst_mask = (ver_stage == 0x02U) ? 0x10U : 0x20U;
        if (reg_addr == (uintptr_t)DSP_SLOT_BASEADDR && (val & rst_mask)) {
            reset_dma_s2mm();
            if (ver_stage == 0x02U) {
                reset_tbd_ring();
            }
        }
        uint32_t rsp[2] = {0x82U, Xil_In32(reg_addr)};
        send_udp_words(pcb, addr, port, rsp, 2);

    } else if (cmd == CMD_TRACK_READ) {
        handle_track_read(pcb, addr, port);

    } else if (cmd == CMD_IMM_READ) {
        handle_imm_read(pcb, addr, port);

    } else if (cmd == CMD_IPC_READ) {
        handle_ipc_read_rsp(pcb, addr, port, req[1], 0x89U);

    } else if (cmd == CMD_DMA_RESEND && copy_len >= 16) {
        /* Re-stream chunks [first_seq, first_seq+n_seq) of the LAST captured frame from
         * dma_rx_buf without touching the PL (no new CPI, no R5F tracker step). Used by the
         * host to recover individual lost UDP datagrams. */
        uint32_t n_words   = req[1];
        uint32_t first_seq = req[2];
        uint32_t n_seq     = req[3];
        if (n_words == 0U || n_words > MAX_CAPTURE_SAMPLES) n_words = MAX_CAPTURE_SAMPLES;
        stream_rx_udp_range(pcb, addr, port, 0x83U, n_words, first_seq, n_seq);

    } else if (cmd == CMD_DMA_CAP) {
        uint32_t n_words = req[1];
        if (n_words == 0) n_words = 1024;
        if (n_words > MAX_CAPTURE_SAMPLES) n_words = MAX_CAPTURE_SAMPLES;

        /* Auto-recover AXI-DMA if a previous burst left S2MM halted/errored */
        uint32_t s2mm_sr = XAxiDma_ReadReg(axi_dma.RegBase + XAXIDMA_RX_OFFSET, XAXIDMA_SR_OFFSET);
        if (s2mm_sr & XAXIDMA_ERR_ALL_MASK) {
            reset_dma_s2mm();
        }

        uint32_t ver_stage = detect_ver_stage();
        uint32_t ctrl = Xil_In32(DSP_SLOT_BASEADDR + 0x00U);

        /* Stage 0: 1 word/sample;
         * Stage 1: 8 words/frame (single-axis) or 24 words/frame (Triad CTRL[12]=1);
         * Stage 2: exact n_words (up to 65536; full 256x64 RDM = 16384 words or sparse CFAR). */
        if (ver_stage == 0x01U) {
            uint32_t wpf = (ctrl & (1U << 12)) ? 24U : 8U;
            uint32_t n_frames = (n_words + wpf - 1U) / wpf;
            if (n_frames * wpf > MAX_CAPTURE_SAMPLES) {
                n_frames = MAX_CAPTURE_SAMPLES / wpf;
            }
            n_words = n_frames * wpf;
            Xil_Out32(DSP_SLOT_BASEADDR + 0x08U, n_frames);
        } else if (ver_stage == 0x02U) {
            /* Stage 2 Radar: do NOT touch 0x08 (CFAR_MIN_POW) or clobber CTRL */
        } else {
            Xil_Out32(DSP_SLOT_BASEADDR + 0x08U, n_words);
            Xil_Out32(DSP_SLOT_BASEADDR + 0x00U, (ctrl | 0x4U) & ~0x1U);
            Xil_Out32(DSP_SLOT_BASEADDR + 0x00U, ctrl & ~0x5U);
        }

        /* Invalidate RX buffer before DMA writes to DDR4 */
        uint32_t nbytes = n_words * (uint32_t)sizeof(uint32_t);
        Xil_DCacheInvalidateRange((INTPTR)dma_rx_buf, nbytes);

        int st = XAxiDma_SimpleTransfer(&axi_dma, (UINTPTR)dma_rx_buf, nbytes,
                                        XAXIDMA_DEVICE_TO_DMA);
        if (st == XST_SUCCESS) {
            if (ver_stage == 0x02U) {
                /* Stage 2 single-shot internal echo_gen: pulse W1P CTRL[2] echo_start_cpi
                 * AFTER arming S2MM so the 2048-deep RDM FIFO never backpressures/overflows. */
                if (!(ctrl & 0x01U) && !(ctrl & 0x02U)) {
                    Xil_Out32(DSP_SLOT_BASEADDR + 0x00U, ctrl | 0x04U);
                }
            } else if (ver_stage != 0x01U) {
                Xil_Out32(DSP_SLOT_BASEADDR + 0x00U, ctrl | 0x1U);
            }
            XTime t0, now;
            XTime_GetTime(&t0);
            int dma_ok = 1;
            while (XAxiDma_Busy(&axi_dma, XAXIDMA_DEVICE_TO_DMA)) {
                uint32_t sr = XAxiDma_ReadReg(axi_dma.RegBase + XAXIDMA_RX_OFFSET, XAXIDMA_SR_OFFSET);
                if (sr & XAXIDMA_ERR_ALL_MASK) {
                    xil_printf("WARN: AXI-DMA S2MM error SR=0x%08X, resetting DMA\r\n", sr);
                    reset_dma_s2mm();
                    dma_ok = 0;
                    break;
                }
                XTime_GetTime(&now);
                if ((now - t0) > (XTime)(5ULL * COUNTS_PER_SECOND)) {
                    xil_printf("WARN: AXI-DMA S2MM timeout, resetting DMA\r\n");
                    reset_dma_s2mm();
                    dma_ok = 0;
                    break;
                }
            }
            if (!dma_ok) {
                return;
            }
            uint32_t out_words = (ver_stage == 0x02U) ? read_s2mm_actual_words(n_words) : n_words;
            Xil_DCacheInvalidateRange((INTPTR)dma_rx_buf, out_words * (uint32_t)sizeof(uint32_t));
            if (ver_stage == 0x02U && out_words == 16384U) {
                publish_tbd_rdm_slice(Xil_In32(DSP_SLOT_BASEADDR + 0x84U));
            }
            stream_rx_udp(pcb, addr, port, 0x83U, out_words);
        }

    } else if (cmd == CMD_DMA_STREAM && copy_len >= 12) {
        uint32_t tx_words = req[1];
        uint32_t rx_words = req[2];
        if (tx_words > MAX_TX_WORDS) tx_words = MAX_TX_WORDS;
        if (rx_words == 0U) rx_words = 1024U;
        if (rx_words > MAX_CAPTURE_SAMPLES) rx_words = MAX_CAPTURE_SAMPLES;

        uint32_t s2mm_sr = XAxiDma_ReadReg(axi_dma.RegBase + XAXIDMA_RX_OFFSET, XAXIDMA_SR_OFFSET);
        uint32_t mm2s_sr = XAxiDma_ReadReg(axi_dma.RegBase + XAXIDMA_TX_OFFSET, XAXIDMA_SR_OFFSET);
        if ((s2mm_sr & XAXIDMA_ERR_ALL_MASK) || (mm2s_sr & XAXIDMA_ERR_ALL_MASK)) {
            reset_dma_s2mm();
        }

        uint32_t ver_stage = detect_ver_stage();
        if (ver_stage != 0x02U) {
            uint32_t ctrl = Xil_In32(DSP_SLOT_BASEADDR + 0x00U);
            uint32_t wpf = (ctrl & (1U << 12)) ? 24U : 8U;
            uint32_t n_frames = (rx_words + wpf - 1U) / wpf;
            if (n_frames * wpf > MAX_CAPTURE_SAMPLES) {
                n_frames = MAX_CAPTURE_SAMPLES / wpf;
            }
            rx_words = n_frames * wpf;
            Xil_Out32(DSP_SLOT_BASEADDR + 0x08U, n_frames);
        }

        uint32_t tx_bytes = tx_words * (uint32_t)sizeof(uint32_t);
        uint32_t rx_bytes = rx_words * (uint32_t)sizeof(uint32_t);
        if (tx_bytes > 0U) {
            Xil_DCacheFlushRange((INTPTR)dma_tx_buf, tx_bytes);
        }
        Xil_DCacheInvalidateRange((INTPTR)dma_rx_buf, rx_bytes);

        int st_rx = XAxiDma_SimpleTransfer(&axi_dma, (UINTPTR)dma_rx_buf, rx_bytes,
                                           XAXIDMA_DEVICE_TO_DMA);
        int st_tx = XST_SUCCESS;
        if (st_rx == XST_SUCCESS && tx_bytes > 0U) {
            st_tx = XAxiDma_SimpleTransfer(&axi_dma, (UINTPTR)dma_tx_buf, tx_bytes,
                                           XAXIDMA_DMA_TO_DEVICE);
        }
        if (st_rx == XST_SUCCESS && st_tx == XST_SUCCESS) {
            XTime t0, now;
            XTime_GetTime(&t0);
            int dma_ok = 1;
            while (XAxiDma_Busy(&axi_dma, XAXIDMA_DEVICE_TO_DMA) ||
                   (tx_bytes > 0U && XAxiDma_Busy(&axi_dma, XAXIDMA_DMA_TO_DEVICE))) {
                uint32_t rsr = XAxiDma_ReadReg(axi_dma.RegBase + XAXIDMA_RX_OFFSET, XAXIDMA_SR_OFFSET);
                uint32_t tsr = XAxiDma_ReadReg(axi_dma.RegBase + XAXIDMA_TX_OFFSET, XAXIDMA_SR_OFFSET);
                if ((rsr & XAXIDMA_ERR_ALL_MASK) || (tsr & XAXIDMA_ERR_ALL_MASK)) {
                    xil_printf("WARN: AXI-DMA STREAM err RX=0x%08X TX=0x%08X, resetting DMA\r\n", rsr, tsr);
                    reset_dma_s2mm();
                    dma_ok = 0;
                    break;
                }
                XTime_GetTime(&now);
                if ((now - t0) > (XTime)(10ULL * COUNTS_PER_SECOND)) {
                    xil_printf("WARN: AXI-DMA STREAM timeout, resetting DMA\r\n");
                    reset_dma_s2mm();
                    dma_ok = 0;
                    break;
                }
            }
            if (!dma_ok) {
                return;
            }
            uint32_t out_words = (ver_stage == 0x02U) ? read_s2mm_actual_words(rx_words) : rx_words;
            Xil_DCacheInvalidateRange((INTPTR)dma_rx_buf, out_words * (uint32_t)sizeof(uint32_t));
            if (ver_stage == 0x02U && out_words == 16384U) {
                publish_tbd_rdm_slice(Xil_In32(DSP_SLOT_BASEADDR + 0x84U));
            }
            stream_rx_udp(pcb, addr, port, 0x85U, out_words);
        } else {
            xil_printf("WARN: AXI-DMA STREAM start failed (rx=%d, tx=%d)\r\n", st_rx, st_tx);
            reset_dma_s2mm();
        }
    }
}

int main(void) {
    ip_addr_t ipaddr, netmask, gw;
    unsigned char mac_addr[] = {0x00, 0x0A, 0x35, 0x01, 0x02, 0x03};

    uint32_t ver_s1 = Xil_In32(DSP_SLOT_BASEADDR + 0xECU);
    uint32_t ver_s0 = Xil_In32(DSP_SLOT_BASEADDR + 0x38U);
    uint32_t ver    = (((ver_s1 >> 16) & 0xFFFFU) == 0x5A55U) ? ver_s1 : ver_s0;
    uint32_t stage  = (ver >> 8) & 0xFFU;

    xil_printf("\r\n=== ZUBoard 1CG A53 UDP-DMA Bridge (Stage %u) ===\r\n", stage);
    xil_printf("DSP Slot Version: 0x%08X\r\n", ver);
    if (stage == 0x02U) {
        uint32_t grid = Xil_In32(DSP_SLOT_BASEADDR + 0x8CU);
        reset_tbd_ring();
        xil_printf("Stage 2 Radar Grid: %ux%u | Track Mailbox @ 0x%08X (CMD 0x06) | TBD Ring @ 0x%08X\r\n",
                   (unsigned)((grid >> 16) & 0xFFFFU), (unsigned)(grid & 0xFFFFU),
                   RADAR_TRACK_MAILBOX_ADDR, RADAR_TBD_RING_ADDR);
    }

    if (init_dma() != XST_SUCCESS) {
        return -1;
    }

    lwip_init();
    IP4_ADDR(&ipaddr,  192, 168, 1, 10);
    IP4_ADDR(&netmask, 255, 255, 255, 0);
    IP4_ADDR(&gw,      192, 168, 1, 1);

    if (!xemac_add(&server_netif, &ipaddr, &netmask, &gw, mac_addr,
                   XPAR_XEMACPS_0_BASEADDR)) {
        xil_printf("ERROR: xemac_add failed\r\n");
        return -1;
    }
    netif_set_default(&server_netif);
    netif_set_up(&server_netif);
    Xil_ExceptionEnable();

    struct udp_pcb *pcb = udp_new();
    udp_bind(pcb, IP_ADDR_ANY, UDP_PORT);
    udp_recv(pcb, udp_recv_cb, NULL);

    xil_printf("UDP server listening on 192.168.1.10:%u\r\n", UDP_PORT);
    XTime last_arp_t, now_t;
    XTime_GetTime(&last_arp_t);
    while (1) {
        xemacif_input(&server_netif);
        XTime_GetTime(&now_t);
        if ((now_t - last_arp_t) >= (XTime)COUNTS_PER_SECOND) {
            last_arp_t = now_t;
            etharp_tmr();
        }
    }
    return 0;
}
