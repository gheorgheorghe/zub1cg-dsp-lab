"""Host C99 ctypes bridge to the exact Cortex-R5F Stage 2 Radar Tracker firmware.

Compiles `sw/r5f_radar_tracker/src/radar_tracker_core.c` and
`sw/r5f_radar_tracker/src/zu1cg_split_kalmannet.c` with `gcc -std=c99 -O2 -shared -fPIC`
so `--mock` GUI sessions, automated sign-off benchmarks, and ABI unit tests execute the
genuine zero-float INT8 Split-KalmanNet + Hungarian GNN C99 tracker and export exact
640-byte `radar_track_mailbox_t` payloads parsed by `host.zuboard_client.parse_track_mailbox`.
"""

from __future__ import annotations

import ctypes
import hashlib
from pathlib import Path
import subprocess
import tempfile
from typing import TYPE_CHECKING, Sequence

if TYPE_CHECKING:
    import numpy as np

from host.zuboard_client import (
    RADAR_IMM_MAILBOX_BYTES,
    RADAR_STATUS_DET_EMPTY,
    RADAR_TRACK_MAILBOX_BYTES,
    RadarImmMailbox,
    RadarTrackMailbox,
    parse_imm_mailbox,
    parse_track_mailbox,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SW_COMMON_DIR = REPO_ROOT / "sw" / "common"
SW_R5F_SRC_DIR = REPO_ROOT / "sw" / "r5f_radar_tracker" / "src"

_C_SHIM_SRC = r"""
#define _POSIX_C_SOURCE 199309L
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

#include "radar_tracker_core.h"

static uint32_t host_100mhz_ticks(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    uint64_t ns = (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
    return (uint32_t)(ns / 10ULL);
}

uint32_t host_r5f_ctx_size(void) {
    return (uint32_t)sizeof(radar_tracker_ctx_t);
}

uint32_t host_r5f_mb_size(void) {
    return (uint32_t)sizeof(radar_track_mailbox_t);
}

uint32_t host_r5f_slot_size(void) {
    return (uint32_t)sizeof(radar_track_slot_t);
}

void host_r5f_abi_offsets(uint32_t *out16) {
    out16[0]  = (uint32_t)sizeof(radar_track_mailbox_t);
    out16[1]  = (uint32_t)sizeof(radar_track_slot_t);
    out16[2]  = (uint32_t)offsetof(radar_track_mailbox_t, magic);
    out16[3]  = (uint32_t)offsetof(radar_track_mailbox_t, seq_begin);
    out16[4]  = (uint32_t)offsetof(radar_track_mailbox_t, grid_info);
    out16[5]  = (uint32_t)offsetof(radar_track_mailbox_t, knet_step_us);
    out16[6]  = (uint32_t)offsetof(radar_track_mailbox_t, tracks);
    out16[7]  = (uint32_t)offsetof(radar_track_mailbox_t, seq_end);
    out16[8]  = (uint32_t)offsetof(radar_track_mailbox_t, knet_calls);
    out16[9]  = (uint32_t)offsetof(radar_track_slot_t, status);
    out16[10] = (uint32_t)offsetof(radar_track_slot_t, range_m);
    out16[11] = (uint32_t)offsetof(radar_track_slot_t, ref_range_m);
    out16[12] = (uint32_t)offsetof(radar_track_slot_t, k_gain_r);
    out16[13] = (uint32_t)offsetof(radar_track_slot_t, last_range_bin);
    out16[14] = (uint32_t)offsetof(radar_track_slot_t, k_los_r_q12);
    out16[15] = (uint32_t)offsetof(radar_track_slot_t, range_q10);
}

void host_r5f_init(
    void *ctx_buf,
    uint16_t n_range,
    uint16_t m_pulses,
    uint8_t m_confirm,
    uint8_t n_confirm,
    uint8_t max_coast,
    float gate_chi2,
    float sigma_a_mps2,
    uint8_t cluster_radius,
    float mti_notch_mps
) {
    radar_tracker_ctx_t *ctx = (radar_tracker_ctx_t *)ctx_buf;
    radar_tracker_cfg_t cfg;
    radar_tracker_default_cfg(&cfg);
    if (n_range > 0U)  cfg.n_range  = n_range;
    if (m_pulses > 0U) cfg.m_pulses = m_pulses;
    if (m_confirm > 0U) cfg.m_confirm = m_confirm;
    if (n_confirm > 0U) cfg.n_confirm = n_confirm;
    cfg.max_coast = max_coast;
    if (gate_chi2 > 0.0f) cfg.gate_chi2 = gate_chi2;
    if (sigma_a_mps2 > 0.0f) cfg.sigma_a_mps2 = sigma_a_mps2;
    cfg.cluster_radius = cluster_radius;
    cfg.mti_notch_mps = (mti_notch_mps > 0.0f) ? mti_notch_mps : 0.0f;

    radar_tracker_init(ctx, &cfg);
    radar_tracker_set_profiler(ctx, host_100mhz_ticks, 100000000U);
}

void host_r5f_set_mti_notch(void *ctx_buf, float mps) {
    radar_tracker_set_mti_notch((radar_tracker_ctx_t *)ctx_buf, mps);
}

uint32_t host_r5f_clutter_notched_count(const void *ctx_buf) {
    return radar_tracker_clutter_notched_count((const radar_tracker_ctx_t *)ctx_buf);
}

uint32_t host_r5f_last_clutter_notched(const void *ctx_buf) {
    const radar_tracker_ctx_t *ctx = (const radar_tracker_ctx_t *)ctx_buf;
    return ctx ? ctx->last_clutter_notched_count : 0U;
}

void host_r5f_step_and_export(
    void *ctx_buf,
    uint32_t pl_cpi_count,
    uint32_t pl_status,
    const uint32_t *metas,
    const uint32_t *pows,
    const uint32_t *noises,
    uint32_t n_raw,
    float dt_s,
    uint32_t seq_even,
    uint8_t *mb_out_640
) {
    radar_tracker_ctx_t *ctx = (radar_tracker_ctx_t *)ctx_buf;
    radar_raw_det_t raw[RADAR_MAX_RAW_DETS];
    if (n_raw > RADAR_MAX_RAW_DETS) {
        n_raw = RADAR_MAX_RAW_DETS;
    }
    for (uint32_t i = 0U; i < n_raw; ++i) {
        radar_decode_fifo_entry(metas[i], pows[i], noises[i], &raw[i]);
    }
    radar_tracker_step_cpi(ctx, pl_cpi_count, pl_status, raw, n_raw, dt_s);
    radar_track_mailbox_t mb;
    radar_tracker_export_mailbox(ctx, pl_status, seq_even & ~1U, &mb);
    mb.reserved_tail[RADAR_MB_TAIL_TBD_FUSED] = ctx->tbd_fused_inits + ctx->tbd_fused_reinforces;
    memcpy(mb_out_640, &mb, sizeof(mb));
}

uint32_t host_r5f_fuse_tbd_and_export(
    void *ctx_buf,
    const int16_t *y_logits_4096,
    int16_t logit_thresh_q10,
    float dt_s,
    float latency_s,
    uint32_t pl_status,
    uint32_t seq_even,
    uint8_t *mb_out_640
) {
    radar_tracker_ctx_t *ctx = (radar_tracker_ctx_t *)ctx_buf;
    uint32_t act = radar_tracker_fuse_tbd_logits(ctx, y_logits_4096, logit_thresh_q10, dt_s, latency_s);
    radar_track_mailbox_t mb;
    radar_tracker_export_mailbox(ctx, pl_status, seq_even & ~1U, &mb);
    mb.reserved_tail[RADAR_MB_TAIL_TBD_FUSED] = ctx->tbd_fused_inits + ctx->tbd_fused_reinforces;
    memcpy(mb_out_640, &mb, sizeof(mb));
    return act;
}

void host_r5f_export_imm(const void *ctx_buf, uint32_t seq_even, uint8_t *imm_out_192) {
    radar_imm_mailbox_t imm_mb;
    radar_tracker_export_imm_mailbox((const radar_tracker_ctx_t *)ctx_buf, seq_even & ~1U, &imm_mb);
    memcpy(imm_out_192, &imm_mb, sizeof(imm_mb));
}
"""

_CACHED_LIB: ctypes.CDLL | None = None
_CACHED_SO_PATH: Path | None = None
_CACHED_TBD_LIB: ctypes.CDLL | None = None
_TBD_C_DIR = Path("/gemini/gpu-dsp-ml-lab/out/zu1cg_tbd_2p1d")

_TBD_SHIM_SRC = r"""
#include <stdint.h>
#include "zu1cg_tbd_2p1d.h"
static tbd_2p1d_workspace_t g_host_tbd_ws;
void host_tbd_2p1d_infer(const int16_t *x_in_32768, int16_t *y_out_4096) {
    tbd_2p1d_infer_q10(x_in_32768, y_out_4096, &g_host_tbd_ws);
}
"""


def _source_fingerprint() -> str:
    h = hashlib.sha256()
    h.update(_C_SHIM_SRC.encode("utf-8"))
    for p in (
        SW_COMMON_DIR / "radar_track_mailbox.h",
        SW_R5F_SRC_DIR / "radar_tracker_core.h",
        SW_R5F_SRC_DIR / "radar_tracker_internal.h",
        SW_R5F_SRC_DIR / "radar_tracker_core.c",
        SW_R5F_SRC_DIR / "radar_imm_filter.c",
        SW_R5F_SRC_DIR / "radar_gnn_assoc.c",
        SW_R5F_SRC_DIR / "zu1cg_split_kalmannet.h",
        SW_R5F_SRC_DIR / "zu1cg_split_kalmannet.c",
    ):
        h.update(p.read_bytes())
    return h.hexdigest()[:12]


def load_r5f_tracker_lib() -> ctypes.CDLL:
    """Build (if stale) and load the host-compiled C99 R5F tracker shared library."""
    global _CACHED_LIB, _CACHED_SO_PATH
    if _CACHED_LIB is not None:
        return _CACHED_LIB

    cache_dir = Path(__file__).resolve().parent / "__pycache__"
    cache_dir.mkdir(parents=True, exist_ok=True)
    tag = _source_fingerprint()
    so_path = cache_dir / f"lib_r5f_radar_tracker_{tag}.so"

    if not so_path.exists():
        with tempfile.TemporaryDirectory() as td:
            shim_c = Path(td) / "host_r5f_shim.c"
            shim_c.write_text(_C_SHIM_SRC, encoding="utf-8")
            tmp_so = cache_dir / f".tmp_lib_r5f_{tag}_{Path(td).name}.so"
            cmd = [
                "gcc",
                "-std=c99",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-shared",
                "-fPIC",
                f"-I{SW_COMMON_DIR}",
                f"-I{SW_R5F_SRC_DIR}",
                str(shim_c),
                str(SW_R5F_SRC_DIR / "radar_tracker_core.c"),
                str(SW_R5F_SRC_DIR / "radar_imm_filter.c"),
                str(SW_R5F_SRC_DIR / "radar_gnn_assoc.c"),
                str(SW_R5F_SRC_DIR / "zu1cg_split_kalmannet.c"),
                "-o",
                str(tmp_so),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if res.returncode != 0:
                raise RuntimeError(
                    f"Failed to compile host C99 R5F tracker:\nCMD: {' '.join(cmd)}\n"
                    f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
                )
            tmp_so.replace(so_path)

    lib = ctypes.CDLL(str(so_path))
    lib.host_r5f_ctx_size.restype = ctypes.c_uint32
    lib.host_r5f_mb_size.restype = ctypes.c_uint32
    lib.host_r5f_slot_size.restype = ctypes.c_uint32
    lib.host_r5f_abi_offsets.argtypes = [ctypes.POINTER(ctypes.c_uint32)]
    lib.host_r5f_init.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint16,
        ctypes.c_uint16,
        ctypes.c_uint8,
        ctypes.c_uint8,
        ctypes.c_uint8,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_uint8,
        ctypes.c_float,
    ]
    lib.host_r5f_set_mti_notch.argtypes = [ctypes.c_void_p, ctypes.c_float]
    lib.host_r5f_clutter_notched_count.argtypes = [ctypes.c_void_p]
    lib.host_r5f_clutter_notched_count.restype = ctypes.c_uint32
    lib.host_r5f_last_clutter_notched.argtypes = [ctypes.c_void_p]
    lib.host_r5f_last_clutter_notched.restype = ctypes.c_uint32
    lib.host_r5f_step_and_export.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint32,
        ctypes.c_float,
        ctypes.c_uint32,
        ctypes.c_void_p,
    ]
    lib.host_r5f_fuse_tbd_and_export.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int16),
        ctypes.c_int16,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
    ]
    lib.host_r5f_fuse_tbd_and_export.restype = ctypes.c_uint32
    lib.host_r5f_export_imm.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_void_p,
    ]
    _CACHED_LIB = lib
    _CACHED_SO_PATH = so_path
    return lib


def run_c99_tbd_2p1d_infer(x_stack_q10: "np.ndarray") -> "np.ndarray":
    """Run exact bit-exact C99 INT8 (2+1)D Track-Before-Detect on an (8, 64, 64) int16 Q6.10 stack."""
    import numpy as np

    global _CACHED_TBD_LIB
    if _CACHED_TBD_LIB is None:
        if not (_TBD_C_DIR / "zu1cg_tbd_2p1d.c").is_file():
            raise FileNotFoundError(f"Missing C99 tbd_2p1d reference in {_TBD_C_DIR}")
        cache_dir = Path(__file__).resolve().parent / "__pycache__"
        cache_dir.mkdir(parents=True, exist_ok=True)
        so_path = cache_dir / "lib_zu1cg_tbd_2p1d_host.so"
        if not so_path.exists():
            with tempfile.TemporaryDirectory() as td:
                shim_c = Path(td) / "host_tbd_shim.c"
                shim_c.write_text(_TBD_SHIM_SRC, encoding="utf-8")
                tmp_so = cache_dir / f".tmp_tbd_{Path(td).name}.so"
                cmd = [
                    "gcc", "-std=c99", "-O2", "-shared", "-fPIC",
                    f"-I{_TBD_C_DIR}",
                    str(shim_c),
                    str(_TBD_C_DIR / "zu1cg_tbd_2p1d.c"),
                    "-o", str(tmp_so),
                ]
                res = subprocess.run(cmd, capture_output=True, text=True, check=False)
                if res.returncode != 0:
                    raise RuntimeError(f"Failed to compile C99 tbd_2p1d:\n{res.stderr}")
                tmp_so.replace(so_path)
        lib = ctypes.CDLL(str(so_path))
        lib.host_tbd_2p1d_infer.argtypes = [ctypes.POINTER(ctypes.c_int16), ctypes.POINTER(ctypes.c_int16)]
        _CACHED_TBD_LIB = lib

    x_arr = np.ascontiguousarray(x_stack_q10.reshape(-1), dtype=np.int16)
    assert x_arr.size == 8 * 64 * 64
    y_arr = np.empty(64 * 64, dtype=np.int16)
    _CACHED_TBD_LIB.host_tbd_2p1d_infer(
        x_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        y_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
    )
    return y_arr.reshape(64, 64)


def query_c_abi_offsets() -> dict[str, int]:
    """Return exact C99 compiler `sizeof` and `offsetof` values from `radar_track_mailbox.h`."""
    lib = load_r5f_tracker_lib()
    arr = (ctypes.c_uint32 * 16)()
    lib.host_r5f_abi_offsets(arr)
    names = [
        "sizeof_mailbox",
        "sizeof_slot",
        "off_magic",
        "off_seq_begin",
        "off_grid_info",
        "off_knet_step_us",
        "off_tracks",
        "off_seq_end",
        "off_knet_calls",
        "slot_off_status",
        "slot_off_range_m",
        "slot_off_ref_range_m",
        "slot_off_k_gain_r",
        "slot_off_last_range_bin",
        "slot_off_k_los_r_q12",
        "slot_off_range_q10",
    ]
    return {k: int(arr[i]) for i, k in enumerate(names)}


class HostR5FRadarTracker:
    """Stateful Python wrapper around host-compiled C99 `radar_tracker_core.c`."""

    def __init__(
        self,
        n_range: int = 256,
        m_pulses: int = 64,
        m_confirm: int = 2,
        n_confirm: int = 3,
        max_coast: int = 5,
        gate_chi2: float = 25.0,
        sigma_a_mps2: float = 12.0,
        cluster_radius: int = 1,
        mti_notch_mps: float = 8.0,
    ) -> None:
        self._lib = load_r5f_tracker_lib()
        ctx_sz = int(self._lib.host_r5f_ctx_size())
        assert int(self._lib.host_r5f_mb_size()) == RADAR_TRACK_MAILBOX_BYTES
        self._ctx = ctypes.create_string_buffer(ctx_sz)
        self._seq = 0
        self._lib.host_r5f_init(
            self._ctx,
            int(n_range),
            int(m_pulses),
            int(m_confirm),
            int(n_confirm),
            int(max_coast),
            float(gate_chi2),
            float(sigma_a_mps2),
            int(cluster_radius),
            float(mti_notch_mps),
        )

    def set_mti_notch(self, mps: float) -> None:
        """Configure zero-Doppler MTI clutter-notch half-width in m/s (0.0 disables)."""
        self._lib.host_r5f_set_mti_notch(self._ctx, float(mps))

    @property
    def clutter_notched_count(self) -> int:
        """Total cumulative raw CFAR hits suppressed by the zero-Doppler MTI notch."""
        return int(self._lib.host_r5f_clutter_notched_count(self._ctx))

    @property
    def last_clutter_notched_count(self) -> int:
        """Raw CFAR hits suppressed by the zero-Doppler MTI notch in the most recent CPI."""
        return int(self._lib.host_r5f_last_clutter_notched(self._ctx))

    def step_raw_bytes(
        self,
        cpi_count: int,
        detections: Sequence[dict[str, int]],
        dt_s: float,
        pl_status: int | None = None,
    ) -> bytes:
        """Run one CPI through C99 tracker and return exact 640-byte mailbox payload."""
        n_raw = min(len(detections), 64)
        metas = (ctypes.c_uint32 * max(n_raw, 1))()
        pows = (ctypes.c_uint32 * max(n_raw, 1))()
        noises = (ctypes.c_uint32 * max(n_raw, 1))()
        cpi_id = int(cpi_count) & 0xFF
        for i in range(n_raw):
            d = detections[i]
            rb = int(d["range_bin"]) & 0x0FFF
            db = int(d["doppler_bin"]) & 0x0FFF
            cid = int(d.get("cpi_id", cpi_id)) & 0xFF
            metas[i] = (cid << 24) | (db << 12) | rb
            pows[i] = int(d["cut_power"]) & 0xFFFFFFFF
            noises[i] = int(d["noise_est"]) & 0xFFFFFFFF

        if pl_status is None:
            pl_status = ((n_raw & 0xFFFF) << 16) | (RADAR_STATUS_DET_EMPTY if n_raw == 0 else 0)

        self._seq += 2
        mb_buf = ctypes.create_string_buffer(RADAR_TRACK_MAILBOX_BYTES)
        self._lib.host_r5f_step_and_export(
            self._ctx,
            int(cpi_count),
            int(pl_status),
            metas,
            pows,
            noises,
            n_raw,
            float(dt_s),
            int(self._seq),
            mb_buf,
        )
        return bytes(mb_buf.raw)

    def step(
        self,
        cpi_count: int,
        detections: Sequence[dict[str, int]],
        dt_s: float,
        pl_status: int | None = None,
    ) -> tuple[RadarTrackMailbox, bytes]:
        """Run one CPI, returning `(parsed RadarTrackMailbox, raw 640B payload)`."""
        raw = self.step_raw_bytes(cpi_count, detections, dt_s, pl_status=pl_status)
        return parse_track_mailbox(raw, strict=True), raw

    def fuse_tbd_logits(
        self,
        y_logits_q10: "np.ndarray",
        *,
        logit_thresh_q10: int = 2048,
        dt_s: float = 0.08,
        latency_s: float = 0.0,
        pl_status: int = 0,
    ) -> tuple[int, RadarTrackMailbox, bytes]:
        """Fuse 64x64 Q6.10 neural logit map into C99 tracker's TENTATIVE initiator."""
        import numpy as np

        y_arr = np.ascontiguousarray(y_logits_q10.reshape(-1), dtype=np.int16)
        assert y_arr.size == 4096
        self._seq += 2
        mb_buf = ctypes.create_string_buffer(RADAR_TRACK_MAILBOX_BYTES)
        actions = int(
            self._lib.host_r5f_fuse_tbd_and_export(
                self._ctx,
                y_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                ctypes.c_int16(int(logit_thresh_q10)),
                float(dt_s),
                float(latency_s),
                int(pl_status),
                int(self._seq),
                mb_buf,
            )
        )
        raw = bytes(mb_buf.raw)
        return actions, parse_track_mailbox(raw, strict=True), raw

    def export_imm_mailbox(self) -> tuple[RadarImmMailbox, bytes]:
        """Export exact 192-byte bare-metal C99 IMM-CV/CA mailbox extension."""
        imm_buf = ctypes.create_string_buffer(RADAR_IMM_MAILBOX_BYTES)
        self._lib.host_r5f_export_imm(self._ctx, int(self._seq), imm_buf)
        raw = bytes(imm_buf.raw)
        return parse_imm_mailbox(raw, strict=True), raw
