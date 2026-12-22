"""Backwards-compatible facade re-exporting split IMU HOOTL engine, HW driver & telemetry modules."""

from host.hootl.engine import LiveIMUServerState
from host.hootl.hw_driver import (
    CTRL_PL_TCN_EN,
    CTRL_PL_TCN_TEMP_OVR,
    REG_TCN_BIAS_MDPH,
    REG_TCN_BIAS_RAW_MDPH,
    REG_TCN_STATUS,
    REG_TCN_TEMP_Q8,
    STAGE1_V4_VERSION,
    VALID_FS_HIL_HZ,
    HardwareDriverMixin,
    _s32_from_u32,
)
from host.hootl.telemetry import _rot_to_rph, build_chunk_telemetry

__all__ = [
    "CTRL_PL_TCN_EN",
    "CTRL_PL_TCN_TEMP_OVR",
    "HardwareDriverMixin",
    "LiveIMUServerState",
    "REG_TCN_BIAS_MDPH",
    "REG_TCN_BIAS_RAW_MDPH",
    "REG_TCN_STATUS",
    "REG_TCN_TEMP_Q8",
    "STAGE1_V4_VERSION",
    "VALID_FS_HIL_HZ",
    "_rot_to_rph",
    "_s32_from_u32",
    "build_chunk_telemetry",
]
