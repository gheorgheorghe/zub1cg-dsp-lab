"""Layer 3 Hypothesis property-based tests for fixed-point QFormat and 36-bit split registers."""

from __future__ import annotations

import numpy as np
from hypothesis import given
from hypothesis import strategies as st

from host.gyro_dashboard import _to_s36
from model.fixed_point import QFormat, quantize_array


def _unpack_s36(lo: int, hi: int) -> int:
    raw = ((hi & 0xF) << 32) | (lo & 0xFFFFFFFF)
    return raw - (1 << 36) if (raw & (1 << 35)) else raw


@given(
    total_bits=st.integers(min_value=8, max_value=40),
    frac_ratio=st.floats(min_value=0.0, max_value=0.8),
    val=st.floats(min_value=-100.0, max_value=100.0, allow_nan=False, allow_infinity=False),
)
def test_qformat_bounds_and_idempotence(total_bits: int, frac_ratio: float, val: float) -> None:
    frac_bits = max(1, min(total_bits - 2, int(total_bits * frac_ratio)))
    qf = QFormat(total_bits=total_bits, frac_bits=frac_bits)
    q = qf.to_int(val)
    assert qf.min_int <= q <= qf.max_int
    # Round-trip idempotence: quantizing an already-quantized float is exact
    f = qf.to_float(q)
    assert qf.to_int(f) == q


@given(
    total_bits=st.integers(min_value=12, max_value=32),
    frac_bits=st.integers(min_value=4, max_value=10),
    a=st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
    b=st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
)
def test_qformat_monotonic_and_array_parity(total_bits: int, frac_bits: int, a: float, b: float) -> None:
    qf = QFormat(total_bits=total_bits, frac_bits=frac_bits)
    if a <= b:
        assert qf.to_int(a) <= qf.to_int(b)
    arr = np.array([a, b], dtype=np.float64)
    q_arr = quantize_array(arr, total_bits=total_bits, frac_bits=frac_bits)
    assert np.all(q_arr >= qf.to_float(qf.min_int))
    assert np.all(q_arr <= qf.to_float(qf.max_int))


@given(
    q_signed=st.integers(min_value=-(1 << 35), max_value=(1 << 35) - 1),
)
def test_s36_pack_unpack_exact_roundtrip(q_signed: int) -> None:
    frac = 34
    val = q_signed / float(1 << frac)
    lo, hi = _to_s36(val, frac)
    assert 0 <= lo <= 0xFFFFFFFF
    assert 0 <= hi <= 0xF
    recovered = _unpack_s36(lo, hi)
    # float64 has 53 bits of significand (> 36 bits), so every 36-bit integer round-trips bit-exact
    assert recovered == q_signed
