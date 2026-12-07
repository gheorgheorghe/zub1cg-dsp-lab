"""Stage 2 FMCW / Pulse-Doppler Fixed-Point Radar Golden Model (Backwards-Compatible Facade).

Split cleanly into three domain modules:
  - ``model/radar_physics.py``     : Ku-band physics, grid profiles, resource budgets, target specs
  - ``model/radar_dsp_fixed.py``   : Bit-exact RTL echo gen, R2SDF FFT, MTI, 2D CA-CFAR, SQNR/SFDR
  - ``model/radar_tracker_ref.py`` : Reference Kalman/Alpha-Beta filter, Hungarian GNN, M-of-N manager

All symbols are re-exported here so existing tests, cocotb benches, and host
scripts importing from ``model.radar_sim_model`` continue to work unchanged.
"""

from __future__ import annotations

from model.radar_physics import (  # noqa: F401
    CANONICAL_GRID,
    C_LIGHT_MPS,
    DEFAULT_F0_HZ,
    DEFAULT_PRF_HZ,
    ECHO_COS_QW_Q15,
    FFT_COS_Q15,
    PRNG_DEFAULT_SEED,
    SILICON_GRID,
    SIM_GRID,
    XCZU1CG_BRAM36K_COUNT,
    XCZU1CG_BRAM_BITS,
    XCZU1CG_DSP48E2_COUNT,
    EchoGenState,
    GridProfile,
    RadarEchoConfig,
    RadarPhysics,
    TargetSpec,
    _SALT_0,
    _SALT_1,
    _SALT_2,
    _SALT_3,
    _SALT_CLUT,
    grid_resource_budget,
)
from model.radar_dsp_fixed import (  # noqa: F401
    RDMPipelineResult,
    _bitrev_indices,
    _fft_cos_full_q15,
    _fft_sin_half_q15,
    _s12,
    _safe_seed,
    _xorshift32,
    ca_cfar_2d_int,
    compute_sfdr_dbc,
    compute_sqnr_db,
    extract_subbin_detections,
    generate_echo_cpi_int16,
    init_echo_state,
    mti_3pulse_fixed,
    noise_amp_for_complex_sigma,
    pack_iq_axis,
    parabolic_subbin_peak,
    r2sdf_fft_fixed_1d,
    run_rdm_float,
    run_rdm_pipeline_fixed,
)
from model.radar_tracker_ref import (  # noqa: F401
    KalmanRangeDopplerFilter,
    Track,
    TrackManager,
    evaluate_track_custody,
    gnn_associate,
)
