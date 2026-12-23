SHELL := /bin/bash
VENV  := .venv
PY    := $(VENV)/bin/python
PIP   := $(VENV)/bin/pip
SIM   ?= verilator
VIVADO ?= vivado
VITIS  ?= vitis
XSDB   ?= xsdb
BOARD_REPO ?=
PROJECT ?= stage1_mems
JOBS ?= 8

.PHONY: help venv board-files lint lint-py lint-regmap verify-formal cov-reset cov-report check sim sim-nco sim-slot sim-lockin sim-plant sim-closed-loop sim-stage1-axis sim-postsynth-tcn sim-radar sim-radar-echo sim-radar-axis sim-wire-link sim-sonar-hil sim-sonar-dfe test-model test-radar-model test-r5f-aie test-stage1-host test-stage1-silicon test-stage2-host test-sonar-model test-browser-e2e plot-drg plot-hrg plot-space-hrg bd bit sw boot mock-host status watch-status clean

help:
	@echo "Targets:"
	@echo "  make status        Check ZUBoard 1CG hardware, Vivado/Vitis builds & RTL sims"
	@echo "  make watch-status  Live-refresh FPGA status every 2s"
	@echo "  make venv          Create Python venv and install cocotb/numpy/scipy/pytest"
	@echo "  make board-files   Download Avnet ZUBoard 1CG board files for Vivado 2024.2"
	@echo "  make test-model    Run Stage 1 DRG/HRG golden model & bit-width pytest suite"
	@echo "  make test-radar-model Run Stage 2 Radar fixed-point golden model pytest suite"
	@echo "  make plot-drg      Plot DRG (11 kHz, Q=100k) closed-loop simulation"
	@echo "  make plot-hrg      Plot Micro-HRG (11 kHz, Q=1M) closed-loop simulation"
	@echo "  make plot-space-hrg Plot Space HRG (4.2 kHz, Q=5M) closed-loop simulation"
	@echo "  make lint          Run Verilator lint on all SystemVerilog RTL"
	@echo "  make lint-py       Run Ruff static checks on Python (host/model/sim/tools)"
	@echo "  make lint-regmap   Verify cross-layer Tcl/C/Python register base addresses"
	@echo "  make check         Run fast static + model + mock-host verification gate"
	@echo "  make sim           Run all cocotb + Verilator RTL testbenches"
	@echo "  make sim-radar     Run Stage 2 Radar 2D FFT + Corner-Turn + CA-CFAR sim"
	@echo "  make sim-radar-echo Run Stage 2 Radar Echo Generator + RDM/CFAR wiring sim"
	@echo "  make sim-radar-axis Run Stage 2 Radar AXI4-Lite + AXI4-Stream slot wrap sim"
	@echo "  make bd            Generate Vivado 2024.2 BD (PROJECT=stage0|stage1_mems|stage2_radar|stage2_radar_ai)"
	@echo "  make bit           Full Vivado synth/impl/bitstream + .xsa (PROJECT=$(PROJECT))"
	@echo "  make mock-host     Run host UDP client in offline --mock mode"
	@echo "  make clean         Remove simulation and Vivado build outputs"

venv:
	python3 -m venv $(VENV)
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt

board-files:
	rm -rf hw/board_files/.tmp_xbs
	git clone --depth 1 --filter=blob:none --sparse --branch 2024.2 \
		https://github.com/Xilinx/XilinxBoardStore.git hw/board_files/.tmp_xbs
	git -C hw/board_files/.tmp_xbs sparse-checkout set boards/Avnet/zub1cg
	mkdir -p hw/board_files
	rm -rf hw/board_files/zub1cg
	mv hw/board_files/.tmp_xbs/boards/Avnet/zub1cg hw/board_files/zub1cg
	rm -rf hw/board_files/.tmp_xbs
	@echo "Installed ZUBoard 1CG board files in hw/board_files/zub1cg"

lint:
	verilator --lint-only -Wall --sv --top-module sv_axil_slave_if rtl/common/sv_axil_slave_if.sv
	verilator --lint-only -Wall --sv --top-module sv_sync_fifo rtl/common/sv_sync_fifo.sv
	verilator --lint-only -Wall --sv --top-module axil_regfile \
		rtl/common/sv_axil_slave_if.sv rtl/common/axil_regfile.sv
	verilator --lint-only -Wall --sv --top-module sv_imu_spi_master \
		rtl/common/sv_axil_slave_if.sv rtl/robotics_io/sv_imu_spi_master.sv
	verilator --lint-only -Wall --sv --top-module imu_spi_bd_wrap \
		rtl/common/sv_axil_slave_if.sv rtl/robotics_io/sv_imu_spi_master.sv \
		rtl/robotics_io/imu_spi_bd_wrap.v
	verilator --lint-only -Wall --sv --top-module stage0_dsp_slot \
		rtl/common/sv_nco_cordic.sv rtl/common/stage0_dsp_slot.sv
	verilator --lint-only -Wall --sv --top-module mems_hil_axis_wrap \
		rtl/common/sv_axil_slave_if.sv \
		rtl/common/sv_nco_cordic.sv \
		rtl/common/sv_pi_ctrl.sv \
		rtl/common/sv_lockin.sv \
		rtl/mems_hil/mems_plant_2dof.sv \
		rtl/mems_hil/mems_ctrl_top.sv \
		rtl/mems_hil/mems_hil_top.sv \
		rtl/mems_hil/mems_tcn_hyst_int8.sv \
		rtl/mems_hil/mems_hil_axis_wrap.sv
	verilator --lint-only -Wall --sv --top-module sv_radar_rdm_cfar_top \
		rtl/radar_rf/sv_fft_radix2.sv \
		rtl/radar_rf/sv_bram_corner_turn.sv \
		rtl/radar_rf/sv_ca_cfar_2d.sv \
		rtl/radar_rf/sv_radar_rdm_cfar_top.sv
	verilator --lint-only -Wall --sv --top-module sv_radar_echo_gen \
		rtl/radar_rf/sv_radar_echo_gen.sv
	verilator --lint-only -Wall --sv --top-module radar_rf_axis_wrap \
		rtl/common/sv_axil_slave_if.sv \
		rtl/common/sv_sync_fifo.sv \
		rtl/radar_rf/sv_radar_echo_gen.sv \
		rtl/radar_rf/sv_fft_radix2.sv \
		rtl/radar_rf/sv_bram_corner_turn.sv \
		rtl/radar_rf/sv_ca_cfar_2d.sv \
		rtl/radar_rf/sv_radar_rdm_cfar_top.sv \
		rtl/radar_rf/radar_rf_axis_wrap.sv
	verilator --lint-only -Wall --sv --top-module stage2_bd_wrap \
		rtl/common/sv_axil_slave_if.sv \
		rtl/common/sv_sync_fifo.sv \
		rtl/radar_rf/sv_radar_echo_gen.sv \
		rtl/radar_rf/sv_fft_radix2.sv \
		rtl/radar_rf/sv_bram_corner_turn.sv \
		rtl/radar_rf/sv_ca_cfar_2d.sv \
		rtl/radar_rf/sv_radar_rdm_cfar_top.sv \
		rtl/radar_rf/radar_rf_axis_wrap.sv \
		rtl/radar_rf/stage2_bd_wrap.v
	verilator --lint-only -Wall --sv --top-module tb_hil_wire_link \
		rtl/common/sv_async_fifo.sv \
		rtl/common/sv_hil_wire_link.sv \
		sim/tb_hil_wire_link.sv
	verilator --lint-only -Wall --sv --top-module sonar_channel_hil \
		rtl/common/sv_nco_cordic.sv \
		rtl/sonar_dsp/sonar_channel_hil.sv
	verilator --lint-only -Wall --sv --top-module sonar_hil_axis_wrap \
		rtl/common/sv_axil_slave_if.sv \
		rtl/common/sv_nco_cordic.sv \
		rtl/sonar_dsp/sonar_channel_hil.sv \
		rtl/sonar_dsp/sonar_dfe_ipnlms.sv \
		rtl/sonar_dsp/sonar_hil_axis_wrap.sv

lint-py:
	$(VENV)/bin/ruff check host model sim tools

lint-regmap:
	$(PY) tools/check_regmap_sync.py

verify-formal:
	$(PY) tools/verify_split_reg_z3.py

cov-reset:
	rm -f .coverage .coverage.*

cov-report:
	$(VENV)/bin/coverage report --skip-empty

check: lint lint-py lint-regmap verify-formal cov-reset test-model test-radar-model test-r5f-aie test-sonar-model test-stage1-host test-stage2-host cov-report mock-host

sim: sim-nco sim-slot sim-lockin sim-plant sim-closed-loop sim-stage1-axis sim-radar sim-radar-echo sim-radar-axis sim-wire-link

sim-nco:
	@echo "=== Running cocotb: sv_nco_cordic ==="
	$(PY) -m pytest -s sim/test_nco.py

sim-slot:
	@echo "=== Running cocotb: stage0_dsp_slot ==="
	$(PY) -m pytest -s sim/test_stage0_slot.py

sim-lockin:
	@echo "=== Running cocotb: sv_lockin & sv_pi_ctrl ==="
	$(PY) -m pytest -s sim/test_lockin_pi.py

sim-plant:
	@echo "=== Running cocotb: mems_plant_2dof (DRG Q=100k & HRG Q=1M) ==="
	$(PY) -m pytest -s sim/test_mems_plant.py

sim-closed-loop:
	@echo "=== Running cocotb: mems_hil_top closed-loop DRG ==="
	$(PY) -m pytest -s sim/test_mems_closed_loop.py

sim-stage1-axis:
	@echo "=== Running cocotb: mems_hil_axis_wrap (AXI-Lite + 8-word AXI-Stream) ==="
	$(PY) -m pytest -s sim/test_stage1_axis.py

sim-postsynth-tcn:
	@echo "=== Running Vivado OOC synth + xsim post-synthesis netlist test (mems_tcn_hyst_int8) ==="
	./sim/run_postsynth_tcn_xsim.sh

sim-radar:
	@echo "=== Running cocotb: Stage 2 Radar 2D FFT + BRAM Corner-Turn + 2D CA-CFAR ==="
	$(PY) -m pytest -s sim/test_radar_rdm_cfar.py

sim-radar-echo:
	@echo "=== Running cocotb: Stage 2 Radar Echo Generator + RDM/CFAR Direct Wiring ==="
	$(PY) -m pytest -s sim/test_radar_echo_gen.py

sim-radar-axis:
	@echo "=== Running cocotb: Stage 2 Radar AXI4-Lite + AXI4-Stream DSP Slot Wrapper ==="
	$(PY) -m pytest -s sim/test_stage2_axis.py

sim-wire-link:
	@echo "=== Running cocotb: Dual-Board 2-bit SDR Wire Link (+50 ppm drift & CRC-8) ==="
	$(PY) -m pytest -s sim/test_hil_wire_link.py

sim-sonar-hil:
	@echo "=== Running cocotb: Stage 4 kHz Sonar Multipath + Farrow + Doppler HIL (sonar_channel_hil.sv) ==="
	PYTHONPATH=. $(PY) -m pytest -s sim/test_sonar_channel_hil.py

sim-sonar-dfe:
	@echo "=== Running cocotb: Stage 4 Closed-Loop AXI-Lite Sonar HIL -> IPNLMS-DFE+PLL ==="
	PYTHONPATH=. $(PY) -m pytest -s sim/test_sonar_dfe_closed_loop.py

test-sonar-model:
	@echo "=== Running Stage 4 kHz Sonar Multipath & ULA Beamformer pytest suite ==="
	PYTHONPATH=. $(PY) -m pytest -v --cov=model --cov-append --cov-report= model/test_sonar_model.py

test-model:
	@echo "=== Running Stage 1 DRG/HRG golden model & bit-width study ==="
	PYTHONPATH=. $(PY) model/fixed_point.py
	PYTHONPATH=. $(PY) -m pytest -v --cov=model --cov-append --cov-report= model/test_mems_model.py model/test_fixed_point_properties.py

test-radar-model:
	@echo "=== Running Stage 2 Radar, Clutter Mitigation & RF Hardware Budget pytest suite ==="
	PYTHONPATH=. $(PY) -m pytest -v --cov=model --cov-append --cov-report= model/test_radar_model.py model/test_clutter_mitigation.py model/test_rf_hardware_budget.py

test-r5f-aie:
	@echo "=== Running Cortex-R5F C99 (IMU Nav, SelfCal GN, TCN) & Versal AIE-ML Emulator pytest suite ==="
	PYTHONPATH=. $(PY) -m pytest -v --cov=model --cov=aie_ve2302 --cov-append --cov-report= model/test_r5f_imu_nav.py model/test_r5f_selfcal_gn.py model/test_r5f_tcn_integration.py aie_ve2302/test_ve2302_aie_emu.py

test-stage1-host:
	@echo "=== Running Stage 1 decoder, GNC/Celestial/TCN, Booster RTLS, v6 4-Pillar & Falsification + live IMU cockpit QA pytest suite ==="
	PYTHONPATH=. $(PY) -m pytest -v --cov=host --cov-append --cov-report= host/test_decode_hw_frames.py host/test_imu_live_web.py host/test_hootl_ai_imu_and_split.py host/test_sim_physics_realism.py host/test_stage1_v5_gnc_tcn.py host/test_booster_gnc_mc.py host/test_r5f_gnc_parity.py host/test_lunar_lidar_hda.py host/test_tetrad_fdi.py host/test_hypersonic_hgv.py host/test_stage1_v6_falsification.py host/test_ftrt_autotuner_and_twin.py

test-stage1-silicon:
	@echo "=== Running Stage 1 live-silicon HIL smoke gate (ZUBoard 1CG 0-LSB TCN + 100 Hz DMA) ==="
	PYTHONPATH=. $(PY) -m pytest -v host/test_stage1_silicon_smoke.py

test-stage2-host:
	@echo "=== Running Stage 2 C99 R5F Split-KalmanNet E2E + step-latency gate ==="
	PYTHONPATH=. $(PY) -m pytest -v --cov=host --cov-append --cov-report= host/test_stage2_host.py

test-browser-e2e:
	@echo "=== Running headless Playwright browser E2E smoke tests (IMU + Radar live web) ==="
	PYTHONPATH=. $(PY) -m pytest -v host/test_browser_e2e.py

plot-drg:
	PYTHONPATH=. $(PY) model/mems_gyro_model.py --preset drg_11khz_q100k

plot-hrg:
	PYTHONPATH=. $(PY) model/mems_gyro_model.py --preset hrg_micro_11khz_q1m

plot-space-hrg:
	PYTHONPATH=. $(PY) model/mems_gyro_model.py --preset hrg_space_4khz_q5m

bd:
	mkdir -p hw/build
	PROJECT=$(PROJECT) PL_CLK_MHZ=$(PL_CLK_MHZ) BOARD_REPO=$(BOARD_REPO) HLS_IP_REPO=$(HLS_IP_REPO) $(VIVADO) -mode batch -source hw/scripts/create_bd.tcl \
		-log hw/build/create_bd_$(PROJECT).log -journal hw/build/create_bd_$(PROJECT).jou

bit:
	mkdir -p hw/build
	PROJECT=$(PROJECT) PL_CLK_MHZ=$(PL_CLK_MHZ) BOARD_REPO=$(BOARD_REPO) HLS_IP_REPO=$(HLS_IP_REPO) JOBS=$(JOBS) $(VIVADO) -mode batch -source hw/scripts/build_bit.tcl \
		-log hw/build/build_bit_$(PROJECT).log -journal hw/build/build_bit_$(PROJECT).jou

sw:
	PROJECT=$(PROJECT) $(VITIS) -s sw/build_vitis.py $(PROJECT)

boot:
	PROJECT=$(PROJECT) $(XSDB) sw/boot_jtag.tcl

mock-host:
	$(PY) host/zuboard_client.py --mock --freq-hz 16000 --samples 2048 --no-plot

status:
	@python3 host/fpga_status.py

watch-status:
	@python3 host/fpga_status.py --watch 2

clean:
	rm -rf sim/sim_build sim/results.xml sim/*.vcd sim/*.fst hw/build .Xil *.log *.jou
