# =============================================================================
# Makefile — XCVE2302 AIE-ML cint32 2D Radar FFT Prototype & Software Emulator
# =============================================================================
# Local targets (run right now with g++ -O3 + repo .venv, no aietools required):
#   make emu         - Build C++17 bit-exact cint32 x cint16 AIE-ML emulator (.so + CLI)
#   make test        - Run pytest bit-exact & XCVE2302 resource/cycle verification suite
#   make report      - Run full Torrance clutter + VE2302 benchmark & regenerate HTML/JSON
#
# Vitis 2024.2 AIE-ML targets (require Versal AI Edge + aietools + Vitis_Libraries/dsp):
#   make aie-x86sim  - Compile ADF graph for x86simulator (functional check)
#   make aie-sim     - Compile ADF graph for xcve2302-sfva784-1LP-e-S & run aiesimulator
# =============================================================================

SHELL       := /bin/bash
CXX         := g++
CXXFLAGS    := -O3 -std=c++17 -Wall -Wextra -Wpedantic -fPIC
PYTHON      := ../.venv/bin/python
PYTEST      := ../.venv/bin/pytest
RUFF        := ../.venv/bin/ruff

VITIS_ROOT  ?= /tools/Xilinx/Vitis/2024.2
AIETOOLS    := $(VITIS_ROOT)/aietools
DSPLIB_ROOT ?= /tools/Xilinx/Vitis_Libraries/dsp
PART        ?= xcve2302-sfva784-1LP-e-S
# 0 = 256x64 (ZUBoard parity), 1 = 1024x512 (MemTile sweetspot), 2 = 2048x1024 (DDR4 NoC)
PROFILE     ?= 1

BUILD_DIR   := build
EMU_SRC     := emu/aieml_cint32_2dfft_emu.cpp
EMU_SO      := $(BUILD_DIR)/libaieml_cint32_emu.so
EMU_BIN     := $(BUILD_DIR)/aieml_cint32_emu_cli

.PHONY: all emu test report lint aie-preflight aie-x86sim aie-sim clean

all: emu test

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

emu: $(EMU_SO) $(EMU_BIN)

$(EMU_SO): $(EMU_SRC) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -shared -o $@ $< -lm

$(EMU_BIN): $(EMU_SRC) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -DAIEML_EMU_BUILD_CLI -o $@ $< -lm

test: emu
	$(PYTEST) -v test_ve2302_aie_emu.py

report: emu
	$(PYTHON) run_ve2302_benchmark.py

lint:
	$(RUFF) check run_ve2302_benchmark.py test_ve2302_aie_emu.py

# -----------------------------------------------------------------------------
# Vitis 2024.2 AIE-ML Compiler / Simulator Preflight & Targets
# -----------------------------------------------------------------------------
aie-preflight:
	@if [ ! -d "$(AIETOOLS)" ] || [ ! -x "$(VITIS_ROOT)/bin/v++" ]; then \
		echo "ERROR: Vitis AIE Engine Tools ($(AIETOOLS)) are NOT installed on this host."; \
		echo ""; \
		echo "Verified host state: $(VITIS_ROOT) has Vitis Embedded + Vitis HLS (Zynq/UltraScale+) only."; \
		echo "To enable real aiecompiler / x86simulator / aiesimulator for XCVE2302:"; \
		echo "  1. Run Xilinx Information Center / Unified Installer (xic -> Add Design Tools or Devices):"; \
		echo "       Select: Vitis -> AI Engine Tools + Devices -> Versal AI Edge Series (XCVE2302, free in Standard Edition)"; \
		echo "  2. Clone AMD Vitis_Libraries (2024.2 tag):"; \
		echo "       git clone --branch 2024.2 --depth 1 https://github.com/Xilinx/Vitis_Libraries.git $(HOME)/Vitis_Libraries"; \
		echo "  3. Source $(VITIS_ROOT)/settings64.sh and re-run: make aie-x86sim PROFILE=$(PROFILE)"; \
		exit 1; \
	fi
	@if [ ! -d "$(DSPLIB_ROOT)/L2/include/aie" ]; then \
		echo "ERROR: Vitis_Libraries DSPLib not found at $(DSPLIB_ROOT)."; \
		echo "Clone with: git clone --branch 2024.2 --depth 1 https://github.com/Xilinx/Vitis_Libraries.git $(HOME)/Vitis_Libraries"; \
		exit 1; \
	fi

aie-x86sim: aie-preflight | $(BUILD_DIR)
	source $(VITIS_ROOT)/settings64.sh && \
	v++ -c --mode aie --target x86sim \
		--part $(PART) \
		--work_dir $(BUILD_DIR)/Work_x86sim_p$(PROFILE) \
		--include src \
		--include $(DSPLIB_ROOT)/L2/include/aie \
		--include $(DSPLIB_ROOT)/L1/include/aie \
		--include $(DSPLIB_ROOT)/L1/src/aie \
		--aie.Xpreproc="-DRADAR_PROFILE=$(PROFILE)" \
		src/radar_2d_fft_graph.cpp && \
	x86simulator --pkg-dir=$(BUILD_DIR)/Work_x86sim_p$(PROFILE)

aie-sim: aie-preflight | $(BUILD_DIR)
	source $(VITIS_ROOT)/settings64.sh && \
	v++ -c --mode aie --target hw \
		--part $(PART) \
		--work_dir $(BUILD_DIR)/Work_hw_p$(PROFILE) \
		--include src \
		--include $(DSPLIB_ROOT)/L2/include/aie \
		--include $(DSPLIB_ROOT)/L1/include/aie \
		--include $(DSPLIB_ROOT)/L1/src/aie \
		--aie.Xpreproc="-DRADAR_PROFILE=$(PROFILE)" \
		src/radar_2d_fft_graph.cpp && \
	aiesimulator --pkg-dir=$(BUILD_DIR)/Work_hw_p$(PROFILE) --profile

clean:
	rm -rf $(BUILD_DIR)
