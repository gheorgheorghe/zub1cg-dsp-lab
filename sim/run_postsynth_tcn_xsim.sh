#!/usr/bin/env bash
# ============================================================================
# Post-Synthesis Functional Netlist Regression for mems_tcn_hyst_int8 (Vivado xsim)
#
# 1. Synthesizes rtl/mems_hil/mems_tcn_hyst_int8.sv out-of-context for xczu1cg
#    using Vivado 2024.2 and runs hw/scripts/check_synth_invariants.tcl.
# 2. Exports post-synth Verilog netlist (with real DSP48E2 & SRL16E primitives).
# 3. Simulates all 70 thermal hysteresis golden vectors in Vivado xsim against
#    Xilinx unisims_ver and asserts 0-LSB exact match + CTRL[15] gating.
# ============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if ! command -v vivado >/dev/null 2>&1; then
    if [[ -f /tools/Xilinx/Vivado/2024.2/settings64.sh ]]; then
        # shellcheck disable=SC1091
        source /tools/Xilinx/Vivado/2024.2/settings64.sh
    else
        echo "ERROR: vivado/xsim not found on PATH." >&2
        exit 1
    fi
fi

BUILD_DIR="$REPO_ROOT/sim/sim_build"
mkdir -p "$BUILD_DIR"

# 1. Extract 70-step golden vector file from sim/pl_tcn_int8_vectors.json
.venv/bin/python - <<'PY'
import json
from pathlib import Path
v = json.loads(Path("sim/pl_tcn_int8_vectors.json").read_text())
lines = [f"{d} {e}\n" for d, e in zip(v["dT_cycle_q8"], v["expected_mdph"], strict=True)]
Path("sim/sim_build/pl_tcn_postsynth_vectors.txt").write_text("".join(lines))
print(f"Prepared {len(lines)} golden vectors for post-synth xsim.")
PY

# 2. Out-of-context Vivado synthesis + DSP48E2 RND invariant check + funcsim netlist export
cat > "$BUILD_DIR/synth_tcn_ooc.tcl" <<'TCL'
read_verilog -sv rtl/mems_hil/mems_tcn_hyst_int8.sv
synth_design -top mems_tcn_hyst_int8 -part xczu1cg-sbva484-1-e -mode out_of_context
# Check every DSP48E2 in this standalone module for non-zero RND / OPMODE[8:7]=2'b10
set dsps [get_cells -quiet -hier -filter {REF_NAME == DSP48E2}]
foreach d $dsps {
    set rnd_val [string toupper [get_property -quiet RND $d]]
    puts "INFO: OOC DSP48E2 $d -> PREG=[get_property PREG $d] OPMODEREG=[get_property OPMODEREG $d] RND=$rnd_val"
    if {$rnd_val ne "" && $rnd_val ne "48'H000000000000" && $rnd_val ne "0"} {
        error "ERROR: OOC DSP48E2 $d has non-zero RND=$rnd_val (Vivado RND retiming bug)!"
    }
}
write_verilog -force -mode funcsim sim/sim_build/mems_tcn_hyst_int8_funcsim.v
TCL

echo "=== [1/3] Vivado OOC synthesis + DSP48E2 RND check ==="
vivado -mode batch -nojournal -nolog -source "$BUILD_DIR/synth_tcn_ooc.tcl"

# 3. Compile and run Vivado xsim with Xilinx unisims_ver
echo "=== [2/3] Compiling post-synth netlist with Xilinx unisims_ver ==="
pushd "$BUILD_DIR" >/dev/null
xvlog --sv --nolog \
    "$XILINX_VIVADO/data/verilog/src/glbl.v" \
    "$BUILD_DIR/mems_tcn_hyst_int8_funcsim.v" \
    "$REPO_ROOT/sim/tb_pl_tcn_postsynth.sv"
xelab --nolog -debug off -L unisims_ver -L secureip \
    work.tb_pl_tcn_postsynth work.glbl -s tb_pl_tcn_postsynth_sim
popd >/dev/null

echo "=== [3/3] Running post-synthesis xsim bit-exact verification (70 steps) ==="
xsim --nolog --xsimdir "$BUILD_DIR/xsim.dir" tb_pl_tcn_postsynth_sim -R
