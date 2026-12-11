// =============================================================================
// radar_2d_fft_graph.cpp — Top-Level Vitis ADF Application Harness for XCVE2302
// =============================================================================
// Instantiates Radar2DFftGraph and executes 1 CPI frame under x86simulator or
// cycle-accurate aiesimulator once Xilinx aietools + Vitis_Libraries are installed.
// =============================================================================

#include "radar_2d_fft_graph.h"

radar_aie::Radar2DFftGraph radar_2d_fft_top;

#if defined(__AIESIM__) || defined(__X86SIM__)
int main(void) {
    radar_2d_fft_top.init();
    // Execute one complete CPI (kMPulses / kLanes range FFTs per lane -> corner-turn ->
    // kNRange / kLanes windowed Doppler FFTs per lane)
    radar_2d_fft_top.run(1);
    radar_2d_fft_top.end();
    return 0;
}
#endif
