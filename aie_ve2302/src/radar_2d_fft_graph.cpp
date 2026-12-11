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
#if RADAR_PROFILE == PROFILE_CANONICAL_2048x1024
    // External LPDDR4/DDR4 NoC GMIO 2D corner-turn (16 MB cube > XCVE2302 8.5 MB MemTiles)
    constexpr std::size_t kLaneSamples =
        static_cast<std::size_t>(radar_aie::Radar2DFftGraph::kRowsPerLane) * radar_aie::kNRange;
    constexpr std::size_t kLaneBytes = kLaneSamples * sizeof(cint32);
    cint32* wr_buf[radar_aie::kParallelLanes];
    cint32* rd_buf[radar_aie::kParallelLanes];
    for (unsigned int lane = 0; lane < radar_aie::kParallelLanes; ++lane) {
        wr_buf[lane] = reinterpret_cast<cint32*>(adf::GMIO::malloc(kLaneBytes));
        rd_buf[lane] = reinterpret_cast<cint32*>(adf::GMIO::malloc(kLaneBytes));
    }
    for (unsigned int cpi = 0; cpi < radar_aie::kRadarNumCpis; ++cpi) {
        radar_2d_fft_top.run(1);
        for (unsigned int lane = 0; lane < radar_aie::kParallelLanes; ++lane) {
            radar_2d_fft_top.noc_corner_wr[lane].aie2gm_nb(wr_buf[lane], kLaneBytes);
        }
        for (unsigned int lane = 0; lane < radar_aie::kParallelLanes; ++lane) {
            radar_2d_fft_top.noc_corner_wr[lane].wait();
        }
        // Transpose row-major [M x N] in LPDDR4 into column-major [N x M] Doppler lanes
        for (unsigned int p = 0; p < radar_aie::kMPulses; ++p) {
            const unsigned int wr_lane = p / radar_aie::Radar2DFftGraph::kRowsPerLane;
            const unsigned int wr_row  = p % radar_aie::Radar2DFftGraph::kRowsPerLane;
            const cint32* src_row = wr_buf[wr_lane] + static_cast<std::size_t>(wr_row) * radar_aie::kNRange;
            for (unsigned int r = 0; r < radar_aie::kNRange; ++r) {
                const unsigned int rd_lane = r / radar_aie::Radar2DFftGraph::kColsPerLane;
                const unsigned int rd_col  = r % radar_aie::Radar2DFftGraph::kColsPerLane;
                rd_buf[rd_lane][static_cast<std::size_t>(rd_col) * radar_aie::kMPulses + p] = src_row[r];
            }
        }
        for (unsigned int lane = 0; lane < radar_aie::kParallelLanes; ++lane) {
            radar_2d_fft_top.noc_corner_rd[lane].gm2aie_nb(rd_buf[lane], kLaneBytes);
        }
        for (unsigned int lane = 0; lane < radar_aie::kParallelLanes; ++lane) {
            radar_2d_fft_top.noc_corner_rd[lane].wait();
        }
        radar_2d_fft_top.wait();
    }
    for (unsigned int lane = 0; lane < radar_aie::kParallelLanes; ++lane) {
        adf::GMIO::free(wr_buf[lane]);
        adf::GMIO::free(rd_buf[lane]);
    }
#else
    // Execute kRadarNumCpis complete CPIs (kMPulses / kLanes range FFTs per lane -> corner-turn ->
    // kNRange / kLanes windowed Doppler FFTs per lane)
    radar_2d_fft_top.run(radar_aie::kRadarNumCpis);
#endif
    radar_2d_fft_top.end();
    return 0;
}
#endif
