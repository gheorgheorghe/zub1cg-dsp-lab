// ============================================================================
// Module: sv_axil_slave_if
// Description:
//   Reusable, AXI4-Lite compliant 32-bit slave bus adapter designed for Vivado
//   AXI SmartConnect (independent AW and W channel acceptance, full byte-strobe
//   forwarding, optional 1-cycle registered write pipeline for 200+ MHz timing).
//
//   Local bus contract:
//     - Write: `wr_en` pulses for 1 cycle with valid `wr_addr`, `wr_data`,
//       and `wr_strb`. Caller latches register updates on `posedge aclk` when
//       `wr_en` is high.
//     - Read:  `rd_en` pulses for 1 cycle with valid `rd_addr`. Caller drives
//       combinational `rd_data` for `rd_addr`; this module registers `rd_data`
//       into `s_axi_rdata` on the same `posedge aclk` (allowing caller to also
//       trigger atomic read side-effects like snapshot freezes on `rd_en`).
// ============================================================================
`timescale 1ns / 1ps

module sv_axil_slave_if #(
    parameter int ADDR_W  = 8,   // Byte address width (e.g., 6=64B, 8=256B)
    parameter bit PIPE_WR = 1'b0, // 0: single-cycle commit; 1: 1-cycle registered commit
    parameter bit PIPE_RD = 1'b0  // 0: single-cycle read mux; 1: 1-cycle registered araddr -> rdata
) (
    input  logic              aclk,
    input  logic              aresetn,

    // AXI4-Lite Slave Interface
    input  logic [ADDR_W-1:0] s_axi_awaddr,
    input  logic              s_axi_awvalid,
    output logic              s_axi_awready,

    input  logic [31:0]       s_axi_wdata,
    input  logic [3:0]        s_axi_wstrb,
    input  logic              s_axi_wvalid,
    output logic              s_axi_wready,

    output logic [1:0]        s_axi_bresp,
    output logic              s_axi_bvalid,
    input  logic              s_axi_bready,

    input  logic [ADDR_W-1:0] s_axi_araddr,
    input  logic              s_axi_arvalid,
    output logic              s_axi_arready,

    output logic [31:0]       s_axi_rdata,
    output logic [1:0]        s_axi_rresp,
    output logic              s_axi_rvalid,
    input  logic              s_axi_rready,

    // Simple Local Register-Bus Interface
    output logic              wr_en,
    output logic [ADDR_W-1:0] wr_addr,
    output logic [31:0]       wr_data,
    output logic [3:0]        wr_strb,

    output logic              rd_en,
    output logic [ADDR_W-1:0] rd_addr,
    input  logic [31:0]       rd_data
);

    // ------------------------------------------------------------------------
    // Write Channel (Independent AW & W Acceptance)
    // ------------------------------------------------------------------------
    logic              aw_latched;
    logic [ADDR_W-1:0] aw_addr_reg;
    logic              w_latched;
    logic [31:0]       w_data_reg;
    logic [3:0]        w_strb_reg;

    logic              wr_pend;
    (* max_fanout = 32 *) logic [ADDR_W-1:0] wr_pend_addr;
    (* max_fanout = 32 *) logic [31:0]       wr_pend_data;
    (* max_fanout = 32 *) logic [3:0]        wr_pend_strb;

    logic [ADDR_W-1:0] wr_addr_eff;
    logic [31:0]       wr_data_eff;
    logic [3:0]        wr_strb_eff;
    logic              wr_fire;

    assign s_axi_bresp   = 2'b00; // OKAY
    assign s_axi_awready = !aw_latched && !(PIPE_WR && wr_pend) && !s_axi_bvalid;
    assign s_axi_wready  = !w_latched  && !(PIPE_WR && wr_pend) && !s_axi_bvalid;

    assign wr_fire = !(PIPE_WR && wr_pend) &&
                     (aw_latched || (s_axi_awvalid && s_axi_awready)) &&
                     (w_latched  || (s_axi_wvalid  && s_axi_wready));

    assign wr_addr_eff = aw_latched ? aw_addr_reg : s_axi_awaddr;
    assign wr_data_eff = w_latched  ? w_data_reg  : s_axi_wdata;
    assign wr_strb_eff = w_latched  ? w_strb_reg  : s_axi_wstrb;

    assign wr_en   = PIPE_WR ? wr_pend      : wr_fire;
    assign wr_addr = PIPE_WR ? wr_pend_addr : wr_addr_eff;
    assign wr_data = PIPE_WR ? wr_pend_data : wr_data_eff;
    assign wr_strb = PIPE_WR ? wr_pend_strb : wr_strb_eff;

    always_ff @(posedge aclk) begin
        if (!aresetn) begin
            aw_latched   <= 1'b0;
            w_latched    <= 1'b0;
            aw_addr_reg  <= '0;
            w_data_reg   <= 32'h0;
            w_strb_reg   <= 4'h0;
            wr_pend      <= 1'b0;
            wr_pend_addr <= '0;
            wr_pend_data <= 32'h0;
            wr_pend_strb <= 4'h0;
            s_axi_bvalid <= 1'b0;
        end else begin
            if (s_axi_bvalid && s_axi_bready) begin
                s_axi_bvalid <= 1'b0;
            end

            if (PIPE_WR && wr_pend) begin
                wr_pend      <= 1'b0;
                s_axi_bvalid <= 1'b1;
            end else if (wr_fire) begin
                aw_latched <= 1'b0;
                w_latched  <= 1'b0;
                if (PIPE_WR) begin
                    wr_pend      <= 1'b1;
                    wr_pend_addr <= wr_addr_eff;
                    wr_pend_data <= wr_data_eff;
                    wr_pend_strb <= wr_strb_eff;
                end else begin
                    s_axi_bvalid <= 1'b1;
                end
            end else begin
                if (s_axi_awvalid && s_axi_awready) begin
                    aw_latched  <= 1'b1;
                    aw_addr_reg <= s_axi_awaddr;
                end
                if (s_axi_wvalid && s_axi_wready) begin
                    w_latched  <= 1'b1;
                    w_data_reg <= s_axi_wdata;
                    w_strb_reg <= s_axi_wstrb;
                end
            end
        end
    end

    // ------------------------------------------------------------------------
    // Read Channel (Optional 2-Cycle Address + Sub-Mux Staging for 280+ MHz 64:1 Muxes)
    // ------------------------------------------------------------------------
    logic              rd_pend;
    logic              rd_pend_d1;
    logic [ADDR_W-1:0] rd_pend_addr;
    logic              ar_fire;

    assign s_axi_arready = !s_axi_rvalid && !(PIPE_RD && (rd_pend || rd_pend_d1));
    assign s_axi_rresp   = 2'b00; // OKAY
    assign ar_fire       = s_axi_arvalid && s_axi_arready;
    assign rd_en         = PIPE_RD ? rd_pend_d1   : ar_fire;
    assign rd_addr       = PIPE_RD ? rd_pend_addr : s_axi_araddr;

    always_ff @(posedge aclk) begin
        if (!aresetn) begin
            rd_pend      <= 1'b0;
            rd_pend_d1   <= 1'b0;
            rd_pend_addr <= '0;
            s_axi_rvalid <= 1'b0;
            s_axi_rdata  <= 32'h0;
        end else begin
            if (s_axi_rvalid && s_axi_rready) begin
                s_axi_rvalid <= 1'b0;
            end
            if (PIPE_RD) begin
                if (rd_pend_d1) begin
                    rd_pend_d1   <= 1'b0;
                    s_axi_rvalid <= 1'b1;
                    s_axi_rdata  <= rd_data;
                end else if (rd_pend) begin
                    rd_pend      <= 1'b0;
                    rd_pend_d1   <= 1'b1;
                end else if (ar_fire) begin
                    rd_pend      <= 1'b1;
                    rd_pend_addr <= s_axi_araddr;
                end
            end else if (ar_fire) begin
                s_axi_rvalid <= 1'b1;
                s_axi_rdata  <= rd_data;
            end
        end
    end

endmodule
