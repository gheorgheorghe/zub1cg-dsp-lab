// ============================================================================
// Post-Synthesis Functional Netlist Testbench for mems_tcn_hyst_int8
// Runs in Vivado xsim against Xilinx unisims_ver (real DSP48E2 + SRL16E models)
// using the exact 70-step thermal hysteresis golden vectors.
//
// Catches Vivado synthesis divergences (e.g. DSP48E2 .RND retiming bugs or
// SRL reset mismatches) that behavioral Verilator simulation cannot see.
// ============================================================================
`timescale 1ns / 1ps

module tb_pl_tcn_postsynth;
    logic               clk;
    logic               rst_n;
    logic               tcn_en;
    logic               step_valid;
    logic signed [31:0] pll_adj_in;
    logic               temp_override_en;
    logic signed [15:0] temp_override_q8;

    logic signed [31:0] bias_mdph_out;
    logic signed [31:0] bias_mdph_raw;
    logic signed [15:0] temp_dT_q8_out;
    logic               tcn_busy;
    logic               tcn_valid;
    logic [15:0]        tcn_step_cnt;

    // 200 MHz clock (5 ns period)
    initial clk = 1'b0;
    always #2.5 clk = ~clk;

    mems_tcn_hyst_int8 dut (
        .clk              (clk),
        .rst_n            (rst_n),
        .tcn_en           (tcn_en),
        .step_valid       (step_valid),
        .pll_adj_in       (pll_adj_in),
        .temp_override_en (temp_override_en),
        .temp_override_q8 (temp_override_q8),
        .bias_mdph_out    (bias_mdph_out),
        .bias_mdph_raw    (bias_mdph_raw),
        .temp_dT_q8_out   (temp_dT_q8_out),
        .tcn_busy         (tcn_busy),
        .tcn_valid        (tcn_valid),
        .tcn_step_cnt     (tcn_step_cnt)
    );

    integer fd;
    integer rc;
    integer step_idx;
    integer dT_in;
    integer exp_mdph;
    integer diff_val;
    integer max_abs_diff;
    integer err_cnt;
    integer cyc;

    initial begin
        rst_n            = 1'b0;
        tcn_en           = 1'b1;
        step_valid       = 1'b0;
        pll_adj_in       = 32'sd0;
        temp_override_en = 1'b1;
        temp_override_q8 = 16'sd0;
        max_abs_diff     = 0;
        err_cnt          = 0;
        step_idx         = 0;

        // Wait for Xilinx GSR (glbl global set/reset = 100 ns) + synchronous reset
        #150;
        repeat (10) @(posedge clk);
        rst_n = 1'b1;
        repeat (4) @(posedge clk);

        fd = $fopen("sim/sim_build/pl_tcn_postsynth_vectors.txt", "r");
        if (fd == 0) begin
            $display("FATAL: Could not open sim/sim_build/pl_tcn_postsynth_vectors.txt");
            $fatal(1);
        end

        while (!$feof(fd)) begin
            rc = $fscanf(fd, "%d %d\n", dT_in, exp_mdph);
            if (rc == 2) begin
                @(negedge clk);
                temp_override_q8 = dT_in[15:0];
                step_valid       = 1'b1;
                @(posedge clk);
                @(negedge clk);
                step_valid       = 1'b0;

                // Wait for FSM completion (~1345 cycles @ 200 MHz)
                cyc = 0;
                @(posedge clk);
                while (tcn_busy && cyc < 3000) begin
                    @(posedge clk);
                    cyc = cyc + 1;
                end
                if (cyc >= 3000) begin
                    $display("FAIL: Timeout waiting for tcn_busy to clear at step %0d", step_idx);
                    $fatal(1);
                end
                @(posedge clk);

                diff_val = bias_mdph_out - exp_mdph;
                if (diff_val < 0) diff_val = -diff_val;
                if (diff_val > max_abs_diff) max_abs_diff = diff_val;

                if (bias_mdph_out !== exp_mdph || bias_mdph_raw !== exp_mdph) begin
                    $display("FAIL step=%0d dT_q8=%0d: got_out=%0d got_raw=%0d exp=%0d (diff=%0d)",
                             step_idx, dT_in, bias_mdph_out, bias_mdph_raw, exp_mdph, bias_mdph_out - exp_mdph);
                    err_cnt = err_cnt + 1;
                end
                if (temp_dT_q8_out !== dT_in[15:0]) begin
                    $display("FAIL step=%0d: temp_dT_q8_out=%0d != %0d", step_idx, temp_dT_q8_out, dT_in);
                    err_cnt = err_cnt + 1;
                end
                step_idx = step_idx + 1;
            end
        end
        $fclose(fd);

        if (tcn_step_cnt !== step_idx[15:0]) begin
            $display("FAIL: tcn_step_cnt=%0d != %0d", tcn_step_cnt, step_idx);
            err_cnt = err_cnt + 1;
        end

        // Verify CTRL[15] tcn_en=0 hardware gating: out=0 while raw retains last non-zero bias
        // (step 31 at 55 degC is ~70000 mdph; re-trigger one hot step to confirm gating)
        @(negedge clk);
        temp_override_q8 = 16'sd7680;
        step_valid       = 1'b1;
        @(posedge clk);
        @(negedge clk);
        step_valid       = 1'b0;
        cyc = 0;
        @(posedge clk);
        while (tcn_busy && cyc < 3000) begin
            @(posedge clk);
            cyc = cyc + 1;
        end
        @(negedge clk);
        tcn_en = 1'b0;
        #2;
        if (bias_mdph_out !== 32'sd0 || bias_mdph_raw === 32'sd0) begin
            $display("FAIL: tcn_en=0 gating broken (out=%0d, raw=%0d)", bias_mdph_out, bias_mdph_raw);
            err_cnt = err_cnt + 1;
        end

        if (err_cnt == 0 && step_idx == 70) begin
            $display("PASS: Post-synthesis Vivado xsim (UNISIM DSP48E2) 0-LSB bit-exact across all %0d steps! (max_abs_diff=%0d)",
                     step_idx, max_abs_diff);
            $finish;
        end else begin
            $display("FAIL: Post-synthesis netlist check failed (%0d errors, %0d steps, max_abs_diff=%0d)",
                     err_cnt, step_idx, max_abs_diff);
            $fatal(1);
        end
    end
endmodule
