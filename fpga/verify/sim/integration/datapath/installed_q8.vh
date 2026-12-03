// Installed program integration uses the production datapath and AXI movers.
// Test observation never selects a route or changes an installed instruction.
logic installed_inject_error = 0;
logic installed_running = 0, installed_capture = 0, installed_compare = 0;
integer installed_layout = 0, installed_start_cycle = 0;
integer installed_trace_count = 0, installed_q8_requests = 0, installed_q8_responses = 0;
integer installed_r_requests = 0, installed_r_responses = 0, installed_weight_beats = 0;
integer installed_q8_writes[0:27][0:3], installed_q8_reads[0:27][0:3];
integer installed_norm_words[0:27][0:1], installed_swiglu_words[0:27];
integer installed_project_words[0:27][0:1], installed_residual_words[0:27][0:1];
integer installed_live_writes = 0, installed_same_cycle = 0;
reg [31:0] installed_recipes[0:453];
reg [1087:0] installed_golden_q8[0:27][0:3][0:191];
reg [127:0] installed_golden_norm[0:27][0:1][0:2047];
reg [31:0] installed_golden_swiglu[0:27][0:6143];
reg [31:0] installed_golden_projection[0:27][0:1][0:12287];
reg [127:0] installed_golden_residual[0:27][0:1][0:2047];
reg [1087:0] installed_q8_shadow[0:1][0:511], installed_q8_queue[0:15];
reg [127:0] installed_r_shadow[0:1][0:4095], installed_r_queue[0:15];
reg [31:0] installed_final_r[0:2047];
integer installed_cycles[0:1], installed_traffic[0:1];
logic installed_check_memory = 0, installed_seed_memory = 0;

function automatic [63:0] installed_layer_address(input integer layer_index, word_index);
    installed_layer_address = 64'h1_0000_0000 + (64'(layer_index) << 27) + (64'(word_index) << 24);
endfunction
function automatic bit installed_positive(input integer layer_index, matrix_kind, row, k);
    installed_positive = (((row*37) ^ (k*19) ^ ((k/32)*7) ^ ((row/16)*13) ^
        (matrix_kind == 3 ? 113 : 0) ^ (layer_index*7)) % 17) < 8;
endfunction
function automatic [15:0] installed_scale(input integer layer_index, matrix_kind, row, kblock);
    case ((layer_index+row+kblock+(matrix_kind == 3 ? 1 : 0))%3)
        0: installed_scale = 16'h2000;
        1: installed_scale = 16'h2400;
        default: installed_scale = 16'h2800;
    endcase
endfunction
function automatic [127:0] installed_memory_word(input [63:0] address);
    reg [127:0] value;
    reg [63:0] offset;
    integer layer_index, kind, rowblock, kblock, part, slot, element, beat, port_number;
    integer kdim, mdim, port_bytes, row;
    begin
        value = 0;
        if (address >= 64'h1_0000_0000) begin
            offset = address-64'h1_0000_0000;
            layer_index = integer'(offset >> 27);
            kind = integer'((offset >> 24)&7);
            offset = offset & 64'h00ff_ffff;
            if (kind >= 4) begin
                // Signed, nonconstant FP32 gamma; Q/K inputs remain zero.
                for (slot = 0; slot < 4; slot = slot+1)
                    value[slot*32 +: 32] = ((integer'(offset/4)+slot+layer_index)%5 == 0) ? 32'hbf000000 :
                        ((integer'(offset/4)+slot)%3 == 0 ? 32'h3fc00000 : 32'h3f800000);
            end else if (kind == 2 || kind == 3) begin
                kdim = kind == 2 ? 2048 : 6144;
                mdim = kind == 2 ? 12288 : 2048;
                port_bytes = (mdim/16)*(kdim/128)*5*16;
                port_number = integer'(offset)/port_bytes;
                beat = (integer'(offset)%port_bytes)/16;
                rowblock = beat/((kdim/128)*5); kblock = (beat/5)%(kdim/128); part = beat%5;
                for (slot = 0; slot < 4; slot = slot+1) begin
                    row = rowblock*16+port_number*4+slot;
                    if (part == 0) value[slot*32 +: 32] = {2{installed_scale(layer_index,kind,row,kblock)}};
                    else for (element = 0; element < 32; element = element+1)
                        value[slot*32+element] = installed_positive(layer_index,kind,row,kblock*128+(part-1)*32+element);
                end
            end
        end else if (address >= 64'h0040_0000 && address < 64'h0041_0000) begin
            value = {32'd0,32'h3f800000,32'd0,32'h3f800000};
        end else if (address >= 64'h0030_0000 && address < 64'h0031_0000) begin
            value = {4{32'h3f800000}};
        end else if (address >= 64'h0010_0000 && address < 64'h0011_0000) begin
            beat = integer'((address-64'h0010_0000)/16); part = beat%5; kblock = beat/5;
            for (slot = 0; slot < 4; slot = slot+1) begin
                if (part == 0) value[slot*32 +: 32] = {2{(kblock%3 == 0 ? 16'h3800 : kblock%3 == 1 ? 16'h3c00 : 16'h3e00)}};
                else for (element = 0; element < 32; element = element+1)
                    value[slot*32+element] = ((kblock*128+(part-1)*32+element+slot)%3 != 0);
            end
        end
        installed_memory_word = value;
    end
endfunction

// Independent projection check at layer0 verifies that real AXI packing and
// source views agree with the integer/scaled-dot arithmetic. Subsequent layers
// compare every emitted value with the same default program's captured result.
function automatic [31:0] installed_projection_oracle(input integer kind, row);
    integer qb, element, dot, quant, asig, wsig, aexp, wexp, shift, msb, exponent;
    reg [271:0] activation;
    reg [15:0] ascale, wscale;
    reg signed [103:0] accumulator, term;
    reg [103:0] magnitude, normalized;
    reg sign;
    begin
        accumulator = 0;
        for (qb = 0; qb < (kind == 2 ? 64 : 192); qb = qb+1) begin
            activation = installed_golden_q8[0][kind == 2 ? 2 : 3][qb][271:0];
            dot = 0;
            for (element = 0; element < 32; element = element+1) begin
                quant = integer'($signed(activation[element*8 +: 8]));
                dot = dot+(installed_positive(0,kind,row,qb*32+element) ? quant : -quant);
            end
            ascale = activation[271:256]; wscale = installed_scale(0,kind,row,qb/4);
            asig = integer'(ascale[9:0])+(ascale[14:10] == 0 ? 0 : 1024);
            wsig = integer'(wscale[9:0])+(wscale[14:10] == 0 ? 0 : 1024);
            aexp = ascale[14:10] == 0 ? -24 : integer'(ascale[14:10])-25;
            wexp = wscale[14:10] == 0 ? -24 : integer'(wscale[14:10])-25;
            if (ascale[15]) asig = -asig;
            if (wscale[15]) wsig = -wsig;
            shift = aexp+wexp+48;
            term = 104'(dot); term = term*asig*wsig;
            accumulator = accumulator+(term <<< shift);
        end
        sign = accumulator[103]; magnitude = sign ? -accumulator : accumulator;
        msb = 0;
        for (element = 0; element < 104; element = element+1) if (magnitude[element]) msb = element;
        normalized = msb >= 23 ? magnitude >> (msb-23) : magnitude << (23-msb);
        exponent = msb-48+127;
        installed_projection_oracle = magnitude == 0 ? 32'd0 :
            exponent <= 0 ? {sign,31'd0} : exponent >= 255 ? {sign,8'hfe,23'h7fffff} : {sign,8'(exponent),normalized[22:0]};
    end
endfunction

integer iq_layer, iq_kind, iq_index, iq_base, iq_extent, iq_lane, iq_trace_index;
reg [31:0] iq_expected;
always @(posedge clk) begin
    if (q8views_mode && installed_running && !run_clear) begin
        iq_layer = integer'(debug_layer);
        if (trace_valid) begin
            iq_trace_index = installed_trace_count;
            iq_expected = canonical_program_word(iq_trace_index,28);
            if (trace_stage != iq_expected[4:0])
                $fatal(1,"installed instruction trace mismatch index=%0d",iq_trace_index);
            if (trace_layer != (iq_trace_index == 0 ? 0 : (iq_trace_index-1)/8))
                $fatal(1,"installed layer trace mismatch");
            if (installed_q8_requests != installed_q8_responses || installed_r_requests != installed_r_responses)
                $fatal(1,"installed command retired with outstanding arena responses");
            installed_trace_count = installed_trace_count+1;
        end
        for (iq_lane = 0; iq_lane < 4; iq_lane = iq_lane+1)
            if (weight_axi_rvalid[iq_lane] && weight_axi_rready[iq_lane]) installed_weight_beats = installed_weight_beats+1;
        if (dut.arena_r_rd_req_valid && dut.arena_r_rd_req_ready) begin
            installed_r_queue[installed_r_requests%16] = installed_r_shadow[integer'(dut.arena_r_rd_req_wave)][integer'(dut.arena_r_rd_req_addr)];
            installed_r_requests = installed_r_requests+1;
        end
        if (dut.arena_r_rd_rsp_valid && dut.arena_r_rd_rsp_ready) begin
            if (installed_r_responses >= installed_r_requests || dut.arena_r_rd_rsp_data !== installed_r_queue[installed_r_responses%16])
                $fatal(1,"production R response differs from latest committed payload");
            installed_r_responses = installed_r_responses+1;
        end
        if (dut.arena_r_wr_valid && dut.arena_r_wr_ready) begin
            if (dut.arena_r_wr_wave || dut.arena_r_wr_lane_mask != 1 || dut.arena_r_wr_addr >= 2048)
                $fatal(1,"production R write escaped active view");
            if (debug_stage == `ENGINE_STAGE_O_PROJ_RESID || debug_stage == `ENGINE_STAGE_DOWN_RESID) begin
                iq_kind = debug_stage == `ENGINE_STAGE_DOWN_RESID ? 1 : 0;
                iq_index = installed_residual_words[iq_layer][iq_kind];
                if (integer'(dut.arena_r_wr_addr) != iq_index) $fatal(1,"residual order mismatch");
                if (installed_capture) installed_golden_residual[iq_layer][iq_kind][iq_index] = dut.arena_r_wr_data;
                if (installed_compare && dut.arena_r_wr_data !== installed_golden_residual[iq_layer][iq_kind][iq_index])
                    $fatal(1,"installed residual mismatch layer=%0d kind=%0d row=%0d",iq_layer,iq_kind,iq_index);
                installed_residual_words[iq_layer][iq_kind] = iq_index+1;
            end else if (debug_stage != `ENGINE_STAGE_EMBED) $fatal(1,"unexpected production R writer");
            installed_r_shadow[0][integer'(dut.arena_r_wr_addr)][31:0] = dut.arena_r_wr_data[31:0];
        end
        if (dut.arena_q8_wr_valid && dut.arena_q8_wr_ready) begin
            case (debug_stage)
                `ENGINE_STAGE_ATTN_NORM: begin iq_kind=0; iq_base=installed_layout==0?0:448; iq_extent=64; end
                `ENGINE_STAGE_ATTENTION: begin iq_kind=1; iq_base=installed_layout==0?0:448; iq_extent=64; end
                `ENGINE_STAGE_FFN_NORM: begin iq_kind=2; iq_base=installed_layout==0?0:384; iq_extent=64; end
                `ENGINE_STAGE_GATE_UP_SWIGLU_Q8: begin iq_kind=3; iq_base=installed_layout==0?128:0; iq_extent=192; end
                default: $fatal(1,"unexpected installed Q8 writer stage=%0d",debug_stage);
            endcase
            iq_index = installed_q8_writes[iq_layer][iq_kind];
            if (dut.arena_q8_wr_wave || dut.arena_q8_wr_lane_mask != 1 || integer'(dut.arena_q8_wr_addr) != iq_base+iq_index || iq_index >= iq_extent)
                $fatal(1,"installed Q8 destination/order mismatch layer=%0d stage=%0d addr=%0d expected=%0d",iq_layer,debug_stage,dut.arena_q8_wr_addr,iq_base+iq_index);
            if (installed_capture) installed_golden_q8[iq_layer][iq_kind][iq_index] = dut.arena_q8_wr_data;
            if (installed_compare && dut.arena_q8_wr_data !== installed_golden_q8[iq_layer][iq_kind][iq_index])
                $fatal(1,"installed Q8 numeric mismatch layer=%0d kind=%0d block=%0d",iq_layer,iq_kind,iq_index);
            if (iq_kind != 1 && dut.arena_q8_wr_data[271:256] == 0)
                $fatal(1,"nonzero installed fixture became empty Q8");
            installed_q8_shadow[0][iq_base+iq_index][271:0] = dut.arena_q8_wr_data[271:0];
            installed_q8_writes[iq_layer][iq_kind] = iq_index+1;
            if (iq_kind == 3 && installed_q8_reads[iq_layer][2] < 49152) begin
                installed_live_writes = installed_live_writes+1;
                if (dut.arena_q8_rd_req_valid && dut.arena_q8_rd_req_ready) installed_same_cycle = installed_same_cycle+1;
            end
        end
        if (dut.arena_q8_rd_req_valid && dut.arena_q8_rd_req_ready) begin
            case (debug_stage)
                `ENGINE_STAGE_QKV_ROPE: begin iq_kind=0; iq_base=installed_layout==0?0:448; iq_extent=64; end
                `ENGINE_STAGE_O_PROJ_RESID: begin iq_kind=1; iq_base=installed_layout==0?0:448; iq_extent=64; end
                `ENGINE_STAGE_GATE_UP_SWIGLU_Q8: begin iq_kind=2; iq_base=installed_layout==0?0:384; iq_extent=64; end
                `ENGINE_STAGE_DOWN_RESID: begin iq_kind=3; iq_base=installed_layout==0?128:0; iq_extent=192; end
                default: $fatal(1,"unexpected installed Q8 reader");
            endcase
            iq_index = installed_q8_reads[iq_layer][iq_kind];
            if (dut.arena_q8_rd_req_wave || integer'(dut.arena_q8_rd_req_addr) != iq_base+iq_index%iq_extent)
                $fatal(1,"installed Q8 source/order mismatch");
            installed_q8_queue[installed_q8_requests%16] = installed_q8_shadow[0][integer'(dut.arena_q8_rd_req_addr)];
            installed_q8_requests = installed_q8_requests+1;
            installed_q8_reads[iq_layer][iq_kind] = iq_index+1;
        end
        if (dut.arena_q8_rd_rsp_valid && dut.arena_q8_rd_rsp_ready) begin
            if (installed_q8_responses >= installed_q8_requests || dut.arena_q8_rd_rsp_data !== installed_q8_queue[installed_q8_responses%16])
                $fatal(1,"installed Q8 consumer observed stale generation");
            installed_q8_responses = installed_q8_responses+1;
        end
        if (dut.u_vector_sink_cluster.v_leaf_in_valid && dut.u_vector_sink_cluster.v_leaf_in_ready) begin
            iq_kind = debug_stage == `ENGINE_STAGE_FFN_NORM ? 1 : 0;
            iq_index = installed_norm_words[iq_layer][iq_kind];
            if (iq_index >= 2048) $fatal(1,"normalized FP32 overflow");
            if (installed_capture) installed_golden_norm[iq_layer][iq_kind][iq_index] = dut.u_vector_sink_cluster.v_leaf_in_data;
            if (installed_compare && dut.u_vector_sink_cluster.v_leaf_in_data !== installed_golden_norm[iq_layer][iq_kind][iq_index])
                $fatal(1,"installed normalized FP32 changed");
            installed_norm_words[iq_layer][iq_kind] = iq_index+1;
        end
        if (dut.u_vector_sink_cluster.s_leaf_in_valid && dut.u_vector_sink_cluster.s_leaf_in_ready) begin
            iq_index = installed_swiglu_words[iq_layer];
            if (debug_stage != `ENGINE_STAGE_GATE_UP_SWIGLU_Q8 || iq_index >= 6144) $fatal(1,"unexpected installed SwiGLU stream");
            if (installed_capture) installed_golden_swiglu[iq_layer][iq_index] = dut.u_vector_sink_cluster.s_leaf_in_data[31:0];
            if (installed_compare && dut.u_vector_sink_cluster.s_leaf_in_data[31:0] !== installed_golden_swiglu[iq_layer][iq_index])
                $fatal(1,"installed SwiGLU FP32 changed");
            installed_swiglu_words[iq_layer] = iq_index+1;
        end
        if (dut.sink_proj_valid && dut.sink_proj_ready && (debug_stage == `ENGINE_STAGE_GATE_UP_SWIGLU_Q8 || debug_stage == `ENGINE_STAGE_DOWN_RESID)) begin
            iq_kind = debug_stage == `ENGINE_STAGE_DOWN_RESID ? 1 : 0;
            iq_index = installed_project_words[iq_layer][iq_kind];
            if (integer'(dut.sink_proj_row) != iq_index || dut.sink_proj_token != 0) $fatal(1,"installed projection order changed");
            if (installed_capture) begin
                if (iq_layer == 0 && dut.sink_proj_data_f32 !== installed_projection_oracle(iq_kind == 0 ? 2 : 3,iq_index))
                    $fatal(1,"production AXI projection oracle mismatch kind=%0d row=%0d got=%h expected=%h",iq_kind,iq_index,dut.sink_proj_data_f32,installed_projection_oracle(iq_kind == 0 ? 2 : 3,iq_index));
                installed_golden_projection[iq_layer][iq_kind][iq_index] = dut.sink_proj_data_f32;
            end
            if (installed_compare && dut.sink_proj_data_f32 !== installed_golden_projection[iq_layer][iq_kind][iq_index])
                $fatal(1,"installed projection value changed layer=%0d",iq_layer);
            installed_project_words[iq_layer][iq_kind] = iq_index+1;
        end
        if (installed_q8_requests-installed_q8_responses > 2 || installed_r_requests-installed_r_responses > 2)
            $fatal(1,"installed arena capacity exceeded");
    end
end

genvar installed_lane;
generate for (installed_lane=0; installed_lane<4; installed_lane=installed_lane+1) begin : g_installed_memory
    integer wave, address;
    always @(posedge clk) if (installed_seed_memory) begin
        // Test-only power-on payload seeding; no control/program RAM is changed.
        for (wave=0;wave<2;wave=wave+1) begin
            for (address=0;address<4096;address=address+1)
                dut.u_engine.u_arenas.g_lane[installed_lane].u_r.mem[address][wave*32 +: 32] <= installed_r_shadow[wave][address][installed_lane*32 +: 32];
            for (address=0;address<512;address=address+1)
                dut.u_engine.u_arenas.g_lane[installed_lane].u_q8.mem[wave*512+address] <= installed_q8_shadow[wave][address][installed_lane*272 +: 272];
        end
    end else if (installed_check_memory) begin
        for (wave=0;wave<2;wave=wave+1) begin
            for (address=0;address<4096;address=address+1)
                if (dut.u_engine.u_arenas.g_lane[installed_lane].u_r.mem[address][wave*32 +: 32] !== installed_r_shadow[wave][address][installed_lane*32 +: 32])
                    $fatal(1,"installed R RAM/canary mismatch lane=%0d wave=%0d row=%0d",installed_lane,wave,address);
            for (address=0;address<512;address=address+1)
                if (dut.u_engine.u_arenas.g_lane[installed_lane].u_q8.mem[wave*512+address] !== installed_q8_shadow[wave][address][installed_lane*272 +: 272])
                    $fatal(1,"installed Q8 RAM or inactive canary changed");
        end
    end
end endgenerate

task automatic installed_reset_counts;
    integer layer_index, kind;
    begin
        installed_trace_count=0; installed_q8_requests=0; installed_q8_responses=0;
        installed_r_requests=0; installed_r_responses=0; installed_weight_beats=0;
        installed_live_writes=0; installed_same_cycle=0;
        for (layer_index=0;layer_index<28;layer_index=layer_index+1) begin
            installed_swiglu_words[layer_index]=0;
            for (kind=0;kind<4;kind=kind+1) begin
                installed_q8_writes[layer_index][kind]=0; installed_q8_reads[layer_index][kind]=0;
            end
            for (kind=0;kind<2;kind=kind+1) begin
                installed_norm_words[layer_index][kind]=0; installed_project_words[layer_index][kind]=0;
                installed_residual_words[layer_index][kind]=0;
            end
        end
        // Identical response stalls measured relative to each command start.
        lfsr_q=32'h7a31_4d29;
        installed_start_cycle=cycle_count; installed_running=1;
    end
endtask

task automatic installed_load(input integer layout);
    integer layer_index, word_index;
    begin
        installed_layout=layout;
        if (model_spec_sealed) begin
            @(negedge clk); model_spec_clear_valid=1;
            while (!model_spec_clear_ready) @(negedge clk);
            @(negedge clk); model_spec_clear_valid=0;
        end
        send_model_spec_begin();
        for (layer_index=0;layer_index<28;layer_index=layer_index+1)
            for (word_index=0;word_index<8;word_index=word_index+1) send_layer_word(6'(layer_index),3'(word_index));
        for (word_index=0;word_index<227;word_index=word_index+1) begin
            if (installed_recipes[layout*227+word_index] !== (layout==0 ? canonical_program_word(word_index,28) : q8_view_program_word(word_index,28,448,448,384,0,448)))
                $fatal(1,"actual runner recipe disagrees with independent installed encoding oracle");
            send_program_word(word_index,installed_recipes[layout*227+word_index]);
        end
        seal_model_spec();
        if (interface_version != 32'h0001_000A) $fatal(1,"installed ABI version mismatch");
    end
endtask

task automatic installed_run(input bit capture);
    integer layer_index, block, changed;
    begin
        installed_capture=capture; installed_compare=!capture;
        installed_reset_counts(); issue_tile(32'hab100000+32'(installed_layout),0);
        wait_for_commit(32'hab100000+32'(installed_layout),1,0);
        installed_running=0;
        if (installed_trace_count != 225 || installed_q8_requests != installed_q8_responses || installed_r_requests != installed_r_responses)
            $fatal(1,"installed full-model retirement/count mismatch");
        for (layer_index=0;layer_index<28;layer_index=layer_index+1) begin
            if (installed_q8_writes[layer_index][0]!=64 || installed_q8_writes[layer_index][1]!=64 ||
                installed_q8_writes[layer_index][2]!=64 || installed_q8_writes[layer_index][3]!=192 ||
                installed_q8_reads[layer_index][0]!=16384 || installed_q8_reads[layer_index][1]!=8192 ||
                installed_q8_reads[layer_index][2]!=49152 || installed_q8_reads[layer_index][3]!=24576 ||
                installed_project_words[layer_index][0]!=12288 || installed_project_words[layer_index][1]!=2048 ||
                installed_residual_words[layer_index][0]!=2048 || installed_residual_words[layer_index][1]!=2048 ||
                installed_norm_words[layer_index][0]!=2048 || installed_norm_words[layer_index][1]!=2048 || installed_swiglu_words[layer_index]!=6144)
                $fatal(1,"installed per-layer traffic mismatch layer=%0d qkv=%0d",layer_index,installed_q8_reads[layer_index][0]);
            if (layer_index!=0) begin
                changed=0;
                for (block=0;block<64;block=block+1)
                    if (installed_golden_q8[layer_index][2][block] !== installed_golden_q8[layer_index-1][2][block]) changed=changed+1;
                if (changed==0) $fatal(1,"installed reused normalized generation did not change");
            end
        end
        if (installed_live_writes == 0 || installed_same_cycle == 0) $fatal(1,"installed live span concurrency not exercised");
        for (block=0;block<2048;block=block+1) begin
            if (capture) installed_final_r[block]=installed_r_shadow[0][block][31:0];
            else if (installed_final_r[block] !== installed_r_shadow[0][block][31:0]) $fatal(1,"installed final R mismatch");
        end
        installed_cycles[installed_layout]=cycle_count-installed_start_cycle;
        installed_traffic[installed_layout]=installed_weight_beats;
        @(negedge clk); installed_check_memory=1; @(negedge clk); installed_check_memory=0;
        $display("INSTALLED_Q8 layout=%0d layers=28 tokens=1 cycles=%0d weight_axi_beats=%0d Q8_read_records=%0d Q8_write_records=10752 live_input_writes=%0d same_cycle_Q8_read_write=%0d",installed_layout,installed_cycles[installed_layout],installed_weight_beats,installed_q8_requests,installed_live_writes,installed_same_cycle);
        $fflush();
    end
endtask

task automatic installed_clear;
    integer deadline;
    begin
        @(negedge clk); run_clear=1; installed_running=0;
        deadline=cycle_count+10000;
        while (!clear_done && cycle_count<deadline) @(negedge clk);
        if (!clear_done || commit_valid || error_valid) $fatal(1,"installed clear failed to drain");
        @(negedge clk); run_clear=0;
        do @(negedge clk); while (!clear_done && cycle_count<deadline);
        if (!cmd_ready || |weight_active || dut.arena_q8_rd_rsp_valid || dut.arena_r_rd_rsp_valid)
            $fatal(1,"installed clear left stale owner/response");
    end
endtask

// Fault injection holds the real arena response slot, without changing data or
// routing. A weight AXI error must not let the core retire while the sink drains.
task automatic installed_reader_error;
    integer deadline, responses_before;
    begin
        installed_capture=0; installed_compare=1; error_ready=0;
        installed_reset_counts(); issue_tile(32'habad0002,0);
        deadline=cycle_count+1000000;
        while (debug_stage!=`ENGINE_STAGE_DOWN_RESID && cycle_count<deadline) @(negedge clk);
        if (cycle_count>=deadline) $fatal(1,"installed error did not reach Down");
        force dut.arena_r_rd_rsp_valid=1'b0;
        force dut.arena_r_rd_rsp_ready=1'b0;
        while (!(installed_r_requests>installed_r_responses && |weight_axi_rvalid) && cycle_count<deadline) @(negedge clk);
        if (cycle_count>=deadline) $fatal(1,"installed error lacks outstanding residual and AXI work");
        responses_before=installed_r_responses;
        installed_inject_error=1;
        @(negedge clk);
        while (!dut.projection_done_valid && cycle_count<deadline) begin
            @(negedge clk);
            if (error_valid || commit_valid) $fatal(1,"core retired reader error before sink drain");
        end
        installed_inject_error=0;
        if (!dut.projection_done_valid || !dut.projection_done_error || !dut.sink_busy)
            $fatal(1,"installed reader error failed to expose pending sink drain");
        repeat (8) begin
            @(negedge clk);
            if (error_valid || commit_valid || !dut.gemm_owner_q || !dut.sink_busy ||
                installed_r_responses!=responses_before || dut.arena_r_wr_valid || dut.arena_q8_wr_valid)
                $fatal(1,"installed failed projection released ownership early");
        end
        release dut.arena_r_rd_rsp_valid;
        release dut.arena_r_rd_rsp_ready;
        while (!error_valid && cycle_count<deadline) @(negedge clk);
        if (!error_valid || error_code!=`ENGINE_ERROR_LEAF || error_stage!=`ENGINE_STAGE_DOWN_RESID ||
            error_layer!=0 || installed_r_requests!=installed_r_responses || installed_q8_requests!=installed_q8_responses || dut.sink_busy)
            $fatal(1,"installed reader failure did not drain before reporting");
        @(negedge clk); error_ready=1; @(negedge clk); installed_running=0;
        while (!cmd_ready && cycle_count<deadline) @(negedge clk);
        if (!cmd_ready) $fatal(1,"installed error did not release retained program");
        $display("PASS installed reader error: core held until delayed residual response drained; retry without global clear or reinstall");
        $fflush();
    end
endtask

task automatic run_installed_q8;
    string recipe_path;
    integer deadline, wave, address, bank;
    begin
        for (wave=0;wave<2;wave=wave+1) begin
            for (address=0;address<4096;address=address+1)
                for (bank=0;bank<4;bank=bank+1) installed_r_shadow[wave][address][bank*32 +: 32] = 32'h4a100000 | (32'(wave)<<16) | (32'(address)<<2) | 32'(bank);
            for (address=0;address<512;address=address+1)
                for (bank=0;bank<4;bank=bank+1) installed_q8_shadow[wave][address][bank*272 +: 272] = {16'h3555,{32{8'(90+bank+wave)}}};
        end
        @(negedge clk); installed_seed_memory=1; @(negedge clk); installed_seed_memory=0;
        if (!$value$plusargs("recipes=%s",recipe_path)) $fatal(1,"missing actual runner programs");
        $readmemh(recipe_path,installed_recipes);
        installed_load(0); installed_run(1);
        installed_load(1);
        // Stop during a real GateUp transaction, then retry the sealed program.
        installed_capture=0; installed_compare=1; installed_reset_counts(); issue_tile(32'habad0001,0);
        deadline=cycle_count+1000000;
        while (!(debug_stage==`ENGINE_STAGE_GATE_UP_SWIGLU_Q8 && |weight_active &&
            dut.u_projection.q8_outstanding_q!=0 && dut.u_vector_sink_cluster.q8_busy) && cycle_count<deadline) @(negedge clk);
        if (cycle_count>=deadline) $fatal(1,"installed clear missed live GateUp/AXI/Q8 ownership");
        installed_clear();
        installed_reader_error();
        installed_run(0);
        if (installed_cycles[0]!=installed_cycles[1] || installed_traffic[0]!=installed_traffic[1])
            $fatal(1,"installed view placement changed cycles or external traffic");
        $display("PASS installed Q8 views: actual runner programs, immutable full28-layer execution, independent first-layer projection oracle, exact streams/finalR, live spans, AXI clear/error drain/retry, unchanged cycles/traffic");
    end
endtask
