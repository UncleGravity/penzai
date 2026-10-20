`default_nettype none

// Experimental local-tile alternative to bonsai2_fwht512. The descriptor,
// operation ordering and truncating arithmetic contract are unchanged. A fixed
// 128 x 128-bit (2KiB logical) synchronous dual-port RAM retains the complete
// vector through all nine butterfly stages. There is no asynchronous tile read
// or array reset. Each successful command overwrites every row before use.
// Scratch traffic is 256 source/sign reads followed by128 destination writes;
// no intermediate butterfly values leave this tile. Independent butterflies are
// issued every two clocks: both RAM ports read on one clock and write on the
// other. A fixed address/last pipeline follows the five-cycle adders, and each
// stage drains completely before the next starts. Physical BRAM allocation
// depends on the target's supported width/depth shapes and must be measured.
// Clear/reset MUST be shared with scratch. Cancellation/runtime error is not
// rollback: final destination writes already accepted may remain committed.
module bonsai2_fwht512_tile (
    input wire clk,
    input wire rst_n,
    input wire clear,
    input wire cfg_valid,
    output wire cfg_ready,
    input wire [31:0] cfg_tag,
    input wire [1:0] cfg_source_region,
    input wire [16:0] cfg_source_offset,
    input wire [1:0] cfg_destination_region,
    input wire [16:0] cfg_destination_offset,
    input wire [1:0] cfg_signs_region,
    input wire [16:0] cfg_signs_offset,
    output wire busy,
    output wire done_valid,
    input wire done_ready,
    output reg [31:0] done_tag,
    output reg [7:0] done_status,
    output wire mem_req_valid,
    input wire mem_req_ready,
    output wire [63:0] mem_req_control,
    output wire [271:0] mem_req_data,
    input wire mem_rsp_valid,
    output wire mem_rsp_ready,
    input wire [31:0] mem_rsp_tag,
    input wire [7:0] mem_rsp_status,
    input wire [271:0] mem_rsp_data
);
    localparam [4:0] IDLE=0, INIT_SOURCE=1, INIT_SIGNS=2, MUL_LAUNCH=3,
        MUL_WAIT=4, INIT_STORE=5, TILE_READ=6, TILE_STORE=10, OUTPUT_READ=11, DONE=12,
        OUTPUT_CAPTURE=13, OUTPUT_WRITE=14;
    // Descriptor errors precede memory access. Runtime errors report partial
    // execution: 4=bad sign/input, 5=scratch status/tag/payload violation.
    localparam [7:0] OK=0, BAD_ALIGNMENT=1, OUT_OF_BOUNDS=2,
        BAD_OPERANDS=3, BAD_VALUE=4, MEMORY_ERROR=5;
    reg [4:0] state;
    reg [1:0] source_region_q,destination_region_q,signs_region_q;
    reg [16:0] source_offset_q,destination_offset_q,signs_offset_q;
    reg [6:0] index_q,pair_q;
    reg [3:0] stage_q;
    reg [127:0] operand_a_q,operand_b_q,result_a_q;
    reg [3:0] signs_q;
    reg mem_wait_q;
    reg issue_done_q,read_pending_q,operand_valid_q;
    reg [6:0] read_a_q,read_b_q,operand_address_a_q,operand_address_b_q;
    reg read_last_q,operand_last_q;
    reg [4:0] add_tag_valid_q,add_tag_last_q;
    reg [6:0] add_address_a_q[0:4],add_address_b_q[0:4];
    wire enabled=rst_n && !clear;
    wire arithmetic_rst_n=enabled;

    function automatic span_valid(input [1:0] region,input [16:0] offset);
        span_valid=!region[1] && ({1'b0,offset}+18'd2048 <=
            (region[0]?18'd65536:18'd98304));
    endfunction
    function automatic overlap(input [1:0] ar,input [16:0] a,input [1:0] br,input [16:0] b);
        overlap=ar==br && {1'b0,a} < {1'b0,b}+18'd2048 &&
            {1'b0,b} < {1'b0,a}+18'd2048;
    endfunction
    wire descriptor_bad_operands=cfg_source_region[1] || cfg_destination_region[1] || cfg_signs_region[1] ||
        (overlap(cfg_source_region,cfg_source_offset,cfg_destination_region,cfg_destination_offset) &&
            cfg_source_offset!=cfg_destination_offset) ||
        overlap(cfg_signs_region,cfg_signs_offset,cfg_destination_region,cfg_destination_offset);
    wire descriptor_bad_alignment=|{cfg_source_offset[3:0],cfg_destination_offset[3:0],cfg_signs_offset[3:0]};
    wire descriptor_bad_bounds=!span_valid(cfg_source_region,cfg_source_offset) ||
        !span_valid(cfg_destination_region,cfg_destination_offset) || !span_valid(cfg_signs_region,cfg_signs_offset);
    wire [7:0] descriptor_status=descriptor_bad_operands?BAD_OPERANDS:
        descriptor_bad_alignment?BAD_ALIGNMENT:descriptor_bad_bounds?OUT_OF_BOUNDS:OK;
    wire [6:0] stride_beats=7'd1 << (stage_q-4'd2);
    wire [6:0] a_beat=stage_q<2?pair_q:
        ((pair_q & ~(stride_beats-7'd1))<<1) | (pair_q & (stride_beats-7'd1));
    wire [6:0] b_beat=a_beat+stride_beats;
    // The two ports share an alternating read/write schedule. No butterfly
    // within a stage depends on another pair; the final tagged write is the
    // barrier before changing stage_q. Addresses travel with the arithmetic.
    wire compute_state=state==TILE_READ || state==TILE_STORE;
    wire tile_read=enabled && state==TILE_READ && !issue_done_q;
    wire tile_retire=enabled && compute_state && add_tag_valid_q[4] && (&add_valid);
    (* ram_style = "block" *) reg [127:0] tile [0:127];
    reg [127:0] tile_a_data,tile_b_data;
    wire tile_a_enable=enabled && (state==INIT_STORE || tile_read ||
        tile_retire || state==OUTPUT_READ);
    wire tile_a_write=state==INIT_STORE || tile_retire;
    wire [6:0] tile_a_address=(state==INIT_STORE || state==OUTPUT_READ)?index_q:
        tile_retire?add_address_a_q[4]:a_beat;
    wire [127:0] tile_a_write_data=state==INIT_STORE?result_a_q:add_data[127:0];
    wire tile_b_enable=enabled && stage_q>=2 && (tile_read || tile_retire);
    wire tile_b_write=tile_retire;
    wire [6:0] tile_b_address=tile_retire?add_address_b_q[4]:b_beat;
    always @(posedge clk) begin
        if(tile_a_enable) begin
            if(tile_a_write) tile[tile_a_address]<=tile_a_write_data;
            else tile_a_data<=tile[tile_a_address];
        end
    end
    always @(posedge clk) begin
        if(tile_b_enable) begin
            if(tile_b_write) tile[tile_b_address]<=add_data[255:128];
            else tile_b_data<=tile[tile_b_address];
        end
    end
    wire memory_state=state==INIT_SOURCE || state==INIT_SIGNS || state==OUTPUT_WRITE;
    wire memory_write=state==OUTPUT_WRITE;
    wire [1:0] memory_region=state==INIT_SOURCE?source_region_q:
        state==INIT_SIGNS?signs_region_q:destination_region_q;
    wire [16:0] memory_base=state==INIT_SOURCE?source_offset_q:
        state==INIT_SIGNS?signs_offset_q:destination_offset_q;
    wire [16:0] memory_offset=memory_base+{6'd0,index_q,4'b0};
    wire [127:0] memory_data=memory_write?result_a_q:128'b0;
    assign cfg_ready=enabled && state==IDLE;
    assign busy=state!=IDLE;
    assign done_valid=enabled && state==DONE;
    assign mem_req_valid=enabled && memory_state && !mem_wait_q;
    assign mem_req_control={3'b0,memory_write,memory_region,9'b0,memory_offset,done_tag};
    assign mem_req_data={144'b0,memory_data};
    assign mem_rsp_ready=enabled && memory_state && mem_wait_q;
    wire memory_return=mem_rsp_valid && mem_rsp_ready;
    wire memory_error=mem_rsp_status!=0 || mem_rsp_tag!=done_tag ||
        (memory_write ? (|mem_rsp_data) : (|mem_rsp_data[271:128]));
    reg invalid_values,invalid_signs;
    integer v;
    always @* begin
        invalid_values=0;
        invalid_signs=0;
        for(v=0;v<4;v=v+1) begin
            // Normal finite values and signed zeros only at the input boundary.
            if(mem_rsp_data[v*32+23 +:8]==8'hff ||
                (mem_rsp_data[v*32+23 +:8]==0 && (|mem_rsp_data[v*32 +:23]))) invalid_values=1;
            if(mem_rsp_data[v*32 +:32]!=32'h3f800000 &&
                mem_rsp_data[v*32 +:32]!=32'hbf800000) invalid_signs=1;
        end
    end

    wire [3:0] mul_valid;
    wire [127:0] mul_data;
    reg [255:0] add_a,add_b;
    wire [7:0] add_valid;
    wire [255:0] add_data;
    always @* begin
        add_a=0; add_b=0;
        if(stage_q==0) begin
            add_a[31:0]=operand_a_q[31:0]; add_b[31:0]=operand_a_q[63:32];
            add_a[63:32]=operand_a_q[31:0]; add_b[63:32]=operand_a_q[63:32]^32'h80000000;
            add_a[95:64]=operand_a_q[95:64]; add_b[95:64]=operand_a_q[127:96];
            add_a[127:96]=operand_a_q[95:64]; add_b[127:96]=operand_a_q[127:96]^32'h80000000;
        end else if(stage_q==1) begin
            add_a[31:0]=operand_a_q[31:0]; add_b[31:0]=operand_a_q[95:64];
            add_a[63:32]=operand_a_q[63:32]; add_b[63:32]=operand_a_q[127:96];
            add_a[95:64]=operand_a_q[31:0]; add_b[95:64]=operand_a_q[95:64]^32'h80000000;
            add_a[127:96]=operand_a_q[63:32]; add_b[127:96]=operand_a_q[127:96]^32'h80000000;
        end else begin
            add_a={operand_a_q,operand_a_q};
            add_b={operand_b_q^128'h80000000800000008000000080000000,operand_b_q};
        end
    end
    genvar g;
    generate
        for(g=0;g<4;g=g+1) begin: multipliers
            fmul u_scale(.clk(clk),.rst_n(arithmetic_rst_n),.valid_in(state==MUL_LAUNCH && enabled),
                .a(operand_a_q[g*32 +:32] ^ {signs_q[g],31'b0}),.b(32'h3d3504f3),
                .valid_out(mul_valid[g]),.out(mul_data[g*32 +:32]));
        end
        for(g=0;g<8;g=g+1) begin: adders
            fadd u_butterfly(.clk(clk),.rst_n(arithmetic_rst_n),.valid_in(operand_valid_q && enabled && compute_state),
                .a(add_a[g*32 +:32]),.b(add_b[g*32 +:32]),
                .valid_out(add_valid[g]),.out(add_data[g*32 +:32]));
        end
    endgenerate

    integer pipe;
    always @(posedge clk) begin
        if(!rst_n || clear) begin
            state<=IDLE;
            issue_done_q<=0;read_pending_q<=0;operand_valid_q<=0;
            read_a_q<=0;read_b_q<=0;operand_address_a_q<=0;operand_address_b_q<=0;
            read_last_q<=0;operand_last_q<=0;add_tag_valid_q<=0;add_tag_last_q<=0;
            for(pipe=0;pipe<5;pipe=pipe+1)begin add_address_a_q[pipe]<=0;add_address_b_q[pipe]<=0;end
            source_region_q<=0; destination_region_q<=0; signs_region_q<=0;
            source_offset_q<=0; destination_offset_q<=0; signs_offset_q<=0;
            index_q<=0; pair_q<=0; stage_q<=0;
            operand_a_q<=0; operand_b_q<=0; result_a_q<=0; signs_q<=0;
            mem_wait_q<=0; done_tag<=0; done_status<=OK;
        end else begin
            read_pending_q<=tile_read;
            operand_valid_q<=read_pending_q;
            add_tag_valid_q<={add_tag_valid_q[3:0],operand_valid_q && compute_state};
            add_tag_last_q<={add_tag_last_q[3:0],operand_last_q};
            add_address_a_q[0]<=operand_address_a_q;add_address_b_q[0]<=operand_address_b_q;
            for(pipe=1;pipe<5;pipe=pipe+1)begin
                add_address_a_q[pipe]<=add_address_a_q[pipe-1];
                add_address_b_q[pipe]<=add_address_b_q[pipe-1];
            end
            if(tile_read)begin
                read_a_q<=a_beat;read_b_q<=b_beat;
                read_last_q<=pair_q==(stage_q<2?7'd127:7'd63);
                if(pair_q==(stage_q<2?7'd127:7'd63))issue_done_q<=1;
                else pair_q<=pair_q+1'b1;
            end
            if(read_pending_q)begin
                operand_a_q<=tile_a_data;operand_b_q<=tile_b_data;
                operand_address_a_q<=read_a_q;operand_address_b_q<=read_b_q;operand_last_q<=read_last_q;
            end
            if(mem_req_valid && mem_req_ready) mem_wait_q<=1;
            if(memory_return) begin
                mem_wait_q<=0;
                if(memory_error) begin done_status<=MEMORY_ERROR; state<=DONE; end
                else case(state)
                    INIT_SOURCE: begin
                        if(invalid_values) begin done_status<=BAD_VALUE; state<=DONE; end
                        else begin operand_a_q<=mem_rsp_data[127:0]; state<=INIT_SIGNS; end
                    end
                    INIT_SIGNS: begin
                        if(invalid_signs) begin done_status<=BAD_VALUE; state<=DONE; end
                        else begin
                            signs_q<={mem_rsp_data[127],mem_rsp_data[95],mem_rsp_data[63],mem_rsp_data[31]};
                            state<=MUL_LAUNCH;
                        end
                    end
                    OUTPUT_WRITE: begin
                        if(index_q==127) state<=DONE;
                        else begin index_q<=index_q+1'b1; state<=OUTPUT_READ; end
                    end
                    default: begin done_status<=MEMORY_ERROR; state<=DONE; end
                endcase
            end
            case(state)
                IDLE: if(cfg_valid) begin
                    source_region_q<=cfg_source_region; destination_region_q<=cfg_destination_region; signs_region_q<=cfg_signs_region;
                    source_offset_q<=cfg_source_offset; destination_offset_q<=cfg_destination_offset; signs_offset_q<=cfg_signs_offset;
                    done_tag<=cfg_tag; done_status<=descriptor_status;
                    index_q<=0; pair_q<=0; stage_q<=0; mem_wait_q<=0;issue_done_q<=0;
                    state<=descriptor_status==OK?INIT_SOURCE:DONE;
                end
                MUL_LAUNCH: state<=MUL_WAIT;
                MUL_WAIT: if(&mul_valid) begin result_a_q<=mul_data; state<=INIT_STORE; end
                INIT_STORE: begin
                    if(index_q==127) begin pair_q<=0; stage_q<=0; state<=TILE_READ; end
                    else begin index_q<=index_q+1'b1; state<=INIT_SOURCE; end
                end
                TILE_READ,TILE_STORE: begin
                    state<=state==TILE_READ?TILE_STORE:TILE_READ;
                    if(tile_retire && add_tag_last_q[4])begin
                        pair_q<=0;issue_done_q<=0;
                        if(stage_q==8)begin index_q<=0;state<=OUTPUT_READ;end
                        else begin stage_q<=stage_q+1'b1;state<=TILE_READ;end
                    end
                end
                OUTPUT_READ: state<=OUTPUT_CAPTURE;
                OUTPUT_CAPTURE: begin result_a_q<=tile_a_data; state<=OUTPUT_WRITE; end
                DONE: if(done_ready) state<=IDLE;
                default: begin end
            endcase
        end
    end
endmodule
`default_nettype wire
