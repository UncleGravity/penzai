`default_nettype none

// Finite one-token scratch operations, sharing the existing MAC4 and gate leaves.
// CONV loops cfg_channels (4..1536, multiple of four); other ops require zero.
// cfg_regions/offsets pack six descriptors with role0 in the least significant
// bits. Every used span is 16-byte aligned and pairwise disjoint in raw Query or
// Residual; every unused descriptor must be zero. CONV current/output may alias
// exactly; partial overlaps are rejected. Role layouts:
//   0 CONV4: history[C][3], current[C], kernel[C][4], unused, output[C], unused.
//            Channel-major history/kernel, oldest tap first. History is updated
//            in place to {old1,old2,current} only after all four MACs succeed.
//   1 GEMV4: input[2048], weights[2048][4], unused, unused, output[4], unused.
//            Weights are zipped by input coordinate, not four contiguous rows.
//   2 GATES16: alpha[16], beta[16], bias[16], a[16], decay[16], beta_out[16].
// Each four-channel group commits before the next group; later failures may
// leave earlier groups updated. All arrays are F32. Arithmetic follows the reused leaves' measured semantics,
// not CPU-exact IEEE arithmetic. Every arithmetic result is staged before writes.
// Scratch write errors can leave partial output/history: poison the owning
// recipe. Clear/reset must also cancel the attached scratch response pipeline.
module bonsai2_vector_service (
    input wire clk,rst_n,clear,
    input wire cfg_valid,output wire cfg_ready,
    input wire [31:0] cfg_tag,input wire [1:0] cfg_op,input wire [10:0] cfg_channels,
    input wire [11:0] cfg_regions,input wire [101:0] cfg_offsets,
    output wire busy,
    output wire done_valid,input wire done_ready,
    output reg [31:0] done_tag,output reg [7:0] done_status,
    output wire mem_req_valid,input wire mem_req_ready,
    output wire [63:0] mem_req_control,output wire [271:0] mem_req_data,
    input wire mem_rsp_valid,output wire mem_rsp_ready,
    input wire [31:0] mem_rsp_tag,input wire [7:0] mem_rsp_status,input wire [271:0] mem_rsp_data
);
    localparam [1:0] CONV4=0,GEMV4=1,GATES16=2;
    localparam [4:0] IDLE=0,LOAD=1,MAC_START=2,INPUT_READ=3,WEIGHT_READ=4,MAC_SEND=5,
        MAC_NEXT=6,MAC_FINISH=7,GATE_START=8,GATE_WAIT=9,WRITE_PREP=10,WRITE=11,DONE=12,DRAIN=13;
    localparam [7:0] OK=0,BAD_ALIGNMENT=1,OUT_OF_BOUNDS=2,BAD_OPERANDS=3,
        MEMORY_ERROR=5,BAD_FRAME=7,ARITHMETIC_ERROR=8;
    reg [4:0] state;
    reg [1:0] op_q;
    reg [11:0] regions_q;
    reg [101:0] offsets_q;
    reg [2:0] role_q;
    reg [1:0] beat_q,group_q,head_lane_q;
    reg [10:0] term_q,channels_q,channel_q;
    reg mem_wait_q,mac_fault_q;
    reg [383:0] history_q;
    reg [127:0] current_q,input_q,weight_q,write_q;
    reg [511:0] kernel_q,gate_inputs_q;
    reg [1023:0] results_q;
    wire enabled=rst_n && !clear;
    function automatic [17:0] span_bytes(input [1:0] op,input [2:0] role,input [10:0] channels);
        begin
            span_bytes=0;
            case(op)
                CONV4:case(role)0:span_bytes={7'd0,channels}*18'd12;1,4:span_bytes={5'd0,channels,2'd0};2:span_bytes={3'd0,channels,4'd0};default:begin end endcase
                GEMV4:case(role)0:span_bytes=8192;1:span_bytes=32768;4:span_bytes=16;default:begin end endcase
                GATES16:if(role<6)span_bytes=64;
                default:begin end
            endcase
        end
    endfunction
    function automatic overlap(input [1:0] ar,input [16:0] a,input [17:0] an,
        input [1:0] br,input [16:0] b,input [17:0] bn);
        overlap=ar==br && {2'b0,a}<{2'b0,b}+{1'b0,bn} && {2'b0,b}<{2'b0,a}+{1'b0,an};
    endfunction
    reg descriptor_operands,descriptor_alignment,descriptor_bounds;
    integer a,b;
    reg [17:0] count_a,count_b;
    always @* begin
        descriptor_operands=cfg_op==3 || (cfg_op==CONV4?(cfg_channels<4 || cfg_channels>1536 || |cfg_channels[1:0]):cfg_channels!=0);descriptor_alignment=0;descriptor_bounds=0;count_a=0;count_b=0;
        for(a=0;a<6;a=a+1)begin
            count_a=span_bytes(cfg_op,a[2:0],cfg_channels);
            if(count_a==0)begin
                if(|cfg_regions[a*2+:2] || |cfg_offsets[a*17+:17])descriptor_operands=1;
            end else begin
                if(cfg_regions[a*2+1])descriptor_operands=1;
                if(|cfg_offsets[a*17+:4])descriptor_alignment=1;
                if({2'd0,cfg_offsets[a*17+:17]}+{1'b0,count_a}>(cfg_regions[a*2]?19'd65536:19'd98304))descriptor_bounds=1;
                for(b=0;b<6;b=b+1)begin
                    count_b=span_bytes(cfg_op,b[2:0],cfg_channels);
                    if(b>a && count_b!=0 && overlap(cfg_regions[a*2+:2],cfg_offsets[a*17+:17],count_a,
                        cfg_regions[b*2+:2],cfg_offsets[b*17+:17],count_b) &&
                        !(cfg_op==CONV4 && a==1 && b==4 && cfg_regions[a*2+:2]==cfg_regions[b*2+:2] && cfg_offsets[a*17+:17]==cfg_offsets[b*17+:17]))descriptor_operands=1;
                end
            end
        end
    end
    wire [7:0] descriptor_status=descriptor_operands?BAD_OPERANDS:descriptor_alignment?BAD_ALIGNMENT:descriptor_bounds?OUT_OF_BOUNDS:OK;
    wire child_clear=clear || state==IDLE || state==DONE || state==DRAIN;
    wire mac_ready,mac_input_ready,mac_busy,mac_done;
    wire [31:0] mac_tag;
    wire [7:0] mac_status;
    wire [127:0] mac_result;
    reg [127:0] mac_data,mac_weight;
    integer lane;
    always @* begin
        mac_data=0;mac_weight=0;
        for(lane=0;lane<4;lane=lane+1)begin
            if(op_q==CONV4)begin
                mac_data[lane*32+:32]=term_q==3?current_q[lane*32+:32]:history_q[(lane*3+int'(term_q))*32+:32];
                mac_weight[lane*32+:32]=kernel_q[(lane*4+int'(term_q))*32+:32];
            end else begin
                mac_data[lane*32+:32]=input_q[term_q[1:0]*32+:32];
                mac_weight[lane*32+:32]=weight_q[lane*32+:32];
            end
        end
    end
    wire mac_last=op_q==CONV4?term_q==3:term_q==2047;
    bonsai2_mac4 mac(.clk(clk),.rst_n(rst_n),.clear(child_clear),
        .cfg_valid(enabled && state==MAC_START),.cfg_ready(mac_ready),.cfg_tag(done_tag),.cfg_terms(op_q==CONV4?14'd4:14'd2048),
        .input_valid(enabled && state==MAC_SEND),.input_ready(mac_input_ready),.input_data(mac_data),.input_weight(mac_weight),.input_last(mac_last),.busy(mac_busy),
        .done_valid(mac_done),.done_ready(enabled && state==MAC_FINISH),.done_tag(mac_tag),.done_status(mac_status),.done_result(mac_result));
    wire mac_failure=mac_done && mac_status!=0;
    wire gate_ready,gate_valid,gate_error;
    wire [31:0] gate_decay,gate_beta;
    bonsai2_gates gates(.clk(clk),.rst_n(rst_n),.clear(child_clear),
        .input_valid(enabled && state==GATE_START),.input_ready(gate_ready),
        .input_alpha(gate_inputs_q[head_lane_q*32+:32]),.input_beta(gate_inputs_q[128+head_lane_q*32+:32]),
        .input_bias(gate_inputs_q[256+head_lane_q*32+:32]),.input_a(gate_inputs_q[384+head_lane_q*32+:32]),
        .output_valid(gate_valid),.output_ready(enabled && state==GATE_WAIT),.output_decay(gate_decay),.output_beta(gate_beta),.output_error(gate_error));
    reg memory_state,memory_write;
    reg [2:0] memory_role;
    reg [16:0] memory_delta;
    always @* begin
        memory_state=1;memory_write=0;memory_role=role_q;memory_delta={11'd0,beat_q,4'd0};
        case(state)
            LOAD:if(op_q==GATES16)memory_delta={11'd0,group_q,4'd0};
            INPUT_READ:begin memory_role=0;memory_delta={4'd0,term_q[10:2],4'd0};end
            WEIGHT_READ:begin memory_role=1;memory_delta={2'd0,term_q,4'd0};end
            WRITE:memory_write=1;
            default:memory_state=0;
        endcase
        if(op_q==CONV4 && (state==LOAD || state==WRITE))begin
            case(role_q)
                0:memory_delta={6'd0,channel_q}*17'd12+{11'd0,beat_q,4'd0};
                1,4:memory_delta={4'd0,channel_q,2'd0};
                2:memory_delta={2'd0,channel_q,4'd0}+{11'd0,beat_q,4'd0};
                default:begin end
            endcase
        end
    end
    wire [1:0] memory_region=regions_q[memory_role*2+:2];
    wire [16:0] memory_offset=offsets_q[memory_role*17+:17]+memory_delta;
    assign cfg_ready=enabled && state==IDLE;
    assign busy=state!=IDLE;
    assign done_valid=enabled && state==DONE;
    // Read ahead while the MAC accumulates. If it fails, an already advertised
    // scratch read must still handshake and drain, even under backpressure.
    // The fault branch freezes its address and prevents all later requests.
    assign mem_req_valid=enabled && memory_state && !mem_wait_q;
    assign mem_req_control={3'd0,memory_write,memory_region,9'd0,memory_offset,done_tag};
    assign mem_req_data=memory_write?{144'd0,write_q}:272'd0;
    assign mem_rsp_ready=enabled && mem_wait_q && (memory_state || state==DRAIN);
    wire memory_complete=mem_rsp_valid && mem_rsp_ready;
    wire memory_bad=mem_rsp_status!=0 || mem_rsp_tag!=done_tag || (memory_write? |mem_rsp_data : |mem_rsp_data[271:128]);
    integer row;
    always @(posedge clk)begin
        if(!rst_n || clear)begin
            state<=IDLE;op_q<=0;regions_q<=0;offsets_q<=0;role_q<=0;beat_q<=0;group_q<=0;head_lane_q<=0;term_q<=0;channels_q<=0;channel_q<=0;mem_wait_q<=0;mac_fault_q<=0;
            history_q<=0;current_q<=0;input_q<=0;weight_q<=0;write_q<=0;kernel_q<=0;gate_inputs_q<=0;results_q<=0;done_tag<=0;done_status<=OK;
        end else begin
            if(mem_req_valid && mem_req_ready)mem_wait_q<=1;
            if(memory_complete)mem_wait_q<=0;
            if((mac_failure || mac_fault_q) && state!=IDLE && state!=DONE && state!=DRAIN)begin
                if(!mac_fault_q)done_status<=mac_tag==done_tag?mac_status:BAD_FRAME;
                mac_fault_q<=1;
                if(memory_complete || !memory_state)state<=DONE;
                else if(mem_wait_q || (mem_req_valid && mem_req_ready))state<=DRAIN;
            end else if(memory_complete)begin
                if(state==DRAIN)state<=DONE;
                else if(memory_bad)begin done_status<=MEMORY_ERROR;state<=DONE;end
                else case(state)
                    LOAD:begin
                        if(op_q==CONV4)begin
                            case(role_q)
                                0:begin history_q[beat_q*128+:128]<=mem_rsp_data[127:0];if(beat_q==2)begin role_q<=1;beat_q<=0;end else beat_q<=beat_q+1'b1;end
                                1:begin current_q<=mem_rsp_data[127:0];role_q<=2;beat_q<=0;end
                                2:begin kernel_q[beat_q*128+:128]<=mem_rsp_data[127:0];if(beat_q==3)state<=MAC_START;else beat_q<=beat_q+1'b1;end
                                default:begin done_status<=BAD_FRAME;state<=DONE;end
                            endcase
                        end else begin
                            gate_inputs_q[role_q*128+:128]<=mem_rsp_data[127:0];
                            if(role_q==3)begin head_lane_q<=0;state<=GATE_START;end else role_q<=role_q+1'b1;
                        end
                    end
                    INPUT_READ:begin input_q<=mem_rsp_data[127:0];state<=WEIGHT_READ;end
                    WEIGHT_READ:begin weight_q<=mem_rsp_data[127:0];state<=MAC_SEND;end
                    WRITE:begin
                        if(op_q==CONV4 && role_q==0)begin
                            if(beat_q==2)begin role_q<=4;beat_q<=0;end else beat_q<=beat_q+1'b1;
                            state<=WRITE_PREP;
                        end else if(op_q==GATES16)begin
                            if(beat_q!=3)begin beat_q<=beat_q+1'b1;state<=WRITE_PREP;end
                            else if(role_q==4)begin role_q<=5;beat_q<=0;state<=WRITE_PREP;end else state<=DONE;
                        end else if(op_q==CONV4 && {1'b0,channel_q}+12'd4<{1'b0,channels_q})begin
                            channel_q<=channel_q+11'd4;role_q<=0;beat_q<=0;term_q<=0;state<=LOAD;
                        end else state<=DONE;
                    end
                    default:begin done_status<=BAD_FRAME;state<=DONE;end
                endcase
            end else case(state)
                IDLE:if(cfg_valid && cfg_ready)begin
                    done_tag<=cfg_tag;done_status<=descriptor_status;op_q<=cfg_op;regions_q<=cfg_regions;offsets_q<=cfg_offsets;
                    role_q<=0;beat_q<=0;group_q<=0;head_lane_q<=0;term_q<=0;channels_q<=cfg_channels;channel_q<=0;mem_wait_q<=0;mac_fault_q<=0;
                    state<=descriptor_status!=OK?DONE:cfg_op==GEMV4?MAC_START:LOAD;
                end
                MAC_START:if(mac_ready)state<=op_q==CONV4?MAC_SEND:INPUT_READ;
                MAC_SEND:if(mac_input_ready)begin
                    if(mac_last)state<=MAC_FINISH;else begin term_q<=term_q+1'b1;state<=MAC_NEXT;end
                end
                MAC_NEXT:state<=op_q==CONV4?MAC_SEND:term_q[1:0]==0?INPUT_READ:WEIGHT_READ;
                MAC_FINISH:if(mac_done)begin
                    if(mac_tag!=done_tag || mac_status!=0)begin done_status<=BAD_FRAME;state<=DONE;end
                    else begin
                        results_q[127:0]<=mac_result;beat_q<=0;role_q<=op_q==CONV4?0:4;
                        for(row=0;row<4;row=row+1)begin
                            history_q[(row*3)*32+:32]<=history_q[(row*3+1)*32+:32];
                            history_q[(row*3+1)*32+:32]<=history_q[(row*3+2)*32+:32];
                            history_q[(row*3+2)*32+:32]<=current_q[row*32+:32];
                        end
                        state<=WRITE_PREP;
                    end
                end
                GATE_START:if(gate_ready)state<=GATE_WAIT;
                GATE_WAIT:if(gate_valid)begin
                    if(gate_error)begin done_status<=ARITHMETIC_ERROR;state<=DONE;end
                    else begin
                        results_q[({group_q,head_lane_q})*32+:32]<=gate_decay;
                        results_q[(16+int'({group_q,head_lane_q}))*32+:32]<=gate_beta;
                        if(head_lane_q!=3)begin head_lane_q<=head_lane_q+1'b1;state<=GATE_START;end
                        else if(group_q!=3)begin group_q<=group_q+1'b1;role_q<=0;state<=LOAD;end
                        else begin role_q<=4;beat_q<=0;state<=WRITE_PREP;end
                    end
                end
                WRITE_PREP:begin
                    if(op_q==CONV4 && role_q==0)write_q<=history_q[beat_q*128+:128];
                    else if(op_q==GATES16)write_q<=results_q[((role_q==5?4:0)+int'(beat_q))*128+:128];
                    else write_q<=results_q[127:0];
                    state<=WRITE;
                end
                DONE:if(done_ready)state<=IDLE;
                default:begin end
            endcase
        end
    end
endmodule
`default_nettype wire
