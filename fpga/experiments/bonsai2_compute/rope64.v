`default_nettype none

// Finite text-only Bonsai2 partial RoPE. Each256-channel head rotates NEOX
// pairs(i,i+32), i=0..31; channels64..255 are copied bit-for-bit. Source and
// destination are token/head/channel contiguous F32, heads2(K) or8(Q).
// Coefficients are staged token/pair/{cos,sin} F32 rows,256B/token. They must
// be bound by the caller to cfg_first_position using the validated Prism
// parameters (base1e7, rotary64, no scaling, t=h=w=position, sections11/11/10).
// Bounds/range checks cannot establish coefficient provenance; the finite host
// runner owns this binding. There is no trigonometric datapath or vision mode.
// Clear/reset MUST also clear the attached scratch response state. Runtime
// errors/cancellation can leave accepted writes committed; no rollback promise.
module bonsai2_rope64 (
    input wire clk,rst_n,clear,
    input wire cfg_valid,output wire cfg_ready,input wire [31:0] cfg_tag,
    input wire [3:0] cfg_tokens,cfg_heads,input wire [16:0] cfg_first_position,
    input wire [1:0] cfg_source_region,cfg_destination_region,cfg_coeff_region,
    input wire [16:0] cfg_source_offset,cfg_destination_offset,cfg_coeff_offset,
    output wire busy,output wire done_valid,input wire done_ready,
    output reg [31:0] done_tag,output reg [7:0] done_status,
    output wire mem_req_valid,input wire mem_req_ready,
    output wire [63:0] mem_req_control,output wire [271:0] mem_req_data,
    input wire mem_rsp_valid,output wire mem_rsp_ready,
    input wire [31:0] mem_rsp_tag,input wire [7:0] mem_rsp_status,
    input wire [271:0] mem_rsp_data
);
    localparam [3:0] IDLE=0,READ_A=1,READ_B=2,COEFF_A=3,COEFF_B=4,
        LAUNCH=5,WAIT=6,WRITE_A=7,WRITE_B=8,COPY_READ=9,COPY_WRITE=10,DONE=11;
    localparam [7:0] OK=0,BAD_ALIGNMENT=1,OUT_OF_BOUNDS=2,BAD_OPERANDS=3,BAD_VALUE=4,MEMORY_ERROR=5;
    reg [3:0] state;
    reg [3:0] tokens_q,heads_q;
    reg [2:0] token_q,head_q,pair_q;
    reg [5:0] copy_q;
    reg [1:0] source_region_q,destination_region_q,coeff_region_q;
    reg [16:0] source_offset_q,destination_offset_q,coeff_offset_q;
    reg [127:0] a_q,b_q,ca_q,cb_q,ya_q,yb_q;
    reg mem_wait_q;
    wire enabled=rst_n&&!clear;
    wire [17:0] cfg_extent={14'b0,cfg_tokens} << (cfg_heads==8?13:11);
    wire [17:0] coeff_extent={14'b0,cfg_tokens} << 8;
    wire [17:0] position_end={1'b0,cfg_first_position}+{14'b0,cfg_tokens};
    function automatic span_ok(input [1:0] region,input [16:0] base,input [17:0] extent);
        span_ok=!region[1] && {1'b0,base}+extent<=(region[0]?18'd65536:18'd98304);
    endfunction
    function automatic overlap(input [1:0] ar,input [16:0] a,input [17:0] an,
        input [1:0] br,input [16:0] b,input [17:0] bn);
        overlap=ar==br && {1'b0,a}<{1'b0,b}+bn && {1'b0,b}<{1'b0,a}+an;
    endfunction
    wire bad_operands=cfg_tokens==0||cfg_tokens>8||(cfg_heads!=2&&cfg_heads!=8)||
        cfg_source_region[1]||cfg_destination_region[1]||cfg_coeff_region[1]||
        (overlap(cfg_source_region,cfg_source_offset,cfg_extent,cfg_destination_region,cfg_destination_offset,cfg_extent)&&
            cfg_source_offset!=cfg_destination_offset)||
        overlap(cfg_coeff_region,cfg_coeff_offset,coeff_extent,cfg_source_region,cfg_source_offset,cfg_extent)||
        overlap(cfg_coeff_region,cfg_coeff_offset,coeff_extent,cfg_destination_region,cfg_destination_offset,cfg_extent);
    wire bad_alignment=|{cfg_source_offset[3:0],cfg_destination_offset[3:0],cfg_coeff_offset[3:0]};
    wire bad_bounds=position_end>512||!span_ok(cfg_source_region,cfg_source_offset,cfg_extent)||
        !span_ok(cfg_destination_region,cfg_destination_offset,cfg_extent)||!span_ok(cfg_coeff_region,cfg_coeff_offset,coeff_extent);
    wire [7:0] cfg_status=bad_operands?BAD_OPERANDS:bad_alignment?BAD_ALIGNMENT:bad_bounds?OUT_OF_BOUNDS:OK;
    wire [16:0] head_offset=({14'b0,token_q} << (heads_q==8?13:11))+{4'b0,head_q,10'b0};
    wire [16:0] pair_offset={10'b0,pair_q,4'b0};
    wire memory_state=state==READ_A||state==READ_B||state==COEFF_A||state==COEFF_B||
        state==WRITE_A||state==WRITE_B||state==COPY_READ||state==COPY_WRITE;
    wire writing=state==WRITE_A||state==WRITE_B||state==COPY_WRITE;
    wire coefficients=state==COEFF_A||state==COEFF_B;
    wire [1:0] region=coefficients?coeff_region_q:writing?destination_region_q:source_region_q;
    wire [16:0] offset=coefficients?(coeff_offset_q+{6'b0,token_q,8'b0}+{9'b0,pair_q,5'b0}+(state==COEFF_B?17'd16:17'd0)):
        ((writing?destination_offset_q:source_offset_q)+head_offset+
         ((state==COPY_READ||state==COPY_WRITE)?{7'b0,copy_q,4'b0}:
          pair_offset+((state==READ_B||state==WRITE_B)?17'd128:17'd0)));
    assign cfg_ready=enabled&&state==IDLE;
    assign busy=state!=IDLE;
    assign done_valid=enabled&&state==DONE;
    assign mem_req_valid=enabled&&memory_state&&!mem_wait_q;
    assign mem_req_control={3'b0,writing,region,3'b0,6'b0,offset,done_tag};
    assign mem_req_data=writing?{144'b0,(state==WRITE_B?yb_q:ya_q)}:272'b0;
    assign mem_rsp_ready=enabled&&memory_state&&mem_wait_q;
    wire response=mem_rsp_valid&&mem_rsp_ready;
    wire bad_response=mem_rsp_status!=0||mem_rsp_tag!=done_tag||
        (writing?mem_rsp_data!=0:|mem_rsp_data[271:128]);
    function automatic bad_values(input [127:0] x,input coefficient);
        integer i;reg [30:0] magnitude;
        begin bad_values=0;
            for(i=0;i<4;i=i+1)begin
                magnitude=x[i*32+:31];
                if(magnitude>(coefficient?31'h3f800000:31'h71800000)||
                    (x[i*32+23+:8]==0&&|x[i*32+:23]))bad_values=1;
            end
        end
    endfunction
    wire [255:0] pair_data,pair_coeff;
    wire [255:0] result;
    wire result_valid;
    genvar lane;
    generate for(lane=0;lane<4;lane=lane+1)begin: pairs
        assign pair_data[lane*64+:64]={b_q[lane*32+:32],a_q[lane*32+:32]};
    end endgenerate
    assign pair_coeff={cb_q,ca_q};
    rope4 arithmetic(.clk(clk),.rst_n(enabled),.in_valid(enabled&&state==LAUNCH),
        .in_data(pair_data),.in_coeff(pair_coeff),.out_valid(result_valid),.out_data(result));
    task automatic fail(input [7:0] status);
        begin done_status<=status;state<=DONE;mem_wait_q<=0;end
    endtask
    integer i;
    always @(posedge clk)begin
        if(!rst_n||clear)begin
            state<=IDLE;tokens_q<=0;heads_q<=0;token_q<=0;head_q<=0;pair_q<=0;copy_q<=0;
            source_region_q<=0;destination_region_q<=0;coeff_region_q<=0;
            source_offset_q<=0;destination_offset_q<=0;coeff_offset_q<=0;
            a_q<=0;b_q<=0;ca_q<=0;cb_q<=0;ya_q<=0;yb_q<=0;
            mem_wait_q<=0;done_tag<=0;done_status<=0;
        end else begin
            if(mem_req_valid&&mem_req_ready)mem_wait_q<=1;
            if(response)mem_wait_q<=0;
            // Response payload is private until the checked state transition
            // permits arithmetic or a write. Capture independently of status,
            // tag and numeric validation so those checks do not fan out into
            // the wide operand enables. A failed response still enters DONE
            // on this edge; the next command overwrites operands before use.
            if(response)case(state)
                READ_A:a_q<=mem_rsp_data[127:0];
                READ_B:b_q<=mem_rsp_data[127:0];
                COEFF_A:ca_q<=mem_rsp_data[127:0];
                COEFF_B:cb_q<=mem_rsp_data[127:0];
                COPY_READ:ya_q<=mem_rsp_data[127:0];
                default:begin end
            endcase
            case(state)
                IDLE:if(cfg_valid)begin
                    done_tag<=cfg_tag;done_status<=cfg_status;tokens_q<=cfg_tokens;heads_q<=cfg_heads;
                    source_region_q<=cfg_source_region;destination_region_q<=cfg_destination_region;coeff_region_q<=cfg_coeff_region;
                    source_offset_q<=cfg_source_offset;destination_offset_q<=cfg_destination_offset;coeff_offset_q<=cfg_coeff_offset;
                    token_q<=0;head_q<=0;pair_q<=0;copy_q<=16;mem_wait_q<=0;
                    state<=cfg_status==OK?READ_A:DONE;
                end
                READ_A,READ_B,COEFF_A,COEFF_B,COPY_READ:if(response)begin
                    if(bad_response)fail(MEMORY_ERROR);
                    else if(bad_values(mem_rsp_data[127:0],coefficients))fail(BAD_VALUE);
                    else case(state)
                        READ_A:state<=READ_B;
                        READ_B:state<=COEFF_A;
                        COEFF_A:state<=COEFF_B;
                        COEFF_B:state<=LAUNCH;
                        default:state<=COPY_WRITE;
                    endcase
                end
                LAUNCH:state<=WAIT;
                WAIT:if(result_valid)begin
                    // Inputs are bounded so the pair additions cannot overflow.
                    for(i=0;i<4;i=i+1)begin ya_q[i*32+:32]<=result[i*64+:32];yb_q[i*32+:32]<=result[i*64+32+:32];end
                    state<=WRITE_A;
                end
                WRITE_A,WRITE_B,COPY_WRITE:if(response)begin
                    if(bad_response)fail(MEMORY_ERROR);
                    else if(state==WRITE_A)state<=WRITE_B;
                    else if(state==WRITE_B)begin
                        if(pair_q==7)begin copy_q<=16;state<=COPY_READ;end
                        else begin pair_q<=pair_q+1'b1;state<=READ_A;end
                    end else if(copy_q!=63)begin copy_q<=copy_q+1'b1;state<=COPY_READ;end
                    else begin
                        pair_q<=0;copy_q<=16;
                        if({1'b0,head_q}+1'b1<heads_q)begin head_q<=head_q+1'b1;state<=READ_A;end
                        else if({1'b0,token_q}+1'b1<tokens_q)begin head_q<=0;token_q<=token_q+1'b1;state<=READ_A;end
                        else state<=DONE;
                    end
                end
                DONE:if(done_ready)state<=IDLE;
                default:fail(BAD_OPERANDS);
            endcase
        end
    end
endmodule
`default_nettype wire
