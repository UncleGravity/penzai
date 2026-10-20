`default_nettype none
`include "command_layout.vh"
// Experimental AXI-Lite command mailbox, unrelated to the production Qwen3 ABI.
// 000 identity,004 version,008/00c layout hash,010 scratch version,014 op mask;
// 018 status {bit3 quarantine,bit2 completion,bit1 pending,bit0 can_submit};
// 01c control: SUBMIT=1, ACK=2, CLEAR=4 (exactly one, full byte strobes).
// 020/024/028 held completion tag/status/cycles;100..17c staging record RW;
// 200..27c last accepted record RO. Staging may change during execution; the
// accepted record is immutable. Submission requires an idle/drained child.
// AW and W are independently buffered; each accepted pair causes one B reply.
// Read replies and B replies remain stable until accepted. Misaligned/unknown
// addresses and invalid control actions return SLVERR without side effects.
// WSTRB=0 is an explicit no-op. CLEAR keeps AXI-Lite ownership and record RAM,
// cancels local completion, and asks the child to drain existing external AXI.
// Never reset this front end alone to pretend outstanding device work drained.
module bonsai2_command_mailbox #(parameter integer ADDR_W=40) (
    input wire clk,rst_n,clear,output wire system_clear,output wire command_busy,
    input wire [11:0] s_axi_awaddr,input wire s_axi_awvalid,output wire s_axi_awready,
    input wire [31:0] s_axi_wdata,input wire [3:0] s_axi_wstrb,
    input wire s_axi_wvalid,output wire s_axi_wready,
    output reg [1:0] s_axi_bresp,output reg s_axi_bvalid,input wire s_axi_bready,
    input wire [11:0] s_axi_araddr,input wire s_axi_arvalid,output wire s_axi_arready,
    output reg [31:0] s_axi_rdata,output reg [1:0] s_axi_rresp,
    output reg s_axi_rvalid,input wire s_axi_rready,
    output wire cfg_valid,input wire cfg_ready,input wire system_busy,
    output wire cfg_parallel,output wire group_hold,
    output wire [7:0] cfg_op,output wire [31:0] cfg_tag,
    output wire [3:0] cfg_tokens,output wire [15:0] cfg_columns,output wire cfg_l2,
    output wire [31:0] cfg_epsilon,
    output wire [1:0] cfg_source_region,cfg_destination_region,cfg_aux_region,
    output wire [16:0] cfg_source_offset,cfg_destination_offset,cfg_aux_offset,
    output wire [16:0] cfg_output_stride,output wire [2:0] cfg_first_token,
    output wire [63:0] cfg_external_address,output wire [16:0] cfg_byte_count,
    output wire [7:0] cfg_first_block,output wire [11:0] cfg_regions,
    output wire [101:0] cfg_offsets,output wire [255:0] cfg_parameters,output wire [255:0] cfg_addresses,
    input wire done_valid,output wire done_ready,input wire [31:0] done_tag,input wire [7:0] done_status,
    output wire [ADDR_W-1:0] m_axi_plan_araddr,
    output wire [7:0] m_axi_plan_arlen,output wire [2:0] m_axi_plan_arsize,
    output wire [1:0] m_axi_plan_arburst,output wire m_axi_plan_arvalid,input wire m_axi_plan_arready,
    input wire [127:0] m_axi_plan_rdata,input wire [1:0] m_axi_plan_rresp,
    input wire m_axi_plan_rlast,m_axi_plan_rvalid,output wire m_axi_plan_rready
);
    localparam [2:0] IDLE=0,CHECK=1,DISPATCH=2,RUN=3,DONE=4,PLAN_RUN=5,PLAN_DONE=6;
    localparam [63:0] LAYOUT=`BONSAI2_COMMAND_LAYOUT;
    reg [2:0] state_q;
    reg [31:0] staging[0:31];reg [1023:0] record_q;
    reg [31:0] plan_registers[0:13];
    reg [63:0] plan_address_q;reg [31:0] plan_count_q,plan_position_q;
    reg [31:0] plan_tokens_q;reg [255:0] plan_ids_q;reg plan_start_q;
    wire plan_mode=state_q==PLAN_RUN||state_q==PLAN_DONE;
    wire plan_ready,plan_busy,plan_valid,plan_done,plan_command_ready,plan_parallel,plan_group_hold;
    wire [1023:0] plan_record;
    wire [7:0] plan_status;
    wire [31:0] plan_completed,plan_failed;
    wire [63:0] plan_cycles;
    wire [415:0] plan_op_counts;wire [831:0] plan_op_cycles;
    reg [31:0] completion_tag_q,cycles_q,completion_cycles_q;
    reg [7:0] completion_status_q;
    reg clear_q,aw_full_q,w_full_q;
    reg [11:0] awaddr_q;reg [31:0] wdata_q;reg [3:0] wstrb_q;
    wire enabled=rst_n&&!clear&&!clear_q;
    assign system_clear=clear||clear_q;
    assign command_busy=!enabled || state_q!=IDLE || plan_busy;
    wire can_submit=enabled && state_q==IDLE && cfg_ready && !system_busy && plan_ready;
    assign cfg_valid=enabled && (state_q==DISPATCH || (state_q==PLAN_RUN && plan_valid));
    assign cfg_parallel=enabled&&state_q==PLAN_RUN&&plan_parallel;
    assign group_hold=enabled&&state_q==PLAN_RUN&&plan_group_hold;
    assign done_ready=enabled && (state_q==RUN || (state_q==PLAN_RUN && plan_command_ready));
    assign s_axi_awready=rst_n&&!aw_full_q&&!s_axi_bvalid;
    assign s_axi_wready=rst_n&&!w_full_q&&!s_axi_bvalid;
    assign s_axi_arready=rst_n&&!s_axi_rvalid;
    wire write_commit=aw_full_q&&w_full_q&&!s_axi_bvalid;
    wire aligned_write=awaddr_q[1:0]==0;
    wire staging_write=awaddr_q>=12'h100&&awaddr_q<12'h180;
    wire control_write=awaddr_q==12'h01c;
    wire control_submit=wdata_q==1,control_ack=wdata_q==2,control_clear=wdata_q==4,control_plan=wdata_q==8;
    wire plan_write=awaddr_q>=12'h040&&awaddr_q<12'h078;
    wire control_ok=enabled && wstrb_q==15 &&
        (((control_submit||control_plan)&&can_submit)||(control_ack&&(state_q==DONE||state_q==PLAN_DONE))||control_clear);
    wire write_ok=aligned_write && (wstrb_q==0 || staging_write || (plan_write&&can_submit) || (control_write&&control_ok));
    // Side effects use their exact address/control class. The shared response
    // legality expression must not pull live child readiness into CLEAR/ACK.
    wire control_commit=write_commit&&aligned_write&&enabled&&wstrb_q==15&&control_write;
    wire submit=control_commit&&control_submit&&can_submit;
    wire ack=control_commit&&control_ack&&(state_q==DONE||state_q==PLAN_DONE);
    wire clear_command=control_commit&&control_clear;
    wire start_plan=control_commit&&control_plan&&can_submit;
    wire [7:0] decode_status;
    bonsai2_plan_executor #(.ADDR_W(ADDR_W)) executor(
        .clk(clk),.rst_n(rst_n),.clear(system_clear),
        .start_valid(plan_start_q),.start_ready(plan_ready),
        .start_address(plan_address_q),.start_count(plan_count_q),.start_position(plan_position_q),
        .start_tokens(plan_tokens_q),.start_ids(plan_ids_q),.busy(plan_busy),
        .record(plan_record),.record_valid(plan_valid),.record_parallel(plan_parallel),.group_hold(plan_group_hold),.record_ready(state_q==PLAN_RUN&&cfg_ready),.record_status(decode_status),
        .command_done_valid(state_q==PLAN_RUN&&done_valid),.command_done_ready(plan_command_ready),
        .command_done_tag(done_tag),.command_done_status(done_status),
        .done_valid(plan_done),.done_ready(state_q==PLAN_DONE&&ack),.done_status(plan_status),
        .completed_records(plan_completed),.failed_record(plan_failed),.cycles(plan_cycles),
        .op_counts(plan_op_counts),.op_cycles(plan_op_cycles),
        .m_axi_araddr(m_axi_plan_araddr),.m_axi_arlen(m_axi_plan_arlen),.m_axi_arsize(m_axi_plan_arsize),
        .m_axi_arburst(m_axi_plan_arburst),.m_axi_arvalid(m_axi_plan_arvalid),.m_axi_arready(m_axi_plan_arready),
        .m_axi_rdata(m_axi_plan_rdata),.m_axi_rresp(m_axi_plan_rresp),.m_axi_rlast(m_axi_plan_rlast),
        .m_axi_rvalid(m_axi_plan_rvalid),.m_axi_rready(m_axi_plan_rready));
    bonsai2_command_decode decode(.record(plan_mode?plan_record:record_q),.status(decode_status),
        .cfg_op(cfg_op),.cfg_tag(cfg_tag),.cfg_tokens(cfg_tokens),.cfg_columns(cfg_columns),.cfg_l2(cfg_l2),.cfg_epsilon(cfg_epsilon),
        .cfg_source_region(cfg_source_region),.cfg_destination_region(cfg_destination_region),.cfg_aux_region(cfg_aux_region),
        .cfg_source_offset(cfg_source_offset),.cfg_destination_offset(cfg_destination_offset),.cfg_aux_offset(cfg_aux_offset),
        .cfg_output_stride(cfg_output_stride),.cfg_first_token(cfg_first_token),.cfg_external_address(cfg_external_address),.cfg_byte_count(cfg_byte_count),
        .cfg_first_block(cfg_first_block),.cfg_regions(cfg_regions),.cfg_offsets(cfg_offsets),.cfg_parameters(cfg_parameters),.cfg_addresses(cfg_addresses));
    reg [31:0] read_data;reg [1:0] read_response;
    always @* begin
        read_data=0;read_response=0;
        if(s_axi_araddr[1:0]!=0)read_response=2;
        else if(s_axi_araddr>=12'h100&&s_axi_araddr<12'h180)read_data=staging[s_axi_araddr[6:2]];
        else if(s_axi_araddr>=12'h200&&s_axi_araddr<12'h280)read_data=record_q[s_axi_araddr[6:2]*32+:32];
        else if(s_axi_araddr>=12'h040&&s_axi_araddr<12'h078)read_data=plan_registers[s_axi_araddr[5:2]];
        else if(s_axi_araddr>=12'h300&&s_axi_araddr<12'h3d0)begin
            case(s_axi_araddr[3:2])
                0:read_data=plan_op_counts[((s_axi_araddr-12'h300)>>4)*32+:32];
                1:read_data=plan_op_cycles[((s_axi_araddr-12'h300)>>4)*64+:32];
                2:read_data=plan_op_cycles[((s_axi_araddr-12'h300)>>4)*64+32+:32];
                default:read_data=0;
            endcase
        end else case(s_axi_araddr)
            12'h000:read_data=`BONSAI2_COMMAND_ID;
            12'h004:read_data=`BONSAI2_COMMAND_VERSION;
            12'h008:read_data=LAYOUT[31:0];
            12'h00c:read_data=LAYOUT[63:32];
            12'h010:read_data=2;
            12'h014:read_data=32'h1fff;
            12'h018:read_data={28'd0,(system_busy||!cfg_ready||!plan_ready),(state_q==DONE||state_q==PLAN_DONE),(state_q!=IDLE&&state_q!=DONE&&state_q!=PLAN_DONE),can_submit};
            12'h01c:read_data=0;
            12'h020:read_data=completion_tag_q;
            12'h024:read_data={24'd0,completion_status_q};
            12'h028:read_data=plan_mode?plan_cycles[31:0]:completion_cycles_q;
            12'h02c:read_data=plan_mode?plan_cycles[63:32]:0;
            12'h030:read_data=plan_completed;
            12'h034:read_data=plan_failed;
            12'h038:read_data=1; // resident plan ABI
            12'h03c:read_data=3; // sequential execution and bounded GDN/DMA overlap
            default:read_response=2;
        endcase
    end
    integer i,b,j;
    always @(posedge clk)begin
        if(!rst_n)begin
            aw_full_q<=0;w_full_q<=0;awaddr_q<=0;wdata_q<=0;wstrb_q<=0;
            s_axi_bvalid<=0;s_axi_bresp<=0;s_axi_rvalid<=0;s_axi_rresp<=0;s_axi_rdata<=0;clear_q<=0;
            for(i=0;i<32;i=i+1)staging[i]<=0;
            for(i=0;i<14;i=i+1)plan_registers[i]<=0;
        end else begin
            clear_q<=clear_command;
            if(s_axi_awvalid&&s_axi_awready)begin aw_full_q<=1;awaddr_q<=s_axi_awaddr;end
            if(s_axi_wvalid&&s_axi_wready)begin w_full_q<=1;wdata_q<=s_axi_wdata;wstrb_q<=s_axi_wstrb;end
            if(s_axi_bvalid&&s_axi_bready)s_axi_bvalid<=0;
            if(write_commit)begin
                aw_full_q<=0;w_full_q<=0;s_axi_bvalid<=1;s_axi_bresp<=write_ok?2'd0:2'd2;
                if(aligned_write&&plan_write&&can_submit&&wstrb_q!=0)
                    for(b=0;b<4;b=b+1)if(wstrb_q[b])plan_registers[awaddr_q[5:2]][b*8+:8]<=wdata_q[b*8+:8];
                if(aligned_write&&staging_write&&wstrb_q!=0)
                    for(b=0;b<4;b=b+1)if(wstrb_q[b])staging[awaddr_q[6:2]][b*8+:8]<=wdata_q[b*8+:8];
            end
            if(s_axi_rvalid&&s_axi_rready)s_axi_rvalid<=0;
            if(s_axi_arvalid&&s_axi_arready)begin s_axi_rvalid<=1;s_axi_rdata<=read_data;s_axi_rresp<=read_response;end
        end
    end
    always @(posedge clk)begin
        if(!rst_n)begin
            plan_start_q<=0;plan_address_q<=0;plan_count_q<=0;plan_position_q<=0;plan_tokens_q<=0;plan_ids_q<=0;
            state_q<=IDLE;record_q<=0;completion_tag_q<=0;completion_status_q<=0;cycles_q<=0;completion_cycles_q<=0;
        end else if(clear||clear_q)begin
            plan_start_q<=0;state_q<=IDLE;completion_tag_q<=0;completion_status_q<=0;cycles_q<=0;completion_cycles_q<=0;
        end else begin
            plan_start_q<=0;
            if(state_q==CHECK||state_q==DISPATCH||state_q==RUN)if(cycles_q!=32'hffffffff)cycles_q<=cycles_q+1'b1;
            case(state_q)
                IDLE:if(start_plan)begin
                    plan_address_q<={plan_registers[1],plan_registers[0]};plan_count_q<=plan_registers[2];
                    completion_tag_q<=plan_registers[3];
                    plan_position_q<=plan_registers[4];plan_tokens_q<=plan_registers[5];
                    for(j=0;j<8;j=j+1)plan_ids_q[j*32+:32]<=plan_registers[6+j];
                    plan_start_q<=1;state_q<=PLAN_RUN;
                end else if(submit)begin
                    for(j=0;j<32;j=j+1)record_q[j*32+:32]<=staging[j];
                    completion_tag_q<=staging[1];completion_status_q<=0;cycles_q<=0;completion_cycles_q<=0;state_q<=CHECK;
                end
                CHECK:if(decode_status!=0)begin completion_status_q<=decode_status;completion_cycles_q<=cycles_q+1'b1;state_q<=DONE;end
                      else state_q<=DISPATCH;
                DISPATCH:if(cfg_valid&&cfg_ready)state_q<=RUN;
                RUN:if(done_valid&&done_ready)begin
                    completion_status_q<=done_tag==completion_tag_q?done_status:8'hb0;
                    completion_cycles_q<=cycles_q==32'hffffffff ? cycles_q:cycles_q+1'b1;state_q<=DONE;
                end
                DONE:if(ack)state_q<=IDLE;
                PLAN_RUN:if(plan_done)begin completion_status_q<=plan_status;state_q<=PLAN_DONE;end
                PLAN_DONE:if(ack)state_q<=IDLE;
                default:state_q<=IDLE;
            endcase
        end
    end
endmodule
`default_nettype wire
