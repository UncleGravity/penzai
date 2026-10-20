`default_nettype none
// Bounded executor for prevalidated resident records. Only two
// records are prefetched; no model code, branching, or address translation lives
// here. Software owns the plan allocation until CLEAR has drained this reader.
// Installed record word26 is one typed substitution (0..5); it is removed
// before the ordinary command decoder. Word27 permits a GDN command followed
// by one or two sequential DMA commands. Only one compute and one DMA owner
// may overlap. A group lease survives early GDN completion and all fault drains.
module bonsai2_plan_executor #(parameter integer ADDR_W=40) (
    input wire clk,rst_n,clear,
    input wire start_valid,output wire start_ready,
    input wire [63:0] start_address,input wire [31:0] start_count,
    input wire [31:0] start_position,input wire [31:0] start_tokens,
    input wire [255:0] start_ids,
    output wire busy,
    output reg [1023:0] record,output wire record_valid,
    output wire record_parallel,output reg group_hold,
    input wire record_ready,input wire [7:0] record_status,
    input wire command_done_valid,output wire command_done_ready,
    input wire [31:0] command_done_tag,input wire [7:0] command_done_status,
    output wire done_valid,input wire done_ready,
    output reg [7:0] done_status,output reg [31:0] completed_records,failed_record,
    output reg [63:0] cycles,
    output wire [415:0] op_counts,output wire [831:0] op_cycles,
    output wire [ADDR_W-1:0] m_axi_araddr,
    output wire [7:0] m_axi_arlen,output wire [2:0] m_axi_arsize,
    output wire [1:0] m_axi_arburst,output wire m_axi_arvalid,input wire m_axi_arready,
    input wire [127:0] m_axi_rdata,input wire [1:0] m_axi_rresp,
    input wire m_axi_rlast,m_axi_rvalid,output wire m_axi_rready
);
    localparam [3:0] IDLE=0,START=1,WAIT_RECORD=2,PATCH=3,CHECK=4,ISSUE=5,RUN=6,DRAIN=7,DONE=8;
    reg [3:0] state;
    reg [63:0] address_q;
    // Full public inputs are checked by start_ok before any reader/command starts.
    // Admitted plans contain at most 2^18 records; position is in 0..511.
    reg [18:0] count_q;
    reg [8:0] position_q;
    reg [3:0] tokens_q;
    reg [255:0] ids_q;
    wire [1023:0] fifo[0:1];
    reg write_slot,read_slot;
    reg [2:0] beat;
    reg [1:0] occupancy;
    reg [18:0] fetched;
    reg fetch_failed;
    reg [7:0] patch_error;
    reg [31:0] counts[0:12];
    reg [63:0] active_cycles[0:12];
    reg [63:0] command_cycles;
    reg [18:0] next_pc,record_pc,fetch_failed_pc;
    reg halted;
    reg [1:0] record_followers;
    reg [18:0] group_base,group_end;
    reg [2:0] group_good;
    reg primary_live,side_live;
    reg [31:0] primary_tag,side_tag;
    reg [18:0] primary_pc,side_pc;
    reg [3:0] primary_op,side_op;
    reg [63:0] primary_cycles,side_cycles;
    wire reader_ready,reader_busy,reader_done,reader_error;
    wire [127:0] read_data;
    wire read_valid,read_last,read_error;
    wire abort_reader=state==DRAIN;
    wire accept_beat=read_valid&&read_ready;
    wire read_ready=state!=IDLE&&state!=DRAIN&&state!=DONE&&occupancy<2;
    wire push=accept_beat&&!read_error&&beat==7;
    wire pop=state==WAIT_RECORD&&occupancy!=0&&!fetch_failed&&!halted&&!fault_stop;
    wire [64:0] end_address={1'b0,start_address}+({33'd0,start_count}<<7);
    wire start_ok=start_count!=0&&start_count<=262144&&start_address[6:0]==0&&
        (start_address>>ADDR_W)==0&&
        end_address<= (65'd1<<ADDR_W)&&start_tokens>=1&&start_tokens<=8&&
        start_position<512&&({1'b0,start_position}+{1'b0,start_tokens})<=512;
    assign start_ready=rst_n&&!clear&&state==IDLE&&reader_ready;
    assign busy=state!=IDLE||reader_busy||reader_done;
    assign record_valid=rst_n&&!clear&&state==ISSUE&&!fetch_failed&&!halted&&!fault_stop;
    assign record_parallel=group_hold;
    assign command_done_ready=rst_n&&!clear&&state!=IDLE&&state!=DONE&&(primary_live||side_live);
    assign done_valid=rst_n&&!clear&&state==DONE;
    genvar g;generate for(g=0;g<13;g=g+1)begin:metrics
        assign op_counts[g*32+:32]=counts[g];
        assign op_cycles[g*64+:64]=active_cycles[g];
    end endgenerate
    // Sixteen fixed 128-bit registers preserve the two-record FIFO without
    // synthesizing a 1024-bit read/modify/write memory for each incoming beat.
    // Data is deliberately not reset: occupancy and complete-record publication
    // prevent any bank from being observed before all eight beats are written.
    genvar slot_index,beat_index;
    generate for(slot_index=0;slot_index<2;slot_index=slot_index+1)begin:fifo_slots
        for(beat_index=0;beat_index<8;beat_index=beat_index+1)begin:beats
            localparam SLOT=slot_index!=0;
            localparam [2:0] BEAT=beat_index;
            reg [127:0] data_q;
            always @(posedge clk)begin
                if(rst_n&&!clear&&accept_beat&&!read_error&&write_slot==SLOT&&beat==BEAT)
                    data_q<=read_data;
            end
            assign fifo[slot_index][beat_index*128+:128]=data_q;
        end
    end endgenerate
    axi_read128 #(.ADDR_W(ADDR_W)) reader(
        .clk(clk),.rst_n(rst_n),.clear(clear),.abort_run(abort_reader),
        .cmd_valid(state==START),.cmd_ready(reader_ready),.cmd_addr(address_q),
         .cmd_segment_beats({10'd0,count_q,3'd0}),.cmd_stride_bytes(32'd0),.cmd_repeats(17'd1),
        .out_data(read_data),.out_valid(read_valid),.out_ready(read_ready),.out_last(read_last),.out_error(read_error),
        .busy(reader_busy),.done_valid(reader_done),.done_ready(1'b1),.done_error(reader_error),.done_status(),
        .m_axi_araddr(m_axi_araddr),.m_axi_arlen(m_axi_arlen),.m_axi_arsize(m_axi_arsize),
        .m_axi_arburst(m_axi_arburst),.m_axi_arvalid(m_axi_arvalid),.m_axi_arready(m_axi_arready),
        .m_axi_rdata(m_axi_rdata),.m_axi_rresp(m_axi_rresp),.m_axi_rlast(m_axi_rlast),
        .m_axi_rvalid(m_axi_rvalid),.m_axi_rready(m_axi_rready));
    wire [31:0] patch=record[26*32+:32];
    wire [7:0] op=record[7:0];
    wire [63:0] patched_address;
    wire patched_address_bad;
    // Keep every public address bit checked. Narrow only the already bounded
    // sum for deployed 32/40-bit address spaces, retaining its carry bit.
    // Other generic widths keep the original modulo-64-bit arithmetic/check.
    generate if(ADDR_W==32||ADDR_W==40)begin:bounded_patch
        wire [18:0] position_offset=patch==4?{2'd0,position_q,8'd0}:{position_q,10'd0};
        wire [ADDR_W:0] address_sum={1'b0,record[18*32+:ADDR_W]}+
            {{(ADDR_W-18){1'b0}},position_offset};
        assign patched_address={{(63-ADDR_W){1'b0}},address_sum};
        assign patched_address_bad=|record[18*32+ADDR_W+:64-ADDR_W]||address_sum[ADDR_W];
    end else begin:original_patch
        assign patched_address=record[18*32+:64]+({55'd0,position_q}<<(patch==4?8:10));
        assign patched_address_bad=(record[18*32+:64]>>ADDR_W)!=0||(patched_address>>ADDR_W)!=0;
    end endgenerate
    wire fetch_fault_now=(accept_beat&&(read_error||read_last!=(fetched+1==count_q&&beat==7)))||
        (reader_done&&reader_error);
    wire completion=command_done_valid&&command_done_ready;
    wire match_primary=primary_live&&command_done_tag==primary_tag;
    wire match_side=side_live&&command_done_tag==side_tag;
    wire unknown_completion=completion&&!match_primary&&!match_side;
    // A sole owner can retire a mismatched completion as a protocol failure.
    // With two owners there is no sound attribution: retain both until their
    // tagged completions arrive (or CLEAR drains the system).
    wire retire_primary=completion&&(match_primary||(unknown_completion&&primary_live&&!side_live));
    wire retire_side=completion&&(match_side||(unknown_completion&&side_live&&!primary_live));
    // One physical completion channel and distinct live tags permit one
    // metric update. Unknown dual-owner completions intentionally retire none.
    wire metric_retire=retire_primary||retire_side;
    wire [3:0] metric_op=retire_side?side_op:primary_op;
    wire [63:0] metric_cycles=retire_side?side_cycles:primary_cycles;
    // A single completion channel feeds one registered metric tuple per clock.
    // Ownership/fault/prefix retirement is immediate; metric addition follows
    // one edge later and can consume/refill this slot on consecutive clocks.
    reg metric_pending;
    reg [3:0] metric_op_q;
    reg [63:0] metric_cycles_q;
    wire [18:0] completion_pc=match_side?side_pc:primary_live?primary_pc:side_pc;
    wire [7:0] completion_status=unknown_completion?8'hb0:command_done_status;
    // Stop admission on the arrival edge, independently of PC arbitration.
    // Capture each same-edge candidate before choosing the earliest PC. CHECK
    // can then advance to ISSUE: its registered validation fault suppresses
    // ISSUE, including when another event already sent the machine to DRAIN.
    wire active=state!=IDLE&&state!=DONE;
    wire decode_check=state==CHECK;
    wire fetch_event=active&&!halted&&(fetch_failed||fetch_fault_now);
    wire completion_event=active&&completion&&completion_status!=0;
    reg decode_checked_q,fetch_fault_q,completion_fault_q;
    reg [18:0] decode_pc_q,fetch_pc_q,completion_pc_q;
    reg [7:0] decode_status_q,completion_status_q;
    // Capture every CHECK result; only the registered nonzero status denotes
    // a fault. Wide schema validation must not drive the PC/status register
    // enables. The check marker and its payload advance on the same edge.
    wire decode_fault_q=decode_checked_q&&decode_status_q!=0;
    wire fault_valid=decode_fault_q||fetch_fault_q||completion_fault_q;
    wire fault_stop=fault_valid||fetch_event||completion_event;
    // All PC comparisons use independently registered candidates; none takes
    // another comparator's selected PC as its input. Same-edge ties retain
    // the original order: completion, then decode, then fetch. A later event
    // at the same PC cannot replace a previously published failure.
    wire decode_wins=decode_fault_q&&(!fetch_fault_q||decode_pc_q<=fetch_pc_q)&&
        (!completion_fault_q||decode_pc_q<completion_pc_q);
    wire fetch_wins=fetch_fault_q&&(!decode_fault_q||fetch_pc_q<decode_pc_q)&&
        (!completion_fault_q||fetch_pc_q<completion_pc_q);
    wire completion_wins=completion_fault_q&&(!decode_fault_q||completion_pc_q<=decode_pc_q)&&
        (!fetch_fault_q||completion_pc_q<=fetch_pc_q);
    wire no_prior_fault=failed_record==32'hffffffff;
    wire report_decode=decode_wins&&(no_prior_fault||decode_pc_q<failed_record);
    wire report_fetch=fetch_wins&&(no_prior_fault||fetch_pc_q<failed_record);
    wire report_completion=completion_wins&&(no_prior_fault||completion_pc_q<failed_record);
    wire report_fault=report_decode||report_fetch||report_completion;
    wire [31:0] fault_pc={13'd0,(({19{report_decode}}&decode_pc_q)|
        ({19{report_fetch}}&fetch_pc_q)|({19{report_completion}}&completion_pc_q))};
    wire [7:0] fault_status=({8{report_decode}}&decode_status_q)|
        ({8{report_fetch}}&8'hb2)|({8{report_completion}}&completion_status_q);
    wire [18:0] group_prefix=!group_good[0]?group_base:
        !group_good[1]?group_base+19'd1:
        (group_end==group_base+19'd1||!group_good[2])?group_base+19'd2:group_base+19'd3;
    integer i;
    always @(posedge clk)begin
        if(!rst_n||clear)begin
            state<=IDLE;address_q<=0;count_q<=0;position_q<=0;tokens_q<=0;ids_q<=0;
            record<=0;write_slot<=0;read_slot<=0;beat<=0;occupancy<=0;fetched<=0;
            fetch_failed<=0;fetch_failed_pc<=0;patch_error<=0;done_status<=0;
            completed_records<=0;failed_record<=32'hffffffff;cycles<=0;command_cycles<=0;
            next_pc<=0;record_pc<=0;halted<=0;record_followers<=0;
            decode_checked_q<=0;fetch_fault_q<=0;completion_fault_q<=0;metric_pending<=0;
            decode_pc_q<=0;fetch_pc_q<=0;completion_pc_q<=0;
            decode_status_q<=0;completion_status_q<=0;
            group_hold<=0;group_base<=0;group_end<=0;group_good<=0;
            primary_live<=0;side_live<=0;primary_tag<=0;side_tag<=0;primary_pc<=0;side_pc<=0;
            primary_op<=0;side_op<=0;primary_cycles<=0;side_cycles<=0;
            for(i=0;i<13;i=i+1)begin counts[i]<=0;active_cycles[i]<=0;end
        end else begin
            metric_pending<=metric_retire;
            if(metric_retire)begin metric_op_q<=metric_op;metric_cycles_q<=metric_cycles;end
            decode_checked_q<=decode_check;fetch_fault_q<=fetch_event;completion_fault_q<=completion_event;
            if(decode_check)begin decode_pc_q<=record_pc;decode_status_q<=patch_error!=0?patch_error:record_status;end
            if(fetch_event)fetch_pc_q<=fetch_failed?fetch_failed_pc:fetched;
            if(completion_event)begin completion_pc_q<=completion_pc;completion_status_q<=completion_status;end
            if(report_fault&&active)begin failed_record<=fault_pc;done_status<=fault_status;end
            if(state!=IDLE&&state!=DONE)cycles<=cycles+1'b1;
            if(state==PATCH||state==CHECK||state==ISSUE)command_cycles<=command_cycles+1'b1;
            if(primary_live)primary_cycles<=primary_cycles+1'b1;
            if(side_live)side_cycles<=side_cycles+1'b1;
            if(fetch_fault_now&&!fetch_failed)begin fetch_failed<=1;fetch_failed_pc<=fetched;end
            if(accept_beat&&!read_error)begin
                beat<=beat+1'b1;
                if(beat==7)begin write_slot<=!write_slot;fetched<=fetched+1'b1;end
            end
            case({push,pop})
                2'b10:occupancy<=occupancy+1'b1;
                2'b01:occupancy<=occupancy-1'b1;
                default:;
            endcase
            if(group_hold)begin
                completed_records<=group_prefix<failed_record?group_prefix:failed_record;
            end
            if(metric_pending)begin
                counts[metric_op_q]<=counts[metric_op_q]+1'b1;
                active_cycles[metric_op_q]<=active_cycles[metric_op_q]+metric_cycles_q+1'b1;
            end
            if(retire_primary)begin
                primary_live<=0;
                if(completion_status==0)begin
                    if(group_hold)group_good[0]<=1;
                    else completed_records<=primary_pc+1'b1;
                end
            end
            if(retire_side)begin
                side_live<=0;
                if(completion_status==0)group_good[side_pc-group_base]<=1;
            end
            // Failure reporting follows program order, not completion order.
            // Accepted children keep their ownership throughout this drain.
            if(fault_stop&&active)begin
                halted<=1;state<=DRAIN;
            end else case(state)
                IDLE:if(start_valid&&start_ready)begin
                    address_q<=start_address;count_q<=start_count[18:0];position_q<=start_position[8:0];tokens_q<=start_tokens[3:0];ids_q<=start_ids;
                    write_slot<=0;read_slot<=0;beat<=0;occupancy<=0;fetched<=0;fetch_failed<=0;fetch_failed_pc<=0;
                    done_status<=0;completed_records<=0;failed_record<=32'hffffffff;cycles<=0;
                    next_pc<=0;record_pc<=0;halted<=0;record_followers<=0;group_hold<=0;group_good<=0;
                    primary_live<=0;side_live<=0;
                    for(i=0;i<13;i=i+1)begin counts[i]<=0;active_cycles[i]<=0;end
                    if(start_ok)state<=START;
                    else begin done_status<=8'hb1;failed_record<=0;state<=DONE;end
                end
                START:if(reader_ready)state<=WAIT_RECORD;
                WAIT_RECORD:if(pop)begin record<=fifo[read_slot];record_pc<=next_pc;read_slot<=!read_slot;command_cycles<=0;state<=PATCH;end
                PATCH:begin
                    patch_error<=0;record[26*32+:32]<=0;record[27*32+:32]<=0;
                    record_followers<=record[27*32+:2];
                    case(patch)
                        0:;
                        1:if(op==10&&record[2*32+:8]=={4'd0,tokens_q})record[10*32+:256]<=ids_q;else patch_error<=8'hb3;
                        2:if(op==9)record[11*32+:32]<={23'd0,position_q};else patch_error<=8'hb3;
                        3:if(op==11)record[10*32+:32]<={23'd0,position_q};else patch_error<=8'hb3;
                        4,5:if(((patch==4&&op==4)||(patch==5&&op==5))&&
                            !patched_address_bad)
                            record[18*32+:64]<=patched_address;else patch_error<=8'hb3;
                        default:patch_error<=8'hb3;
                    endcase
                    if(group_hold)begin
                        if(record[27*32+:32]!=0||(op!=4&&op!=5)||record[32+:32]==primary_tag)patch_error<=8'hb3;
                    end else if(record[27*32+:32]!=0)begin
                        if(op!=7||record[27*32+:32]>2||{14'd0,record_pc}+{1'b0,record[27*32+:32]}>= {14'd0,count_q})patch_error<=8'hb3;
                    end
                    state<=CHECK;
                end
                CHECK:state<=ISSUE;
                ISSUE:if(record_valid&&record_ready)begin
                    next_pc<=record_pc+1'b1;
                    if(group_hold)begin
                        side_live<=1;side_tag<=record[32+:32];side_pc<=record_pc;side_op<=op[3:0];side_cycles<=command_cycles+1'b1;
                    end else begin
                        primary_live<=1;primary_tag<=record[32+:32];primary_pc<=record_pc;primary_op<=op[3:0];primary_cycles<=command_cycles+1'b1;
                        if(record_followers!=0)begin group_hold<=1;group_base<=record_pc;group_end<=record_pc+{17'd0,record_followers};group_good<=0;end
                    end
                    state<=RUN;
                end
                RUN:begin
                    if(group_hold)begin
                        if(next_pc<=group_end&&!side_live)state<=WAIT_RECORD;
                        else if(next_pc>group_end&&!primary_live&&!side_live)begin
                            group_hold<=0;
                            if(next_pc==count_q)state<=DRAIN;else state<=WAIT_RECORD;
                        end
                    end else if(!primary_live)begin
                        if(next_pc==count_q)state<=DRAIN;else state<=WAIT_RECORD;
                    end
                end
                // A queued tuple commits on this edge. With no new retirement
                // the slot is empty when DONE becomes observable; no extra
                // drain clock is needed. CLEAR discards pending work above.
                DRAIN:if(!reader_busy&&!reader_done&&!primary_live&&!side_live&&!metric_retire)begin group_hold<=0;state<=DONE;end
                DONE:if(done_ready)state<=IDLE;
                default:state<=IDLE;
            endcase
        end
    end
endmodule
`default_nettype wire
