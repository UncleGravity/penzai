`timescale 1ns/1ps
`default_nettype none

module bonsai2_scratch_tb #(parameter EXTENDED_Q8=0,parameter STAGED_ADMISSION=1);
    localparam integer Q8_BLOCKS=EXTENDED_Q8?256:64;
    reg clk=0;
    always #5 clk=~clk;
    reg rst_n=0, clear=0;
    reg req_valid=0, rsp_ready=0;
    wire req_ready, rsp_valid;
    reg [63:0] req_control=0;
    reg [271:0] req_data=0;
    wire [31:0] rsp_tag;
    wire [7:0] rsp_status;
    wire [271:0] rsp_data;
    integer cycles=0;
    reg random_stalls=1, hold_wr=0, hold_rq=0, hold_rs=0;
    wire gate_wr=!hold_wr && (!random_stalls || cycles%7 >= 2);
    wire gate_rq=!hold_rq && (!random_stalls || cycles%11 >= 3);
    wire gate_rs=!hold_rs && (!random_stalls || cycles%13 >= 4);
    integer native_writes=0,native_reads=0,commands=0,trace_commands=0;
    integer write_stalls=0,read_stalls=0,native_response_stalls=0,response_stalls=0;
    integer canceled=0,setup_cancels=0,check_cycles=0;
    reg active=0;
    reg [63:0] active_control;
    reg [271:0] active_payload;
    reg previous_stall=0;
    reg [311:0] previous_response;
    integer active_accesses=0;
    wire r_wr_valid;
    wire r_wr_ready;
    wire r_wr_wave;
    wire [11:0] r_wr_addr;
    wire [3:0] r_wr_lane_mask;
    wire [127:0] r_wr_data;
    wire r_rd_req_valid;
    wire r_rd_req_ready;
    wire r_rd_req_wave;
    wire [11:0] r_rd_req_addr;
    wire r_rd_rsp_valid;
    wire r_rd_rsp_ready;
    wire [127:0] r_rd_rsp_data;
    wire r_arena_wr_ready,r_arena_rq_ready,r_arena_rs_valid;
    assign r_wr_ready=r_arena_wr_ready && gate_wr;
    assign r_rd_req_ready=r_arena_rq_ready && gate_rq;
    assign r_rd_rsp_valid=r_arena_rs_valid && gate_rs;
    wire query_wr_valid;
    wire query_wr_ready;
    wire query_wr_wave;
    wire [11:0] query_wr_addr;
    wire [3:0] query_wr_lane_mask;
    wire [127:0] query_wr_data;
    wire query_rd_req_valid;
    wire query_rd_req_ready;
    wire query_rd_req_wave;
    wire [11:0] query_rd_req_addr;
    wire query_rd_rsp_valid;
    wire query_rd_rsp_ready;
    wire [127:0] query_rd_rsp_data;
    wire query_arena_wr_ready,query_arena_rq_ready,query_arena_rs_valid;
    assign query_wr_ready=query_arena_wr_ready && gate_wr;
    assign query_rd_req_ready=query_arena_rq_ready && gate_rq;
    assign query_rd_rsp_valid=query_arena_rs_valid && gate_rs;
    wire q8_wr_valid;
    wire q8_wr_ready;
    wire q8_wr_wave;
    wire [8:0] q8_wr_addr;
    wire [3:0] q8_wr_lane_mask;
    wire [1087:0] q8_wr_data;
    wire q8_rd_req_valid;
    wire q8_rd_req_ready;
    wire q8_rd_req_wave;
    wire [8:0] q8_rd_req_addr;
    wire q8_rd_rsp_valid;
    wire q8_rd_rsp_ready;
    wire [1087:0] q8_rd_rsp_data;
    wire q8_arena_wr_ready,q8_arena_rq_ready,q8_arena_rs_valid;
    assign q8_wr_ready=q8_arena_wr_ready && gate_wr;
    assign q8_rd_req_ready=q8_arena_rq_ready && gate_rq;
    assign q8_rd_rsp_valid=q8_arena_rs_valid && gate_rs;
    bonsai2_scratch_adapter #(.EXTENDED_Q8(EXTENDED_Q8)) dut (
        .clk(clk),.rst_n(rst_n),.clear(clear),
        .req_valid(req_valid),.req_ready(req_ready),.req_control(req_control),.req_data(req_data),
        .rsp_valid(rsp_valid),.rsp_ready(rsp_ready),.rsp_tag(rsp_tag),.rsp_status(rsp_status),.rsp_data(rsp_data),
        .r_wr_valid(r_wr_valid),
        .r_wr_ready(r_wr_ready),
        .r_wr_wave(r_wr_wave),
        .r_wr_addr(r_wr_addr),
        .r_wr_lane_mask(r_wr_lane_mask),
        .r_wr_data(r_wr_data),
        .r_rd_req_valid(r_rd_req_valid),
        .r_rd_req_ready(r_rd_req_ready),
        .r_rd_req_wave(r_rd_req_wave),
        .r_rd_req_addr(r_rd_req_addr),
        .r_rd_rsp_valid(r_rd_rsp_valid),
        .r_rd_rsp_ready(r_rd_rsp_ready),
        .r_rd_rsp_data(r_rd_rsp_data),
        .query_wr_valid(query_wr_valid),
        .query_wr_ready(query_wr_ready),
        .query_wr_wave(query_wr_wave),
        .query_wr_addr(query_wr_addr),
        .query_wr_lane_mask(query_wr_lane_mask),
        .query_wr_data(query_wr_data),
        .query_rd_req_valid(query_rd_req_valid),
        .query_rd_req_ready(query_rd_req_ready),
        .query_rd_req_wave(query_rd_req_wave),
        .query_rd_req_addr(query_rd_req_addr),
        .query_rd_rsp_valid(query_rd_rsp_valid),
        .query_rd_rsp_ready(query_rd_rsp_ready),
        .query_rd_rsp_data(query_rd_rsp_data),
        .q8_wr_valid(q8_wr_valid),
        .q8_wr_ready(q8_wr_ready),
        .q8_wr_wave(q8_wr_wave),
        .q8_wr_addr(q8_wr_addr),
        .q8_wr_lane_mask(q8_wr_lane_mask),
        .q8_wr_data(q8_wr_data),
        .q8_rd_req_valid(q8_rd_req_valid),
        .q8_rd_req_ready(q8_rd_req_ready),
        .q8_rd_req_wave(q8_rd_req_wave),
        .q8_rd_req_addr(q8_rd_req_addr),
        .q8_rd_rsp_valid(q8_rd_rsp_valid),
        .q8_rd_rsp_ready(q8_rd_rsp_ready),
        .q8_rd_rsp_data(q8_rd_rsp_data)
    );
    resident_arenas arena (
        .clk(clk),
        .rst_n(rst_n),
        .clear(clear),
        .r_wr_valid(r_wr_valid && gate_wr),
        .r_wr_ready(r_arena_wr_ready),
        .r_wr_wave(r_wr_wave),
        .r_wr_addr(r_wr_addr),
        .r_wr_lane_mask(r_wr_lane_mask),
        .r_wr_data(r_wr_data),
        .r_rd_req_valid(r_rd_req_valid && gate_rq),
        .r_rd_req_ready(r_arena_rq_ready),
        .r_rd_req_wave(r_rd_req_wave),
        .r_rd_req_addr(r_rd_req_addr),
        .r_rd_rsp_valid(r_arena_rs_valid),
        .r_rd_rsp_ready(r_rd_rsp_ready && gate_rs),
        .r_rd_rsp_data(r_rd_rsp_data),
        .query_wr_valid(query_wr_valid && gate_wr),
        .query_wr_ready(query_arena_wr_ready),
        .query_wr_wave(query_wr_wave),
        .query_wr_addr(query_wr_addr),
        .query_wr_lane_mask(query_wr_lane_mask),
        .query_wr_data(query_wr_data),
        .query_rd_req_valid(query_rd_req_valid && gate_rq),
        .query_rd_req_ready(query_arena_rq_ready),
        .query_rd_req_wave(query_rd_req_wave),
        .query_rd_req_addr(query_rd_req_addr),
        .query_rd_rsp_valid(query_arena_rs_valid),
        .query_rd_rsp_ready(query_rd_rsp_ready && gate_rs),
        .query_rd_rsp_data(query_rd_rsp_data),
        .q8_wr_valid(q8_wr_valid && gate_wr),
        .q8_wr_ready(q8_arena_wr_ready),
        .q8_wr_wave(q8_wr_wave),
        .q8_wr_addr(q8_wr_addr),
        .q8_wr_lane_mask(q8_wr_lane_mask),
        .q8_wr_data(q8_wr_data),
        .q8_rd_req_valid(q8_rd_req_valid && gate_rq),
        .q8_rd_req_ready(q8_arena_rq_ready),
        .q8_rd_req_wave(q8_rd_req_wave),
        .q8_rd_req_addr(q8_rd_req_addr),
        .q8_rd_rsp_valid(q8_arena_rs_valid),
        .q8_rd_rsp_ready(q8_rd_rsp_ready && gate_rs),
        .q8_rd_rsp_data(q8_rd_rsp_data),
        .newkv_wr_valid(1'b0),.newkv_wr_ready(),.newkv_wr_wave(1'b0),.newkv_wr_addr(11'b0),
        .newkv_wr_lane_mask(4'b0),.newkv_wr_data(64'b0),
        .newkv_rd_req_valid(1'b0),.newkv_rd_req_ready(),.newkv_rd_req_wave(1'b0),.newkv_rd_req_addr(11'b0),
        .newkv_rd_rsp_valid(),.newkv_rd_rsp_ready(1'b1),.newkv_rd_rsp_data()
    );

    function automatic [63:0] control(input integer region,input bit write_command,
        input integer offset,input integer token,input integer block_id,input integer tag);
        control=(64'(region)<<58)|(64'(write_command)<<60)|(64'(offset)<<32)|
            (64'(token)<<55)|(64'(block_id%64)<<49)|64'(tag)|
            (EXTENDED_Q8?(64'(block_id/64)<<61):64'd0);
    endfunction
    function automatic [271:0] pattern(input integer seed,input bit raw);
        reg [271:0] p;
        for(integer b=0;b<34;b=b+1) p[b*8 +:8]=8'((seed*37)^(b*91)^(seed>>(b%13)));
        if(raw) p[271:128]=0;
        pattern=p;
    endfunction
    function automatic [7:0] expected_status(input [63:0] c,input [271:0] p);
        if(c[63] || ((!EXTENDED_Q8 || !c[59]) && (|c[62:61])) || (!c[60] && (|p)) ||
           (!c[59] && ((|c[57:49]) || (|p[271:128]))) ||
           (c[59] && (|c[48:32]))) expected_status=3;
        else if(!c[59] && (|c[35:32])) expected_status=1;
        else if(!c[59] && ((c[58] && c[48:32]>=65536) || (!c[58] && c[48:32]>=98304))) expected_status=2;
        else expected_status=0;
    endfunction

    // Independent request-to-native mapping checks. Round trips alone would
    // not detect an incorrect but bijective row/wave/lane permutation.
    task automatic check_access(input integer selected,input bit writing,
        input bit wave,input integer row,input [3:0] mask,input [1087:0] payload);
        integer expected_row,expected_lane;
        reg expected_wave;
        reg [1087:0] expected_payload;
        if(!active || expected_status(active_control,active_payload)!=0)
            $fatal(1,"native access without a valid command");
        if(selected!=int'(active_control[59:58]) || writing!=active_control[60])
            $fatal(1,"wrong native arena or direction");
        if(selected<2) begin
            expected_row=int'(active_control[48:32])/32;
            expected_wave=((int'(active_control[48:32])/16)%2)!=0;
            if(writing && (mask!=15 || payload[127:0]!==active_payload[127:0]))
                $fatal(1,"raw lane/data mismatch");
        end else begin
            expected_row=int'(active_control[54:49])+(EXTENDED_Q8?64*int'(active_control[62:61]):0)+(selected==3?Q8_BLOCKS:0);
            expected_lane=int'(active_control[57:55])%4;
            expected_wave=int'(active_control[57:55])>=4;
            expected_payload=1088'(active_payload)<<(expected_lane*272);
            if(writing && (mask!=(4'b1<<expected_lane) || payload!==expected_payload))
                $fatal(1,"Q8 whole-record lane/data mismatch");
        end
        if(row!=expected_row || wave!=expected_wave) $fatal(1,"native address mapping mismatch");
        active_accesses=active_accesses+1;
        if(writing) native_writes=native_writes+1; else native_reads=native_reads+1;
    endtask

    always @(posedge clk) begin
        cycles=cycles+1;
        if(!rst_n || clear) begin
            active=0;
            previous_stall=0;
        end else begin
            if(STAGED_ADMISSION && dut.state==6) begin
                if(req_ready || rsp_valid || r_wr_valid || query_wr_valid || q8_wr_valid ||
                   r_rd_req_valid || query_rd_req_valid || q8_rd_req_valid ||
                   r_rd_rsp_ready || query_rd_rsp_ready || q8_rd_rsp_ready)
                    $fatal(1,"CHECK exposed native access or response");
                check_cycles=check_cycles+1;
            end
            if(previous_stall && (!rsp_valid || {rsp_tag,rsp_status,rsp_data}!==previous_response))
                $fatal(1,"response changed under backpressure");
            previous_stall=rsp_valid && !rsp_ready;
            previous_response={rsp_tag,rsp_status,rsp_data};
            if(req_valid && req_ready) begin
                if(active) $fatal(1,"accepted a second outstanding request");
                active=1;
                active_accesses=0;
                active_control=req_control;
                active_payload=req_data;
            end
            if(active && req_ready && !(req_valid && req_ready)) $fatal(1,"ready while outstanding");
            if(r_wr_valid && r_wr_ready)
                check_access(1,1,r_wr_wave,int'(r_wr_addr),r_wr_lane_mask,1088'(r_wr_data));
            if(r_rd_req_valid && r_rd_req_ready)
                check_access(1,0,r_rd_req_wave,int'(r_rd_req_addr),0,0);
            if(r_wr_valid && !r_wr_ready) write_stalls=write_stalls+1;
            if(r_rd_req_valid && !r_rd_req_ready) read_stalls=read_stalls+1;
            if(r_arena_rs_valid && !(r_rd_rsp_ready && gate_rs)) native_response_stalls=native_response_stalls+1;
            if(query_wr_valid && query_wr_ready)
                check_access(0,1,query_wr_wave,int'(query_wr_addr),query_wr_lane_mask,1088'(query_wr_data));
            if(query_rd_req_valid && query_rd_req_ready)
                check_access(0,0,query_rd_req_wave,int'(query_rd_req_addr),0,0);
            if(query_wr_valid && !query_wr_ready) write_stalls=write_stalls+1;
            if(query_rd_req_valid && !query_rd_req_ready) read_stalls=read_stalls+1;
            if(query_arena_rs_valid && !(query_rd_rsp_ready && gate_rs)) native_response_stalls=native_response_stalls+1;
            if(q8_wr_valid && q8_wr_ready)
                check_access(int'(active_control[59:58]),1,q8_wr_wave,int'(q8_wr_addr),q8_wr_lane_mask,1088'(q8_wr_data));
            if(q8_rd_req_valid && q8_rd_req_ready)
                check_access(int'(active_control[59:58]),0,q8_rd_req_wave,int'(q8_rd_req_addr),0,0);
            if(q8_wr_valid && !q8_wr_ready) write_stalls=write_stalls+1;
            if(q8_rd_req_valid && !q8_rd_req_ready) read_stalls=read_stalls+1;
            if(q8_arena_rs_valid && !(q8_rd_rsp_ready && gate_rs)) native_response_stalls=native_response_stalls+1;
            if(rsp_valid && !rsp_ready) response_stalls=response_stalls+1;
            if(rsp_valid && rsp_ready) begin
                if(!active || rsp_tag!==active_control[31:0] ||
                   rsp_status!==expected_status(active_control,active_payload))
                    $fatal(1,"response command/status mismatch");
                if(active_accesses!=(rsp_status==0?1:0)) $fatal(1,"wrong native access count");
                active=0;
                commands=commands+1;
            end
        end
    end

    task automatic transact(input [63:0] c,input [271:0] p,input [7:0] status,input [271:0] data);
        integer timeout,stall;
        @(negedge clk);
        req_valid=1; req_control=c; req_data=p; rsp_ready=0;
        timeout=0;
        while(!req_ready) begin
            @(negedge clk); timeout=timeout+1;
            if(timeout>100) $fatal(1,"request timeout");
        end
        @(negedge clk);
        req_valid=0; req_control=~c; req_data=~p;
        timeout=0;
        while(!rsp_valid) begin
            @(negedge clk); timeout=timeout+1;
            if(timeout>100) $fatal(1,"response timeout");
        end
        // Offer changing next-command data while busy; no acceptance is legal.
        req_valid=1;
        stall=random_stalls ? int'(c[2:0]) : 0;
        repeat(stall) begin
            if(req_ready || !rsp_valid || rsp_tag!==c[31:0] || rsp_status!==status || rsp_data!==data)
                $fatal(1,"held response mismatch command=%h status=%h expected=%h data=%h expected_data=%h",c,rsp_status,status,rsp_data,data);
            @(negedge clk);
        end
        req_valid=0;
        if(rsp_tag!==c[31:0] || rsp_status!==status || rsp_data!==data)
            $fatal(1,"response mismatch command=%h status=%h expected=%h data=%h expected_data=%h",c,rsp_status,status,rsp_data,data);
        rsp_ready=1;
        @(negedge clk);
        rsp_ready=0;
    endtask

    // Initialization is a testbench-only physical canary. No reset/clear is
    // allowed to erase unused banks or neighboring words/lanes.
    genvar lane;
    generate for(lane=0;lane<4;lane=lane+1) begin: canaries
        initial begin
            for(integer j=0;j<4096;j=j+1) begin
                arena.g_lane[lane].u_r.mem[j]=64'h91ec008012340000 ^ 64'(j) ^ (64'(lane)<<40);
                arena.g_lane[lane].u_query.mem[j]=64'h0cc1008067890000 ^ 64'(j) ^ (64'(lane)<<40);
                arena.g_lane[lane].u_newkv.mem[j]=16'hac00 ^ 16'(j) ^ 16'(lane);
            end
            for(integer j=0;j<1024;j=j+1)
                arena.g_lane[lane].u_q8.mem[j]=pattern(j+lane*1024,0);
        end
        task automatic check_unused;
            for(integer j=2048;j<4096;j=j+1)
                if(arena.g_lane[lane].u_r.mem[j] !== (64'h91ec008012340000 ^ 64'(j) ^ (64'(lane)<<40)))
                    $fatal(1,"R unused bank canary");
            for(integer j=3072;j<4096;j=j+1)
                if(arena.g_lane[lane].u_query.mem[j] !== (64'h0cc1008067890000 ^ 64'(j) ^ (64'(lane)<<40)))
                    $fatal(1,"Query unused bank canary");
            for(integer j=0;j<4096;j=j+1)
                if(arena.g_lane[lane].u_newkv.mem[j] !== (16'hac00 ^ 16'(j) ^ 16'(lane)))
                    $fatal(1,"NewKV canary");
            for(integer wave=0;wave<2;wave=wave+1)
                for(integer j=2*Q8_BLOCKS;j<512;j=j+1)
                    if(arena.g_lane[lane].u_q8.mem[wave*512+j] !== pattern(wave*512+j+lane*1024,0))
                        $fatal(1,"Q8 unused block canary");
        endtask
    end endgenerate

    task automatic cancel_cycle(input bit reset_cycle);
        @(negedge clk);
        if(reset_cycle) rst_n=0; else clear=1;
        #1;
        if(req_ready || rsp_valid || r_wr_valid || query_wr_valid || q8_wr_valid ||
           r_rd_req_valid || query_rd_req_valid || q8_rd_req_valid)
            $fatal(1,"interface not gated during cancellation");
        @(negedge clk);
        clear=0; rst_n=1; req_valid=0; rsp_ready=0;
        hold_wr=0; hold_rq=0; hold_rs=0;
        repeat(8) begin
            @(negedge clk);
            if(rsp_valid) $fatal(1,"phantom response after cancellation");
        end
        if(!req_ready) $fatal(1,"not recovered after cancellation");
        canceled=canceled+1;
    endtask

    task automatic issue_only(input [63:0] c,input [271:0] p);
        @(negedge clk);
        if(!req_ready) $fatal(1,"issue_only not idle");
        req_valid=1; req_control=c; req_data=p; rsp_ready=0;
        @(negedge clk); req_valid=0;
    endtask

    task automatic cancellation_tests;
        integer before_access,timeout,test_token,test_block;
        // Every region: stall before native write/read acceptance, then cancel.
        for(integer region=0;region<4;region=region+1) begin
            test_token=EXTENDED_Q8 && region>=2?7:0;
            test_block=EXTENDED_Q8 && region>=2?255:0;
            transact(control(region,1,0,test_token,test_block,100+region),pattern(1000+region,region<2),0,0);
            for(integer reset_case=0;reset_case<2;reset_case=reset_case+1) begin
                before_access=native_writes;
                hold_wr=1;
                issue_only(control(region,1,0,test_token,test_block,200+region),pattern(2000+region,region<2));
                repeat(3) @(negedge clk);
                cancel_cycle(reset_case!=0);
                if(native_writes!=before_access) $fatal(1,"canceled unaccepted write reached RAM");
                transact(control(region,0,0,test_token,test_block,300+region),0,0,pattern(1000+region,region<2));
                hold_rq=1;
                issue_only(control(region,0,0,test_token,test_block,400+region),0);
                repeat(3) @(negedge clk);
                cancel_cycle(reset_case!=0);
                hold_rs=1;
                issue_only(control(region,0,0,test_token,test_block,500+region),0);
                repeat(8) @(negedge clk);
                cancel_cycle(reset_case!=0);
                issue_only(control(region,0,0,test_token,test_block,600+region),0);
                timeout=0;
                while(!rsp_valid) begin
                    @(negedge clk); timeout=timeout+1;
                    if(timeout>100) $fatal(1,"cancel response timeout");
                end
                cancel_cycle(reset_case!=0);
                transact(control(region,0,0,test_token,test_block,700+region),0,0,pattern(1000+region,region<2));
            end
        end
        // Cancel after native write acceptance. Its registered intent commits
        // even on the clear/reset edge; cancellation is not memory rollback.
        random_stalls=0;
        for(integer reset_case=0;reset_case<2;reset_case=reset_case+1) begin
            before_access=native_writes;
            issue_only(control(0,1,16,0,0,800),pattern(3000+reset_case,1));
            timeout=0;
            while(native_writes==before_access) begin
                @(negedge clk); timeout=timeout+1;
                if(timeout>100) $fatal(1,"cancel native-write timeout");
            end
            // Already at the negedge after acceptance: assert cancellation now.
            if(reset_case!=0) rst_n=0; else clear=1;
            @(negedge clk); rst_n=1; clear=0;
            repeat(5) begin @(negedge clk); if(rsp_valid) $fatal(1,"accepted write phantom completion"); end
            canceled=canceled+1;
            transact(control(0,0,16,0,0,801),0,0,pattern(3000+reset_case,1));
        end
        random_stalls=1;
    endtask

    task automatic setup_cancellation_tests;
        integer before_access,test_token,test_block;
        reg [63:0] c;
        reg [271:0] p;
        random_stalls=0;
        for(integer region=0;region<4;region=region+1) begin
            test_token=region<2?0:7;
            test_block=region<2?0:Q8_BLOCKS-1;
            transact(control(region,1,0,test_token,test_block,900),pattern(5000+region,region<2),0,0);
            for(integer reset_case=0;reset_case<2;reset_case=reset_case+1)
            for(integer writing=0;writing<2;writing=writing+1)
            for(integer invalid=0;invalid<2;invalid=invalid+1) begin
                c=control(region,writing!=0,0,test_token,test_block,901)|(invalid?64'b1<<63:64'd0);
                p=writing!=0?pattern(6000+region,region<2):272'd0;
                before_access=native_writes+native_reads;
                issue_only(c,p);
                if(dut.state!=6) $fatal(1,"missing captured CHECK stage");
                // issue_only returns at the first negedge after admission;
                // cancel now, before CHECK gets its validation edge.
                req_control=~c;req_data=~p;
                if(reset_case!=0)rst_n=0;else clear=1;
                #1;
                if(req_ready || rsp_valid || r_wr_valid || query_wr_valid || q8_wr_valid ||
                   r_rd_req_valid || query_rd_req_valid || q8_rd_req_valid)
                    $fatal(1,"CHECK cancellation was not immediate");
                @(negedge clk);rst_n=1;clear=0;req_valid=0;rsp_ready=0;
                repeat(5)begin @(negedge clk);if(rsp_valid)$fatal(1,"CHECK cancellation published stale completion");end
                if(!req_ready || native_writes+native_reads!=before_access)$fatal(1,"CHECK cancellation reached native memory");
                canceled=canceled+1;setup_cancels=setup_cancels+1;
                transact(control(region,0,0,test_token,test_block,902),0,0,pattern(5000+region,region<2));
            end
        end
        random_stalls=1;
    endtask

    task automatic latency_profile;
        integer start_cycle;
        random_stalls=0;
        for(integer region=0;region<4;region=region+1)begin
            start_cycle=cycles;
            transact(control(region,1,0,0,0,950),pattern(7000+region,region<2),0,0);
            $display("PROFILE region=%0d write=1 status=0 cycles=%0d",region,cycles-start_cycle);
            start_cycle=cycles;
            transact(control(region,0,0,0,0,951),0,0,pattern(7000+region,region<2));
            $display("PROFILE region=%0d write=0 status=0 cycles=%0d",region,cycles-start_cycle);
        end
        start_cycle=cycles;transact(control(0,0,0,0,0,952),272'd1,3,0);
        $display("PROFILE region=0 write=0 status=3 cycles=%0d",cycles-start_cycle);
        start_cycle=cycles;transact(control(0,0,1,0,0,953),0,1,0);
        $display("PROFILE region=0 write=0 status=1 cycles=%0d",cycles-start_cycle);
        start_cycle=cycles;transact(control(0,0,98304,0,0,954),0,2,0);
        $display("PROFILE region=0 write=0 status=2 cycles=%0d",cycles-start_cycle);
        random_stalls=1;
    endtask

    integer fd,fields;
    string trace_path;
    reg [63:0] tc;
    reg [271:0] tp,td;
    reg [7:0] ts;
    initial begin
        repeat(4) @(negedge clk);
        rst_n=1;
        latency_profile();
        // Exhaustive valid raw beats, all four lane words and both waves.
        for(integer region=0;region<2;region=region+1) begin
            for(integer beat=0;beat<(region==0?6144:4096);beat=beat+1)
                transact(control(region,1,beat*16,0,0,beat),pattern(beat+region*7000,1),0,0);
            for(integer beat=0;beat<(region==0?6144:4096);beat=beat+1)
                transact(control(region,0,beat*16,0,0,beat),0,0,pattern(beat+region*7000,1));
        end
        // Whole-record Q8 writes must preserve all unselected native lanes.
        for(integer region=2;region<4;region=region+1)
            for(integer token_id=0;token_id<8;token_id=token_id+1)
                for(integer block_id=0;block_id<Q8_BLOCKS;block_id=block_id+1)
                    transact(control(region,1,0,token_id,block_id,token_id*Q8_BLOCKS+block_id),pattern(region*10000+token_id*Q8_BLOCKS+block_id,0),0,0);
        for(integer region=2;region<4;region=region+1)
            for(integer token_id=0;token_id<8;token_id=token_id+1)
                for(integer block_id=0;block_id<Q8_BLOCKS;block_id=block_id+1)
                    transact(control(region,0,0,token_id,block_id,token_id*Q8_BLOCKS+block_id),0,0,pattern(region*10000+token_id*Q8_BLOCKS+block_id,0));
        // All R/Query bytes must survive writes to the other raw arena and
        // both Q8 views, including the physical row/wave/lane boundaries.
        for(integer region=0;region<2;region=region+1)
            for(integer beat=0;beat<(region==0?6144:4096);beat=beat+1)
                transact(control(region,0,beat*16,0,0,beat),0,0,pattern(beat+region*7000,1));
        // Priority: malformed operands, then alignment, then range.
        for(integer region=0;region<4;region=region+1) begin
            transact(control(region,0,0,0,0,1),272'b1,3,0);
            transact(control(region,1,0,0,0,2)|(64'b1<<63),0,3,0);
            if(region<2) begin
                transact(control(region,1,0,0,0,3),272'b1<<128,3,0);
                transact(control(region,0,0,1,0,4),0,3,0);
                transact(control(region,0,0,0,1,5),0,3,0);
                transact(control(region,0,1,0,0,6),0,1,0);
                transact(control(region,0,region==0?98304:65536,0,0,7),0,2,0);
                transact(control(region,0,131071,0,0,8),0,1,0);
                transact(control(region,0,131071,1,0,9),0,3,0);
            end else transact(control(region,0,16,0,0,10),0,3,0);
        end
        // The high block bits are never allowed on raw requests, and remain
        // reserved on Q8 in legacy mode. Version2 exercises every value above.
        for(integer region=0;region<4;region=region+1)
            if(region<2 || !EXTENDED_Q8)
                for(integer highbit=61;highbit<=62;highbit=highbit+1)
                    transact(control(region,1,0,0,0,90)|(64'b1<<highbit),0,3,0);
        cancellation_tests();
        if(STAGED_ADMISSION)setup_cancellation_tests();
        if($value$plusargs("trace=%s",trace_path)) begin
            fd=$fopen(trace_path,"r");
            if(fd==0) $fatal(1,"cannot open trace %s",trace_path);
            while(!$feof(fd)) begin
                fields=$fscanf(fd,"%h %h %h %h",tc,tp,ts,td);
                if(fields==4) begin
                    transact(tc,tp,ts,td);
                    trace_commands=trace_commands+1;
                end else if(fields!=-1) $fatal(1,"invalid trace line after %0d commands: %0d fields",trace_commands,fields);
            end
            $fclose(fd);
            if(trace_commands==0) $fatal(1,"empty trace");
        end
        canaries[0].check_unused(); canaries[1].check_unused();
        canaries[2].check_unused(); canaries[3].check_unused();
        if(write_stalls==0 || read_stalls==0 || native_response_stalls==0 || response_stalls==0)
            $fatal(1,"backpressure coverage missing");
        $display("PASS bonsai2_scratch commands=%0d trace_commands=%0d native_writes=%0d native_reads=%0d canceled=%0d setup_cancels=%0d check_cycles=%0d write_stalls=%0d read_stalls=%0d native_response_stalls=%0d response_stalls=%0d cycles=%0d",commands,trace_commands,native_writes,native_reads,canceled,setup_cancels,check_cycles,write_stalls,read_stalls,native_response_stalls,response_stalls,cycles);
        $finish;
    end
endmodule
`default_nettype wire
