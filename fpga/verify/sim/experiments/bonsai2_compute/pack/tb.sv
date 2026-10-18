`timescale 1ns/1ps
`default_nettype none
module bonsai2_pack_tb;
    reg clk=0;
    always #5 clk=~clk;
    reg rst_n=0,clear=0,cfg_valid=0,done_ready=0;
    wire cfg_ready,busy,done_valid;
    reg [31:0] cfg_tag=0;
    reg [1:0] cfg_src_region=0,cfg_q8_region=2;
    reg [16:0] cfg_src_offset=0;
    reg [2:0] cfg_first_token=0;
    reg [3:0] cfg_tokens=1;
    wire [15:0] cfg_columns=16'd2048;
    wire [7:0] cfg_first_block=8'd0;
    wire [31:0] done_tag;
    wire [7:0] done_status;
    wire mem_req_valid,mem_req_ready,mem_rsp_ready;
    wire [63:0] mem_req_control;
    wire [271:0] mem_req_data;
    reg mem_rsp_valid=0;
    reg [31:0] mem_rsp_tag=0;
    reg [7:0] mem_rsp_status=0;
    reg [271:0] mem_rsp_data=0;
    bonsai2_pack dut(.*);
    reg [127:0] query_mem[0:6143],residual_mem[0:4095];
    reg [127:0] query_expected[0:6143],residual_expected[0:4095];
    reg [271:0] q8_mem[0:1023],q8_expected[0:1023],records[0:511];
    reg [31:0] inputs[0:16383];
    integer cycles=0,requests=0,reads=0,writes=0,request_stalls=0;
    integer delay_left=0,error_request=0,error_kind=0,completed=0,canceled=0;
    integer source_region,source_offset,q8_region,first_token,tokens;
    integer record_index;
    reg pending=0,previous_req_stall=0,previous_done_stall=0;
    reg [31:0] expected_tag;
    reg [335:0] held_request;
    reg [39:0] held_done;
    assign mem_req_ready=rst_n && !clear && !pending && !mem_rsp_valid && cycles%7>=2;
    function automatic [127:0] sentinel(input integer region,input integer index);
        sentinel={32'h73e00100 ^ 32'(index),32'h8c222000 ^ 32'(region),32'hfc733000 ^ 32'(index),32'h12345678 ^ 32'(region+index)};
    endfunction
    function automatic [271:0] record_sentinel(input integer index);
        record_sentinel={sentinel(2,index),sentinel(3,index),16'hacbd};
    endfunction

    always @(posedge clk) begin
        cycles=cycles+1;
        if(cycles>3000000) $fatal(1,"global timeout");
        if(!rst_n || clear) begin
            pending=0; mem_rsp_valid<=0; delay_left=0;
            previous_req_stall=0; previous_done_stall=0;
        end else begin
            if(previous_req_stall && (!mem_req_valid || {mem_req_control,mem_req_data}!==held_request))
                $fatal(1,"scratch request changed under backpressure");
            previous_req_stall=mem_req_valid && !mem_req_ready;
            held_request={mem_req_control,mem_req_data};
            if(previous_done_stall && (!done_valid || {done_tag,done_status}!==held_done))
                $fatal(1,"done changed under backpressure");
            previous_done_stall=done_valid && !done_ready;
            held_done={done_tag,done_status};
            if(mem_req_valid && !mem_req_ready) request_stalls=request_stalls+1;
            if(mem_rsp_valid && mem_rsp_ready) mem_rsp_valid<=0;
            if(pending) begin
                if(delay_left==0) begin mem_rsp_valid<=1; pending=0; end
                else delay_left=delay_left-1;
            end
            if(mem_req_valid && mem_req_ready) begin
                requests=requests+1;
                if(mem_req_control[31:0]!==expected_tag || mem_req_control[63:61]!=0)
                    $fatal(1,"scratch tag/reserved mismatch");
                if(mem_req_control[60]) begin
                    if(int'(mem_req_control[59:58])!=q8_region || mem_req_control[48:32]!=0 ||
                        int'(mem_req_control[57:55])!=first_token+writes/64 ||
                        int'(mem_req_control[54:49])!=writes%64 || writes>=tokens*64)
                        $fatal(1,"Q8 write view/token/block mapping mismatch");
                    if(mem_req_data!==records[writes])
                        $fatal(1,"Q8 canonical record mismatch index=%0d got=%h expected=%h",writes,mem_req_data,records[writes]);
                    record_index=(q8_region-2)*512+(first_token+writes/64)*64+writes%64;
                    q8_mem[record_index]=mem_req_data;
                    writes=writes+1;
                    mem_rsp_data<=0;
                end else begin
                    if(int'(mem_req_control[59:58])!=source_region || mem_req_control[57:49]!=0 ||
                        int'(mem_req_control[48:32])!=source_offset+reads*16 || reads>=tokens*512 || mem_req_data!=0)
                        $fatal(1,"raw read token/stride mapping mismatch");
                    if(source_region==1) mem_rsp_data<={144'b0,residual_mem[mem_req_control[47:36]]};
                    else mem_rsp_data<={144'b0,query_mem[mem_req_control[48:36]]};
                    reads=reads+1;
                end
                mem_rsp_tag<=expected_tag; mem_rsp_status<=0;
                if(error_request==requests) begin
                    if(error_kind==0) mem_rsp_status<=2;
                    if(error_kind==1) mem_rsp_tag<=expected_tag^32'h100;
                    if(error_kind==2) mem_rsp_data<=272'b1<<144;
                end
                delay_left=cycles%5+1; pending=1;
            end
        end
    end

    task automatic prepare(input integer region,input integer view,input integer count,input integer first,input integer offset);
        for(integer i=0;i<6144;i=i+1) begin query_mem[i]=sentinel(0,i); query_expected[i]=sentinel(0,i); end
        for(integer i=0;i<4096;i=i+1) begin residual_mem[i]=sentinel(1,i); residual_expected[i]=sentinel(1,i); end
        for(integer i=0;i<1024;i=i+1) begin q8_mem[i]=record_sentinel(i); q8_expected[i]=record_sentinel(i); end
        cfg_src_region=2'(region); cfg_q8_region=2'(view); cfg_src_offset=17'(offset);
        cfg_tokens=4'(count); cfg_first_token=3'(first);
        for(integer i=0;i<count*2048;i=i+1) begin
            if(region==0) begin
                query_mem[offset/16+i/4][(i%4)*32 +:32]=inputs[i];
                query_expected[offset/16+i/4][(i%4)*32 +:32]=inputs[i];
            end else begin
                residual_mem[offset/16+i/4][(i%4)*32 +:32]=inputs[i];
                residual_expected[offset/16+i/4][(i%4)*32 +:32]=inputs[i];
            end
        end
        error_request=0; error_kind=0; requests=0; reads=0; writes=0;
    endtask
    task automatic launch;
        @(negedge clk);
        if(!cfg_ready || busy) $fatal(1,"not idle");
        cfg_tag=32'hac000000+32'(completed+canceled); expected_tag=cfg_tag;
        source_region=int'(cfg_src_region); q8_region=int'(cfg_q8_region); source_offset=int'(cfg_src_offset);
        first_token=int'(cfg_first_token); tokens=int'(cfg_tokens);
        cfg_valid=1;
        @(negedge clk); cfg_valid=0;
        cfg_src_offset=17'h1ffff; cfg_tokens=15; cfg_q8_region=0; cfg_tag=~cfg_tag;
    endtask
    task automatic finish(input [7:0] status);
        integer timeout,before_count;
        timeout=0;
        while(!done_valid) begin
            @(negedge clk); timeout=timeout+1;
            if(timeout>120000) $fatal(1,"pack timeout requests=%0d state=%0d",requests,dut.state);
        end
        before_count=requests; cfg_valid=1;
        repeat(7) begin
            if(done_status!==status || done_tag!==expected_tag || cfg_ready || !busy)
                $fatal(1,"done mismatch got=%0d expected=%0d",done_status,status);
            @(negedge clk);
        end
        cfg_valid=0;
        if(requests!=before_count) $fatal(1,"access after completion/error");
        done_ready=1; @(negedge clk); done_ready=0;
        if(!cfg_ready || busy) $fatal(1,"not idle after done");
        completed=completed+1;
    endtask
    task automatic compare_all;
        for(integer i=0;i<tokens*64;i=i+1)
            q8_expected[(q8_region-2)*512+first_token*64+i]=records[i];
        for(integer i=0;i<1024;i=i+1)
            if(q8_mem[i]!==q8_expected[i]) $fatal(1,"Q8 view/neighbor canary mismatch record=%0d",i);
        for(integer i=0;i<6144;i=i+1)
            if(query_mem[i]!==query_expected[i]) $fatal(1,"Query source changed");
        for(integer i=0;i<4096;i=i+1)
            if(residual_mem[i]!==residual_expected[i]) $fatal(1,"Residual source changed");
        if(requests!=tokens*576 || reads!=tokens*512 || writes!=tokens*64)
            $fatal(1,"unexpected read/write count");
    endtask
    task automatic cancel(input bit reset_cycle,input integer target);
        integer timeout;
        prepare(0,2,1,0,16); launch(); timeout=0;
        while(int'(dut.state)!=target) begin
            @(negedge clk); timeout=timeout+1;
            if(timeout>120000) $fatal(1,"cancel phase timeout");
        end
        if(reset_cycle) rst_n=0; else clear=1;
        #1;
        if(mem_req_valid || mem_rsp_ready || cfg_ready || done_valid) $fatal(1,"not gated on clear/reset");
        @(negedge clk); rst_n=1; clear=0;
        repeat(12) begin @(negedge clk); if(done_valid || mem_req_valid) $fatal(1,"phantom activity after cancellation"); end
        canceled=canceled+1;
        prepare(0,2,1,0,16); launch(); finish(0); compare_all();
    endtask

    string input_file,record_file;
    initial begin
        if(!$value$plusargs("inputs=%s",input_file) || !$value$plusargs("records=%s",record_file)) $fatal(1,"missing vector files");
        $readmemh(input_file,inputs); $readmemh(record_file,records);
        repeat(4) @(negedge clk); rst_n=1;
        // Both raw regions, both Q8 views, both token waves, exact span ends.
        for(integer region=0;region<2;region=region+1)
            for(integer view=2;view<4;view=view+1) begin
                prepare(region,view,1,7,region==0?90112:57344); launch(); finish(0); compare_all();
                prepare(region,view,8,0,region==0?32768:0); launch(); finish(0); compare_all();
                prepare(region,view,3,3,16); launch(); finish(0); compare_all();
            end
        for(integer kind=0;kind<7;kind=kind+1) begin
            prepare(0,2,1,0,16);
            case(kind)
                0:cfg_tokens=0;
                1:cfg_tokens=9;
                2:begin cfg_first_token=7; cfg_tokens=2; end
                3:cfg_src_region=2;
                4:cfg_q8_region=1;
                5:cfg_src_offset=17;
                6:cfg_src_offset=90128;
            endcase
            launch(); finish(kind==5?8'd1:kind==6?8'd2:8'd3);
            if(requests!=0) $fatal(1,"bad descriptor accessed scratch");
        end
        // Reject nonfinite/subnormal input and nonzero scales that round to
        // binary16 zero or infinity. Later-block failures leave prior writes.
        for(integer kind=0;kind<5;kind=kind+1) begin
            prepare(0,2,1,0,16);
            case(kind)
                0:query_mem[1][31:0]=32'h7fc00000;
                1:query_mem[9][31:0]=32'h00000001;
                2:query_mem[9][31:0]=32'h7f800000;
                3:query_mem[1][31:0]=32'h501502f9; // 1e10: scale overflow
                4:query_mem[1][31:0]=32'h00800000; // min normal: scale rounds to zero
            endcase
            launch(); finish(4);
            if((kind==1 || kind==2) && writes!=1) $fatal(1,"missing partial write failure");
        end
        for(integer kind=0;kind<4;kind=kind+1) begin
            prepare(0,2,1,0,16);
            error_request=kind==0?1:kind==1?9:kind==2?20:18;
            error_kind=kind==0?0:kind==2?1:2;
            launch(); finish(5);
            if(requests!=error_request) $fatal(1,"memory failure not fail-closed");
            prepare(0,2,1,0,16); launch(); finish(0); compare_all();
        end
        for(integer reset_case=0;reset_case<2;reset_case=reset_case+1) begin
            cancel(reset_case!=0,2); cancel(reset_case!=0,3); cancel(reset_case!=0,4);
            cancel(reset_case!=0,6); cancel(reset_case!=0,7);
        end
        if(request_stalls==0) $fatal(1,"no request backpressure");
        $display("PASS bonsai2_pack completed=%0d canceled=%0d request_stalls=%0d cycles=%0d exact_rational_records=1",completed,canceled,request_stalls,cycles);
        $finish;
    end
endmodule
`default_nettype wire
