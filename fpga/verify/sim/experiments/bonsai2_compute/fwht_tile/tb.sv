`timescale 1ns/1ps
`default_nettype none
module bonsai2_fwht_tile_tb #(parameter TILE=1);
    reg clk=0;
    always #5 clk=~clk;
    reg rst_n=0,clear=0,cfg_valid=0,done_ready=0;
    wire cfg_ready,busy,done_valid;
    reg [31:0] cfg_tag=0;
    reg [1:0] cfg_source_region=0,cfg_destination_region=0,cfg_signs_region=1;
    reg [16:0] cfg_source_offset=16,cfg_destination_offset=3072,cfg_signs_offset=1024;
    wire [31:0] done_tag;
    wire [7:0] done_status;
    wire mem_req_valid,mem_req_ready,mem_rsp_ready;
    wire [63:0] mem_req_control;
    wire [271:0] mem_req_data;
    reg mem_rsp_valid=0;
    reg [31:0] mem_rsp_tag=0;
    reg [7:0] mem_rsp_status=0;
    reg [271:0] mem_rsp_data=0;
    wire [4:0] dut_state;
    wire dut_memory_wait,dut_add_pending,dut_add_drain,dut_final_stage;
    integer maximum_inflight=0;
    generate if(TILE!=0) begin: tiled
        bonsai2_fwht512_tile dut(.*);
        assign dut_state=dut.state;
        assign dut_memory_wait=dut.mem_wait_q;
        assign dut_add_pending=|dut.add_tag_valid_q;
        assign dut_add_drain=dut.issue_done_q && dut_add_pending;
        assign dut_final_stage=dut.stage_q==8 && dut_add_pending;
        always @(posedge clk)if(rst_n && !clear)begin
            if(dut.tile_read && dut.tile_retire)$fatal(1,"tile read/write port collision");
            if(dut.add_valid!=={8{dut.add_tag_valid_q[4]}})$fatal(1,"butterfly address/result pipeline mismatch");
            if(dut.tile_retire && dut.state!=10)$fatal(1,"butterfly returned outside write slot");
            if(dut.tile_b_enable && dut.tile_a_address==dut.tile_b_address)$fatal(1,"dual-port butterfly alias");
            if($countones(dut.add_tag_valid_q)>maximum_inflight)maximum_inflight=$countones(dut.add_tag_valid_q);
        end
    end else begin: baseline
        bonsai2_fwht512 dut(.*);
        assign dut_state=dut.state;
        assign dut_memory_wait=dut.mem_wait_q;
        assign dut_add_pending=0;
        assign dut_add_drain=0;assign dut_final_stage=0;
    end endgenerate
    reg [127:0] query_mem[0:6143],residual_mem[0:4095];
    reg [127:0] query_expected[0:6143],residual_expected[0:4095];
    reg [31:0] input_words[0:511],sign_words[0:511],expected_words[0:511],cpu_words[0:511];
    integer cycles=0,requests=0,reads=0,writes=0,request_stalls=0;
    integer delay_left=0,error_request=0,error_kind=0,completed=0,canceled=0;
    integer launch_cycle=0,command_cycles=0,success_cycles=0,success_commands=0;
    reg pending=0,hold_memory=0;
    reg [31:0] expected_tag;
    reg [1:0] source_region,destination_region,signs_region;
    reg [16:0] source_offset,destination_offset,signs_offset;
    reg previous_req_stall=0,previous_done_stall=0;
    reg [335:0] held_request;
    reg [39:0] held_done;
    assign mem_req_ready=rst_n && !clear && !pending && !mem_rsp_valid && !hold_memory && cycles%7>=2;

    function automatic [127:0] sentinel(input integer region,input integer index);
        sentinel={32'h73e00100 ^ 32'(index),32'h8c222000 ^ 32'(region),32'hfc733000 ^ 32'(index),32'h12345678 ^ 32'(region+index)};
    endfunction
    function automatic within_span(input [1:0] region,input [16:0] offset,input [1:0] base_region,input [16:0] base_offset);
        within_span=region==base_region && offset>=base_offset && {1'b0,offset}<{1'b0,base_offset}+2048;
    endfunction

    always @(posedge clk) begin
        cycles=cycles+1;
        if(cycles>2000000) $fatal(1,"global timeout");
        if(!rst_n || clear) begin
            pending=0; mem_rsp_valid<=0; delay_left=0;
            previous_req_stall=0; previous_done_stall=0;
        end else begin
            if(previous_req_stall && (!mem_req_valid || {mem_req_control,mem_req_data}!==held_request))
                $fatal(1,"scratch request changed under backpressure");
            previous_req_stall=mem_req_valid && !mem_req_ready;
            held_request={mem_req_control,mem_req_data};
            if(previous_done_stall && (!done_valid || {done_tag,done_status}!==held_done))
                $fatal(1,"done response changed under backpressure");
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
                if(mem_req_control[31:0]!==expected_tag || mem_req_control[63:61]!=0 ||
                    mem_req_control[59] || mem_req_control[57:49]!=0 || mem_req_control[35:32]!=0 ||
                    (|mem_req_data[271:128])) $fatal(1,"noncanonical scratch request");
                if((mem_req_control[58] && mem_req_control[48:32]>=65536) ||
                    (!mem_req_control[58] && mem_req_control[48:32]>=98304)) $fatal(1,"scratch range violation");
                if(mem_req_control[60]) begin
                    if(!within_span(mem_req_control[59:58],mem_req_control[48:32],destination_region,destination_offset))
                        $fatal(1,"write outside declared destination");
                    if(mem_req_control[58]) residual_mem[mem_req_control[47:36]]=mem_req_data[127:0];
                    else query_mem[mem_req_control[48:36]]=mem_req_data[127:0];
                    writes=writes+1;
                    mem_rsp_data<=0;
                end else begin
                    if(mem_req_data!=0) $fatal(1,"read with nonzero payload");
                    if(!within_span(mem_req_control[59:58],mem_req_control[48:32],source_region,source_offset) &&
                        !within_span(mem_req_control[59:58],mem_req_control[48:32],signs_region,signs_offset) &&
                        !within_span(mem_req_control[59:58],mem_req_control[48:32],destination_region,destination_offset))
                        $fatal(1,"read outside declared spans");
                    if(mem_req_control[58]) mem_rsp_data<={144'b0,residual_mem[mem_req_control[47:36]]};
                    else mem_rsp_data<={144'b0,query_mem[mem_req_control[48:36]]};
                    reads=reads+1;
                end
                mem_rsp_tag<=expected_tag;
                mem_rsp_status<=0;
                if(error_request==requests) begin
                    if(error_kind==0) mem_rsp_status<=2;
                    if(error_kind==1) mem_rsp_tag<=expected_tag^32'h100;
                    if(error_kind==2) mem_rsp_data<=272'b1<<144;
                end
                delay_left=cycles%5+1;
                pending=1;
            end
        end
    end

    task automatic prepare(input bit inplace,input bit relocated);
        integer src_word,sign_word;
        for(integer i=0;i<6144;i=i+1) begin query_mem[i]=sentinel(0,i); query_expected[i]=sentinel(0,i); end
        for(integer i=0;i<4096;i=i+1) begin residual_mem[i]=sentinel(1,i); residual_expected[i]=sentinel(1,i); end
        if(!relocated) begin
            cfg_source_region=0; cfg_destination_region=0; cfg_signs_region=1;
            cfg_source_offset=16; cfg_destination_offset=inplace?17'd16:17'd3072; cfg_signs_offset=1024;
        end else if(inplace) begin
            cfg_source_region=1; cfg_destination_region=1; cfg_signs_region=0;
            cfg_source_offset=63488; cfg_destination_offset=63488; cfg_signs_offset=16;
        end else begin
            cfg_source_region=1; cfg_destination_region=0; cfg_signs_region=1;
            cfg_source_offset=16; cfg_destination_offset=96256; cfg_signs_offset=4096;
        end
        for(integer i=0;i<512;i=i+1) begin
            src_word=int'(cfg_source_offset)/16+i/4;
            sign_word=int'(cfg_signs_offset)/16+i/4;
            if(cfg_source_region==0) begin
                query_mem[src_word][(i%4)*32 +:32]=input_words[i];
                query_expected[src_word][(i%4)*32 +:32]=input_words[i];
            end else begin
                residual_mem[src_word][(i%4)*32 +:32]=input_words[i];
                residual_expected[src_word][(i%4)*32 +:32]=input_words[i];
            end
            if(cfg_signs_region==0) begin
                query_mem[sign_word][(i%4)*32 +:32]=sign_words[i];
                query_expected[sign_word][(i%4)*32 +:32]=sign_words[i];
            end else begin
                residual_mem[sign_word][(i%4)*32 +:32]=sign_words[i];
                residual_expected[sign_word][(i%4)*32 +:32]=sign_words[i];
            end
        end
        error_request=0; error_kind=0; requests=0; reads=0; writes=0;
    endtask

    task automatic launch;
        @(negedge clk);
        if(!cfg_ready || busy) $fatal(1,"launch while not idle");
        cfg_tag=32'hfa000000+32'(completed+canceled);
        expected_tag=cfg_tag;
        source_region=cfg_source_region; destination_region=cfg_destination_region; signs_region=cfg_signs_region;
        source_offset=cfg_source_offset; destination_offset=cfg_destination_offset; signs_offset=cfg_signs_offset;
        launch_cycle=cycles;
        cfg_valid=1;
        @(negedge clk); cfg_valid=0;
        // Configuration pins may change immediately after acceptance.
        cfg_source_offset=17'h1ffff; cfg_destination_offset=17'h1ffff; cfg_signs_offset=17'h1ffff;
        cfg_tag=~cfg_tag;
    endtask

    task automatic finish(input [7:0] status);
        integer timeout,before_count;
        timeout=0;
        while(!done_valid) begin
            @(negedge clk); timeout=timeout+1;
            if(timeout>60000) $fatal(1,"command timeout requests=%0d state=%0d",requests,dut_state);
        end
        command_cycles=cycles-launch_cycle;
        before_count=requests;
        // Busy includes a held completion. New configurations are ignored.
        cfg_valid=1;
        repeat(7) begin
            if(done_status!==status || done_tag!==expected_tag || cfg_ready || !busy)
                $fatal(1,"done mismatch got=%0d expected=%0d",done_status,status);
            @(negedge clk);
        end
        cfg_valid=0;
        if(requests!=before_count) $fatal(1,"access after completion/error");
        done_ready=1;
        @(negedge clk); done_ready=0;
        if(!cfg_ready || busy) $fatal(1,"failed to return idle");
        completed=completed+1;
    endtask

    task automatic compare_all;
        for(integer i=0;i<512;i=i+1) begin
            if(destination_region==0)
                query_expected[int'(destination_offset)/16+i/4][(i%4)*32 +:32]=expected_words[i];
            else residual_expected[int'(destination_offset)/16+i/4][(i%4)*32 +:32]=expected_words[i];
        end
        for(integer i=0;i<6144;i=i+1)
            if(query_mem[i]!==query_expected[i]) $fatal(1,"FWHT/query mismatch beat=%0d actual=%h expected=%h",i,query_mem[i],query_expected[i]);
        for(integer i=0;i<4096;i=i+1)
            if(residual_mem[i]!==residual_expected[i]) $fatal(1,"signs/residual canary changed");
        if(requests!=(TILE!=0?384:2688) || reads!=(TILE!=0?256:1408) || writes!=(TILE!=0?128:1280))
            $fatal(1,"unexpected operation counts %0d/%0d/%0d",requests,reads,writes);
    endtask

    task automatic measure;
        success_cycles=success_cycles+command_cycles;
        success_commands=success_commands+1;
        $display("FWHT_MEASURE tile=%0d case=%0d source_region=%0d destination_region=%0d source_offset=%0d destination_offset=%0d cycles=%0d requests=%0d reads=%0d writes=%0d",TILE,cases,source_region,destination_region,source_offset,destination_offset,command_cycles,requests,reads,writes);
    endtask

    task automatic cancel(input bit reset_cycle,input integer target_state);
        integer timeout;
        prepare(0,0);
        launch();
        timeout=0;
        while((target_state==16?!dut_add_pending:target_state==17?!dut_add_drain:target_state==18?!dut_final_stage:int'(dut_state)!=target_state) || (target_state==1 && !dut_memory_wait) ||
            (target_state==14 && (!dut_memory_wait || writes<3))) begin
            @(negedge clk); timeout=timeout+1;
            if(timeout>60000) $fatal(1,"cancel phase timeout");
        end
        if(reset_cycle) rst_n=0; else clear=1;
        #1;
        if(mem_req_valid || mem_rsp_ready || cfg_ready || done_valid) $fatal(1,"not gated during clear/reset");
        @(negedge clk); rst_n=1; clear=0;
        repeat(12) begin @(negedge clk); if(done_valid || mem_req_valid) $fatal(1,"stale activity after cancellation"); end
        if(!cfg_ready) $fatal(1,"not idle after cancellation");
        canceled=canceled+1;
        prepare(0,0); launch(); finish(0); compare_all();
    endtask

    integer fd,fields,cases=0;
    string vectors;
    initial begin
        if(!$value$plusargs("vectors=%s",vectors)) $fatal(1,"missing +vectors");
        fd=$fopen(vectors,"r");
        if(fd==0) $fatal(1,"cannot open vectors");
        repeat(4) @(negedge clk); rst_n=1;
        while(!$feof(fd)) begin
            fields=$fscanf(fd,"%h %h %h %h",input_words[0],sign_words[0],expected_words[0],cpu_words[0]);
            if(fields==4) begin
                for(integer i=1;i<512;i=i+1) begin
                    fields=$fscanf(fd,"%h %h %h %h",input_words[i],sign_words[i],expected_words[i],cpu_words[i]);
                    if(fields!=4) $fatal(1,"incomplete vector case");
                end
                prepare(0,0); launch(); finish(0); compare_all(); measure();
                prepare(1,0); launch(); finish(0); compare_all(); measure();
                prepare(0,1); launch(); finish(0); compare_all(); measure();
                prepare(1,1); launch(); finish(0); compare_all(); measure();
                cases=cases+1;
            end else if(fields!=-1) $fatal(1,"bad vector line");
        end
        $fclose(fd);
        if(cases<5) $fatal(1,"missing numerical cases");
        // Descriptor failures must perform zero memory accesses.
        for(integer kind=0;kind<5;kind=kind+1) begin
            prepare(0,0);
            case(kind)
                0:cfg_source_offset=17;
                1:cfg_source_offset=96272;
                2:cfg_source_region=2;
                3:cfg_destination_offset=32;
                4:begin cfg_signs_region=0; cfg_signs_offset=3072; end
            endcase
            launch(); finish(kind==0?8'd1:kind==1?8'd2:8'd3);
            if(requests!=0) $fatal(1,"invalid descriptor accessed scratch");
        end
        // Data validation and scratch failures may leave a partial destination.
        for(integer kind=0;kind<4;kind=kind+1) begin
            prepare(0,0);
            case(kind)
                0:query_mem[1][31:0]=32'h7fc00000;
                1:query_mem[5][31:0]=32'h00000001;
                2:residual_mem[64][31:0]=0;
                3:residual_mem[67][31:0]=32'h3f000000;
            endcase
            launch(); finish(4);
            if(TILE==0 && (kind==1 || kind==3) && writes==0) $fatal(1,"missing partial-write failure coverage");
            if(TILE!=0 && writes!=0) $fatal(1,"tile published destination before complete input validation");
        end
        for(integer kind=0;kind<3;kind=kind+1) begin
            prepare(0,0); error_request=kind==0?1:(TILE!=0?300:30); error_kind=kind;
            launch(); finish(5);
            if(requests!=error_request) $fatal(1,"scratch error not fail-closed");
            prepare(0,0); launch(); finish(0); compare_all();
        end
        // Reset/clear at memory, multiply, add and held-completion phases.
        for(integer reset_case=0;reset_case<2;reset_case=reset_case+1) begin
            cancel(reset_case!=0,1);
            cancel(reset_case!=0,4);
            cancel(reset_case!=0,TILE!=0?16:9);
            cancel(reset_case!=0,12);
            if(TILE!=0) begin
                cancel(reset_case!=0,17); // final in-flight operations at a stage barrier
                cancel(reset_case!=0,18); // arithmetic in the final stage
                cancel(reset_case!=0,5);  // local initialization store
                cancel(reset_case!=0,6);  // synchronous tile read
                cancel(reset_case!=0,10); // butterfly tile store
                cancel(reset_case!=0,11); // final tile readout
                cancel(reset_case!=0,14); // external final write
            end
        end
        if(TILE!=0 && maximum_inflight<2)$fatal(1,"no overlapped butterflies exercised");
        if(request_stalls==0) $fatal(1,"no request backpressure");
        $display("PASS bonsai2_fwht_tile tile=%0d cases=%0d completed=%0d canceled=%0d request_stalls=%0d cycles=%0d measured_commands=%0d measured_cycles=%0d exact_truncating_model=1",TILE,cases,completed,canceled,request_stalls,cycles,success_commands,success_cycles);
        $finish;
    end
endmodule
`default_nettype wire
