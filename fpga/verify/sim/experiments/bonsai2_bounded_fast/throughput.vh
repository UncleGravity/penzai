// Included into the unchanged baseline contract bench by run.sh. These streams
// use the service's existing one-outstanding pattern: response-ready while
// waiting, next command only after completion. No queued-request speedup is
// attributed to dependent services. The test uses real resident_arenas.
integer latency_sum=0,stream_start=0,stream_requests=0,measure_tag=32'h31000000;

// Check the stronger write contract directly at the physical RAM, before the
// response's acceptance edge. A subsequent read alone could hide an early
// acknowledgment because resident_arenas also stalls read/write collisions.
wire [127:0] committed_r,committed_query;
wire [1087:0] committed_q8;
genvar commit_lane;
generate for(commit_lane=0;commit_lane<4;commit_lane=commit_lane+1) begin: commit_check
    assign committed_r[commit_lane*32+:32]=active_control[36]?
        arena.g_lane[commit_lane].u_r.mem[active_control[48:37]][63:32]:
        arena.g_lane[commit_lane].u_r.mem[active_control[48:37]][31:0];
    assign committed_query[commit_lane*32+:32]=active_control[36]?
        arena.g_lane[commit_lane].u_query.mem[active_control[48:37]][63:32]:
        arena.g_lane[commit_lane].u_query.mem[active_control[48:37]][31:0];
    assign committed_q8[commit_lane*272+:272]=arena.g_lane[commit_lane].u_q8.mem[
        {active_control[57],2'b00,active_control[58],active_control[54:49]}];
end endgenerate
always @(posedge clk) begin
    if(rst_n && !clear && rsp_valid && rsp_status==0 && active_control[60]) begin
        case(active_control[59:58])
            0:if(committed_query!==active_payload[127:0])$fatal(1,"Query write acknowledged before physical commit");
            1:if(committed_r!==active_payload[127:0])$fatal(1,"R write acknowledged before physical commit");
            default:if(committed_q8[active_control[56:55]*272+:272]!==active_payload)
                $fatal(1,"Q8 write acknowledged before physical commit");
        endcase
    end
end

task automatic measure_transact(input [63:0] c,input [271:0] p,input [271:0] expected);
    integer accepted_cycle,timeout;
    @(negedge clk);
    if(!req_ready)$fatal(1,"dependent stream not idle");
    req_valid=1;req_control=c;req_data=p;rsp_ready=1;
    @(negedge clk);
    accepted_cycle=cycles;
    req_valid=0;req_control=~c;req_data=~p;
    timeout=0;
    while(!rsp_valid) begin
        @(negedge clk);timeout=timeout+1;
        if(timeout>100)$fatal(1,"dependent stream timeout");
    end
    if(rsp_tag!==c[31:0] || rsp_status!==0 || rsp_data!==expected)
        $fatal(1,"dependent stream result mismatch control=%h actual=%h expected=%h",c,rsp_data,expected);
    @(negedge clk);rsp_ready=0;
    latency_sum=latency_sum+cycles-accepted_cycle;
    stream_requests=stream_requests+1;
endtask

task automatic begin_measure;
    latency_sum=0;stream_start=cycles;stream_requests=0;
endtask

task automatic report_measure(input string stream,input integer stalled);
    $display("scratch_measure stream=%s stalled=%0d commands=%0d elapsed_cycles=%0d latency_sum=%0d",stream,stalled,stream_requests,cycles-stream_start,latency_sum);
endtask

task automatic throughput_tests;
    reg [271:0] current_value,next_value;
    // Pure writes, pure reads, and read-dependent updates exercise all four
    // regions. Values vary by record; Q8 tests visit every lane and both waves.
    for(integer stalled=0;stalled<2;stalled=stalled+1) begin
        random_stalls=stalled!=0;
        for(integer region=0;region<4;region=region+1) begin
            begin_measure();
            for(integer item=0;item<256;item=item+1) begin
                measure_tag=measure_tag+1;
                measure_transact(control(region,1,region<2?item*16:0,
                    region<2?0:item/32,region<2?0:item%32,measure_tag),pattern(region*1000+item,region<2),0);
            end
            report_measure($sformatf("region%0d_write",region),stalled);
            begin_measure();
            for(integer item=0;item<256;item=item+1) begin
                measure_tag=measure_tag+1;
                measure_transact(control(region,0,region<2?item*16:0,
                    region<2?0:item/32,region<2?0:item%32,measure_tag),0,pattern(region*1000+item,region<2));
            end
            report_measure($sformatf("region%0d_read",region),stalled);
            // Read->write->read dependencies at one native row/lane. The
            // acknowledged write must already have reached physical RAM.
            current_value=pattern(region*1000,region<2);
            begin_measure();
            for(integer item=0;item<64;item=item+1) begin
                measure_tag=measure_tag+1;
                measure_transact(control(region,0,0,0,0,measure_tag),0,current_value);
                next_value=current_value ^ pattern(5000+item,region<2);
                measure_tag=measure_tag+1;
                measure_transact(control(region,1,0,0,0,measure_tag),next_value,0);
                current_value=next_value;
            end
            measure_tag=measure_tag+1;
            measure_transact(control(region,0,0,0,0,measure_tag),0,current_value);
            report_measure($sformatf("region%0d_dependent",region),stalled);
        end
    end
    random_stalls=1;
endtask

task automatic additional_commit_cancellation_tests;
    integer before_writes,timeout;
    random_stalls=0;
    // The maintained baseline suite covers the Query commit edge. Extend that
    // exact scenario to R and both Q8 views, preserving whole-record lane data.
    for(integer region=1;region<4;region=region+1)
        for(integer reset_case=0;reset_case<2;reset_case=reset_case+1) begin
            before_writes=native_writes;
            issue_only(control(region,1,region<2?48:0,region<2?0:7,region<2?0:1,900+region),pattern(8000+region+reset_case,region<2));
            timeout=0;
            while(native_writes==before_writes) begin
                @(negedge clk);timeout=timeout+1;
                if(timeout>100)$fatal(1,"extra cancel native-write timeout");
            end
            if(reset_case!=0)rst_n=0;else clear=1;
            #1;if(rsp_valid || req_ready)$fatal(1,"extra cancel interface not gated");
            @(negedge clk);rst_n=1;clear=0;
            repeat(5)begin @(negedge clk);if(rsp_valid)$fatal(1,"extra cancel phantom completion");end
            canceled=canceled+1;
            transact(control(region,0,region<2?48:0,region<2?0:7,region<2?0:1,910+region),0,0,pattern(8000+region+reset_case,region<2));
        end
    random_stalls=1;
endtask
