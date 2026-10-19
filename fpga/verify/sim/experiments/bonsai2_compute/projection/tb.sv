`timescale 1ns/1ps
`default_nettype none
module bonsai2_projection_tb;
    reg clk=0;
    always #5 clk=~clk;
    reg rst_n=0,clear=0,cfg_valid=0,done_ready=0;
    wire cfg_ready,busy,done_valid;
    reg [31:0] cfg_tag=0;
    reg [3:0] cfg_tokens=1;
    wire [15:0] cfg_columns=16'd2048;
    reg [1:0] cfg_q8_region=2;
    reg [16:0] cfg_output_base=32,cfg_output_stride=96;
    wire [31:0] done_tag;
    wire [7:0] done_status;
    reg weight_valid=0,weight_last=0,weight_error=0;
    wire weight_ready;
    reg [511:0] weight_data=0;
    wire mem_req_valid,mem_req_ready,mem_rsp_ready;
    wire [63:0] mem_req_control;
    wire [271:0] mem_req_data;
    reg mem_rsp_valid=0;
    reg [31:0] mem_rsp_tag=0;
    reg [7:0] mem_rsp_status=0;
    reg [271:0] mem_rsp_data=0;
    bonsai2_projection dut(.*,.cfg_rows(15'd16),
        .q8_rd_req_valid(),.q8_rd_req_ready(1'b0),.q8_rd_req_wave(),.q8_rd_req_addr(),
        .q8_rd_rsp_valid(1'b0),.q8_rd_rsp_ready(),.q8_rd_rsp_data(1088'd0));

    reg [511:0] weights[0:143];
    reg [271:0] q8[0:511];
    reg [31:0] expected[0:127];
    reg [127:0] query_mem[0:6143],query_expected[0:6143];
    integer cycles=0,requests=0,reads=0,writes=0,request_stalls=0,weight_stalls=0;
    integer delay_left=0,error_request=0,error_kind=0,completed=0,canceled=0;
    integer sent=0,weight_fault=0,weight_fault_at=0,active_tokens=1,active_region=2;
    integer send_limit=144,child_starts=0,forwarded=0,good_accepted=0,bad_accepted=0;
    integer packet_head=0,packet_tail=0,pop_push_good=0,pop_push_bad=0,full_slot_stalls=0;
    integer deferred_final_cases=0,slot_cancel_cases=0;
    reg [511:0] accepted_packets[0:143];
    integer accepted_cycles[0:143];
    reg previous_child_stall=0;
    reg [511:0] held_child;
    integer output_base=0,output_stride=0,start_cycle=0;
    reg pending=0,hold_memory=0,hold_response=0,stream_enable=0,stalls=1;
    reg [31:0] expected_tag;
    reg previous_req_stall=0,previous_done_stall=0,previous_weight_stall=0;
    reg [335:0] held_request;
    reg [39:0] held_done;
    reg [513:0] held_weight;
    assign mem_req_ready=rst_n && !clear && !pending && !mem_rsp_valid && !hold_memory && (!stalls || cycles%7>=2);

    function automatic [127:0] sentinel(input integer index);
        sentinel={32'h73e00100 ^ 32'(index),32'h8c222000 ^ 32'(index*13),32'hfc733000 ^ 32'(index),32'h12345678 ^ 32'(index)};
    endfunction

    // Independent stream-format oracle. The phase comes from accepted input
    // position, never the DUT's phase/counter/validation result.
    function automatic bit invalid_packet(input [511:0] packet,input bit last,input bit error,input integer index);
        invalid_packet=error || last!=(index==143);
        if(index%9==0) begin
            for(integer i=0;i<32;i=i+1)
                if(packet[i*16+10 +:5]==31) invalid_packet=1;
        end else begin
            for(integer i=0;i<256;i=i+1)
                if(packet[i*2 +:2]==3) invalid_packet=1;
        end
    endfunction

    always @(posedge clk) begin
        cycles=cycles+1;
        if(cycles>4000000) $fatal(1,"global timeout");
        if(!rst_n || clear) begin
            pending=0;mem_rsp_valid<=0;delay_left=0;
            previous_req_stall=0;previous_done_stall=0;previous_weight_stall=0;
            previous_child_stall=0;packet_head=0;packet_tail=0;
            weight_valid<=0;weight_data<=0;weight_last<=0;weight_error<=0;
        end else begin
            if(dut.u_engine.start) child_starts=child_starts+1;
            if(dut.child_weight_fire !== (dut.u_engine.w_valid && dut.u_engine.w_ready))
                $fatal(1,"parent/child weight handshake disagree");
            if(previous_child_stall && !dut.failed_q &&
               (!dut.child_weight_valid || dut.u_engine.w_data!==held_child))
                $fatal(1,"validated packet changed under child backpressure");
            previous_child_stall=dut.child_weight_valid && !dut.engine_weight_ready;
            held_child=dut.u_engine.w_data;
            if(previous_child_stall) full_slot_stalls=full_slot_stalls+1;
            // Pop before push: an empty slot may never forward a packet in
            // the same cycle that the upstream interface accepts it.
            if(dut.child_weight_fire) begin
                if(packet_head>=packet_tail || accepted_cycles[packet_head]>=cycles)
                    $fatal(1,"packet fell through without an earlier accepted input");
                if(dut.u_engine.w_data!==accepted_packets[packet_head])
                    $fatal(1,"child packet order/data mismatch index=%0d",packet_head);
                packet_head=packet_head+1;forwarded=forwarded+1;
            end
            if(weight_valid && weight_ready) begin
                if(invalid_packet(weight_data,weight_last,weight_error,sent)) begin
                    bad_accepted=bad_accepted+1;
                    if(dut.child_weight_fire) pop_push_bad=pop_push_bad+1;
                end else begin
                    if(packet_tail>=144) $fatal(1,"too many validated packets");
                    accepted_packets[packet_tail]=weight_data;accepted_cycles[packet_tail]=cycles;
                    packet_tail=packet_tail+1;good_accepted=good_accepted+1;
                    if(dut.child_weight_fire) pop_push_good=pop_push_good+1;
                end
            end
            if(packet_tail-packet_head>1) $fatal(1,"more than one outstanding packet in bounded slot");
            if(dut.failed_q) begin
                if(dut.child_weight_valid || weight_ready) $fatal(1,"weight traffic after failed transaction");
                packet_head=packet_tail;
            end
            if(previous_req_stall && (!mem_req_valid || {mem_req_control,mem_req_data}!==held_request))
                $fatal(1,"scratch request changed under backpressure");
            previous_req_stall=mem_req_valid && !mem_req_ready;
            held_request={mem_req_control,mem_req_data};
            if(previous_done_stall && (!done_valid || {done_tag,done_status}!==held_done))
                $fatal(1,"done response changed under backpressure");
            previous_done_stall=done_valid && !done_ready;
            held_done={done_tag,done_status};
            if(previous_weight_stall && stream_enable && (!weight_valid || {weight_data,weight_last,weight_error}!==held_weight))
                $fatal(1,"test weight source violated backpressure");
            previous_weight_stall=weight_valid && !weight_ready;
            held_weight={weight_data,weight_last,weight_error};
            if(mem_req_valid && !mem_req_ready) request_stalls=request_stalls+1;
            if(weight_valid && !weight_ready) weight_stalls=weight_stalls+1;
            if(weight_valid && weight_ready) begin sent=sent+1; weight_valid<=0; end
            // The source has one held beat. Insert bubbles without dropping a
            // beat while the real GEMM input is applying backpressure.
            if(!stream_enable) weight_valid<=0;
            else if((!weight_valid || weight_ready) && sent<send_limit && (!stalls || cycles%5>=2)) begin
                weight_valid<=1;weight_data<=weights[sent];
                weight_last<=sent==143;weight_error<=0;
                if(sent==weight_fault_at) begin
                    case(weight_fault)
                        1:weight_last<=1;
                        2:weight_last<=0;
                        3:weight_error<=1;
                        4:weight_data[15:0]<=16'h7c00;
                        5:weight_data[1:0]<=2'b11;
                        6,7:begin
                            weight_last<=sent!=143;
                            weight_error<=weight_fault==6;
                            if(sent%9==0) weight_data[15:0]<=16'h7c00;
                            else weight_data[1:0]<=2'b11;
                        end
                        default:begin end
                    endcase
                end
            end
            if(mem_rsp_valid && mem_rsp_ready) mem_rsp_valid<=0;
            if(pending && !hold_response) begin
                if(delay_left==0) begin mem_rsp_valid<=1;pending=0;end
                else delay_left=delay_left-1;
            end
            if(mem_req_valid && mem_req_ready) begin
                requests=requests+1;
                if(mem_req_control[31:0]!==expected_tag || mem_req_control[63:61]!=0)
                    $fatal(1,"request tag/reserved bits");
                if(mem_req_control[60]) begin
                    if(mem_req_control[59:49]!=0 || mem_req_control[35:32]!=0 || (|mem_req_data[271:128]))
                        $fatal(1,"noncanonical output write");
                    if(int'(mem_req_control[48:32]) != output_base+(writes/4)*output_stride+(writes%4)*16)
                        $fatal(1,"output write address/order mismatch");
                    query_mem[mem_req_control[48:36]]=mem_req_data[127:0];
                    writes=writes+1;mem_rsp_data<=0;
                end else begin
                    if(mem_req_control[59:58]!=2'(active_region) || mem_req_control[48:32]!=0 || mem_req_data!=0 ||
                       int'(mem_req_control[57:55])>=active_tokens) $fatal(1,"invalid Q8 read");
                    // Every Q8 record is read once, in block -> active-token
                    // order. This catches repeated/wrong coordinates even if
                    // a synthetic numerical coincidence were to hide them.
                    if(int'(mem_req_control[54:49])!=reads/active_tokens || int'(mem_req_control[57:55])!=reads%active_tokens)
                        $fatal(1,"Q8 address schedule mismatch read=%0d ctrl=%h",reads,mem_req_control);
                    mem_rsp_data<=q8[int'(mem_req_control[57:55])*64+int'(mem_req_control[54:49])];
                    reads=reads+1;
                end
                mem_rsp_tag<=expected_tag;mem_rsp_status<=0;
                if(error_request==requests) begin
                    if(error_kind==0) mem_rsp_status<=2;
                    if(error_kind==1) mem_rsp_tag<=expected_tag^32'h100;
                    if(error_kind==2) mem_rsp_data<=272'h7c00;
                    if(error_kind==3) mem_rsp_data<=1;
                end
                delay_left=stalls?cycles%5+1:0;pending=1;
            end
        end
    end

    task automatic prepare(input integer tokens,input integer region,input integer base,input integer stride);
        for(integer i=0;i<6144;i=i+1) begin query_mem[i]=sentinel(i);query_expected[i]=sentinel(i);end
        cfg_tokens=4'(tokens);cfg_q8_region=2'(region);cfg_output_base=17'(base);cfg_output_stride=17'(stride);
        error_request=0;error_kind=0;requests=0;reads=0;writes=0;
        sent=0;weight_fault=0;weight_fault_at=0;stream_enable=0;
        send_limit=144;child_starts=0;forwarded=0;good_accepted=0;bad_accepted=0;
        packet_head=0;packet_tail=0;previous_child_stall=0;
    endtask

    task automatic launch;
        @(negedge clk);
        if(!cfg_ready || busy) $fatal(1,"launch while not idle");
        cfg_tag=32'hc2000000+32'(completed+canceled);expected_tag=cfg_tag;
        active_tokens=int'(cfg_tokens);active_region=int'(cfg_q8_region);
        output_base=int'(cfg_output_base);output_stride=int'(cfg_output_stride);
        cfg_valid=1;start_cycle=cycles;
        @(negedge clk);cfg_valid=0;stream_enable=1;
        // All service operands are immutable after acceptance, regardless of
        // subsequent changes on the command bus.
        cfg_tokens=0;cfg_q8_region=0;cfg_output_base=17'h1ffff;cfg_output_stride=0;cfg_tag=~cfg_tag;
    endtask

    task automatic finish(input [7:0] status);
        integer timeout,before_count;
        timeout=0;
        while(!done_valid) begin
            @(negedge clk);timeout=timeout+1;
            if(timeout>60000) $fatal(1,"timeout requests=%0d state=%0d eng=%0d sent=%0d outputs=%0d",requests,dut.state,dut.u_engine.state,sent,dut.outputs_q);
        end
        stream_enable=0;before_count=requests;cfg_valid=1;
        repeat(7) begin
            if(done_status!==status || done_tag!==expected_tag || cfg_ready || !busy)
                $fatal(1,"done mismatch got=%0d expected=%0d",done_status,status);
            @(negedge clk);
        end
        cfg_valid=0;
        if(requests!=before_count || pending || mem_rsp_valid) $fatal(1,"completion before scratch drained");
        if(status==0 && (forwarded!=144 || good_accepted!=144 || bad_accepted!=0 || packet_head!=packet_tail))
            $fatal(1,"success before all accepted good packets reached the child");
        done_ready=1;@(negedge clk);done_ready=0;
        if(!cfg_ready || busy) $fatal(1,"not idle after completion");
        completed=completed+1;
    endtask

    task automatic compare_all;
        for(integer t=0;t<active_tokens;t=t+1)
            for(integer r=0;r<16;r=r+1)
                query_expected[(output_base+t*output_stride)/16+r/4][(r%4)*32 +:32]=expected[t*16+r];
        for(integer i=0;i<6144;i=i+1)
            if(query_mem[i]!==query_expected[i]) $fatal(1,"projection/canary mismatch beat=%0d actual=%h expected=%h",i,query_mem[i],query_expected[i]);
        if(reads!=64*active_tokens || writes!=4*active_tokens || requests!=68*active_tokens || sent!=144 || forwarded!=144)
            $fatal(1,"unexpected counts reads=%0d writes=%0d sent=%0d",reads,writes,sent);
        $display("projection_case tokens=%0d region=%0d cycles=%0d weights=%0d reads=%0d writes=%0d",active_tokens,active_region,cycles-start_cycle,sent,reads,writes);
    endtask

    task automatic success(input integer tokens,input integer region,input integer base,input integer stride);
        prepare(tokens,region,base,stride);launch();finish(0);compare_all();
    endtask

    task automatic reject_descriptor(input integer tokens,input integer region,input integer base,input integer stride);
        prepare(tokens,region,base,stride);launch();finish(1);
        if(requests!=0 || sent!=0 || forwarded!=0 || child_starts!=0)
            $fatal(1,"invalid descriptor accessed child/scratch tokens=%0d region=%0d base=%0d stride=%0d",tokens,region,base,stride);
    endtask

    // Force both sides of the existing child ready net; the real child's
    // internal weight_fire is held too. No substitute GEMM or injected done.
    task automatic hold_child;
        force dut.u_engine.w_ready=1'b0;
        force dut.engine_weight_ready=1'b0;
    endtask
    task automatic release_child;
        release dut.u_engine.w_ready;
        release dut.engine_weight_ready;
    endtask

    task automatic slot_replace(input bit bad);
        integer timeout,before_good,before_bad;
        prepare(1,2,32,96);stalls=0;
        if(bad) begin weight_fault=5;weight_fault_at=1;end
        before_good=pop_push_good;before_bad=pop_push_bad;
        hold_child();launch();timeout=0;
        while(sent!=1 || !weight_valid) begin
            @(negedge clk);timeout=timeout+1;if(timeout>100)$fatal(1,"slot fill timeout");
        end
        repeat(19) begin
            @(negedge clk);
            if(sent!=1 || forwarded!=0 || !dut.weight_slot_valid_q || weight_ready || done_valid)
                $fatal(1,"full slot did not hold upstream/child transaction");
        end
        release_child();@(negedge clk);
        if(sent!=2 || forwarded!=1) $fatal(1,"missing simultaneous slot pop/push");
        if(bad) begin
            if(pop_push_bad!=before_bad+1 || dut.weight_slot_valid_q) $fatal(1,"bad replacement entered validated slot");
            finish(4);
            if(forwarded!=1 || bad_accepted!=1)$fatal(1,"malformed replacement reached child");
        end else begin
            if(pop_push_good!=before_good+1 || !dut.weight_slot_valid_q)$fatal(1,"good replacement lost");
            finish(0);compare_all();
        end
        success(1,2,32,96);
    endtask

    task automatic final_packet_pending;
        integer timeout;
        prepare(1,3,32,96);stalls=0;send_limit=143;launch();timeout=0;
        while(forwarded!=143) begin
            @(negedge clk);timeout=timeout+1;if(timeout>10000)$fatal(1,"final pending setup timeout");
        end
        hold_child();send_limit=144;
        while(sent!=144) begin
            @(negedge clk);timeout=timeout+1;if(timeout>10100)$fatal(1,"final packet not accepted");
        end
        repeat(23) begin
            @(negedge clk);
            if(done_valid || forwarded!=143 || !dut.weight_slot_valid_q || weight_ready)
                $fatal(1,"accepted final packet was not retained until child acceptance");
        end
        deferred_final_cases=deferred_final_cases+1;
        release_child();finish(0);compare_all();
    endtask

    task automatic cancel_full_slot(input bit reset_cycle);
        integer timeout;
        prepare(1,2,32,96);stalls=0;hold_child();launch();timeout=0;
        while(sent!=1) begin @(negedge clk);timeout=timeout+1;if(timeout>100)$fatal(1,"cancel slot fill timeout");end
        if(!dut.weight_slot_valid_q || forwarded!=0)$fatal(1,"cancel did not own full unforwarded slot");
        stream_enable=0;if(reset_cycle)rst_n=0;else clear=1;
        #1;if(weight_ready || dut.child_weight_valid || mem_req_valid || done_valid)$fatal(1,"slot not gated on cancellation");
        @(negedge clk);release_child();rst_n=1;clear=0;
        repeat(12)begin @(negedge clk);if(dut.child_weight_valid || done_valid || mem_req_valid)$fatal(1,"stale slot after cancellation");end
        if(dut.weight_slot_valid_q || !cfg_ready)$fatal(1,"slot not empty after cancellation");
        canceled=canceled+1;slot_cancel_cases=slot_cancel_cases+1;success(1,2,32,96);
    endtask

    task automatic failure_drain;
        integer timeout;
        prepare(1,2,32,96);weight_fault=3;weight_fault_at=5;hold_response=1;
        launch();timeout=0;
        while(!dut.failed_q) begin
            @(negedge clk);timeout=timeout+1;
            if(timeout>1000)$fatal(1,"failed to inject weight error with pending scratch response");
        end
        if(!pending || requests!=1 || sent!=6)$fatal(1,"missing owned scratch response at weight failure");
        repeat(20) begin
            @(negedge clk);
            if(done_valid || mem_req_valid || !mem_rsp_ready)$fatal(1,"weight failure did not retain response ownership");
        end
        hold_response=0;finish(3);
        if(requests!=1 || writes!=0)$fatal(1,"extra traffic after drained error");
        success(1,2,32,96);
    endtask

    task automatic cancel(input bit reset_cycle,input integer phase);
        integer timeout;
        prepare(8,3,32,96);launch();timeout=0;
        case(phase)
            0:begin
                hold_memory=1;
                while(!mem_req_valid) begin @(negedge clk);timeout=timeout+1;if(timeout>1000)$fatal(1,"cancel request timeout");end
            end
            1:while(!pending) begin @(negedge clk);timeout=timeout+1;if(timeout>1000)$fatal(1,"cancel response timeout");end
            2:while(writes<2) begin @(negedge clk);timeout=timeout+1;if(timeout>60000)$fatal(1,"cancel write timeout");end
            3:while(!done_valid) begin @(negedge clk);timeout=timeout+1;if(timeout>60000)$fatal(1,"cancel done timeout");end
        endcase
        stream_enable=0;
        if(reset_cycle) rst_n=0;else clear=1;
        #1;if(mem_req_valid || mem_rsp_ready || cfg_ready || done_valid) $fatal(1,"not gated during clear/reset");
        @(negedge clk);rst_n=1;clear=0;hold_memory=0;
        repeat(12) begin @(negedge clk);if(done_valid || mem_req_valid)$fatal(1,"stale cancellation activity");end
        if(!cfg_ready)$fatal(1,"cancel did not return idle");
        canceled=canceled+1;
        // Previous accepted writes may remain. Retry explicitly seeds a fresh
        // destination; cancellation does not promise transactional rollback.
        success(1,2,32,96);
    endtask

    string vectors;
    initial begin
        if(!$value$plusargs("vectors=%s",vectors))$fatal(1,"missing +vectors");
        $readmemh({vectors,"/weights.hex"},weights);$readmemh({vectors,"/q8.hex"},q8);$readmemh({vectors,"/expected.hex"},expected);
        repeat(4)@(negedge clk);rst_n=1;
        stalls=0;success(1,2,32,96);success(8,3,97792,64);
        stalls=1;success(5,2,64,112);success(8,3,97792,64);
        for(integer tokens=2;tokens<8;tokens=tokens+1)
            if(tokens!=5)success(tokens,tokens%2==0?2:3,32,80);
        // Exact final output byte is98303. With one token the stride is
        // unused but still must be aligned and at least64; its maximum legal
        // encoded value must not spuriously overflow a narrowed calculation.
        success(1,2,98240,64);success(1,3,98240,131056);
        success(2,2,0,98240);
        reject_descriptor(0,2,0,64);
        for(integer tokens=9;tokens<16;tokens=tokens+1)reject_descriptor(tokens,2,0,64);
        reject_descriptor(1,0,0,64);reject_descriptor(1,1,0,64);
        for(integer bit_index=0;bit_index<4;bit_index=bit_index+1) begin
            reject_descriptor(1,2,32+(1<<bit_index),96);
            reject_descriptor(1,2,32,96+(1<<bit_index));
        end
        reject_descriptor(1,2,0,0);reject_descriptor(1,2,0,48);
        reject_descriptor(1,2,98256,64);reject_descriptor(8,3,97808,64);
        reject_descriptor(2,2,0,98256);reject_descriptor(8,3,0,131056);
        reject_descriptor(1,2,131056,64);reject_descriptor(15,3,131056,131056);
        reject_descriptor(8,3,131056,131056);reject_descriptor(8,3,131056,65536);
        slot_replace(0);slot_replace(1);final_packet_pending();
        cancel_full_slot(0);cancel_full_slot(1);
        stalls=1;
        for(integer kind=1;kind<=5;kind=kind+1) begin
            prepare(1,2,32,96);weight_fault=kind;
            weight_fault_at=kind==2?143:kind==4?9:kind==5?10:11;
            launch();finish(kind<=2?8'd2:kind==3?8'd3:8'd4);
            if(sent!=weight_fault_at+1)$fatal(1,"weight error accepted extra beats");
            success(1,2,32,96);
        end
        // First/middle/final accepted-packet failures, including simultaneous
        // transport+framing+payload faults. Transport outranks framing, which
        // outranks malformed payload. Never forward the offending packet.
        for(integer point=0;point<3;point=point+1) begin
            for(integer kind=3;kind<=7;kind=kind+1) begin
                prepare(1,2,32,96);weight_fault=kind;
                if(kind==4)weight_fault_at=point==0?0:point==1?72:135;
                else if(kind==5)weight_fault_at=point==0?1:point==1?71:143;
                else weight_fault_at=point==0?0:point==1?71:143;
                launch();finish(kind==3 || kind==6?8'd3:kind==7?8'd2:8'd4);
                if(sent!=weight_fault_at+1 || bad_accepted!=1 || forwarded>weight_fault_at)
                    $fatal(1,"failed packet escaped or extra input accepted kind=%0d index=%0d",kind,weight_fault_at);
                success(1,2,32,96);
            end
        end
        for(integer kind=0;kind<4;kind=kind+1) begin
            prepare(1,2,32,96);error_kind=kind;error_request=kind==3?65:4;
            launch();finish(5);
            if(requests!=error_request)$fatal(1,"scratch error accepted extra commands");
            if(kind==3 && writes!=1)$fatal(1,"missing partial-output failure coverage");
            success(1,2,32,96);
        end
        failure_drain();
        for(integer reset_case=0;reset_case<2;reset_case=reset_case+1)
            for(integer phase=0;phase<4;phase=phase+1) cancel(reset_case!=0,phase);
        if(pop_push_good==0 || pop_push_bad==0 || full_slot_stalls<38 || deferred_final_cases!=1 || slot_cancel_cases!=2)
            $fatal(1,"missing packet slot coverage");
        $display("projection_slot_coverage pop_push_good=%0d pop_push_bad=%0d full_stall_cycles=%0d deferred_final=%0d slot_cancels=%0d",pop_push_good,pop_push_bad,full_slot_stalls,deferred_final_cases,slot_cancel_cases);
        if(request_stalls==0 || weight_stalls==0)$fatal(1,"missing backpressure coverage");
        $display("bonsai2 projection PASS completed=%0d cancellations=%0d request_stalls=%0d weight_stalls=%0d",completed,canceled,request_stalls,weight_stalls);
        $finish;
    end
endmodule
`default_nettype wire
