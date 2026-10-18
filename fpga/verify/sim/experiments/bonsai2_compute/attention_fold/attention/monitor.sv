`default_nettype none
module attention_fold_monitor(input wire clk,rst_n,tree_fire,tree_ready,
    input wire [15:0] qbeats);
    integer cycles=0,last_fire=-100000,launches=0,minimum_gap=100000,exact32=0;
    always @(posedge clk)begin
        cycles<=cycles+1;
        if(!rst_n)last_fire<=-100000;
        else if(tree_fire)begin
            if(qbeats!=32 || !tree_ready || cycles-last_fire<32)$fatal(1,"folded score admission/cadence");
            if(last_fire>=0)begin
                if(cycles-last_fire<minimum_gap)minimum_gap<=cycles-last_fire;
                if(cycles-last_fire==32)exact32<=exact32+1;
            end
            last_fire<=cycles;launches<=launches+1;
        end
    end
    final begin
        if(launches==0 || exact32==0 || minimum_gap!=32)$fatal(1,"missing score cadence coverage");
        $display("{\"folded_score_launches\":%0d,\"minimum_score_interval\":%0d,\"exact32_score_intervals\":%0d}",launches,minimum_gap,exact32);
    end
endmodule
bind flash_kernel attention_fold_monitor score_monitor(.*);
`default_nettype wire
