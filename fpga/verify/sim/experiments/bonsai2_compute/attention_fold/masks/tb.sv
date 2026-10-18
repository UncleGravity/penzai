`timescale 1ns/1ps
`default_nettype none
// Two independently backpressured kernels consume the same transaction lists.
// Only the candidate uses the folded score tree. Results compare by beat index.
module tb;
    reg clk=0;always #1 clk=~clk;
    reg rst_n=0,start=0,stalls=0;
    integer mode=0,cycles=0,cases=0,compared=0;
    localparam integer TOKENS=8,KV=5,QBEATS=2048,KVBEATS=320,MASKS=40;
    integer qc[0:1],kc[0:1],vc[0:1],mc[0:1],oc[0:1],elapsed[0:1];
    reg [1:0] q_hold=0,k_hold=0,v_hold=0,m_hold=0,seen=0,output_held=0;
    reg [255:0] held_data[0:1],results[0:1][0:QBEATS-1];
    wire [1:0] busy,done,qr,kr,vr,mr,ov,ol,ordy,qv,kv,vv,mv;
    wire [255:0] qdata[0:1],odata[0:1];
    wire [127:0] kdata[0:1],vdata[0:1];
    wire [15:0] mdata[0:1];wire [31:0] keep[0:1];
    function automatic [255:0] query(input integer beat);
        integer x;begin
            for(x=0;x<8;x=x+1)query[x*32+:32]=32'h3e000000+((beat*8+x)%19)*32'h00010000 |
                (((beat+x)%3==0)?32'h80000000:32'd0);
        end
    endfunction
    function automatic [127:0] key(input integer beat);
        integer x;begin
            for(x=0;x<8;x=x+1)key[x*16+:16]=16'h3000+16'((beat*8+x)%31)*16'h0010 |
                (((beat+x)%5==0)?16'h8000:16'd0);
        end
    endfunction
    function automatic [127:0] value(input integer beat);
        integer x;begin
            for(x=0;x<8;x=x+1)value[x*16+:16]=16'h3800+16'((beat*8+x)%43)*16'h0010;
        end
    endfunction
    function automatic [15:0] mask(input integer at,input integer kind);
        integer token,position;begin token=at%8;position=at/8;
            case(kind)
                0:mask=16'h0000;
                1:mask=16'hfc00;
                2:mask=((token+position)%3==0)?16'hfc00:16'h0000;
                3:mask=(token==5)?16'h0000:16'hfc00;
                4:mask=((token+position)%4==0)?16'hfc00:((token+position)%4==1)?16'hbc00:((token+position)%4==2)?16'h3800:16'h0000;
                default:mask=(position%2==0)?16'hfc00:16'h0000;
            endcase
        end
    endfunction
    genvar g;
    generate for(g=0;g<2;g=g+1)begin:drive
        assign qv[g]=qc[g]<QBEATS && (q_hold[g] || !stalls || cycles%7!=2);
        assign kv[g]=kc[g]<KVBEATS && (k_hold[g] || !stalls || cycles%11!=3);
        assign vv[g]=vc[g]<KVBEATS && (v_hold[g] || !stalls || cycles%13!=5);
        assign mv[g]=mc[g]<MASKS && (m_hold[g] || !stalls || cycles%5!=1);
        assign ordy[g]=!stalls || cycles%9<4;
        assign qdata[g]=query(qc[g]);assign kdata[g]=key(kc[g]);assign vdata[g]=value(vc[g]);assign mdata[g]=mask(mc[g],mode);
        always @(posedge clk)begin
            if(!rst_n)begin
                qc[g]<=0;kc[g]<=0;vc[g]<=0;mc[g]<=0;oc[g]<=0;elapsed[g]<=0;seen[g]<=0;
                q_hold[g]<=0;k_hold[g]<=0;v_hold[g]<=0;m_hold[g]<=0;output_held[g]<=0;
            end else begin
                q_hold[g]<=qv[g]&&!qr[g];k_hold[g]<=kv[g]&&!kr[g];v_hold[g]<=vv[g]&&!vr[g];m_hold[g]<=mv[g]&&!mr[g];
                if(qv[g]&&qr[g])qc[g]<=qc[g]+1;
                if(kv[g]&&kr[g])kc[g]<=kc[g]+1;
                if(vv[g]&&vr[g])vc[g]<=vc[g]+1;
                if(mv[g]&&mr[g])mc[g]<=mc[g]+1;
                if(output_held[g] && (!ov[g] || odata[g]!==held_data[g]))$fatal(1,"held output changed");
                output_held[g]<=ov[g]&&!ordy[g];if(ov[g]&&!ordy[g])held_data[g]<=odata[g];
                if(ov[g]&&ordy[g])begin
                    if(oc[g]>=QBEATS || keep[g]!==32'hffffffff || ol[g]!==(oc[g]+1==QBEATS))$fatal(1,"output frame/order");
                    results[g][oc[g]]<=odata[g];oc[g]<=oc[g]+1;
                end
                if(done[g])begin
                    if(seen[g] || qc[g]!=QBEATS || kc[g]!=KVBEATS || vc[g]!=KVBEATS || mc[g]!=MASKS || oc[g]!=QBEATS)$fatal(1,"completion counts");
                    elapsed[g]<=cycles;seen[g]<=1;
                end
            end
        end
    end endgenerate
    flash_kernel_baseline #(.HEAD_DIM_MAX(256),.MAX_HEADS(8),.MAX_HEAD_KV(2),.MAX_TOKENS(8),.MAX_SLOTS(64),.LANES(8),.TILE8_HEAD8_LAYOUT(1)) baseline(
        .clk(clk),.rst_n(rst_n),.start(start),.head_dim_q(16'd256),.head_dim_v(16'd256),.n_heads(16'd8),.n_head_kv(16'd2),.head_ratio(16'd4),.n_kv(17'd5),.n_tokens(16'd8),.scale(32'h3d800000),.busy(busy[0]),.done(done[0]),
        .q_tdata(qdata[0]),.q_tvalid(qv[0]),.q_tready(qr[0]),.q_tlast(qc[0]+1==QBEATS),.q_tkeep(32'hffffffff),
        .k_tdata(kdata[0]),.k_tvalid(kv[0]),.k_tready(kr[0]),.k_tlast(kc[0]+1==KVBEATS),.k_tkeep(16'hffff),
        .v_tdata(vdata[0]),.v_tvalid(vv[0]),.v_tready(vr[0]),.v_tlast(vc[0]+1==KVBEATS),.v_tkeep(16'hffff),
        .mask_tdata(mdata[0]),.mask_tvalid(mv[0]),.mask_tready(mr[0]),.mask_tlast(mc[0]+1==MASKS),.mask_tkeep(2'b11),
        .o_tdata(odata[0]),.o_tvalid(ov[0]),.o_tready(ordy[0]),.o_tlast(ol[0]),.o_tkeep(keep[0]));
    flash_kernel #(.HEAD_DIM_MAX(256),.MAX_HEADS(8),.MAX_HEAD_KV(2),.MAX_TOKENS(8),.MAX_SLOTS(64),.LANES(8),.TILE8_HEAD8_LAYOUT(1),.FOLD_QK_REDUCTION32(1)) candidate(
        .clk(clk),.rst_n(rst_n),.start(start),.head_dim_q(16'd256),.head_dim_v(16'd256),.n_heads(16'd8),.n_head_kv(16'd2),.head_ratio(16'd4),.n_kv(17'd5),.n_tokens(16'd8),.scale(32'h3d800000),.busy(busy[1]),.done(done[1]),
        .q_tdata(qdata[1]),.q_tvalid(qv[1]),.q_tready(qr[1]),.q_tlast(qc[1]+1==QBEATS),.q_tkeep(32'hffffffff),
        .k_tdata(kdata[1]),.k_tvalid(kv[1]),.k_tready(kr[1]),.k_tlast(kc[1]+1==KVBEATS),.k_tkeep(16'hffff),
        .v_tdata(vdata[1]),.v_tvalid(vv[1]),.v_tready(vr[1]),.v_tlast(vc[1]+1==KVBEATS),.v_tkeep(16'hffff),
        .mask_tdata(mdata[1]),.mask_tvalid(mv[1]),.mask_tready(mr[1]),.mask_tlast(mc[1]+1==MASKS),.mask_tkeep(2'b11),
        .o_tdata(odata[1]),.o_tvalid(ov[1]),.o_tready(ordy[1]),.o_tlast(ol[1]),.o_tkeep(keep[1]));
    always @(posedge clk)begin
        if(!rst_n)cycles<=0;else cycles<=cycles+1;
        if(cycles>500000)$fatal(1,"mask differential watchdog");
    end
    integer kind,stall,i;
    initial begin
        for(kind=0;kind<6;kind=kind+1)for(stall=0;stall<2;stall=stall+1)begin
            @(negedge clk);rst_n=0;start=0;mode=kind;stalls=(stall!=0);
            repeat(3)@(negedge clk);rst_n=1;start=1;
            @(negedge clk);start=0;
            while(seen!=2'b11)@(negedge clk);
            for(i=0;i<QBEATS;i=i+1)begin
                if(results[0][i]!==results[1][i])$fatal(1,"mask mode%0d beat%0d differs",mode,i);
                if((mode==1 || (mode==3 && i/256!=5)) && results[1][i]!==256'd0)$fatal(1,"all-masked token nonzero");
                compared=compared+1;
            end
            $display("{\"mask_mode\":%0d,\"stalls\":%0d,\"baseline_cycles\":%0d,\"folded_cycles\":%0d,\"delta_cycles\":%0d}",mode,stall,elapsed[0],elapsed[1],elapsed[1]-elapsed[0]);cases=cases+1;
        end
        $display("{\"passed\":true,\"mask_cases\":%0d,\"exact_output_beats\":%0d}",cases,compared);$finish;
    end
endmodule
`default_nettype wire
