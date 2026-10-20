    wire [1:0] native_rd_valid,native_rd_ready,native_rd_wave,native_rsp_valid,native_rsp_ready;
    wire [23:0] native_rd_addr,native_wr_addr;
    wire [255:0] native_rsp_data,native_wr_data;
    wire [1:0] native_wr_valid,native_wr_ready,native_wr_wave;
    wire [7:0] native_wr_mask;
    bonsai2_local_stream dut(.admit_enable(!rsp_valid),.*);
    reg [31:0] cycle,rng;
    reg host_pending;reg [31:0] host_tag;reg [127:0] host_data;
    assign req_ready=rst_n&&!clear&&!host_pending&&!(|stream_busy);
    assign rsp_valid=rst_n&&!clear&&host_pending;
    assign rsp_tag=host_tag;assign rsp_data={144'd0,host_data};assign rsp_status=0;
    assign q8_rd_req_ready=0;assign q8_rd_rsp_valid=0;assign q8_rd_rsp_data=0;
    wire host_fire=req_valid&&req_ready;
    always @(posedge clk)begin
        if(!rst_n||clear)begin host_pending<=0;host_tag<=0;host_data<=0;cycle<=0;rng<=32'h319a2d41;end
        else begin
            cycle<=cycle+1;
            rng<={rng[30:0],rng[31]^rng[21]^rng[1]^rng[0]};
            if(rsp_valid&&rsp_ready)host_pending<=0;
            if(host_fire)begin host_pending<=1;host_tag<=req_control[31:0];host_data<=req_control[60]?128'd0:(req_control[58]?ports[1].ram[req_control[48:36]]:ports[0].ram[req_control[48:36]]);end
        end
    end
    genvar p;generate for(p=0;p<2;p=p+1)begin:ports
        reg [127:0] ram[0:6143];
        reg [127:0] data_fifo[0:31];reg [31:0] due[0:31];reg [4:0] head,tail;reg [5:0] count;
        reg write_pending;reg [12:0] write_index;reg [127:0] write_data;
        wire [12:0] read_index={native_rd_addr[p*12+:12],native_rd_wave[p]};
        wire rf=native_rd_valid[p]&&native_rd_ready[p],wf=native_wr_valid[p]&&native_wr_ready[p];
        wire pop=native_rsp_valid[p]&&native_rsp_ready[p];
        assign native_rd_ready[p]=rst_n&&!clear&&count<24&&rng[p*7+:3]!=0;
        assign native_wr_ready[p]=rst_n&&!clear&&rng[p*5+8+:2]==0;
        assign native_rsp_valid[p]=rst_n&&!clear&&count!=0&&cycle>=due[head];
        assign native_rsp_data[p*128+:128]=data_fifo[head];
        assign read_issue[p]=rf;assign write_issue[p]=wf;
        wire host_write=host_fire&&req_control[60]&&req_control[58]==p;
        assign physical_valid[p]=write_pending||host_write;
        assign physical_offset[p*17+:17]=host_write?req_control[48:32]:{write_index,4'd0};
        assign physical_data[p*128+:128]=host_write?req_data[127:0]:write_data;
        reg held_read,held_write;reg [12:0] held_read_index,held_write_index;reg [127:0] held_write_data;
        always @(posedge clk)begin
            if(write_pending)ram[write_index]<=write_data;
            if(host_write)ram[req_control[48:36]]<=req_data[127:0];
            if(!rst_n||clear)begin head<=0;tail<=0;count<=0;write_pending<=0;write_index<=0;write_data<=0;held_read<=0;held_write<=0;end
            else begin
                if(held_read&&(!native_rd_valid[p]||read_index!=held_read_index))$fatal(1,"held native read changed");
                if(held_write&&(!native_wr_valid[p]||{native_wr_addr[p*12+:12],native_wr_wave[p]}!=held_write_index||native_wr_data[p*128+:128]!=held_write_data))$fatal(1,"held native write changed");
                held_read<=native_rd_valid[p]&&!native_rd_ready[p];held_read_index<=read_index;
                held_write<=native_wr_valid[p]&&!native_wr_ready[p];held_write_index<={native_wr_addr[p*12+:12],native_wr_wave[p]};held_write_data<=native_wr_data[p*128+:128];
                if(rf)begin data_fifo[tail]<=ram[read_index];due[tail]<=cycle+1+{28'd0,rng[p*8+:4]};tail<=tail+1'b1;end
                if(pop)head<=head+1'b1;
                case({rf,pop})2'b10:count<=count+1'b1;2'b01:count<=count-1'b1;default:begin end endcase
                write_pending<=wf;
                if(wf)begin if(native_wr_mask[p*4+:4]!=15)$fatal(1,"write mask");write_index<={native_wr_addr[p*12+:12],native_wr_wave[p]};write_data<=native_wr_data[p*128+:128];end
            end
        end
    end endgenerate
