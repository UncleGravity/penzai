`default_nettype none
// Experimental record v1, 32 little-endian words; bit0 is word0 bit0.
// This decoder checks the finite schema and every discarded/unused bit. The
// selected leaf retains authoritative span/alias/value checks before its I/O.
// Status A0=version, A2=opcode, A1=reserved/unused, A3=typed operand shape.
// Layout identity is SHA256(schema ASCII) first16 hex digits, not a model hash:
// bonsai2.command.v1;32xu32le;w0=version16:flags8:op8;w1=tag;w2=columns16:first8:tokens8;w3=bytes;w4..9=reserved13:region2:offset17;w10..17=params;w18..25=4xu64le;w26..31=zero;ops=norm,fwht,pack512+2048+6144-firstblock8,project,load,store,vector,gdn,elementwise,rope,embedding,attention,convert_f16;p0=norm.epsilon,fwht.zero,pack.firstblock8,project.stride17x16,vector.subop,gdn.head4,elementwise.subop;project.p1=rows16..16384x16,stride>=rows4-if-tokens>1,weights=m16-tile-major-port-major;gdn.rows=16,gdn.views=512/512/64/4096/64/128;rope.p0=heads2or8,p1=position;embedding.p0..7=tokenids,ddr0=table;attention.p0=history,ddr0=key,ddr1=value;convert.columns=count8..16384x8;strict-unused-zero;scratch=v2;resident-plan=v1,w26=patch0..5,patches=none/ids/rope-position/attention-position/load-pos256/store-pos1024,w27=gdn-following-dma0..2,strip-before-decode
module bonsai2_command_decode (
    input wire [1023:0] record,
    output reg [7:0] status,
    output wire [7:0] cfg_op,output wire [31:0] cfg_tag,
    output wire [3:0] cfg_tokens,output wire [15:0] cfg_columns,output wire cfg_l2,
    output wire [31:0] cfg_epsilon,
    output wire [1:0] cfg_source_region,cfg_destination_region,cfg_aux_region,
    output wire [16:0] cfg_source_offset,cfg_destination_offset,cfg_aux_offset,
    output wire [16:0] cfg_output_stride,output wire [2:0] cfg_first_token,
    output wire [63:0] cfg_external_address,output wire [16:0] cfg_byte_count,
    output wire [7:0] cfg_first_block,output wire [11:0] cfg_regions,
    output wire [101:0] cfg_offsets,output wire [255:0] cfg_parameters,output wire [255:0] cfg_addresses
);
    wire [31:0] w[0:31];
    genvar g;generate for(g=0;g<32;g=g+1)begin:words
        assign w[g]=record[g*32+:32];
    end endgenerate
    genvar v;generate for(v=0;v<6;v=v+1)begin:views
        assign cfg_regions[v*2+:2]=w[4+v][18:17];
        assign cfg_offsets[v*17+:17]=w[4+v][16:0];
    end endgenerate
    assign cfg_parameters=record[10*32+:256];
    assign cfg_addresses=record[18*32+:256];
    assign cfg_first_block=cfg_op==2?w[10][7:0]:0;
    assign cfg_op=w[0][7:0]; assign cfg_tag=w[1];
    assign cfg_tokens=w[2][3:0]; assign cfg_first_token=w[2][10:8];
    assign cfg_columns=w[2][31:16]; assign cfg_l2=w[0][8];
    assign cfg_epsilon=cfg_op==0?w[10]:0;
    assign cfg_output_stride=cfg_op==3?w[10][16:0]:0;
    assign cfg_source_region=w[4][18:17];assign cfg_source_offset=w[4][16:0];
    assign cfg_destination_region=w[5][18:17];assign cfg_destination_offset=w[5][16:0];
    assign cfg_aux_region=w[6][18:17];assign cfg_aux_offset=w[6][16:0];
    assign cfg_external_address={w[19],w[18]};assign cfg_byte_count=w[3][16:0];
    reg reserved_ok,shape_ok;integer i;
    wire tokens_ok=w[2][7:0]>=1 && w[2][7:0]<=8;
    wire raw_source=w[4][18:17]<2,raw_destination=w[5][18:17]<2,raw_aux=w[6][18:17]<2;
    wire q8_source=w[4][18:17]>=2 && w[4][16:0]==0;
    wire q8_destination=w[5][18:17]>=2 && w[5][16:0]==0;
    wire wide_columns=cfg_columns==2048 || cfg_columns==6144;
    always @* begin
        reserved_ok=w[0][15:9]==0 && (cfg_op==0 || !w[0][8]);
        for(i=4;i<10;i=i+1)if(w[i][31:19]!=0)reserved_ok=0;
        if(cfg_op<6 || cfg_op>=8)for(i=7;i<10;i=i+1)if(w[i]!=0)reserved_ok=0;
        for(i=11;i<18;i=i+1)if((cfg_op!=10 && !((cfg_op==3 || cfg_op==9) && i==11)) && w[i]!=0)reserved_ok=0;
        for(i=20;i<32;i=i+1)if(!(cfg_op==11 && i<22) && w[i]!=0)reserved_ok=0;
        shape_ok=1;
        case(cfg_op)
            0:begin
                reserved_ok=reserved_ok && w[3]==0 && w[2][15:8]==0 && w[18]==0 && w[19]==0 && (!cfg_l2 || w[6]==0);
                shape_ok=tokens_ok && (cfg_columns==128 || cfg_columns==256 || cfg_columns==2048) && raw_source && raw_destination && (cfg_l2 || raw_aux);
            end
            1:begin
                reserved_ok=reserved_ok && w[3]==0 && w[2][15:8]==0 && w[10]==0 && w[18]==0 && w[19]==0;
                shape_ok=w[2][7:0]==1 && cfg_columns==512 && raw_source && raw_destination && raw_aux;
            end
            2:begin
                reserved_ok=reserved_ok && w[3]==0 && w[6]==0 && w[18]==0 && w[19]==0;
                shape_ok=tokens_ok && (wide_columns || cfg_columns==512) && raw_source && q8_destination && w[10][31:8]==0 &&
                    ({1'b0,w[10][7:0]}+{1'b0,cfg_columns[12:5]})<=9'd256 &&
                    w[2][15:8]<8 && ({1'b0,w[2][15:8]}+{1'b0,w[2][7:0]})<=9'd8;
            end
            3:begin
                reserved_ok=reserved_ok && w[3]==0 && w[2][15:8]==0 && w[6]==0;
                shape_ok=tokens_ok && wide_columns && q8_source && w[5][18:17]==0 && w[10][31:17]==0 &&
                    w[11]>=16 && w[11]<=16384 && w[11][3:0]==0;
            end
            4,5:begin
                reserved_ok=reserved_ok && w[2]==0 && w[6]==0 && w[10]==0 && (cfg_op==4?w[4]==0:w[5]==0);
                shape_ok=w[3][31:17]==0 && w[3]!=0 && w[3][3:0]==0 && (cfg_op==4?raw_destination:raw_source);
            end
            6:begin
                reserved_ok=reserved_ok && w[3]==0 && w[2][15:8]==0 && w[18]==0 && w[19]==0;
                if(w[10]==0)reserved_ok=reserved_ok && w[7]==0 && w[9]==0;
                if(w[10]==1)reserved_ok=reserved_ok && w[6]==0 && w[7]==0 && w[9]==0;
                shape_ok=w[2][7:0]==1 && w[10]<=2 &&
                    (w[10]==0?(cfg_columns>=4 && cfg_columns<=1536 && cfg_columns[1:0]==0):cfg_columns==0);
                for(i=4;i<10;i=i+1)if(w[i][18:17]>=2)shape_ok=0;
            end
            7:begin
                reserved_ok=reserved_ok && w[3]==0 && w[2][15:8]==0 && w[18]==0 && w[19]==0;
                shape_ok=w[2][7:0]==1 && cfg_columns==0 && w[10]<16;
                for(i=4;i<10;i=i+1)if(w[i][18:17]>=2)shape_ok=0;
            end
            8:begin
                reserved_ok=reserved_ok && w[3]==0 && w[2][15:8]==0 && w[18]==0 && w[19]==0 && (w[10]!=2 || w[6]==0);
                shape_ok=w[2][7:0]==1 && cfg_columns>=4 && cfg_columns<=24576 && cfg_columns[1:0]==0 && w[10]<=4 && raw_source && raw_destination && raw_aux;
            end
            9:begin
                reserved_ok=reserved_ok && w[3]==0 && w[2][15:8]==0 && w[18]==0 && w[19]==0;
                shape_ok=tokens_ok && cfg_columns==256 && raw_source && raw_destination && raw_aux && (w[10]==2 || w[10]==8) && w[11]<512 && ({1'b0,w[11]}+{25'd0,w[2][7:0]})<=33'd512;
            end
            10:begin
                reserved_ok=reserved_ok && w[3]==0 && w[2][15:8]==0 && w[4]==0 && w[6]==0;
                shape_ok=tokens_ok && cfg_columns==2048 && raw_destination;
                for(i=0;i<8;i=i+1)begin
                    if(i<w[2][7:0])begin if(w[10+i]>=248320)shape_ok=0;end
                    else if(w[10+i]!=0)reserved_ok=0;
                end
            end
            11:begin
                reserved_ok=reserved_ok && w[3]==0 && w[2][15:8]==0 && w[6]==0;
                shape_ok=tokens_ok && cfg_columns==256 && raw_source && raw_destination && w[10]<512 && ({1'b0,w[10]}+{25'd0,w[2][7:0]})<=33'd512;
            end
            12:begin
                reserved_ok=reserved_ok && w[3]==0 && w[2][15:8]==0 && w[6]==0 && w[10]==0 && w[18]==0 && w[19]==0;
                shape_ok=w[2][7:0]==1 && cfg_columns>=8 && cfg_columns<=16384 && cfg_columns[2:0]==0 && raw_source && raw_destination;
            end
            default:shape_ok=0;
        endcase
        status=w[0][31:16]!=16'd1 ? 8'ha0:cfg_op>12?8'ha2:!reserved_ok?8'ha1:!shape_ok?8'ha3:8'd0;
    end
endmodule
`default_nettype wire
