`default_nettype none

`include "engine_defs.vh"

// Installed, immutable command RAM. Loading is sequential and bounded; the
// small dependency checker accepts the existing fused recipe plus optional
// NOPs. It does not schedule operations or allocate buffers. Payload RAM is
// never reset: count/loading/sealed state owns its validity.
module engine_program_store (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        mutation_allowed,
    input  wire        clear_valid,
    output wire        clear_ready,
    input  wire        begin_valid,
    output wire        begin_ready,
    input  wire [9:0]  begin_count,
    input  wire [5:0]  begin_layer_count,
    input  wire        wr_valid,
    output wire        wr_ready,
    input  wire [8:0]  wr_index,
    input  wire [31:0] wr_data,
    input  wire        seal_valid,
    output wire        seal_ready,
    output wire        cfg_error_valid,
    input  wire        cfg_error_ready,
    output wire [7:0]  cfg_error_code,
    output wire [5:0]  cfg_error_layer,
    output wire [2:0]  cfg_error_word,
    output wire        loading,
    output wire        sealed,
    output wire [9:0]  program_count,
    input  wire        rd_req_valid,
    output wire        rd_req_ready,
    input  wire [8:0]  rd_req_index,
    output reg         rd_rsp_valid,
    output reg  [31:0] rd_rsp_data
);
    (* ram_style = "block" *) reg [31:0] words [0:`ENGINE_MAX_PROGRAM_WORDS-1];
    reg loading_q;
    reg sealed_q;
    reg [9:0] count_q;
    reg [9:0] written_q;
    reg [5:0] layer_count_q;
    reg [4:0] expected_stage_q;
    reg [5:0] expected_layer_q;
    reg recipe_complete_q;
    reg error_valid_q;
    reg [7:0] error_code_q;
    reg [8:0] error_index_q;

    wire [4:0] incoming_stage = wr_data[4:0];
    wire [5:0] incoming_layer = wr_data[13:8];
    wire incoming_nop = incoming_stage == `ENGINE_STAGE_NOP;
    wire reserved_ok = (wr_data[31:14] == 18'd0) &&
                       (wr_data[7:5] == 3'd0);
    wire instruction_ok = reserved_ok &&
        (incoming_nop ? (incoming_layer == 6'd0) :
         (!recipe_complete_q && incoming_stage == expected_stage_q &&
          incoming_layer == expected_layer_q));
    wire index_ok = ({1'b0, wr_index} == written_q) && (written_q < count_q);

    assign clear_ready = mutation_allowed && !error_valid_q;
    assign begin_ready = mutation_allowed && !loading_q && !sealed_q && !error_valid_q;
    assign wr_ready = mutation_allowed && loading_q && !sealed_q && !error_valid_q;
    assign seal_ready = mutation_allowed && loading_q && !sealed_q && !error_valid_q;
    assign cfg_error_valid = error_valid_q;
    assign cfg_error_code = error_code_q;
    // The existing two descriptor coordinates carry the failing 9-bit program
    // index for program errors: {cfg_error_layer, cfg_error_word}.
    assign cfg_error_layer = error_index_q[8:3];
    assign cfg_error_word = error_index_q[2:0];
    assign loading = loading_q;
    assign sealed = sealed_q;
    assign program_count = count_q;
    assign rd_req_ready = sealed_q;

    always @(posedge clk) begin
        if (!rst_n) begin
            loading_q <= 1'b0;
            sealed_q <= 1'b0;
            count_q <= 10'd0;
            written_q <= 10'd0;
            layer_count_q <= 6'd0;
            expected_stage_q <= `ENGINE_STAGE_EMBED;
            expected_layer_q <= 6'd0;
            recipe_complete_q <= 1'b0;
            error_valid_q <= 1'b0;
            error_code_q <= 8'd0;
            error_index_q <= 9'd0;
            rd_rsp_valid <= 1'b0;
        end else begin
            rd_rsp_valid <= 1'b0;
            if (rd_req_valid && rd_req_ready) begin
                rd_rsp_data <= words[rd_req_index];
                rd_rsp_valid <= 1'b1;
            end
            if (error_valid_q && cfg_error_ready)
                error_valid_q <= 1'b0;

            if (clear_valid && clear_ready) begin
                loading_q <= 1'b0;
                sealed_q <= 1'b0;
                count_q <= 10'd0;
                written_q <= 10'd0;
                recipe_complete_q <= 1'b0;
                rd_rsp_valid <= 1'b0;
            end else if (begin_valid && begin_ready) begin
                written_q <= 10'd0;
                expected_stage_q <= `ENGINE_STAGE_EMBED;
                expected_layer_q <= 6'd0;
                recipe_complete_q <= 1'b0;
                if ((begin_count == 10'd0) ||
                    (begin_count > `ENGINE_MAX_PROGRAM_WORDS) ||
                    (begin_layer_count == 6'd0) ||
                    (begin_layer_count > `ENGINE_MAX_LAYERS)) begin
                    error_valid_q <= 1'b1;
                    error_code_q <= `MODEL_SPEC_ERROR_BAD_PROGRAM_HEADER;
                    error_index_q <= 9'd0;
                end else begin
                    count_q <= begin_count;
                    layer_count_q <= begin_layer_count;
                    loading_q <= 1'b1;
                end
            end else if (wr_valid && wr_ready) begin
                if (!index_ok || !instruction_ok) begin
                    loading_q <= 1'b0;
                    error_valid_q <= 1'b1;
                    error_code_q <= `MODEL_SPEC_ERROR_BAD_PROGRAM_WORD;
                    error_index_q <= wr_index;
                end else begin
                    words[wr_index] <= wr_data;
                    written_q <= written_q + 1'b1;
                    if (!incoming_nop) begin
                        case (expected_stage_q)
                            `ENGINE_STAGE_EMBED:
                                expected_stage_q <= `ENGINE_STAGE_ATTN_NORM;
                            `ENGINE_STAGE_ATTN_NORM:
                                expected_stage_q <= `ENGINE_STAGE_QKV_ROPE;
                            `ENGINE_STAGE_QKV_ROPE:
                                expected_stage_q <= `ENGINE_STAGE_KV_APPEND;
                            `ENGINE_STAGE_KV_APPEND:
                                expected_stage_q <= `ENGINE_STAGE_ATTENTION;
                            `ENGINE_STAGE_ATTENTION:
                                expected_stage_q <= `ENGINE_STAGE_O_PROJ_RESID;
                            `ENGINE_STAGE_O_PROJ_RESID:
                                expected_stage_q <= `ENGINE_STAGE_FFN_NORM;
                            `ENGINE_STAGE_FFN_NORM:
                                expected_stage_q <= `ENGINE_STAGE_GATE_UP_SWIGLU_Q8;
                            `ENGINE_STAGE_GATE_UP_SWIGLU_Q8:
                                expected_stage_q <= `ENGINE_STAGE_DOWN_RESID;
                            `ENGINE_STAGE_DOWN_RESID: begin
                                if (expected_layer_q + 1'b1 < layer_count_q) begin
                                    expected_layer_q <= expected_layer_q + 1'b1;
                                    expected_stage_q <= `ENGINE_STAGE_ATTN_NORM;
                                end else
                                    expected_stage_q <= `ENGINE_STAGE_FINAL_NORM;
                            end
                            `ENGINE_STAGE_FINAL_NORM:
                                expected_stage_q <= `ENGINE_STAGE_LM_HEAD;
                            `ENGINE_STAGE_LM_HEAD:
                                recipe_complete_q <= 1'b1;
                            default: begin end
                        endcase
                    end
                end
            end else if (seal_valid && seal_ready) begin
                loading_q <= 1'b0;
                if ((written_q != count_q) || !recipe_complete_q) begin
                    error_valid_q <= 1'b1;
                    error_code_q <= `MODEL_SPEC_ERROR_INCOMPLETE_PROGRAM;
                    // Coordinates have nine bits. A missing operation after
                    // all 512 slots points at the last slot instead of wrapping
                    // to zero; otherwise report the next unwritten index.
                    error_index_q <= written_q[9] ? 9'd511 : written_q[8:0];
                end else
                    sealed_q <= 1'b1;
            end
        end
    end
endmodule

`default_nettype wire
