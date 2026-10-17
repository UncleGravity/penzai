// Reference encoding for the recorded, existing dense-model service schedule.
// This is a test oracle, independent of the program store's admission logic.
function automatic [31:0] canonical_program_word(input integer index,
                                                input integer layers);
    integer local_index;
    reg [5:0] layer;
    reg [4:0] stage;
    begin
        layer = 6'd0;
        if (index == 0) begin
            stage = 5'd0;
        end else if (index >= 1 + layers * 8) begin
            layer = 6'(layers - 1);
            stage = (index == 1 + layers * 8) ? 5'd13 : 5'd14;
        end else begin
            local_index = index - 1;
            layer = 6'(local_index / 8);
            case (local_index % 8)
                0: stage = 5'd1;
                1: stage = 5'd2;
                2: stage = 5'd4;
                3: stage = 5'd5;
                4: stage = 5'd6;
                5: stage = 5'd8;
                6: stage = 5'd9;
                default: stage = 5'd11;
            endcase
        end
        canonical_program_word = {
            (stage == 5'd9 ? 9'd128 : 9'd0),
            (stage == 5'd11 ? 9'd128 : 9'd0), layer, 3'd0, stage};
    end
endfunction

// Explicit Q8 views, independent of hardware admission and dispatch logic.
function automatic [31:0] q8_view_program_word(
    input integer index, layers, attn_norm_base, attention_base,
    input integer ffn_norm_base, ffn_base, final_norm_base
);
    reg [31:0] word;
    begin
        word = canonical_program_word(index, layers);
        word[31:14] = 18'd0;
        case (word[4:0])
            5'd1: word[31:23] = 9'(attn_norm_base);
            5'd2: word[22:14] = 9'(attn_norm_base);
            5'd5: word[31:23] = 9'(attention_base);
            5'd6: word[22:14] = 9'(attention_base);
            5'd8: word[31:23] = 9'(ffn_norm_base);
            5'd9: begin word[22:14] = 9'(ffn_norm_base); word[31:23] = 9'(ffn_base); end
            5'd11: word[22:14] = 9'(ffn_base);
            5'd13: word[31:23] = 9'(final_norm_base);
            5'd14: word[22:14] = 9'(final_norm_base);
            default: ;
        endcase
        q8_view_program_word = word;
    end
endfunction
