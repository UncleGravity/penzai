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
        canonical_program_word = {18'd0, layer, 3'd0, stage};
    end
endfunction
