`include "program_words.vh"

task automatic send_program_word(input integer index, input [31:0] data);
    integer deadline;
    begin
        @(negedge clk);
        model_program_wr_index = 9'(index);
        model_program_wr_data = data;
        model_program_wr_valid = 1'b1;
        deadline = 0;
        while (!model_program_wr_ready && deadline < 100) begin
            @(negedge clk);
            deadline = deadline + 1;
        end
        if (!model_program_wr_ready)
            $fatal(1, "program write handshake timed out at word %0d", index);
        @(negedge clk);
        model_program_wr_valid = 1'b0;
    end
endtask

task automatic load_canonical_program(input integer layers, input integer nop_index);
    integer index;
    integer source_index;
    integer count;
    begin
        count = 3 + 8 * layers + ((nop_index >= 0) ? 1 : 0);
        source_index = 0;
        for (index = 0; index < count; index = index + 1) begin
            if (index == nop_index) begin
                send_program_word(index, 32'd31);
            end else begin
                send_program_word(index, canonical_program_word(source_index, layers));
                source_index = source_index + 1;
            end
        end
    end
endtask
