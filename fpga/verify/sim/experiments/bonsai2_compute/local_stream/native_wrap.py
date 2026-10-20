from pathlib import Path
import sys
source=Path(sys.argv[1]).read_text()
ports=source[source.index('    input wire clk'):source.index('\n);')]
ports+=',\n    output wire [1:0] physical_valid,\n    output wire [33:0] physical_offset,\n    output wire [255:0] physical_data,\n    output wire [1:0] read_issue,write_issue\n'
body=(Path(__file__).parent/'native_backend.sv').read_text()
Path(sys.argv[2]).write_text('`default_nettype none\nmodule bonsai2_local_stream_sim(\n'+ports+'\n);\n'+body+'\nendmodule\n`default_nettype wire\n')
