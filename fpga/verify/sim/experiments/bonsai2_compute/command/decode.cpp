#include "Vbonsai2_command_decode.h"
#include "verilated.h"
#include <cstdio>
#include <cstdint>
#include <array>
#include <cstdlib>
// Binary input is concatenated canonical128-byte little-endian records. The
// output contains one status byte per record (same order), plus a JSON summary.
// This exercises the actual combinational RTL decoder, not a software copy.
// Accepted records also prove the complete parameter/address/view transport;
// accepting a new row count without forwarding it is not sufficient.
static bool fields(const Vbonsai2_command_decode &d) {
    const auto &w=d.record;const unsigned op=w[0]&255;
    if(d.cfg_op!=op || d.cfg_tag!=w[1] || d.cfg_tokens!=(w[2]&15) ||
       d.cfg_columns!=(w[2]>>16) || d.cfg_first_token!=((w[2]>>8)&7) ||
       d.cfg_l2!=bool(w[0]&256) || d.cfg_byte_count!=(w[3]&131071) ||
       d.cfg_epsilon!=(op==0?w[10]:0) || d.cfg_output_stride!=(op==3?w[10]:0) ||
       d.cfg_first_block!=(op==2?(w[10]&255):0) ||
       d.cfg_external_address!=(uint64_t(w[19])<<32|w[18]))return false;
    if(d.cfg_source_region!=((w[4]>>17)&3) || d.cfg_source_offset!=(w[4]&131071) ||
       d.cfg_destination_region!=((w[5]>>17)&3) || d.cfg_destination_offset!=(w[5]&131071) ||
       d.cfg_aux_region!=((w[6]>>17)&3) || d.cfg_aux_offset!=(w[6]&131071))return false;
    for(unsigned role=0;role<6;++role){
        unsigned offset=0;
        for(unsigned bit=0;bit<17;++bit)offset|=((d.cfg_offsets[(role*17+bit)/32]>>((role*17+bit)%32))&1)<<bit;
        if(offset!=(w[4+role]&131071) || ((d.cfg_regions>>(2*role))&3)!=((w[4+role]>>17)&3))return false;
    }
    for(unsigned p=0;p<8;++p)if(d.cfg_parameters[p]!=w[10+p] || d.cfg_addresses[p]!=w[18+p])return false;
    return true;
}
int main(int argc,char **argv){
    Verilated::commandArgs(argc,argv);
    if(argc!=3){std::fprintf(stderr,"usage: decoder records.bin statuses.bin\n");return 2;}
    FILE*in=std::fopen(argv[1],"rb"),*out=std::fopen(argv[2],"wb");if(!in||!out)return 2;
    Vbonsai2_command_decode d;std::array<uint8_t,128> bytes{};uint64_t records=0,accepted=0;
    std::array<uint64_t,256> counts{};
    for(;;){
        size_t n=std::fread(bytes.data(),1,128,in);if(!n)break;
        if(n!=128){std::fprintf(stderr,"truncated record\n");return 2;}
        for(unsigned w=0;w<32;++w){uint32_t x=0;for(unsigned b=0;b<4;++b)x|=uint32_t(bytes[w*4+b])<<(b*8);d.record[w]=x;}
        d.eval();uint8_t status=d.status;
        if(status==0&&!fields(d)){std::fprintf(stderr,"decoded field mismatch at record %llu\n",(unsigned long long)records);return 1;}
        if(std::fwrite(&status,1,1,out)!=1)return 2;
        ++records;++counts[status];accepted+=status==0;
    }
    if(std::ferror(in)||std::fclose(in)||std::fclose(out))return 2;
    std::printf("{\"status\":\"PASS\",\"records\":%llu,\"accepted\":%llu,\"decoded_fields_checked\":%llu,\"rejected\":%llu,\"status_counts\":{",(unsigned long long)records,(unsigned long long)accepted,(unsigned long long)accepted,(unsigned long long)(records-accepted));
    bool first=true;for(unsigned s=0;s<256;++s)if(counts[s]){std::printf("%s\"%u\":%llu",first?"":",",s,(unsigned long long)counts[s]);first=false;}
    std::puts("}}");
}
