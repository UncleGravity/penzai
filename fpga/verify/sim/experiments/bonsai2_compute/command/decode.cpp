#include "Vbonsai2_command_decode.h"
#include "verilated.h"
#include <cstdio>
#include <cstdint>
#include <array>
#include <cstdlib>
// Binary input is concatenated canonical128-byte little-endian records. The
// output contains one status byte per record (same order), plus a JSON summary.
// This exercises the actual combinational RTL decoder, not a software copy.
int main(int argc,char **argv){Verilated::commandArgs(argc,argv);if(argc!=3){std::fprintf(stderr,"usage: decoder records.bin statuses.bin\n");return 2;}FILE*in=std::fopen(argv[1],"rb"),*out=std::fopen(argv[2],"wb");if(!in||!out)return 2;Vbonsai2_command_decode d;std::array<uint8_t,128> bytes{};uint64_t records=0,accepted=0;std::array<uint64_t,256> counts{};for(;;){size_t n=std::fread(bytes.data(),1,128,in);if(!n)break;if(n!=128){std::fprintf(stderr,"truncated record\n");return 2;}for(unsigned w=0;w<32;++w){uint32_t x=0;for(unsigned b=0;b<4;++b)x|=uint32_t(bytes[w*4+b])<<(b*8);d.record[w]=x;}d.eval();uint8_t status=d.status;if(std::fwrite(&status,1,1,out)!=1)return 2;++records;++counts[status];accepted+=status==0;}if(std::ferror(in)||std::fclose(in)||std::fclose(out))return 2;std::printf("{\"status\":\"PASS\",\"records\":%llu,\"accepted\":%llu,\"rejected\":%llu,\"status_counts\":{",(unsigned long long)records,(unsigned long long)accepted,(unsigned long long)(records-accepted));bool first=true;for(unsigned s=0;s<256;++s)if(counts[s]){std::printf("%s\"%u\":%llu",first?"":",",s,(unsigned long long)counts[s]);first=false;}std::puts("}}");}
