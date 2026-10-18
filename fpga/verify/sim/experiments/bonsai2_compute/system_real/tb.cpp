// Actual-model DDR -> raw scratch -> Q8 pack -> all2048 projection rows -> DDR.
// The input is the separately qualified real-model rotation fixture (K2048),
// or the dequantized real FFN-down Q8 fixture (K6144). This is memory/compute
// integration qualification, not a claim that upstream model stages ran here.
#include "../system/fixture.h"
#include "bonsai2_test_fixture.h"
#include "bonsai2_projection_fixture.h"
#include <filesystem>
#include <fstream>
namespace bf=bonsai2_fixture;
namespace bp=bonsai2_projection_fixture;
static std::vector<uint8_t>read(const std::filesystem::path&p,size_t bytes){
    std::ifstream f(p,std::ios::binary|std::ios::ate);require(bool(f)&&size_t(f.tellg())==bytes,"fixture byte length");
    std::vector<uint8_t>v(bytes);f.seekg(0);require(bool(f.read(reinterpret_cast<char*>(v.data()),bytes)),"fixture read");return v;
}
struct Real:Sim{
    uint64_t exact=0,total_weight_bytes=0,total_dma_bytes=0;
    template<size_t N>void weightImage(const std::array<bp::Beat,N>&beats){
        require(weightIdle(),"real weight ownership");columns=unsigned(N/9*128);weight_memory.resize(N*64);
        for(auto&r:reader)r.index=0;
        for(unsigned p=0;p<4;++p)for(unsigned b=0;b<N;++b)std::memcpy(weight_memory.data()+(p*N+b)*16,beats[b].data()+p*16,16);
    }
    void load(unsigned region,unsigned offset,const void*data,unsigned bytes){
        const unsigned address=0x10000;require(address+bytes<=ddr.size(),"load staging extent");
        std::memcpy(ddr.data()+address,data,bytes);auto before=ddr;
        defaults();d.cfg_destination_region=region;d.cfg_destination_offset=offset;d.cfg_external_address=address;d.cfg_byte_count=bytes;
        start(4);finish();require(ddr==before,"DMA load modified DDR");std::memcpy(raw[region].data()+offset,data,bytes);total_dma_bytes+=bytes;
    }
    void run(bf::ModelWeights&w,unsigned cols,unsigned tokens,const std::filesystem::path&fixtures){
        const std::string prefix="layer"+std::to_string(w.layer)+"-tokens"+std::to_string(tokens);
        const unsigned blocks=cols/32,view=tokens==8?1:0;
        std::vector<float>input(size_t(tokens)*cols);
        if(cols==2048){auto data=read(fixtures/(prefix+"-rotation.f32"),input.size()*4);std::memcpy(input.data(),data.data(),data.size());}
        else{auto data=read(fixtures/(prefix+"-pack.q8"),size_t(tokens)*blocks*34);const auto*trait=ggml_get_type_traits(GGML_TYPE_Q8_0);require(trait&&trait->to_float,"Q8 fixture dequantizer");trait->to_float(data.data(),input.data(),input.size());}
        auto matrix=w.matrixRole(cols==2048?"ssm_out.weight":"ffn_down.weight");
        require(matrix.input_width==cols&&matrix.output_width==2048,"real system matrix geometry");
        std::vector<uint8_t>packed(size_t(tokens)*blocks*34),cpu(packed.size());
        const auto*q8trait=ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);require(q8trait&&q8trait->from_float,"CPU Q8 fixture oracle");q8trait->from_float(input.data(),cpu.data(),input.size());
        const uint64_t initial_cycle=cycle,initial_reads=weight_reads,initial_dma=total_dma_bytes;
        for(unsigned first=0;first<tokens;){
            unsigned count=std::min(tokens-first,cols==6144?4u:8u);load(0,0,input.data()+first*cols,count*cols*4);
            defaults();d.cfg_tokens=count;d.cfg_columns=cols;d.cfg_first_token=first;d.cfg_source_region=0;d.cfg_destination_region=view+2;d.cfg_destination_offset=0;
            start(2);finish();
            for(unsigned t=first;t<first+count;++t)for(unsigned b=0;b<blocks;++b){auto result=host(false,view+2,0,t,b);q8[view][t][b]=result;std::memcpy(packed.data()+(t*blocks+b)*34,result.data(),34);}
            first+=count;
        }
        require(packed==cpu,"DDR-loaded real input Q8 packing exact CPU bytes");
        std::vector<uint8_t>output(size_t(tokens)*8192);
        for(unsigned row=0;row<2048;row+=16){
            if(cols==2048){bp::Weights weights;require(bp::pack(matrix,row,weights),"real K2048 pack");weightImage(weights);}
            else{bp::WideWeights weights;require(bp::pack(matrix,row,weights),"real K6144 pack");weightImage(weights);}
            defaults();d.cfg_columns=cols;d.cfg_tokens=tokens;d.cfg_source_region=view+2;d.cfg_destination_region=0;d.cfg_destination_offset=row*4;d.cfg_output_stride=8192;
            start(3);finish();
            for(unsigned t=0;t<tokens;++t)for(unsigned packet=0;packet<4;++packet){auto result=host(false,0,t*8192+row*4+packet*16,0,0);
                for(unsigned lane=0;lane<4;++lane){uint32_t actual,expected;std::memcpy(&actual,result.data()+lane*4,4);require(bp::integerProjection(matrix,row+packet*4+lane,packed.data()+t*blocks*34,expected),"raw GGUF integer projection oracle");require(actual==expected,"DDR weights exact projection output");++exact;}
                std::memcpy(output.data()+t*8192+row*4+packet*16,result.data(),16);std::memcpy(raw[0].data()+t*8192+row*4+packet*16,result.data(),16);
            }
        }
        require(weight_reads-initial_reads==128*4*(cols/128*9),"exact real weight DDR byte count");
        const unsigned address=0xff0;auto expected_ddr=ddr;std::copy(output.begin(),output.end(),expected_ddr.begin()+address);
        defaults();d.cfg_source_region=0;d.cfg_source_offset=0;d.cfg_external_address=address;d.cfg_byte_count=unsigned(output.size());start(5);finish();
        require(ddr==expected_ddr,"DDR output values and all untouched bytes");total_dma_bytes+=output.size();verify();
        const uint64_t weight_bytes=(weight_reads-initial_reads)*16;total_weight_bytes+=weight_bytes;
        if(const char*directory=std::getenv("BONSAI2_OUTPUT_DIR")){std::filesystem::create_directories(directory);std::ofstream f(std::filesystem::path(directory)/(prefix+"-k"+std::to_string(cols)+".f32"),std::ios::binary);f.write(reinterpret_cast<const char*>(output.data()),output.size());require(bool(f),"write DDR output evidence");}
        std::printf("{\"layer\":%u,\"columns\":%u,\"tokens\":%u,\"stalls\":%u,\"cycles\":%llu,\"weight_ddr_bytes\":%llu,\"activation_ddr_bytes\":%llu,\"exact_outputs\":%u}\n",w.layer,cols,tokens,stalls,(unsigned long long)(cycle-initial_cycle),(unsigned long long)weight_bytes,(unsigned long long)(total_dma_bytes-initial_dma),tokens*2048);std::fflush(stdout);
    }
};
int main(int argc,char**argv){
    Verilated::commandArgs(argc,argv);require(argc==4,"usage: system-real MODEL FULL_GROUP_OUTPUTS WIDE_OUTPUTS");llama_backend_init();Real s;
    if(const char*setting=std::getenv("BONSAI2_STALLS")){require(std::strcmp(setting,"0")==0||std::strcmp(setting,"1")==0,"stall mode");s.stalls=std::strcmp(setting,"1")==0;}
    for(unsigned layer:{0u,22u}){bf::ModelWeights w(argv[1],layer);for(unsigned cols:{2048u,6144u})for(unsigned tokens:{1u,8u})s.run(w,cols,tokens,argv[cols==2048?2:3]);}
    std::printf("PASS real-model system DDR cases=8 exact_outputs=%llu weight_ddr_bytes=%llu activation_ddr_bytes=%llu checked_canary_bytes=%llu\n",(unsigned long long)s.exact,(unsigned long long)s.total_weight_bytes,(unsigned long long)s.total_dma_bytes,(unsigned long long)s.checked_bytes);llama_backend_free();
}
