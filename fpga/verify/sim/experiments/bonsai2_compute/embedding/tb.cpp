#include "Vbonsai2_embedding.h"
#include "Vbonsai2_embedding___024root.h"
#include "verilated.h"
#include "../../../../../../host/llama/bonsai2_projection_fixture.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <vector>
namespace bp=bonsai2_projection_fixture;
namespace b2=penzai::experimental::bonsai2;
static void check(bool b,const char*s){if(!b){std::fprintf(stderr,"FAIL %s\n",s);std::exit(1);}}
static float f32(uint32_t u){float f;std::memcpy(&f,&u,4);return f;}
static uint32_t widen(uint16_t h){unsigned e=(h>>10)&31;check(e!=31,"oracle finite scale");return (uint32_t(h&0x8000)<<16)|(e?((e+112)<<23)|(uint32_t(h&1023)<<13):0);}
static void read(std::ifstream&f,void*p,size_t n){f.read(static_cast<char*>(p),n);check(bool(f),"fixture read");}
struct Group {std::array<uint8_t,9216>raw{};bp::Weights packed{};std::vector<uint32_t>official;};
struct Data {
    std::map<unsigned,Group> groups;bool real=false;uint64_t official_values=0;double max_official=0;
    Data(){for(unsigned key:{0u,1u,100u,1024u,15519u}){
        auto &g=groups[key];for(unsigned row=0;row<16;++row)for(unsigned b=0;b<32;++b){
            auto*p=g.raw.data()+row*576+b*18;uint16_t scale=uint16_t(0x3000+((key+row*71+b*13)%2000));p[0]=scale&255;p[1]=scale>>8;
            for(unsigned d=0;d<64;++d)p[2+d/4]|=uint8_t(((d+row+b)%3)<<((d%4)*2));
        }pack(g);
    }}
    void pack(Group&g){b2::Matrix m{b2::Format::q2_0_g64,g.raw.data(),g.raw.size(),2048,16};check(bp::pack(m,0,g.packed),"fixture packing");}
    void load(const char*path){std::ifstream f(path,std::ios::binary);check(bool(f),"fixture open");uint32_t h[3];read(f,h,sizeof(h));check(h[0]==0x45423230&&h[1]==1&&h[2]==5,"embedding fixture header");groups.clear();
        for(unsigned i=0;i<h[2];++i){uint32_t key;read(f,&key,4);check(key<15520&&groups.count(key)==0,"fixture group");auto &g=groups[key];read(f,g.raw.data(),g.raw.size());g.official.resize(32768);read(f,g.official.data(),g.official.size()*4);pack(g);}
        std::array<float,2048>signs;read(f,signs.data(),sizeof(signs));for(auto x:signs)check(x==1||x==-1,"inverse embedding sign provenance");char extra;check(!f.read(&extra,1),"fixture trailing bytes");real=true;
    }
    std::array<uint32_t,4> fetch(uint64_t address,uint64_t base){check(address>=base&&address-base<143032320&&(address&15)==0,"embedding DDR bounds");
        uint64_t offset=address-base,linear_group=offset/144;unsigned beat=(offset%144)/16,group=linear_group%16,linear_row=linear_group/16,port=linear_row%4,key=linear_row/4;
        auto it=groups.find(key);check(port<4&&it!=groups.end(),"read from unbound row group");std::array<uint32_t,4> result;std::memcpy(result.data(),it->second.packed[group*9+beat].data()+port*16,16);return result;
    }
    std::vector<uint32_t> row(unsigned token){auto it=groups.find(token/16);check(it!=groups.end(),"unbound token");const auto&g=it->second;const auto*p=g.raw.data()+(token%16)*576;std::vector<uint32_t>result(2048);
        for(unsigned i=0;i<2048;++i){const auto*b=p+(i/64)*18;uint32_t scale=widen(uint16_t(b[0])|(uint16_t(b[1])<<8));unsigned code=(b[2+(i%64)/4]>>((i%4)*2))&3;check(code<3,"reserved oracle code");result[i]=code==1?0:scale^(code==0?0x80000000u:0);
            if(real){const auto expected=g.official[(token%16)*2048+i];max_official=std::max(max_official,std::abs(double(f32(result[i]))-f32(expected)));++official_values;check(result[i]==expected,"official Q2 dequantization differs");}
        }return result;
    }
};
struct Sim {
    Vbonsai2_embedding d;Data &data;
    std::array<std::vector<uint32_t>,2> memory{std::vector<uint32_t>(24576),std::vector<uint32_t>(16384)},expected;
    std::array<uint32_t,9> scratch_response{};std::array<uint32_t,4> reader_data{};
    std::array<uint32_t,8> ids{};unsigned tokens=0,dest=1,offset=0;
    uint64_t base=0x100000,cycles=0,cases=0,cancels=0,read_commands=0,write_commands=0,total_reads=0,total_writes=0,quarantine_cycles=0;
    uint32_t tag=0,scratch_tag=0,scratch_status=0;
    bool stalls=false,scratch_pending=false,held_read=false,held_write=false,last_cfg=false;
    unsigned scratch_delay=0,reader_state=0,reader_delay=0,read_fault_at=0,read_fault_kind=0,write_fault_at=0,write_fault_kind=0,active_fault=0;
    uint64_t held_address=0,held_control=0;std::array<uint32_t,9>held_payload{};
    explicit Sim(Data&data):data(data){d.rst_n=0;step();step();d.rst_n=1;step();}
    void low(){d.clk=0;d.eval();}
    void step(){
        if(!d.rst_n){reader_state=0;scratch_pending=false;held_read=held_write=false;}
        if(d.clear){scratch_pending=false;held_read=held_write=false;}
        low();
        if(d.read_abort&&reader_state&&reader_state!=4){reader_state=4;reader_delay=9;}
        d.read_cmd_ready=d.rst_n&&!d.read_abort&&reader_state==0&&(!stalls||cycles%5!=1);
        d.read_busy=reader_state==1||reader_state==2||reader_state==4;
        d.read_valid=reader_state==2;d.read_done_valid=reader_state==3;
        d.read_done_error=active_fault==6||active_fault==7;d.read_done_status=d.read_done_error?9:0;
        d.read_error=active_fault==1;d.read_last=active_fault!=2;
        for(unsigned i=0;i<16;++i)d.read_data[i]=i<4?reader_data[i]:0;
        if(active_fault==3)d.read_data[4]=1;
        d.mem_req_ready=d.rst_n&&!d.clear&&!scratch_pending&&(!stalls||cycles%7>=2);
        d.mem_rsp_valid=d.rst_n&&!d.clear&&scratch_pending&&scratch_delay==0;
        d.mem_rsp_tag=scratch_tag;d.mem_rsp_status=scratch_status;for(unsigned i=0;i<9;++i)d.mem_rsp_data[i]=scratch_response[i];low();
        if(held_read&&!d.read_abort)check(d.read_cmd_valid&&d.read_cmd_base_addr==held_address,"held reader command");
        held_read=d.read_cmd_valid&&!d.read_cmd_ready;held_address=d.read_cmd_base_addr;
        if(held_write){check(d.mem_req_valid&&d.mem_req_control==held_control,"held scratch control");for(unsigned i=0;i<9;++i)check(d.mem_req_data[i]==held_payload[i],"held scratch payload");}
        held_write=d.mem_req_valid&&!d.mem_req_ready;held_control=d.mem_req_control;for(unsigned i=0;i<9;++i)held_payload[i]=d.mem_req_data[i];
        last_cfg=d.cfg_valid&&d.cfg_ready;
        bool cmd=d.read_cmd_valid&&d.read_cmd_ready,beat=d.read_valid&&d.read_ready,terminal=d.read_done_valid&&d.read_done_ready;
        bool write=d.mem_req_valid&&d.mem_req_ready,ack=d.mem_rsp_valid&&d.mem_rsp_ready;
        const uint64_t address=d.read_cmd_base_addr,control=d.mem_req_control;std::array<uint32_t,9>payload{};for(unsigned i=0;i<9;++i)payload[i]=d.mem_req_data[i];
        if(cmd)check(d.read_cmd_port_mask==1&&d.read_cmd_port_beats==1&&!scratch_pending,"reader count or exclusive store ownership");
        d.clk=1;d.eval();++cycles;
        if(reader_state==4){if(reader_delay)--reader_delay;else reader_state=0;}
        else if(reader_state==1){if(reader_delay)--reader_delay;else reader_state=(active_fault==7||active_fault==8)?3:2;}
        else if(beat)reader_state=3;else if(terminal)reader_state=0;
        if(cmd){++read_commands;++total_reads;reader_data=data.fetch(address,base);active_fault=read_commands==read_fault_at?read_fault_kind:0;
            if(active_fault==4)reader_data.fill(0x7e007e00);if(active_fault==5)reader_data.fill(0xffffffff);
            reader_state=1;reader_delay=stalls?unsigned(cycles%6)+1:0;
        }
        if(ack)scratch_pending=false;else if(scratch_pending&&scratch_delay)--scratch_delay;
        if(write){++write_commands;++total_writes;check(!scratch_pending&&reader_state==0,"scratch/reader ownership overlap");unsigned r=(control>>58)&3,a=(control>>32)&0x1ffff;
            check((control>>61)==0&&((control>>60)&1)&&((control>>49)&0x1ff)==0&&uint32_t(control)==tag&&r==dest&&a==offset+(write_commands-1)*16&&a+16<=memory[r].size()*4,"flat store address/order");
            for(unsigned i=4;i<9;++i)check(payload[i]==0,"store padding");for(unsigned i=0;i<4;++i)memory[r][a/4+i]=payload[i];
            scratch_response.fill(0);scratch_tag=tag;scratch_status=0;
            if(write_commands==write_fault_at){if(write_fault_kind==1)scratch_status=7;else if(write_fault_kind==2)scratch_tag^=1;else scratch_response[8]=1;}
            scratch_pending=true;scratch_delay=stalls?unsigned(cycles%4)+1:0;
        }
    }
    void setup(unsigned count,unsigned variant=0){tokens=count;ids.fill(0);const unsigned groups[]={0,1,100,1024,15519};
        for(unsigned i=0;i<count;++i)ids[i]=groups[(variant+i)%5]*16+((variant*3+i*5)%16);
        for(unsigned r=0;r<2;++r)for(size_t i=0;i<memory[r].size();++i)memory[r][i]=0x41aa0000^(r<<17)^uint32_t(i*31);
        expected=memory;for(unsigned i=0;i<count;++i){auto row=data.row(ids[i]);std::copy(row.begin(),row.end(),expected[dest].begin()+offset/4+i*2048);}
    }
    void configure(){d.cfg_tokens=tokens;for(unsigned i=0;i<8;++i)d.cfg_token_ids[i]=ids[i];d.cfg_table_address=base;d.cfg_destination_region=dest;d.cfg_destination_offset=offset;}
    void start(){low();check(!scratch_pending&&reader_state==0,"launch readiness");read_commands=write_commands=0;d.done_ready=0;d.cfg_tag=++tag;d.cfg_valid=1;for(unsigned age=0;;++age){check(age<20,"configuration handshake watchdog");step();if(last_cfg)break;}d.cfg_valid=0;
        d.cfg_tokens=0;d.cfg_table_address=0;d.cfg_destination_offset=131071;d.cfg_tag=0xdeadbeef;for(unsigned i=0;i<8;++i)d.cfg_token_ids[i]=0xffffffff;
    }
    void finish(unsigned status){for(unsigned age=0;!d.done_valid;++age){if(age==300000)std::fprintf(stderr,"watchdog tag%u reads%llu writes%llu readerstate%u busy%u done%u cfgready%u\n",tag,(unsigned long long)read_commands,(unsigned long long)write_commands,reader_state,unsigned(d.read_busy),unsigned(d.done_valid),unsigned(d.cfg_ready));check(age<300000,"embedding watchdog");step();low();}
        if(d.done_status!=status)std::fprintf(stderr,"tag%u expectedstatus%u got%u reads%llu writes%llu\n",tag,status,unsigned(d.done_status),(unsigned long long)read_commands,(unsigned long long)write_commands);
        check(d.done_status==status&&d.done_tag==tag&&!scratch_pending&&reader_state==0,"completion status/drain");
        for(unsigned i=0;i<7;++i){step();low();check(d.done_valid&&d.done_tag==tag&&d.done_status==status&&!d.cfg_ready&&!d.mem_req_valid&&!d.read_cmd_valid,"held completion");}
        if(!status){check(memory==expected,"raw scalar oracle and full arena canaries");check(read_commands==tokens*144&&write_commands==tokens*512,"embedding access counts");}
        else for(unsigned r=0;r<2;++r)for(size_t i=0;i<memory[r].size();++i)if(r!=dest||i<offset/4||i>=offset/4+tokens*2048)check(memory[r][i]==expected[r][i],"error wrote outside output");
        d.done_ready=1;step();d.done_ready=0;low();check(!d.done_valid&&!d.busy,"completion release");++cases;
    }
    void run(unsigned count,unsigned variant=0,unsigned status=0){setup(count,variant);configure();start();finish(status);}
    void cancel(bool reset){auto before=memory;d.clear=!reset;d.rst_n=!reset;step();d.clear=0;d.rst_n=1;
        for(unsigned age=0;age<40;++age){step();low();check(!d.done_valid&&!d.mem_req_valid&&!d.read_cmd_valid,"canceled operation emitted traffic");if(reader_state){++quarantine_cycles;check(!d.cfg_ready,"admitted while reader draining");}if(d.cfg_ready)break;check(age+1<40,"clear drain timeout");}
        check(memory==before&&d.cfg_ready&&!scratch_pending&&reader_state==0,"clear changed payload or retained ownership");++cancels;
    }
};
int main(int argc,char**argv){Verilated::commandArgs(argc,argv);Data data;if(argc>1)data.load(argv[1]);Sim s(data);
    for(unsigned t=1;t<=8;++t)for(unsigned variant=0;variant<5;++variant){s.stalls=false;s.run(t,variant);auto clean=s.memory;s.stalls=true;s.run(t,variant);check(clean==s.memory,"stalls changed lookup");}
    s.dest=0;s.offset=32768;s.run(8);s.dest=1;s.offset=65536-8192;s.run(1,4);s.offset=0;
    s.base=(uint64_t(1)<<40)-143032320;s.run(1,4);s.base=0x100000;
    for(unsigned fault=0;fault<11;++fault){s.setup(1);s.configure();unsigned status=3;
        if(fault==0)s.d.cfg_tokens=0;else if(fault==1)s.d.cfg_tokens=9;else if(fault==2)s.d.cfg_token_ids[0]=248320;else if(fault==3)s.d.cfg_token_ids[1]=1;
        else if(fault==4)s.d.cfg_destination_region=2;else if(fault==5)s.d.cfg_table_address=0;else if(fault==6){s.d.cfg_table_address|=16;status=1;}
        else if(fault==7){s.d.cfg_destination_offset=1;status=1;}else if(fault==8){s.d.cfg_table_address=(uint64_t(1)<<40)-143032320+64;status=2;}
        else if(fault==9){s.d.cfg_table_address=uint64_t(1)<<40;status=2;}else {s.d.cfg_destination_offset=65536-8192+16;status=2;}
        s.start();s.finish(status);check(s.read_commands==0&&s.write_commands==0,"bad config caused I/O");}
    for(unsigned at:{1u,73u,144u})for(unsigned mode:{1u,2u,3u,6u,7u,8u}){s.read_fault_at=at;s.read_fault_kind=mode;s.run(1,0,mode==6||mode==7?0x29:mode==8?0x22:0x10);check(s.read_commands==at,"read fault issued extra commands");}
    s.read_fault_at=1;s.read_fault_kind=4;s.run(1,0,0x14);s.read_fault_at=2;s.read_fault_kind=5;s.run(1,0,0x18);s.read_fault_at=0;
    for(unsigned at:{1u,257u,512u})for(unsigned mode=1;mode<=3;++mode){s.write_fault_at=at;s.write_fault_kind=mode;s.run(1,0,5);check(s.write_commands==at,"store fault issued extra stores");}s.write_fault_at=0;s.run(8,3);
    for(bool reset:{false,true})for(unsigned age:{0u,1u,2u,4u,6u,9u,15u,30u,80u,400u,1000u}){s.setup(2);s.configure();s.start();for(unsigned i=0;i<age;++i)s.step();s.cancel(reset);s.run(1);}
    s.setup(1);s.configure();s.start();while(!s.d.done_valid)s.step();s.cancel(false);s.run(1);
    check(s.quarantine_cycles>0,"reader quarantine was not exercised");
    std::printf("{\"embedding\":true,\"passed\":true,\"cases\":%llu,\"cancellations\":%llu,\"reader_quarantine_cycles\":%llu,\"reader_commands\":%llu,\"scratch_writes\":%llu,\"cycles\":%llu,\"official_values\":%llu,\"official_max_abs\":%.9g,\"inverse_transform_executed\":false,\"full_model_execution\":false}\n",(unsigned long long)s.cases,(unsigned long long)s.cancels,(unsigned long long)s.quarantine_cycles,(unsigned long long)s.total_reads,(unsigned long long)s.total_writes,(unsigned long long)s.cycles,(unsigned long long)data.official_values,data.max_official);
}
