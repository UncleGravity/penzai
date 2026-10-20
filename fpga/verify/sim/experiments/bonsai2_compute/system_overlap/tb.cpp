#include "Vbonsai2_system_overlap_sim.h"
#include "verilated.h"
#include "../dma/axi_fixture.h"
#include "../gdn_stream_service/fixture.h"
#include "dma_pins.h"
#include <map>
struct Range {unsigned region,offset;std::vector<uint8_t> bytes;unsigned committed=0;};
struct Overlap : AxiFixture {
 Vbonsai2_system_overlap_sim d;DmaPins dma{d};
 std::array<std::vector<uint8_t>,2> shadow{std::vector<uint8_t>(98304),std::vector<uint8_t>(65536)};
 std::vector<Range> ranges;std::map<uint32_t,unsigned> pending;
 Config cfg;Tile expected;Packed packed{};uint32_t next_tag=1,gdn_tag=0;unsigned groups=0,completed=0,rejected=0,cancellations=0;uint64_t physical=0,overlap_cycles=0,group_start=0;
 bool grouping=false,held_done=false;uint32_t held_tag=0;unsigned held_status=0;
 void tick(){
  d.clk=0;driveAxi(dma);d.eval();sampleAxi(dma);
  require(!d.m_axi_weight_arvalid,"GDN/DMA unexpectedly fetched weights");
  if(d.rst_n&&!d.clear){
   if(grouping)require(!d.host_req_ready,"host entered active group lease");
   if(held_done)require(d.done_valid&&d.done_tag==held_tag&&d.done_status==held_status,"held completion owner/payload changed");
   held_done=d.done_valid&&!d.done_ready;held_tag=d.done_tag;held_status=d.done_status;
   if(d.done_valid&&d.done_ready){auto it=pending.find(d.done_tag);require(it!=pending.end(),"unexpected/duplicate completion tag");if(d.done_status!=it->second)std::fprintf(stderr,"tag%u status%u expected%u groups%u gdnstate%u gdnstatus%u schema%u\n",d.done_tag,d.done_status,it->second,groups,d.gdn_state,d.gdn_status,d.compute_schema);require(d.done_status==it->second,"completion status");pending.erase(it);++completed;}
   overlap_cycles+=d.local_busy==3;
  }else held_done=false;
  for(unsigned r=0;r<2;++r)if(d.physical_valid&(1u<<r)){
   unsigned off=(d.physical_offset>>(17*r))&0x1ffff;require(off+16<=shadow[r].size(),"physical write bounds");std::array<uint8_t,16> bytes{};for(unsigned i=0;i<16;++i)bytes[i]=d.physical_data[r*4+i/4]>>(8*(i%4));
   if(grouping){Range*owner=nullptr;for(auto&x:ranges)if(x.region==r&&off>=x.offset&&off+16<=x.offset+x.bytes.size()){require(!owner,"ambiguous physical owner");owner=&x;}require(owner,"physical write outside group footprints");require(std::equal(bytes.begin(),bytes.end(),owner->bytes.begin()+off-owner->offset),"physical output differs from reference");++owner->committed;}
   std::copy(bytes.begin(),bytes.end(),shadow[r].begin()+off);++physical;
  }
  d.clk=1;d.eval();retireAxi(dma);d.clk=0;d.eval();++cycle;
 }
 template<class P>void wait(P p,const char*message,unsigned limit=50000){for(unsigned n=0;!p();++n){if(n==limit)std::fprintf(stderr,"timeout %s cycle%llu gdnstate%u phase%u busy%u local%u pending%zu\n",message,(unsigned long long)cycle,d.gdn_state,d.gdn_phase,d.busy,d.local_busy,pending.size());require(n<limit,message);tick();}}
 Overlap(){d.rst_n=0;tick();tick();d.rst_n=1;tick();require(d.protocol_version==2,"protocol");for(unsigned r=0;r<2;++r)for(unsigned off=0;off<shadow[r].size();off+=16){std::array<uint8_t,16>x{};for(unsigned i=0;i<16;++i)x[i]=(off+i)*13^(off>>8)^(r*73);host(true,r,off,x.data());}}
 std::array<uint8_t,16> host(bool write,unsigned region,unsigned off,const uint8_t*bytes=nullptr){
  require(!grouping,"host in group");d.cfg_parallel=0;d.host_req_control=(uint64_t(write)<<60)|(uint64_t(region)<<58)|(uint64_t(off)<<32)|next_tag++;
  for(unsigned i=0;i<9;++i)d.host_req_data[i]=0;if(write)put(d.host_req_data,bytes,16);d.host_req_valid=1;d.eval();wait([&]{return d.host_req_ready;},"host ready");tick();d.host_req_valid=0;wait([&]{return d.host_rsp_valid;},"host response");require(d.host_rsp_status==0&&d.host_rsp_tag==uint32_t(d.host_req_control),"host identity");auto out=get(d.host_rsp_data);d.host_rsp_ready=1;tick();d.host_rsp_ready=0;tick();return out;
 }
 void load(unsigned region,unsigned off,const void*data,unsigned bytes){auto p=static_cast<const uint8_t*>(data);for(unsigned n=0;n<bytes;n+=16)host(true,region,off+n,p+n);}
 void prepare(Tile c,Config config){
  expected=rounded(c);cfg=config;packed=encode(expected.expected);load(cfg.spans[0].region,cfg.spans[0].offset,expected.q.data(),512);load(cfg.spans[1].region,cfg.spans[1].offset,expected.k.data(),512);load(cfg.spans[2].region,cfg.spans[2].offset,expected.values.data(),64);
  auto state=encode(expected.state);load(cfg.spans[3].region,cfg.spans[3].offset,state.data(),4096);std::array<uint32_t,32>gates{};gates.fill(bits(.25f));gates[cfg.head]=expected.decay;gates[16+cfg.head]=expected.beta;load(cfg.spans[5].region,cfg.spans[5].offset,gates.data(),128);
 }
 void start(unsigned invalid_byte_count=0){
  ranges.clear();ranges.push_back({cfg.spans[3].region,cfg.spans[3].offset,std::vector<uint8_t>(packed.begin(),packed.end())});auto bytes=reinterpret_cast<const uint8_t*>(expected.answers.data());ranges.push_back({cfg.spans[4].region,cfg.spans[4].offset,std::vector<uint8_t>(bytes,bytes+64)});
  d.cfg_parallel=0;d.cfg_external_address=0;d.cfg_byte_count=invalid_byte_count;d.cfg_op=7;d.cfg_tag=gdn_tag=next_tag++;d.cfg_tokens=1;d.cfg_columns=0;d.cfg_regions=0;std::fill_n(d.cfg_offsets.data(),4,0u);std::fill_n(d.cfg_parameters.data(),8,0u);d.cfg_parameters[0]=cfg.head;
  for(unsigned i=0;i<6;++i){d.cfg_regions|=cfg.spans[i].region<<(i*2);unsigned pos=i*17;uint64_t value=uint64_t(cfg.spans[i].offset)<<(pos%32);d.cfg_offsets[pos/32]|=uint32_t(value);if(pos/32<3)d.cfg_offsets[pos/32+1]|=value>>32;}
  d.eval();wait([&]{return d.cfg_ready;},"main GDN admission");pending[gdn_tag]=invalid_byte_count?3:0;d.cfg_valid=1;group_start=cycle;tick();d.cfg_valid=0;d.group_hold=1;grouping=true;d.cfg_regions=0xfff;std::fill_n(d.cfg_offsets.data(),4,~0u);std::fill_n(d.cfg_parameters.data(),8,~0u);d.cfg_parallel=1;
 }
 uint32_t side(bool store,unsigned region,unsigned off,unsigned bytes,uint64_t address,unsigned status=0,unsigned opcode=255){
  d.cfg_parallel=1;d.cfg_op=opcode==255?(store?5:4):opcode;d.cfg_tag=next_tag++;d.cfg_external_address=address;d.cfg_byte_count=bytes;d.cfg_source_region=d.cfg_destination_region=region;d.cfg_source_offset=d.cfg_destination_offset=off;
  d.eval();wait([&]{return d.cfg_ready;},"parallel admission");uint32_t tag=d.cfg_tag;read_index=0;pending[tag]=status;
  if(!store&&!status)ranges.push_back({region,off,std::vector<uint8_t>(ddr.begin()+ddrOffset(address,bytes),ddr.begin()+ddrOffset(address,bytes)+bytes)});
  d.cfg_valid=1;tick();d.cfg_valid=0;d.cfg_external_address=~uint64_t(0);d.cfg_source_region=d.cfg_destination_region=3;d.cfg_source_offset=d.cfg_destination_offset=d.cfg_byte_count=131071;d.cfg_tag=~tag;d.cfg_op=255;if(status==0x83)++rejected;return tag;
 }
 void consume(uint32_t tag){d.done_ready=1;wait([&]{return !pending.count(tag);},"tagged completion");d.done_ready=0;}
 void end(bool complete=true){d.done_ready=1;wait([&]{return pending.empty();},"all group completions");d.done_ready=0;if(groups<4)std::printf("{\"kind\":\"overlap_group\",\"group\":%u,\"axi_stalls\":%s,\"cfg_to_all_completions_consumed_cycles\":%llu}\n",groups,stalls?"true":"false",(unsigned long long)(cycle-group_start));for(unsigned n=0;n<7;++n){tick();require(!d.host_req_ready,"held group lease released host");}if(complete)for(auto&r:ranges)require(r.committed*16==r.bytes.size(),"missing or duplicate physical commits");d.group_hold=0;d.cfg_parallel=0;grouping=false;wait([&]{return !d.busy&&d.cfg_ready;},"group release");++groups;}
 void verify(){for(unsigned r=0;r<2;++r)for(unsigned off=0;off<shadow[r].size();off+=16){auto got=host(false,r,off);require(std::equal(got.begin(),got.end(),shadow[r].begin()+off),"full raw shadow/canary");}d.check_canaries=1;tick();d.check_canaries=0;}
 void cancel(){
  d.clear=1;tick();d.clear=0;d.group_hold=0;d.cfg_parallel=0;pending.clear();
  for(unsigned n=0;n<7;++n){tick();require(!d.cfg_ready&&!d.host_req_ready&&!d.done_valid,"clear released AXI quarantine");}
  hold_ar=hold_aw=hold_w=hold_b=false;wait([&]{require(!d.done_valid,"stale completion after clear");return d.cfg_ready;},"clear drain");grouping=false;ranges.clear();require(!read_active&&!write_active&&!b_pending&&!d.local_busy,"clear left ownership");++cancellations;
 }
};
int main(int argc,char**argv){try{Verilated::commandArgs(argc,argv);require(argc==2,"usage: overlap REAL16");auto real=read(argv[1]);Overlap s;auto tile=real[768];
 for(bool held:{false,true}){s.d.cfg_parallel=1;s.d.group_hold=held;s.d.cfg_valid=1;for(unsigned n=0;n<7;++n){s.tick();require(!s.d.cfg_ready&&!s.d.m_axi_dma_arvalid&&!s.d.m_axi_dma_awvalid,"parallel admission without captured GDN lease");}s.d.cfg_valid=0;s.d.group_hold=0;s.d.cfg_parallel=0;s.tick();}
 for(bool stalls:{false,true}){
  s.stalls=stalls;Config a;s.prepare(tile,a);auto input=encode(rounded(tile).state);std::copy(input.begin(),input.end(),s.ddr.begin()+0x9000);s.start();s.side(false,0,86016,4096,0x9000);s.end();s.verify();
  Config b;b.spans[3].offset=86016;s.prepare(tile,b);auto stored=std::vector<uint8_t>(s.shadow[0].begin()+81920,s.shadow[0].begin()+86016);s.start();auto first=s.side(true,0,81920,4096,0x5000);s.consume(first);s.side(false,0,81920,4096,0x9000);s.end();require(std::equal(stored.begin(),stored.end(),s.ddr.begin()+0x5000),"pingpong store payload");s.verify();
 }
 // Whole-view lease must survive gaps in native traffic and GDN completion.
 for(bool after_done:{false,true})for(bool store:{false,true})for(unsigned view=0;view<6;++view){
  s.prepare(tile,Config{});s.start();if(after_done)s.consume(s.gdn_tag);else s.wait([&]{return s.d.gdn_phase==5&&s.d.gdn_state==7&&!s.d.local_busy;},"GDN arithmetic gap");
  auto target=s.cfg.spans[view];bool conflict=!store||view==3||view==4;auto ar=s.ar_count,aw=s.aw_count;auto bytes=std::vector<uint8_t>(s.shadow[target.region].begin()+target.offset,s.shadow[target.region].begin()+target.offset+16);
  auto tag=s.side(store,target.region,target.offset,16,0x3000,conflict?0x83:0);s.consume(tag);if(conflict)require(ar==s.ar_count&&aw==s.aw_count,"lease conflict emitted DMA traffic");else require(std::equal(bytes.begin(),bytes.end(),s.ddr.begin()+0x3000),"read-only alias store payload");s.end();
 }
 s.prepare(tile,Config{});s.start();auto ar=s.ar_count,aw=s.aw_count;s.side(false,0,86016,16,0x3000,0x83,6);s.end();require(ar==s.ar_count&&aw==s.aw_count,"parallel compute emitted traffic");
 // Hold GDN completion, then let the slower DMA finish: the advertised owner
 // must stay stable until accepted even when another completion becomes ready.
 s.prepare(tile,Config{});s.start();s.hold_ar=true;s.side(false,0,86016,4096,0x9000);s.d.cfg_valid=1;for(unsigned n=0;n<7;++n){s.tick();require(!s.d.cfg_ready,"second parallel DMA admitted");}s.d.cfg_valid=0;s.wait([&]{return s.d.done_valid&&s.d.done_tag==s.gdn_tag;},"held GDN result");for(unsigned n=0;n<9;++n)s.tick();s.hold_ar=false;for(unsigned n=0;n<1000;++n)s.tick();require(s.d.done_tag==s.gdn_tag,"late DMA stole held result");s.end();
 // First a DMA error while GDN continues, then a clean recovery group.
 for(bool store:{false,true}){s.prepare(tile,Config{});s.start();if(store)s.write_fault=true;else s.read_fault=2;
  if(!store)s.ranges.push_back({0,86016,std::vector<uint8_t>(s.ddr.begin()+0x9000,s.ddr.begin()+0xa000)});
  s.side(store,0,86016,4096,0x9000,0x12);s.end(false);require(s.ranges[0].committed==256&&s.ranges[1].committed==4,"DMA error interrupted independent GDN result");s.write_fault=false;s.read_fault=-1;s.prepare(tile,Config{});s.start();s.end();}
 // GDN failure still retains the group lease while an accepted DMA drains.
 s.prepare(tile,Config{});auto corrupt=s.host(false,0,81920);corrupt[0]=0;corrupt[1]=0x7e;s.host(true,0,81920,corrupt.data());s.start();s.pending[s.gdn_tag]=9;s.hold_ar=true;auto fault_side=s.side(false,0,86016,4096,0x9000);s.consume(s.gdn_tag);require(s.pending.count(fault_side)&&!s.d.host_req_ready,"GDN fault released pending DMA lease");s.hold_ar=false;s.end(false);require(s.ranges[0].committed==0&&s.ranges[1].committed==0&&s.ranges[2].committed==256,"faulted GDN publication/DMA drain");s.prepare(tile,Config{});s.start();s.end();
 // The lease is captured with the primary descriptor. A follower accepted in
 // SIZE precedes the primary's observed validation error and must still drain;
 // a held fault result or CLEAR must not release its advertised AXI request.
 for(bool clear:{false,true}){
  s.prepare(tile,Config{});s.start(1);require(!s.d.done_valid&&s.cycle-s.group_start==1,"primary fault published before setup");
  s.hold_ar=true;auto follower=s.side(false,0,86016,16,0x3000);require(!s.d.done_valid&&s.cycle-s.group_start==2,"follower was not accepted during SIZE");
  s.wait([&]{return s.d.m_axi_dma_arvalid&&s.d.done_valid&&s.d.done_tag==s.gdn_tag;},"invalid primary plus held follower AR");
  for(unsigned n=0;n<9;++n){s.tick();require(s.d.done_status==3&&s.pending.count(follower)&&!s.d.host_req_ready,"invalid primary lost held completion or lease");}
  require(s.ranges[0].committed==0&&s.ranges[1].committed==0,"invalid primary published GDN data");
  if(clear)s.cancel();
  else{s.consume(s.gdn_tag);require(s.pending.count(follower)&&!s.d.host_req_ready,"primary validation error released follower");s.hold_ar=false;s.end(false);require(s.ranges[2].committed==1,"accepted pre-fault follower failed to drain");}
  s.prepare(tile,Config{});s.start();s.end();
 }
 for(unsigned point=0;point<4;++point){s.prepare(tile,Config{});s.start();bool store=point!=0;s.hold_ar=point==0;s.hold_aw=point==1;s.hold_w=point==2;s.hold_b=point==3;s.side(store,0,86016,16,0x3000);s.wait([&]{return point==0?s.d.m_axi_dma_arvalid:point==1?s.d.m_axi_dma_awvalid:point==2?s.d.m_axi_dma_wvalid:s.b_pending;},"held cancellation point");s.cancel();s.prepare(tile,Config{});s.start();s.end();}
 s.verify();require(s.overlap_cycles>0,"no actual native stream overlap");std::printf("{\"status\":\"PASS\",\"groups\":%u,\"completions\":%u,\"lease_rejections\":%u,\"cancellations\":%u,\"physical_writes\":%llu,\"both_local_clients_busy_cycles\":%llu,\"dma_AR\":%llu,\"dma_AW\":%llu,\"cycles\":%llu}\n",s.groups,s.completed,s.rejected,s.cancellations,(unsigned long long)s.physical,(unsigned long long)s.overlap_cycles,(unsigned long long)s.ar_count,(unsigned long long)s.aw_count,(unsigned long long)s.cycle);
}catch(const std::exception&e){std::fprintf(stderr,"SYSTEM OVERLAP FAIL: %s\n",e.what());return 1;}}
