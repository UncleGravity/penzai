#include "Vbonsai2_gdn_stream_sim.h"
#include "verilated.h"
#include "fixture.h"
struct Bench{
 Vbonsai2_gdn_stream_sim d;
 std::array<std::vector<uint32_t>,2> shadow{std::vector<uint32_t>(98304/4),std::vector<uint32_t>(65536/4)};
 uint64_t cycles=0,host_transfers=0,physical_writes=0,commands=0,launch_cycle=0,execution_cycles=0,max_execution_cycles=0,last_execution_cycles=0;
 uint32_t rng=0x567a9821,host_tag=1;bool active=false,stalls=false;unsigned issued=0,committed=0,written=0,read_beats=0,cancelled=0,faults=0;
 Config cfg;Tile expected;Packed packed{};
 bool held_write=false;std::array<uint32_t,4> held_data{};
 uint32_t random(){rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;return rng;}
 static uint32_t packed_word(const Packed&p,unsigned i){return uint32_t(p[i*4])|uint32_t(p[i*4+1])<<8|uint32_t(p[i*4+2])<<16|uint32_t(p[i*4+3])<<24;}
 void tick(){
  d.clk=0;d.allow_cfg=!stalls||random()%4!=0;d.allow_data=!stalls||random()%3!=0;d.allow_done=!stalls||random()%5!=0;d.eval();
  if(d.rst_n&&!d.clear){
   if(active)check(!d.host_req_ready,"host stole whole-service ownership");
   if(d.span_cfg_fire){check(active,"unowned span");unsigned phase=d.service_phase;unsigned role=phase<2?5:phase==2?2:phase==3?0:phase==4?1:phase<7?3:4;
    unsigned offset=cfg.spans[role].offset+(phase<2?((phase==1?64:0)+(cfg.head/4)*16):0),bytes=phase<2?16:cfg.spans[role].bytes;
    check(d.span_cfg_write==(phase>=6)&&d.span_cfg_region==cfg.spans[role].region&&d.span_cfg_offset==offset&&d.span_cfg_bytes==bytes,"span descriptor");++issued;
   }
   if(d.span_wfire){check(active,"unowned service write");for(unsigned w=0;w<4;++w){auto x=written<256?packed_word(packed,written*4+w):expected.answers[(written-256)*4+w];check(d.span_wdata[w]==x,"service state/attention output mismatch");}++written;}
   read_beats+=d.span_rfire;
  }
  for(unsigned r=0;r<2;++r)if(d.physical_valid&(1u<<r)){
   unsigned off=(d.physical_offset>>(17*r))&0x1ffff;check(off%16==0&&off+16<=shadow[r].size()*4,"physical bounds");
   if(active){unsigned role=committed<256?3:4;unsigned beat=committed<256?committed:committed-256;check(r==cfg.spans[role].region&&off==cfg.spans[role].offset+beat*16,"physical commit ordering/bounds");++committed;}
   for(unsigned w=0;w<4;++w)shadow[r][off/4+w]=d.physical_data[r*4+w];++physical_writes;
  }
  d.clk=1;d.eval();d.clk=0;d.eval();++cycles;
 }
 Bench(){d.rst_n=0;tick();tick();d.rst_n=1;tick();}
 std::array<uint32_t,4> host(bool write,unsigned region,unsigned offset,const uint32_t*words=nullptr){
  check(!active,"host while active");uint32_t tag=++host_tag;d.host_req_control=(uint64_t(write)<<60)|(uint64_t(region)<<58)|(uint64_t(offset)<<32)|tag;
  for(unsigned w=0;w<9;++w)d.host_req_data[w]=write&&w<4?words[w]:0;
  d.host_req_valid=1;for(unsigned n=0;;++n){check(n<100,"host request timeout");d.eval();bool fire=d.host_req_ready;tick();if(fire)break;}d.host_req_valid=0;
  for(unsigned n=0;!d.host_rsp_valid;++n){check(n<100,"host response timeout");tick();}check(d.host_rsp_tag==tag&&!d.host_rsp_status,"host response");std::array<uint32_t,4> out{};for(unsigned w=0;w<4;++w)out[w]=d.host_rsp_data[w];
  d.host_rsp_ready=1;tick();d.host_rsp_ready=0;tick();++host_transfers;return out;
 }
 void initialize(){for(unsigned r=0;r<2;++r)for(unsigned off=0;off<shadow[r].size()*4;off+=16){std::array<uint32_t,4>w{};for(unsigned i=0;i<4;++i)w[i]=0x37ac0000^(r<<25)^(off+i);host(true,r,off,w.data());}}
 void load(unsigned role,const uint32_t*words){auto s=cfg.spans[role];for(unsigned i=0;i<s.bytes/4;i+=4)host(true,s.region,s.offset+i*4,words+i);}
 void configure(Config c){cfg=c;d.cfg_tag=c.tag;d.cfg_head=c.head;d.cfg_regions=0;for(unsigned w=0;w<4;++w)d.cfg_offsets[w]=0;for(unsigned i=0;i<6;++i){d.cfg_regions|=c.spans[i].region<<(i*2);unsigned pos=i*17;uint64_t bits=uint64_t(c.spans[i].offset)<<(pos%32);d.cfg_offsets[pos/32]|=uint32_t(bits);if(pos/32<3)d.cfg_offsets[pos/32+1]|=bits>>32;}}
 void prepare(Tile c,Config config,bool persistent=false){
  c=rounded(c);config.tag=c.tag;configure(config);expected=c;packed=encode(c.expected);load(0,c.q.data());load(1,c.k.data());load(2,c.values.data());
  std::array<uint32_t,32> gates{};for(unsigned h=0;h<16;++h){gates[h]=bits(.125f);gates[h+16]=bits(.75f);}gates[cfg.head]=c.decay;gates[16+cfg.head]=c.beta;load(5,gates.data());
  auto input=encode(c.state);auto s=cfg.spans[3];for(unsigned beat=0;beat<256;++beat){std::array<uint32_t,4>w{};for(unsigned i=0;i<4;++i)w[i]=packed_word(input,beat*4+i);if(persistent){for(unsigned i=0;i<4;++i)check(shadow[s.region][s.offset/4+beat*4+i]==w[i],"carried physical state mismatch");}else host(true,s.region,s.offset+beat*16,w.data());}
 }
 void launch(){issued=committed=written=read_beats=0;check(d.cfg_ready,"cfg not ready");launch_cycle=cycles;d.cfg_valid=1;tick();d.cfg_valid=0;active=true;d.cfg_tag=~cfg.tag;d.cfg_regions=0xfff;d.cfg_head^=15;for(unsigned w=0;w<4;++w)d.cfg_offsets[w]=~0u;d.host_req_valid=1;}
 void finish(unsigned status=0){
  for(unsigned n=0;n<30000&&!d.done_valid;++n)tick();
  if(!d.done_valid||d.done_status!=status||d.done_tag!=cfg.tag){std::fprintf(stderr,"state=%u phase=%u done=%u status=%u expected=%u spans=%u writes=%u commits=%u\n",d.service_state,d.service_phase,d.done_valid,d.done_status,status,issued,written,committed);check(false,"service completion");}
  if(!status)check(issued==8&&written==260&&committed==260&&read_beats==326,"service physical extent/count");
  else ++faults;
  auto elapsed=cycles-launch_cycle;last_execution_cycles=elapsed;execution_cycles+=elapsed;max_execution_cycles=std::max(max_execution_cycles,elapsed);
  auto writes=physical_writes;for(unsigned n=0;n<9;++n){tick();check(d.done_valid&&d.done_status==status&&d.done_tag==cfg.tag&&writes==physical_writes,"held completion/drain");}
  d.host_req_valid=0;d.done_ready=1;tick();d.done_ready=0;active=false;tick();++commands;
  if(!status)for(unsigned role:{3u,4u}){auto s=cfg.spans[role];for(unsigned b=0;b<s.bytes/16;++b){auto got=host(false,s.region,s.offset+b*16);for(unsigned w=0;w<4;++w)check(got[w]==(role==3?packed_word(packed,b*4+w):expected.answers[b*4+w]),"state/attention physical readback");}}
 }
 void cancel(unsigned phase,unsigned after){for(unsigned n=0;;++n){check(n<30000,"cancel point");if(d.service_phase==phase&&(phase<6?read_beats:written)>=after)break;tick();}d.host_req_valid=0;d.clear=1;tick();d.clear=0;active=false;auto writes=physical_writes;for(unsigned n=0;n<25;++n)tick();check(!d.busy&&!d.done_valid&&writes==physical_writes,"stale work after clear");++cancelled;}
 void canaries(){for(unsigned r=0;r<2;++r)for(unsigned off=0;off<shadow[r].size()*4;off+=16){auto got=host(false,r,off);for(unsigned w=0;w<4;++w)check(got[w]==shadow[r][off/4+w],"arena canary");}d.check_canaries=1;tick();d.check_canaries=0;}
};
int main(int argc,char**argv){try{check(argc==2,"usage: stream-service REAL16_VECTORS");auto real=read(argv[1]);check(real.size()==3072,"real vector geometry");Bench b;b.initialize();
 for(unsigned head=0;head<16;++head){Config c;c.head=head;b.stalls=head&1;if(head&2)c.spans={{{1,0,512},{1,512,512},{1,1024,64},{0,94208,4096},{1,65472,64},{1,2048,128}}};b.prepare(real[768],c);b.launch();b.finish();}
 unsigned actual=0;for(unsigned i=0;i<real.size();++i){if(!((i/768)&1))continue;unsigned token=(i%768)/3,group=i%3;Config c;c.head=group==0?0:group==1?7:15;c.spans[3].offset=4096+group*4096;b.stalls=true;b.prepare(real[i],c,token!=0);b.launch();b.finish();++actual;}
 for(unsigned phase:{0u,3u,5u,6u,7u}){b.prepare(real[768],Config{});b.launch();b.cancel(phase,phase==6?12:phase==7?258:phase==5?90:phase==3?10:0);b.prepare(real[768],Config{});b.launch();b.finish();}
 for(unsigned inject:{1u,2u,3u,4u})for(unsigned phase:{0u,3u,5u,6u,7u}){if(inject==4&&phase>=6)continue;b.prepare(real[768],Config{});b.d.inject=inject;b.d.inject_phase=phase;b.launch();b.finish(inject==4?7:5);if(phase<6)check(b.committed==0,"pre-publication error wrote state");b.d.inject=0;}

 for(unsigned bad=0;bad<6;++bad){Config c;c.tag=0xabc000+bad;switch(bad){case 0:c.spans[0].region=2;break;case 1:c.spans[1].offset=1;break;case 2:c.spans[3].offset=98304-16;break;case 3:c.spans[4].offset=c.spans[3].offset;break;case 4:c.spans[5].region=1;c.spans[5].offset=65536-16;break;case 5:c.spans[3].offset=131056;break;}b.configure(c);b.launch();b.finish(bad==1?1:(bad==0||bad==3)?3:2);check(b.issued==0&&b.committed==0,"invalid descriptor touched memory");}
 for(unsigned error=0;error<5;++error){b.prepare(real[768],Config{});std::array<uint32_t,4>w{};
  if(error==0){auto off=b.cfg.spans[3].offset;w=b.host(false,0,off);w[0]=(w[0]&0xffff0000)|0x7e00;b.host(true,0,off,w.data());}
  if(error==1){w=b.host(false,0,b.cfg.spans[0].offset);w[0]=0x7fc00000;b.host(true,0,b.cfg.spans[0].offset,w.data());}
  if(error==2){std::array<uint32_t,128> keys;keys.fill(0x7f7fffff);b.load(1,keys.data());w.fill(0x7bff7bff);for(unsigned beat=0;beat<256;++beat)b.host(true,0,b.cfg.spans[3].offset+beat*16,w.data());}
  if(error==3){std::array<uint32_t,128> keys;keys.fill(bits(1.f));b.load(1,keys.data());std::array<uint32_t,16> values;values.fill(bits(-65504.f));b.load(2,values.data());w.fill(0x7bff7bff);for(unsigned beat=0;beat<256;++beat)b.host(true,0,b.cfg.spans[3].offset+beat*16,w.data());std::array<uint32_t,32> gates;gates.fill(bits(1.f));b.load(5,gates.data());}
  if(error==4){w=b.host(false,0,b.cfg.spans[5].offset);w[0]=bits(2.f);b.host(true,0,b.cfg.spans[5].offset,w.data());}
  b.launch();b.finish(error==0||error==3?9:error==2?8:4);check(!b.written&&!b.committed,"codec/arithmetic fault published output");
  b.prepare(real[768],Config{});b.launch();b.finish();
 }
 b.canaries();b.stalls=false;b.prepare(real[768],Config{});b.launch();b.finish();std::printf("{\"kind\":\"clean_service\",\"elastic_test_links\":%u,\"cfg_to_done_cycles\":%llu}\n",GDN_ELASTIC_LINKS,(unsigned long long)b.last_execution_cycles);
 std::printf("{\"status\":\"PASS\",\"commands\":%llu,\"real_carried_tiles\":%u,\"cancellations\":%u,\"faults\":%u,\"physical_writes\":%llu,\"cycles\":%llu,\"max_service_cycles\":%llu}\n",(unsigned long long)b.commands,actual,b.cancelled,b.faults,(unsigned long long)b.physical_writes,(unsigned long long)b.cycles,(unsigned long long)b.max_execution_cycles);
}catch(const std::exception&e){std::fprintf(stderr,"GDN STREAM FAIL: %s\n",e.what());return 1;}}
