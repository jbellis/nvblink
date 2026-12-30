#include <thread>
#include <chrono>
#include "../src/target_kv_layout.hpp"
static_assert(nvb::global_block_bytes(2)==425984);
static_assert(nvb::global_block_bytes(1)==212992);
static_assert(nvb::local_tail_elements(2048,2)*sizeof(__half)==81788928);
static_assert(nvb::local_tail_elements(2048,1)*sizeof(__half)==40894464);
#include "kv_cache.hpp"
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <random>
#include <map>
#include <cstring>
#include <vector>
using namespace nvb;
struct Fake {
 static constexpr int B=128,T=40;
 std::vector<std::vector<uint8_t>> blocks,tails;
 std::vector<std::vector<int32_t>> tables;
 Fake(int b,int s):blocks(b,std::vector<uint8_t>(B)),tails(s,std::vector<uint8_t>(T)),tables(s) {}
 KvTransferOps ops() {
  KvTransferOps o;
  o.block_d2h=[this](int b,void* p){std::copy(blocks[b].begin(),blocks[b].end(),static_cast<uint8_t*>(p));};
  o.block_h2d=[this](int b,const void* p){std::copy_n(static_cast<const uint8_t*>(p),B,blocks[b].begin());};
  o.block_d2d=[this](int d,int s){blocks[d]=blocks[s];};
  o.block_partial_d2d=[this](int d,int s,int n){std::copy_n(blocks[s].begin(),n*4,blocks[d].begin());};
  o.block_partial_h2d=[this](int d,const void* p,int n){std::copy_n(static_cast<const uint8_t*>(p),n*4,blocks[d].begin());};
  o.tail_d2h=[this](int s,void* p,int){std::copy(tails[s].begin(),tails[s].end(),static_cast<uint8_t*>(p));};
  o.tail_h2d=[this](int s,const void* p,int){std::copy_n(static_cast<const uint8_t*>(p),T,tails[s].begin());};
  o.tail_d2d=[this](int d,int s){tails[d]=tails[s];};
  o.reset_slot=[this](int s){std::fill(tails[s].begin(),tails[s].end(),0);};
  o.set_block_table=[this](int s,const int32_t* p,int n){if(n) tables[s].assign(p,p+n); else tables[s].clear();}; return o;
 }
 static uint8_t value(int32_t t,int j) { return static_cast<uint8_t>((static_cast<uint32_t>(t)*37u+j*61u) ^ (static_cast<uint32_t>(t)>>8)); }
 void write(int s,const std::vector<int32_t>& t,int from,int to) { for(int i=from;i<to;++i) for(int j=0;j<4;++j) blocks[tables[s][i/32]][(i%32)*4+j]=value(t[i],j); for(int j=0;j<T;++j) tails[s][j]=value(to,j); }
 void check(int s,const std::vector<int32_t>& t,int len) { for(int i=0;i<len;++i) for(int j=0;j<4;++j) assert(blocks[tables[s][i/32]][i%32*4+j]==value(t[i],j)); if(len) for(int j=0;j<T;++j) assert(tails[s][j]==value(len,j)); }
};
KvCacheConfig config(int blocks,int slots,int cpu,int tails) { KvCacheConfig c; c.tp_size=2;c.max_batch=slots;c.max_context=5000;c.num_gpu_blocks=blocks;c.kv_block_bytes=64;c.tail_snapshot_bytes=20;c.max_cpu_blocks=cpu;c.max_cpu_tail_slots=tails;return c; }
void invariants(KvPrefixCacheManager& m) { auto s=m.stats(); assert(s.active_slots+s.idle_cached_slots+s.free_slots==4); assert(s.gpu_blocks_active+s.gpu_blocks_cached+s.gpu_blocks_free==s.gpu_blocks_total); assert(s.cpu_blocks_cached<=s.cpu_blocks_max); assert(s.cpu_tails_cached<=s.cpu_tails_max); }
struct FakeDisk {
 Fake& f; std::map<int,std::vector<uint8_t>> blocks; std::map<int,std::pair<std::vector<uint8_t>,std::vector<uint8_t>>> tails; int next=0,allocs=0,frees=0,host_allocs=0,host_frees=0; bool fail_blocks=false,fail_tail=false;
 explicit FakeDisk(Fake& fake):f(fake) {}
 KvTransferOps ops() {
  auto o=f.ops();
  o.alloc_host=[this](size_t n){++host_allocs;return std::malloc(n);}; o.free_host=[this](void* p){++host_frees;std::free(p);};
  o.disk_alloc_block=[this]{int id=next++; blocks[id]={}; ++allocs; return id;};
  o.disk_free_block=[this](int id){assert(blocks.erase(id)==1); ++frees;};
  o.disk_write_block_async=[this](int id,void* p,auto release){auto* b=static_cast<uint8_t*>(p); blocks.at(id)={b,b+Fake::B}; release(p);};
  o.blocks_disk_to_gpu_batch=[this](const auto& jobs){if(fail_blocks)return false; for(auto [b,id]:jobs) f.blocks[b]=blocks.at(id); return true;};
  o.disk_alloc_tail=[this]{int id=next++; tails[id]={}; ++allocs;return id;};
  o.disk_free_tail=[this](int id){assert(tails.erase(id)==1);++frees;};
  o.disk_write_tail_async=[this](int id,void* t,void* p,auto release){auto* b=static_cast<uint8_t*>(t); tails.at(id).first={b,b+Fake::T}; if(p){b=static_cast<uint8_t*>(p); tails.at(id).second={b,b+Fake::B};} release(t);if(p)release(p);};
  o.tail_disk_to_gpu=[this](int slot,int id,int part,int,int){if(fail_tail)return false; f.tails[slot]=tails.at(id).first; if(part>=0)f.blocks[part]=tails.at(id).second;return true;};
  return o;
 }
};
void disk_roundtrip(int cpu,int cpu_tails,bool fail_block,bool fail_tail) {
 Fake f(4,1); FakeDisk disk(f); auto c=config(4,1,cpu,cpu_tails); c.max_disk_blocks=8; c.max_disk_tail_slots=4;
 {
  KvPrefixCacheManager cache(c,disk.ops()); auto initial=cache.epoch();
  std::vector<int32_t> t(66); for(int i=0;i<66;++i)t[i]=i+17;
  auto x=cache.acquire_slot_for_prompt(t,65); assert(x.ok); f.write(x.slot,t,0,65); cache.release_slot(x.slot,t,65,true); assert(cache.epoch()>initial);
  std::vector<int32_t> other(128,999); x=cache.acquire_slot_for_prompt(other,128); assert(x.ok); cache.release_slot(x.slot,other,0,false);
  auto st=cache.stats(); assert(st.disk_blocks_cached>0); if(!cpu_tails) assert(st.disk_tails_cached==1);
  disk.fail_blocks=fail_block; disk.fail_tail=fail_tail;
  x=cache.acquire_slot_for_prompt(t,66); assert(x.ok);
  if(fail_block || (fail_tail&&!cpu_tails)) assert(x.matched_tokens==0);
  else {assert(x.matched_tokens==65);f.check(x.slot,t,65);}
  cache.release_slot(x.slot,t,x.matched_tokens,false);
  st=cache.stats(); assert(st.gpu_blocks_active+st.gpu_blocks_cached+st.gpu_blocks_free==4); assert(st.disk_blocks_cached<=st.disk_blocks_max); assert(st.disk_tails_cached<=st.disk_tails_max);
 }
 assert(disk.allocs==disk.frees); assert(disk.host_allocs==disk.host_frees);
}
void superseded_tail_eviction() {
 Fake f(20,1); auto c=config(20,1,32,3); KvPrefixCacheManager cache(c,f.ops());
 std::vector<int32_t> slow(65),fast(129); for(int i=0;i<65;++i)slow[i]=10000+i; for(int i=0;i<129;++i)fast[i]=20000+i;
 auto x=cache.acquire_slot_for_prompt(slow,64); assert(x.ok); f.write(x.slot,slow,0,64); assert(cache.preempt_slot_to_cpu(x.slot,slow,64));
 x=cache.acquire_slot_for_prompt(fast,64); assert(x.ok); f.write(x.slot,fast,0,64); assert(cache.preempt_slot_to_cpu(x.slot,fast,64));
 std::vector<int32_t> turn1(fast.begin(),fast.begin()+96); x=cache.acquire_slot_for_prompt(turn1,96); assert(x.ok&&x.matched_tokens==64); f.write(x.slot,turn1,64,96); cache.save_prefill_checkpoint(x.slot,turn1); cache.release_slot(x.slot,turn1,96,false);
 x=cache.acquire_slot_for_prompt(fast,128); assert(x.ok&&x.matched_tokens==96); f.write(x.slot,fast,96,128); cache.save_prefill_checkpoint(x.slot,{fast.begin(),fast.begin()+128}); cache.release_slot(x.slot,fast,128,false);
 std::vector<int32_t> old(fast.begin(),fast.begin()+65); assert(cache.peek_match_length(old)==0); assert(cache.peek_match_length(slow)==64);
 x=cache.acquire_slot_for_prompt(slow,65); assert(x.ok&&x.matched_tokens==64); f.check(x.slot,slow,64); cache.release_slot(x.slot,slow,64,false);
}
void superseded_disk_tail_eviction() {
 Fake f(20,1); FakeDisk disk(f); auto c=config(20,1,32,0); c.max_disk_tail_slots=3; KvPrefixCacheManager cache(c,disk.ops());
 std::vector<int32_t> slow(65),fast(129); for(int i=0;i<65;++i)slow[i]=10000+i; for(int i=0;i<129;++i)fast[i]=20000+i;
 auto x=cache.acquire_slot_for_prompt(slow,64); assert(x.ok); f.write(x.slot,slow,0,64); assert(cache.preempt_slot_to_cpu(x.slot,slow,64));
 x=cache.acquire_slot_for_prompt(fast,64); assert(x.ok); f.write(x.slot,fast,0,64); assert(cache.preempt_slot_to_cpu(x.slot,fast,64));
 std::vector<int32_t> turn1(fast.begin(),fast.begin()+96); x=cache.acquire_slot_for_prompt(turn1,96); assert(x.ok&&x.matched_tokens==64); f.write(x.slot,turn1,64,96); cache.save_prefill_checkpoint(x.slot,turn1); cache.release_slot(x.slot,turn1,96,false);
 x=cache.acquire_slot_for_prompt(fast,128); assert(x.ok&&x.matched_tokens==96); f.write(x.slot,fast,96,128); cache.save_prefill_checkpoint(x.slot,{fast.begin(),fast.begin()+128}); cache.release_slot(x.slot,fast,128,false);
 std::vector<int32_t> old(fast.begin(),fast.begin()+65); assert(cache.peek_match_length(old)==0); assert(cache.peek_match_length(slow)==64);
 x=cache.acquire_slot_for_prompt(slow,65); assert(x.ok&&x.matched_tokens==64); f.check(x.slot,slow,64); cache.release_slot(x.slot,slow,64,false);
}
void disk_randomized() {
 Fake f(24,4); FakeDisk disk(f); auto c=config(24,4,4,2); c.max_disk_blocks=12; c.max_disk_tail_slots=4;
 {
  KvPrefixCacheManager cache(c,disk.ops()); std::vector<std::vector<int32_t>> prompts(25,std::vector<int32_t>(130));
  for(int i=0;i<25;++i) for(int j=0;j<130;++j) prompts[i][j]=j<32?j:i*1000+j;
  for(int k=0;k<500;++k) {auto& t=prompts[(k*7)%25]; auto x=cache.acquire_slot_for_prompt(t,129); assert(x.ok); f.check(x.slot,t,x.matched_tokens); f.write(x.slot,t,x.matched_tokens,129); if(k%3==0) cache.preempt_slot_to_cpu(x.slot,t,129); else cache.release_slot(x.slot,t,129,true); auto st=cache.stats(); assert(st.gpu_blocks_active+st.gpu_blocks_cached+st.gpu_blocks_free==24); assert(st.block_metadata_entries<=40);}
 }
 assert(disk.allocs==disk.frees); assert(disk.host_allocs==disk.host_frees);
}
void disk_tail_cascade() {
 Fake f(4,1); FakeDisk disk(f); auto c=config(4,1,1,1); c.max_disk_blocks=8; c.max_disk_tail_slots=4;
 {
  KvPrefixCacheManager cache(c,disk.ops()); std::vector<int32_t> a(66),b(66); for(int i=0;i<66;++i) {a[i]=i+100;b[i]=i+500;}
  auto x=cache.acquire_slot_for_prompt(a,65); assert(x.ok); f.write(x.slot,a,0,65); assert(cache.preempt_slot_to_cpu(x.slot,a,65));
  x=cache.acquire_slot_for_prompt(b,65); assert(x.ok); f.write(x.slot,b,0,65); assert(cache.preempt_slot_to_cpu(x.slot,b,65));
  assert(cache.stats().disk_tails_cached==1); x=cache.acquire_slot_for_prompt(a,66); assert(x.ok&&x.matched_tokens==65); f.check(x.slot,a,65); assert(cache.stats().disk_tail_restores==1); cache.release_slot(x.slot,a,65,false);
 }
 assert(disk.allocs==disk.frees); assert(disk.host_allocs==disk.host_frees);
}
void disk_idle_failure() {
 Fake f(4,2); FakeDisk disk(f); auto c=config(4,2,0,0); c.max_disk_blocks=4; c.max_disk_tail_slots=2;
 {
  KvPrefixCacheManager cache(c,disk.ops()); std::vector<int32_t> t(66,11),other(96,22);
  auto x=cache.acquire_slot_for_prompt(t,65); assert(x.ok); f.write(x.slot,t,0,65); cache.release_slot(x.slot,t,65,true);
  x=cache.acquire_slot_for_prompt(other,96); assert(x.ok); cache.release_slot(x.slot,other,0,false); assert(cache.stats().disk_blocks_cached>0);
  disk.fail_blocks=true; x=cache.acquire_slot_for_prompt(t,66); assert(x.ok&&x.matched_tokens==0); assert(cache.stats().active_slots==1); cache.release_slot(x.slot,t,0,false);
 }
 assert(disk.allocs==disk.frees); assert(disk.host_allocs==disk.host_frees);
}
void guarded_upgrade_and_restore_cancel() {
 Fake f(4,3); FakeDisk disk(f); auto c=config(4,3,0,0);
 c.max_disk_blocks=4; c.max_disk_tail_slots=2;
 auto ops=disk.ops();
 ops.blocks_disk_to_gpu_batch=[](const auto&){ assert(false); return false; };
 ops.tail_disk_to_gpu=[](int,int,int,int,int){ assert(false); return false; };
 KvPrefixCacheManager cache(c,ops);
 std::vector<int32_t> t(128,7), other(64,9);
 std::vector<uint64_t> hashes; cache.compute_prefix_hashes(t,hashes);
 auto empty=cache.acquire_slot_for_prompt(t,32); assert(empty.ok);
 auto source=cache.acquire_slot_for_prompt(t,64); assert(source.ok);
 f.write(source.slot,t,0,64);
 assert(cache.preempt_slot_to_cpu(source.slot,t,64));
 // Evict just one of the two global blocks.
 auto pressure=cache.acquire_slot_for_prompt(other,64); assert(pressure.ok);
 cache.release_slot(pressure.slot,other,0,false);
 auto can_upgrade=[&] {
  int match=cache.peek_match_length_hashed(t,hashes);
  return match&&!cache.is_prefix_restoring(t,hashes)&&!cache.prefix_needs_disk(t,hashes,match);
 };
 assert(cache.peek_match_length_hashed(t,hashes)==64&&!cache.is_prefix_restoring(t,hashes));
 assert(!can_upgrade());
 auto begin=cache.begin_acquire_slot_for_prompt_hashed(t,hashes,64);
 assert(begin.needs_async_restore&&begin.job.pinned_gpu_nodes.size()==1&&begin.job.disk_blocks.size()==1);
 assert(cache.is_prefix_restoring(t,hashes)&&!can_upgrade());
 assert(!cache.ensure_slot_capacity(empty.slot,128));
 cache.cancel_acquire_slot(begin.job);
 assert(!cache.is_prefix_restoring(t,hashes)&&cache.ensure_slot_capacity(empty.slot,128));
 cache.release_slot(empty.slot,t,0,false);
}
void disk_shared_prefix_cold_oom(bool split) {
 Fake f(4,2); FakeDisk disk(f); auto c=config(4,2,0,0); c.max_disk_blocks=4; c.max_disk_tail_slots=2;
 {
  KvPrefixCacheManager cache(c,disk.ops()); std::vector<int32_t> t(97,19);
  auto a=cache.acquire_slot_for_prompt(t,96); assert(a.ok); f.write(a.slot,t,0,96); assert(cache.preempt_slot_to_cpu(a.slot,t,96));
  auto b=cache.acquire_slot_for_prompt(t,96); assert(b.ok&&b.matched_tokens==96); assert(cache.stats().gpu_blocks_active==3);
  if(split) {
   std::vector<uint64_t> hashes; cache.compute_prefix_hashes(t,hashes);
   auto begin=cache.begin_acquire_slot_for_prompt_hashed(t,hashes,96);
   assert(begin.needs_async_restore&&begin.job.pinned_gpu_nodes.size()==3);
   assert(!cache.finish_acquire_slot(begin.job,false,true).ok);
   assert(!cache.is_prefix_restoring(t,hashes)&&cache.peek_match_length(t)==0);
  } else {
   disk.fail_tail=true;
   assert(!cache.acquire_slot_for_prompt(t,96).ok);
  }
  auto st=cache.stats(); assert(st.active_slots==1&&st.gpu_blocks_active==3&&st.gpu_blocks_free==1);
  cache.release_slot(b.slot,t,96,false);
  auto retry=cache.acquire_slot_for_prompt(t,96); assert(retry.ok&&retry.matched_tokens==0);
  cache.release_slot(retry.slot,t,0,false);
 }
 assert(disk.allocs==disk.frees); assert(disk.host_allocs==disk.host_frees);
}
void disk_shared_restore_failure(bool tail_only) {
 Fake f(4,2); FakeDisk disk(f); auto c=config(4,2,0,0); c.max_disk_blocks=8; c.max_disk_tail_slots=4;
 {
  KvPrefixCacheManager cache(c,disk.ops());
  std::vector<int32_t> a(97,10),b(97,10); for(int i=64;i<97;++i) {a[i]=1000+i; b[i]=2000+i;}
  auto x=cache.acquire_slot_for_prompt(a,96); assert(x.ok); f.write(x.slot,a,0,96); assert(cache.preempt_slot_to_cpu(x.slot,a,96));
  auto y=cache.acquire_slot_for_prompt(b,96); assert(y.ok); f.write(y.slot,b,0,96); assert(cache.preempt_slot_to_cpu(y.slot,b,96));
  std::vector<int32_t> flush(128,999); auto z=cache.acquire_slot_for_prompt(flush,128); assert(z.ok); cache.release_slot(z.slot,flush,0,false);
  assert(cache.peek_match_length(a)==96 && cache.peek_match_length(b)==96);
  if(tail_only) {
   std::vector<uint64_t> hashes;
   cache.compute_prefix_hashes(a,hashes);
   auto begin=cache.begin_acquire_slot_for_prompt_hashed(a,hashes,96);
   assert(begin.needs_async_restore&&begin.job.disk_blocks.size()==3&&begin.job.disk_tail_slot>=0);
   auto cold=cache.finish_acquire_slot(begin.job,true,false);
   assert(cold.ok&&!cold.matched_tokens&&!cache.peek_match_length(a));
   cache.release_slot(cold.slot,a,0,false);
   for(int i=0;i<2;++i) assert(disk.blocks.count(begin.job.disk_blocks[i].second));
   auto hit=cache.acquire_slot_for_prompt(b,96);
   assert(hit.ok&&hit.matched_tokens==96&&cache.stats().disk_block_restores==3);
   f.check(hit.slot,b,96);
   cache.release_slot(hit.slot,b,0,false);
  } else {
   disk.fail_blocks=true;
   auto r=cache.acquire_slot_for_prompt(a,96); assert(r.ok && r.matched_tokens==0);
   // Shared broken disk prefix block must be invalidated so sibling checkpoint b is also reclaimed by gc().
   assert(cache.peek_match_length(b)==0);
   cache.release_slot(r.slot,a,0,false);
  }
 }
 assert(disk.allocs==disk.frees); assert(disk.host_allocs==disk.host_frees);
}
void disk_pressure() {
 Fake f(4,1); FakeDisk disk(f); auto c=config(4,1,1,1); c.max_disk_blocks=2; c.max_disk_tail_slots=2;
 {
  KvPrefixCacheManager cache(c,disk.ops());
  for(int k=0;k<150;++k) {
   std::vector<int32_t> t(65,k+100); auto x=cache.acquire_slot_for_prompt(t,65); assert(x.ok); f.write(x.slot,t,0,65); assert(cache.preempt_slot_to_cpu(x.slot,t,65));
   auto st=cache.stats(); assert(st.block_metadata_entries<=7); assert(st.disk_blocks_cached<=2&&st.disk_tails_cached<=2); assert(st.gpu_blocks_active+st.gpu_blocks_cached+st.gpu_blocks_free==4);
  }
  assert(cache.stats().disk_evictions>0);
 }
 assert(disk.allocs==disk.frees); assert(disk.host_allocs==disk.host_frees);
}
void disk_commit() {
 Fake f(2,1); FakeDisk disk(f); auto c=config(2,1,0,0); c.max_disk_blocks=4;c.max_disk_tail_slots=2;
 {
  KvPrefixCacheManager cache(c,disk.ops()); std::vector<int32_t> t(32,123); auto x=cache.acquire_slot_for_prompt(t,32); assert(x.ok); f.write(x.slot,t,0,32); cache.release_slot(x.slot,t,32,true);
  std::vector<int32_t> other(64,456); x=cache.acquire_slot_for_prompt(other,64); assert(x.ok); cache.release_slot(x.slot,other,0,false); assert(cache.stats().disk_blocks_cached==1);
  x=cache.acquire_slot_for_prompt(t,32); assert(x.ok&&x.matched_tokens==0); f.write(x.slot,t,0,32); cache.commit_full_blocks(x.slot,t,32); assert(cache.stats().disk_blocks_cached==0); cache.release_slot(x.slot,t,32,false);
 }
 assert(disk.allocs==disk.frees); assert(disk.host_allocs==disk.host_frees);
}
void intermediate_and_upgrade() {
 Fake f(30,3); auto ops=f.ops(); int copies=0; auto copy=ops.tail_d2h; ops.tail_d2h=[&](int s,void* p,int n){++copies;copy(s,p,n);};
 KvPrefixCacheManager cache(config(30,3,30,3),ops);
 std::vector<int32_t> t(160); for(int i=0;i<160;++i)t[i]=100+i;
 auto first=cache.acquire_slot_for_prompt(t,160); auto second=cache.acquire_slot_for_prompt(t,160); assert(first.ok&&second.ok);
 auto before=cache.stats(); auto no=cache.upgrade_empty_slot_prefix(second.slot,t,160); auto after=cache.stats();
 assert(!no.ok && before.prefix_misses==after.prefix_misses && before.total_prompt_tokens==after.total_prompt_tokens && before.gpu_blocks_free==after.gpu_blocks_free);
 assert(!cache.has_checkpoint_prefix(t,64)); f.write(first.slot,t,0,64); std::vector<int32_t> p64(t.begin(),t.begin()+64); cache.save_intermediate_checkpoint(first.slot,p64,true); assert(cache.has_checkpoint_prefix(t,64));
 int copied=copies; cache.save_intermediate_checkpoint(first.slot,p64,false); assert(copies==copied);
 auto up=cache.upgrade_empty_slot_prefix(second.slot,t,160); assert(up.ok&&up.matched_tokens==64); f.check(up.slot,t,64);
 after=cache.stats(); assert(after.prefix_hits==1&&after.prefix_misses==1&&after.total_prompt_tokens==320&&after.total_matched_tokens==64);
 f.write(first.slot,t,64,96); std::vector<int32_t> p96(t.begin(),t.begin()+96); cache.save_prefill_checkpoint(first.slot,p96);
 f.write(first.slot,t,96,128); std::vector<int32_t> p128(t.begin(),t.begin()+128); cache.save_intermediate_checkpoint(first.slot,p128,false);
 f.write(first.slot,t,128,160); cache.save_intermediate_checkpoint(first.slot,t,true);
 assert(!cache.has_checkpoint_prefix(t,128)); assert(cache.has_checkpoint_prefix(t,64)); assert(cache.has_checkpoint_prefix(t,96)); assert(cache.has_checkpoint_prefix(t,160));
 cache.release_slot(first.slot,t,160,false); cache.release_slot(up.slot,t,64,false);
}
void intermediate_keeps_matched_checkpoint_hot() {
 Fake f(20,2); KvPrefixCacheManager cache(config(20,2,20,2),f.ops());
 std::vector<int32_t> t(161); for(int i=0;i<161;++i)t[i]=i+1000;
 auto x=cache.acquire_slot_for_prompt(t,161); f.write(x.slot,t,0,64); std::vector<int32_t> a(t.begin(),t.begin()+64); cache.save_intermediate_checkpoint(x.slot,a,true); cache.release_slot(x.slot,t,64,false);
 x=cache.acquire_slot_for_prompt(t,161); assert(x.matched_tokens==64); f.write(x.slot,t,64,96); std::vector<int32_t> b(t.begin(),t.begin()+96); cache.save_intermediate_checkpoint(x.slot,b,false);
 f.write(x.slot,t,96,128); std::vector<int32_t> c(t.begin(),t.begin()+128); cache.save_intermediate_checkpoint(x.slot,c,true);
 assert(cache.has_checkpoint_prefix(t,64)); assert(!cache.has_checkpoint_prefix(t,96)); assert(cache.has_checkpoint_prefix(t,128)); cache.release_slot(x.slot,t,128,false);
}
void intermediate_preserves_lineage() {
 Fake f(30,2); KvPrefixCacheManager cache(config(30,2,30,4),f.ops());
 std::vector<int32_t> t(193); for(int i=0;i<193;++i)t[i]=i+400;
 auto x=cache.acquire_slot_for_prompt(t,193); f.write(x.slot,t,0,64); std::vector<int32_t> a(t.begin(),t.begin()+64); cache.save_intermediate_checkpoint(x.slot,a,true); cache.release_slot(x.slot,t,64,false);
 x=cache.acquire_slot_for_prompt(t,193); assert(x.matched_tokens==64); f.write(x.slot,t,64,96); std::vector<int32_t> b(t.begin(),t.begin()+96); cache.save_prefill_checkpoint(x.slot,b);
 f.write(x.slot,t,96,128); std::vector<int32_t> c(t.begin(),t.begin()+128); cache.save_intermediate_checkpoint(x.slot,c,false);
 f.write(x.slot,t,128,160); cache.release_slot(x.slot,t,160,true);
 x=cache.acquire_slot_for_prompt(t,193); assert(x.matched_tokens==160); f.write(x.slot,t,160,192); std::vector<int32_t> d(t.begin(),t.begin()+192); cache.save_prefill_checkpoint(x.slot,d);
 // The new prefill supersedes the matched turn and its original prefill, not the intermediate.
 f.write(x.slot,t,192,193); cache.save_intermediate_checkpoint(x.slot,t,true);
 assert(!cache.has_checkpoint_prefix(t,96)); assert(cache.has_checkpoint_prefix(t,64)); cache.release_slot(x.slot,t,193,false);
}
void split_restore(bool disk,bool success,bool idle) {
 Fake f(5,3); FakeDisk storage(f);
 auto c=config(5,3,disk?0:2,disk?0:1);
 if(disk) { c.max_disk_blocks=2; c.max_disk_tail_slots=1; }
 auto ops=storage.ops();
 KvPrefixCacheManager cache(c,ops);
 std::vector<int32_t> t(66,7),other(160,9);
 std::vector<uint64_t> hashes;
 cache.compute_prefix_hashes(t,hashes);
 auto cold=cache.begin_acquire_slot_for_prompt_hashed(t,hashes,66);
 assert(cold.ok&&!cold.needs_async_restore);
 f.write(cold.slot,t,0,65);
 if(idle) cache.release_slot(cold.slot,t,65,true);
 else assert(cache.preempt_slot_to_cpu(cold.slot,t,65));
 auto pressure=cache.acquire_slot_for_prompt(other,128);
 assert(pressure.ok);
 cache.release_slot(pressure.slot,other,0,false);
 assert(cache.prefix_needs_disk(t,hashes,65)==disk);
 auto begin=cache.begin_acquire_slot_for_prompt_hashed(t,hashes,66);
 assert(begin.ok&&begin.needs_async_restore&&begin.matched_tokens==65);
 auto& j=begin.job;
 assert(j.idle_gpu_hit==idle&&!j.restoring_nodes.empty());
 assert(cache.is_prefix_restoring(t,hashes));
 assert(!cache.begin_acquire_slot_for_prompt_hashed(t,hashes,66).ok);
 assert(bool(j.cpu_tail_ptr)==(!idle&&!disk));
 assert((j.disk_tail_slot>=0)==(!idle&&disk));
 // Fill all unreserved GPU slots, compete for the pinned tail, then force eviction.
 pressure=cache.acquire_slot_for_prompt(other,64);
 assert(pressure.ok);
 f.write(pressure.slot,other,0,64);
 cache.preempt_slot_to_cpu(pressure.slot,other,64);
 std::vector<int32_t> third(64,99);
 pressure=cache.acquire_slot_for_prompt(third,64);
 assert(pressure.ok&&cache.is_prefix_restoring(t,hashes));
 cache.release_slot(pressure.slot,third,0,false);
 if(success) {
  for(auto [b,p]:j.cpu_blocks) ops.block_h2d(b,p);
  assert(ops.blocks_disk_to_gpu_batch(j.disk_blocks));
  if(j.disk_tail_slot>=0) assert(ops.tail_disk_to_gpu(j.slot,j.disk_tail_slot,j.partial_gpu_block,1,65));
  if(j.cpu_tail_ptr) { ops.tail_h2d(j.slot,j.cpu_tail_ptr,65); ops.block_partial_h2d(j.partial_gpu_block,j.cpu_part_ptr,1); }
 }
 auto r=cache.finish_acquire_slot(j,success,success);
 assert(r.ok&&r.matched_tokens==(success?65:0)&&!cache.is_prefix_restoring(t,hashes));
 if(success) f.check(r.slot,t,65);
 else assert(cache.peek_match_length(t)==0);
 cache.release_slot(r.slot,t,0,false);
 assert(cache.stats().active_slots==0);
}
void overlapping_commit(bool success) {
 Fake f(4,2);
 KvPrefixCacheManager cache(config(4,2,2,1),f.ops());
 std::vector<int32_t> t(65,7),other(128,9);
 auto source=cache.acquire_slot_for_prompt(t,64);
 f.write(source.slot,t,0,64);
 assert(cache.preempt_slot_to_cpu(source.slot,t,64));
 auto pressure=cache.acquire_slot_for_prompt(other,128);
 cache.release_slot(pressure.slot,other,0,false);
 std::vector<uint64_t> hashes;
 cache.compute_prefix_hashes(t,hashes);
 auto begin=cache.begin_acquire_slot_for_prompt_hashed(t,hashes,64);
 assert(begin.needs_async_restore&&begin.job.cpu_blocks.size()==2);
 // A different prompt can commit exactly the prefix being restored.
 std::vector<int32_t> prefix(64,7);
 auto peer=cache.acquire_slot_for_prompt(prefix,64);
 assert(peer.ok);
 f.write(peer.slot,prefix,0,64);
 cache.commit_full_blocks(peer.slot,prefix,64);
 cache.release_slot(peer.slot,prefix,64,false);
 assert(cache.stats().cpu_blocks_cached==2);
 auto ops=f.ops();
 for(auto [b,p]:begin.job.cpu_blocks) ops.block_h2d(b,p);
 ops.tail_h2d(begin.slot,begin.job.cpu_tail_ptr,64);
 auto res=cache.finish_acquire_slot(begin.job,success,success);
 assert(res.ok&&cache.stats().cpu_blocks_cached==0);
 if(success) f.check(res.slot,t,64);
 cache.release_slot(res.slot,t,0,false);
 assert(cache.stats().gpu_blocks_active==0);
}
void block_priority() {
 Fake f(8,1); auto ops=f.ops();
 std::vector<int> copied;
 auto copy=ops.block_d2h;
 ops.block_d2h=[&](int b,void* p){copied.push_back(b);copy(b,p);};
 KvPrefixCacheManager cache(config(8,1,8,4),ops);
 std::vector<int> ids;
 for(int k=0;k<4;++k) {
  std::vector<int32_t> t(64,k);
  auto x=cache.acquire_slot_for_prompt(t,64); assert(x.ok);
  ids.push_back(x.gpu_blocks.front());
  f.write(x.slot,t,0,64);
  if(k==1) cache.save_prefill_checkpoint(x.slot,t);
  else if(k==3) cache.commit_full_blocks(x.slot,t,64);
  else cache.save_intermediate_checkpoint(x.slot,t,k==0);
  cache.release_slot(x.slot,t,64,false);
 }
 auto x=cache.acquire_slot_for_prompt(std::vector<int32_t>(256,88),64);
 assert(x.ok&&copied.empty());
 assert(cache.ensure_slot_capacity(x.slot,256));
 assert(copied.size()==6&&copied[0]==ids[2]&&copied[2]==ids[1]&&copied[4]==ids[0]);
 cache.release_slot(x.slot,{},0,false);
}
void hold_priority(bool expire) {
 Fake f(8,1); auto c=config(8,1,8,2); c.tool_hold_ms=expire?100:30000;
 KvPrefixCacheManager cache(c,f.ops());
 std::vector<int32_t> a(65,1),b(65,2),d(65,3);
 auto save=[&](auto& t){
  auto x=cache.acquire_slot_for_prompt(t,64); assert(x.ok);
  f.write(x.slot,t,0,64); assert(cache.preempt_slot_to_cpu(x.slot,t,64));
 };
 save(a);
 if(expire) std::this_thread::sleep_for(std::chrono::milliseconds(120));
 save(b);
 auto hit=cache.acquire_slot_for_prompt(a,64); assert(hit.matched_tokens==64);
 cache.release_slot(hit.slot,a,64,false);
 save(d);
 assert(cache.peek_match_length(a)==(expire?0:64));
 assert(cache.peek_match_length(b)==(expire?64:0));
}
int main() {
 guarded_upgrade_and_restore_cancel();
 for(bool disk:{true,false}) for(bool success:{true,false}) for(bool idle:{true,false}) split_restore(disk,success,idle);
 overlapping_commit(true); overlapping_commit(false);
 block_priority(); hold_priority(true); hold_priority(false);
 intermediate_and_upgrade(); intermediate_keeps_matched_checkpoint_hot(); intermediate_preserves_lineage();
 superseded_tail_eviction(); superseded_disk_tail_eviction(); disk_pressure(); disk_commit(); disk_idle_failure(); disk_shared_prefix_cold_oom(false); disk_shared_prefix_cold_oom(true); disk_shared_restore_failure(false); disk_shared_restore_failure(true); disk_tail_cascade(); disk_randomized();
 disk_roundtrip(0,0,false,false); disk_roundtrip(1,1,false,false); disk_roundtrip(0,0,true,false); disk_roundtrip(0,0,false,true);
 Fake f(128,4); KvPrefixCacheManager m(config(128,4,256,16),f.ops()); std::vector<int32_t> a(550); for(int i=0;i<550;++i) a[i]=i+100;
 auto r=m.acquire_slot_for_prompt(a,550); assert(r.ok&&!r.matched_tokens); f.write(r.slot,a,0,500); m.save_prefill_checkpoint(r.slot,{a.begin(),a.begin()+500}); f.write(r.slot,a,500,550); m.release_slot(r.slot,a,550,true);
 auto divergent=a; divergent.resize(600); for(int i=510;i<600;++i) divergent[i]=i+9000; r=m.acquire_slot_for_prompt(divergent,600); assert(r.ok&&r.matched_tokens==500); f.check(r.slot,divergent,500); m.release_slot(r.slot,divergent,500,false);
 a.resize(600); for(int i=550;i<600;++i) a[i]=i+100; r=m.acquire_slot_for_prompt(a,600); assert(r.ok&&r.matched_tokens==550); f.check(r.slot,a,550); m.release_slot(r.slot,a,550,false);
 {
  Fake shared(128,4); KvPrefixCacheManager cache(config(128,4,256,16),shared.ops());
  std::vector<int32_t> common(1504); for(int i=0;i<1504;++i) common[i]=i*3;
  for(int id=0;id<10;++id) { auto x=cache.acquire_slot_for_prompt(common,1504); assert(x.ok); shared.check(x.slot,common,x.matched_tokens); shared.write(x.slot,common,x.matched_tokens,1504); cache.release_slot(x.slot,common,1504,true); }
  auto st=cache.stats(); assert(st.gpu_blocks_cached==47); assert(st.active_slots==0);
 }
 std::mt19937 rng(42); std::vector<std::vector<int32_t>> agents(89); for(int id=0;id<89;++id) for(int j=0;j<4000;++j) agents[id].push_back(j<64?j:100000*id+j);
 for(int turn=0;turn<5;++turn) for(int id=0;id<89;++id) { int len=200+turn*900+int(rng()%100); auto prompt=std::vector<int32_t>(agents[id].begin(),agents[id].begin()+len); r=m.acquire_slot_for_prompt(prompt,len); if(!r.ok) { invariants(m); continue; } f.check(r.slot,prompt,r.matched_tokens); f.write(r.slot,prompt,r.matched_tokens,len); if(rng()%5==0) m.preempt_slot_to_cpu(r.slot,prompt,len); else m.release_slot(r.slot,prompt,len,rng()%10!=0); invariants(m); }

 {
  Fake pressure(48,8); KvPrefixCacheManager cache(config(48,8,32,12),pressure.ops());
  std::vector<std::vector<int32_t>> prompts(89,std::vector<int32_t>(180));
  for(int id=0;id<89;++id) for(int j=0;j<180;++j) prompts[id][j]=id*10000+j;
  int max_active=0;
  for(int round=0;round<8;++round) for(int base=0;base<89;base+=8) {
   std::vector<std::pair<int,int>> active;
   for(int id=base;id<std::min(base+8,89);++id) {
    auto x=cache.acquire_slot_for_prompt(prompts[id],160); if(!x.ok) continue;
    pressure.check(x.slot,prompts[id],x.matched_tokens); pressure.write(x.slot,prompts[id],x.matched_tokens,160); active.emplace_back(id,x.slot);
   }
   assert(cache.stats().active_slots==(int)active.size()); max_active=std::max(max_active,static_cast<int>(active.size()));
   for(auto [id,slot]:active) { if((id+round)%7==0) cache.preempt_slot_to_cpu(slot,prompts[id],160); else cache.release_slot(slot,prompts[id],160,(id+round)%11!=0); }
   auto st=cache.stats(); assert(st.gpu_blocks_active+st.gpu_blocks_cached+st.gpu_blocks_free==48); assert(st.block_metadata_entries<=80);
  }
  auto st=cache.stats(); assert(max_active>1); assert(st.gpu_evictions>0); assert(st.cpu_evictions>0);
 }
 {
  Fake tiny(4,2); KvPrefixCacheManager cache(config(4,2,4,2),tiny.ops());
  std::vector<int32_t> t(50); for(int i=0;i<50;++i) t[i]=i;
  auto x=cache.acquire_slot_for_prompt(t,50); assert(x.ok); tiny.write(x.slot,t,0,50); cache.release_slot(x.slot,t,50,true);
  std::vector<int32_t> other(128,777); auto y=cache.acquire_slot_for_prompt(other,128); assert(y.ok); tiny.write(y.slot,other,0,128); cache.release_slot(y.slot,other,128,false);
  t.resize(70,300); x=cache.acquire_slot_for_prompt(t,64); assert(x.ok&&x.matched_tokens==50); tiny.check(x.slot,t,50); cache.release_slot(x.slot,t,50,false);
  auto st=cache.stats(); assert(st.gpu_evictions>0 && st.cpu_block_restores>0 && st.cpu_tail_restores>0);
 }
 {
  Fake fallback(3,2); KvPrefixCacheManager cache(config(3,2,0,3),fallback.ops());
  std::vector<int32_t> tokens(65); for(int i=0;i<65;++i) tokens[i]=i+44;
  auto x=cache.acquire_slot_for_prompt(tokens,32); assert(x.ok); fallback.write(x.slot,tokens,0,32); assert(cache.preempt_slot_to_cpu(x.slot,tokens,32));
  x=cache.acquire_slot_for_prompt(tokens,64); assert(x.ok&&x.matched_tokens==32); fallback.check(x.slot,tokens,32); fallback.write(x.slot,tokens,32,64); cache.release_slot(x.slot,tokens,64,true);
  std::vector<int32_t> short_prompt(tokens.begin(),tokens.begin()+40); x=cache.acquire_slot_for_prompt(short_prompt,32); assert(x.ok&&x.matched_tokens==32); cache.release_slot(x.slot,short_prompt,32,false);
  std::vector<int32_t> other(64,5555); x=cache.acquire_slot_for_prompt(other,64); assert(x.ok); cache.release_slot(x.slot,other,0,false);
  x=cache.acquire_slot_for_prompt(tokens,32); assert(x.ok&&x.matched_tokens==32); fallback.check(x.slot,tokens,32); cache.release_slot(x.slot,tokens,32,false);
 }
 {
  Fake bounded(8,2); KvPrefixCacheManager cache(config(8,2,4,2),bounded.ops());
  for(int k=0;k<5500;++k) { std::vector<int32_t> t(32,k*37); auto x=cache.acquire_slot_for_prompt(t,32); assert(x.ok); bounded.write(x.slot,t,0,32); cache.release_slot(x.slot,t,32,true); assert(cache.stats().block_metadata_entries<=12); }
  assert(cache.stats().gpu_evictions>5000);
 }
 {
  Fake f2(3,2); int allocs=0,frees=0,d2h=0,h2d=0; auto ops=f2.ops();
  ops.alloc_host=[&](size_t n) { ++allocs; return std::malloc(n); };
  ops.free_host=[&](void* p) { ++frees; std::free(p); };
  auto down=ops.block_d2h; auto up=ops.block_h2d;
  ops.blocks_d2h_batch=[&](const auto& batch) { if(batch.size()>1) ++d2h; for(auto [b,p]:batch) down(b,p); };
  ops.blocks_h2d_batch=[&](const auto& batch) { if(batch.size()>1) ++h2d; for(auto [b,p]:batch) up(b,p); };
  {
   KvPrefixCacheManager cache(config(3,2,6,4),ops);
   std::vector<int32_t> t(97); for(int i=0;i<97;++i) t[i]=i+7;
   std::vector<uint64_t> hashes; KvPrefixCacheManager::compute_prefix_hashes(t,hashes);
   assert(cache.peek_match_length(t)==cache.peek_match_length_hashed(t,hashes));
   auto x=cache.acquire_slot_for_prompt_hashed(t,hashes,96); assert(x.ok); f2.write(x.slot,t,0,96);
   for(int n=1;n<=96;++n) cache.commit_full_blocks(x.slot,t,n);
   cache.release_slot(x.slot,t,96,true); assert(cache.peek_match_length(t)==96); assert(cache.peek_match_length_hashed(t,hashes)==96);
   std::vector<int32_t> other(96,12345); auto y=cache.acquire_slot_for_prompt(other,96); assert(y.ok); cache.release_slot(y.slot,other,0,false); assert(d2h==1);
   x=cache.acquire_slot_for_prompt_hashed(t,hashes,96); assert(x.ok&&x.matched_tokens==96); f2.check(x.slot,t,96); assert(h2d==1);
   cache.release_slot(x.slot,t,96,false);
  }
  assert(allocs==frees);
 }
 {
  Fake f2(8,2); KvPrefixCacheManager cache(config(8,2,8,2),f2.ops()); std::vector<int32_t> t(96,42);
  auto x=cache.acquire_slot_for_prompt(t,96); auto y=cache.acquire_slot_for_prompt(t,96); assert(x.ok&&y.ok);
  for(int n=1;n<=96;++n) { cache.commit_full_blocks(x.slot,t,n); cache.commit_full_blocks(y.slot,t,n); }
  assert(cache.stats().gpu_blocks_active==3); cache.release_slot(x.slot,t,96,false); assert(cache.stats().gpu_blocks_active==3);
  cache.release_slot(y.slot,t,96,false); assert(cache.stats().gpu_blocks_cached==3); assert(cache.stats().gpu_blocks_free==5);
 }
 // Cancelling an in-flight restore preserves healthy disk/idle checkpoints for the next caller.
 for(bool idle : {false, true}) {
  Fake f2(5,3); FakeDisk storage(f2);
  auto c=config(5,3,0,0); c.max_disk_blocks=2; c.max_disk_tail_slots=1;
  auto ops=storage.ops();
  KvPrefixCacheManager cache(c,ops);
  std::vector<int32_t> t(66,13), other(160,29);
  std::vector<uint64_t> hashes; cache.compute_prefix_hashes(t,hashes);
  auto cold=cache.acquire_slot_for_prompt_hashed(t,hashes,66); assert(cold.ok);
  f2.write(cold.slot,t,0,65);
  if(idle) cache.release_slot(cold.slot,t,65,true);
  else assert(cache.preempt_slot_to_cpu(cold.slot,t,65));
  auto pressure=cache.acquire_slot_for_prompt(other,128); assert(pressure.ok);
  cache.release_slot(pressure.slot,other,0,false);
  auto begin=cache.begin_acquire_slot_for_prompt_hashed(t,hashes,66);
  assert(begin.ok&&begin.needs_async_restore&&begin.job.idle_gpu_hit==idle);
  cache.cancel_acquire_slot(begin.job);
  assert(!cache.is_prefix_restoring(t,hashes));
  assert(cache.peek_match_length_hashed(t,hashes)==65);
  assert(cache.stats().active_slots==0 && cache.stats().idle_cached_slots==(idle?1:0));
  auto retry=cache.acquire_slot_for_prompt_hashed(t,hashes,66);
  assert(retry.ok&&retry.matched_tokens==65); f2.check(retry.slot,t,65);
  cache.release_slot(retry.slot,t,65,false);
 }
 assert(m.stats().active_slots==0); std::cout<<"kv cache tests passed\n";
}
