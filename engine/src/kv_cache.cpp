#include <chrono>
#include "kv_cache.hpp"
#include <algorithm>
#include <cstring>
#include <cstdlib>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace nvb {
namespace {
uint64_t mix(uint64_t x) { x+=0x9e3779b97f4a7c15ULL; x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL; x=(x^(x>>27))*0x94d049bb133111ebULL; return x^(x>>31); }
uint64_t step(uint64_t h,int32_t t) { return mix(h ^ static_cast<uint32_t>(t)); }
}
size_t BlockKeyHash::operator()(const BlockKey& k) const noexcept { uint64_t h=mix(k.parent_hash); for(auto t:k.tokens) h=step(h,t); return static_cast<size_t>(h); }
struct KvPrefixCacheManager::Impl {
 struct HostBuf {
  void* ptr=nullptr; size_t size=0; KvTransferOps* op=nullptr;
  HostBuf()=default; HostBuf(const HostBuf&)=delete; HostBuf& operator=(const HostBuf&)=delete;
  HostBuf(HostBuf&& x) noexcept : ptr(x.ptr),size(x.size),op(x.op) { x.ptr=nullptr; }
  HostBuf& operator=(HostBuf&& x) noexcept { if(this!=&x) { clear(); ptr=x.ptr; size=x.size; op=x.op; x.ptr=nullptr; } return *this; }
  ~HostBuf() { clear(); }
  bool empty() const { return !ptr; } void* data() { return ptr; } const void* data() const { return ptr; }
  void* detach() { void* p=ptr; ptr=nullptr; size=0; return p; }
  void clear() { if(ptr) { if(op->free_host) op->free_host(ptr); else std::free(ptr); ptr=nullptr; size=0; } }
  void resize(size_t n, KvTransferOps& ops) { clear(); op=&ops; ptr=op->alloc_host?op->alloc_host(n):std::malloc(n); if(!ptr) throw std::bad_alloc(); size=n; }
 };
 struct Node {
  int live_cps=0,live_active_cps=0,shared_cps=0,restore_pins=0;
  bool restoring=false;
  int g_bucket=-1,c_bucket=-1,d_bucket=-1;
  BlockKey key; int gpu=-1,disk=-1,refs=0; HostBuf cpu; uint64_t used=0; int gp=-1,gn=-1,cp=-1,cn=-1,dp=-1,dn=-1; bool ing=false,inc=false,ind=false; };
 struct Slot { int state=0, checkpoint=-1, committed_blocks=0,matched_cp=-1,prefill_cp=-1; uint64_t matched_gen=0,prefill_gen=0; uint64_t committed_parent=0; std::vector<int32_t> blocks; std::vector<int> nodes; };
 using Clock=std::chrono::steady_clock;
 struct Checkpoint {
  Clock::time_point created_at=Clock::now();
  int restore_pins=0;
  bool live=true; std::vector<int32_t> tokens; std::vector<int> nodes; int idle=-1,partial=-1,disk_tail=-1,base_cp=-1; bool superseded=false,shared_prefix=false; HostBuf tail,part; uint64_t hash=0,used=0,gen=0,base_gen=0; };
 KvCacheConfig c; KvTransferOps op; KvCacheStats counters; uint64_t tick=0, epoch=1,next_cp_gen=0; size_t cpu_blocks=0,cpu_tails=0,disk_blocks=0,disk_tails=0;
 std::vector<Node> nodes; std::vector<int> free_nodes; std::unordered_map<BlockKey,int,BlockKeyHash> index;
 std::vector<Slot> slots; std::vector<int> owner; // -1 free, -2 active writable, -3 idle cached partial, otherwise node index
 std::vector<int> free_gpu_blocks; struct LruList { int head=-1,tail=-1; };
 LruList gpu_lru[4],cpu_lru[4],disk_lru[4];
 static int node_class(const Node& n) {
  return !n.live_cps?0:n.shared_cps?3:n.live_active_cps?2:1;
 }
 int victim_in(const LruList (&lists)[4],int Node::*next) const {
  for(auto& list:lists) for(int i=list.head;i>=0;i=nodes[i].*next)
   if(!nodes[i].restore_pins&&!protected_nodes.count(i)) return i;
  return -1;
 }
 int gpu_evictable=0; bool gc_dirty=false;
 int protected_cp=-1; std::set<int> protected_nodes;
 std::vector<Checkpoint> checkpoints; std::vector<int> free_checkpoints; std::unordered_map<uint64_t,std::vector<int>> cpindex; std::map<int,int,std::greater<int>> lengths;
 Impl(KvCacheConfig cfg,KvTransferOps ops):c(cfg),op(std::move(ops)) {
  if(c.tp_size<=0||c.max_batch<=0||c.max_context<=0||c.block_size!=32||c.num_gpu_blocks<0||!c.kv_block_bytes||!c.tail_snapshot_bytes || c.kv_block_bytes>std::numeric_limits<size_t>::max()/static_cast<size_t>(c.tp_size)||c.tail_snapshot_bytes>std::numeric_limits<size_t>::max()/static_cast<size_t>(c.tp_size) || !op.block_d2h||!op.block_h2d||!op.block_partial_d2d||!op.block_partial_h2d||!op.tail_d2h||!op.tail_h2d||!op.reset_slot||!op.set_block_table) throw std::invalid_argument("invalid KV cache configuration or callbacks");
  if ((c.max_disk_blocks && (!op.disk_alloc_block||!op.disk_free_block||!op.disk_write_block_async||!op.blocks_disk_to_gpu_batch)) ||
      (c.max_disk_tail_slots && (!op.disk_alloc_tail||!op.disk_free_tail||!op.disk_write_tail_async||!op.tail_disk_to_gpu))) throw std::invalid_argument("invalid disk KV callbacks");
  slots.resize(c.max_batch); owner.assign(c.num_gpu_blocks,-1); for(int i=c.num_gpu_blocks-1;i>=0;--i) free_gpu_blocks.push_back(i);
 }
 ~Impl() { for(auto& q:checkpoints) if(q.live&&q.disk_tail>=0) op.disk_free_tail(q.disk_tail); for(auto& n:nodes) if(n.disk>=0) op.disk_free_block(n.disk); checkpoints.clear(); nodes.clear(); }
 void free_block(int b) { owner[b]=-1; free_gpu_blocks.push_back(b); }
 void gpu_remove(int id) { auto& n=nodes[id]; if(!n.ing) return; auto& list=gpu_lru[n.g_bucket]; if(n.gp>=0) nodes[n.gp].gn=n.gn; else list.head=n.gn; if(n.gn>=0) nodes[n.gn].gp=n.gp; else list.tail=n.gp; n.gp=n.gn=-1; n.ing=false; --gpu_evictable; n.g_bucket=-1; }
 void gpu_push(int id) { auto& n=nodes[id]; if(n.ing) gpu_remove(id); auto& list=gpu_lru[n.g_bucket=node_class(n)]; n.gp=list.tail; n.gn=-1; if(list.tail>=0) nodes[list.tail].gn=id; else list.head=id; list.tail=id; n.ing=true; ++gpu_evictable; }
 void cpu_remove(int id) { auto& n=nodes[id]; if(!n.inc) return; auto& list=cpu_lru[n.c_bucket]; if(n.cp>=0) nodes[n.cp].cn=n.cn; else list.head=n.cn; if(n.cn>=0) nodes[n.cn].cp=n.cp; else list.tail=n.cp; n.cp=n.cn=-1; n.inc=false; n.c_bucket=-1; }
 void cpu_push(int id) { auto& n=nodes[id]; if(n.inc) cpu_remove(id); auto& list=cpu_lru[n.c_bucket=node_class(n)]; n.cp=list.tail; n.cn=-1; if(list.tail>=0) nodes[list.tail].cn=id; else list.head=id; list.tail=id; n.inc=true; }
 void disk_remove(int id) { auto& n=nodes[id]; if(!n.ind) return; auto& list=disk_lru[n.d_bucket]; if(n.dp>=0) nodes[n.dp].dn=n.dn; else list.head=n.dn; if(n.dn>=0) nodes[n.dn].dp=n.dp; else list.tail=n.dp; n.dp=n.dn=-1; n.ind=false; n.d_bucket=-1; }
 void disk_push(int id) { auto& n=nodes[id]; if(n.ind) disk_remove(id); auto& list=disk_lru[n.d_bucket=node_class(n)]; n.dp=list.tail; n.dn=-1; if(list.tail>=0) nodes[list.tail].dn=id; else list.head=id; list.tail=id; n.ind=true; }
 void reclassify_node(int i) {
  auto& n=nodes[i]; int b=node_class(n);
  if(n.ing&&n.g_bucket!=b) gpu_push(i);
  if(n.inc&&n.c_bucket!=b) cpu_push(i);
  if(n.ind&&n.d_bucket!=b) disk_push(i);
 }
 void account(const Checkpoint& q,int delta) {
  for(int i:q.nodes) {
   auto& n=nodes[i]; n.live_cps+=delta;
   if(!q.superseded) n.live_active_cps+=delta;
   if(q.shared_prefix) n.shared_cps+=delta;
   reclassify_node(i);
  }
 }
 void supersede(Checkpoint& q) {
  if(q.superseded||q.shared_prefix) return;
  q.superseded=true;
  for(int i:q.nodes) { --nodes[i].live_active_cps; reclassify_node(i); }
 }
 void ref(int id) { auto& n=nodes[id]; if(n.refs++==0) gpu_remove(id); }
 size_t bbytes() const { return c.kv_block_bytes*static_cast<size_t>(c.tp_size); }
 size_t tbytes() const { return c.tail_snapshot_bytes*static_cast<size_t>(c.tp_size); }
 int blocks(int n) const { return n/32+(n%32!=0); }
 void table(int s) { auto& b=slots[s].blocks; op.set_block_table(s,b.data(),static_cast<int>(b.size())); }
 void drop(int id) {
  auto& q=checkpoints[id]; if(!q.live) return; q.live=false; account(q,-1);
  if(q.idle>=0) { auto& s=slots[q.idle]; if(q.partial>=0) free_block(q.partial); s=Slot{}; }
  if(!q.tail.empty()) --cpu_tails;
  if(q.disk_tail>=0) { op.disk_free_tail(q.disk_tail); q.disk_tail=-1; --disk_tails; }
  q.tail.clear(); q.part.clear(); q.tokens.clear(); q.nodes.clear();
 }
 void remove_cp(int id) {
  auto& q=checkpoints[id]; if(!q.live||q.restore_pins) return; ++epoch; int len=static_cast<int>(q.tokens.size()); uint64_t h=q.hash;
  drop(id); free_checkpoints.push_back(id); auto it=lengths.find(len); if(--it->second==0) lengths.erase(it);
  auto p=cpindex.find(h); auto& v=p->second; v.erase(std::remove(v.begin(),v.end(),id),v.end()); if(v.empty()) cpindex.erase(p);
 }
 std::function<void(void*)> host_release() { return op.free_host?op.free_host:std::function<void(void*)>([](void* p){std::free(p);}); }
 void mark_superseded_lineage(int id,uint64_t gen) {
  if(id<0||id>=static_cast<int>(checkpoints.size())||!checkpoints[id].live||checkpoints[id].gen!=gen) return;
  auto& cp=checkpoints[id]; if(cp.shared_prefix) return; supersede(cp);
  if(cp.base_cp>=0 && cp.base_cp<static_cast<int>(checkpoints.size())) {auto& base=checkpoints[cp.base_cp]; if(base.live&&base.gen==cp.base_gen&&!base.shared_prefix) supersede(base);}
  for(auto& q:checkpoints) if(q.live&&q.base_cp==id&&q.base_gen==gen&&!q.shared_prefix) supersede(q);
 }
 bool older_tail(int candidate,int victim) const {
  if(victim<0) return true;
  const auto& a=checkpoints[candidate]; const auto& b=checkpoints[victim];
  if(a.superseded!=b.superseded) return a.superseded;
  if(a.shared_prefix!=b.shared_prefix) return !a.shared_prefix;
  if(c.tool_hold_ms) {
   auto now=Clock::now();
   auto held=[&](auto& q){return uint64_t(std::chrono::duration_cast<std::chrono::milliseconds>(now-q.created_at).count())<c.tool_hold_ms;};
   if(held(a)!=held(b)) return !held(a);
  }
  return a.used<b.used;
 }
 bool disk_tail_room() {
  if(disk_tails<c.max_disk_tail_slots) return true;
  int victim=-1; for(int i=0;i<(int)checkpoints.size();++i) if(i!=protected_cp&&!checkpoints[i].restore_pins&&checkpoints[i].live&&checkpoints[i].disk_tail>=0&&older_tail(i,victim)) victim=i;
  if(victim<0) return false;
  remove_cp(victim); ++counters.disk_evictions; return true;
 }
 bool save_disk_tail(Checkpoint& q,HostBuf& tail,HostBuf& part) {
  if(!c.max_disk_tail_slots||!disk_tail_room()) return false;
  int slot=op.disk_alloc_tail(); if(slot<0) return false;
  q.disk_tail=slot; ++disk_tails; op.disk_write_tail_async(slot,tail.detach(),part.detach(),host_release()); return true;
 }
 void tail_room() {
  if(cpu_tails<c.max_cpu_tail_slots) return;
  int victim=-1; for(int i=0;i<(int)checkpoints.size();++i) if(i!=protected_cp&&!checkpoints[i].restore_pins&&checkpoints[i].live&&!checkpoints[i].tail.empty()&&older_tail(i,victim)) victim=i;
  if(victim>=0) { auto& q=checkpoints[victim]; if(save_disk_tail(q,q.tail,q.part)) --cpu_tails; else remove_cp(victim); ++counters.cpu_evictions; }
 }
 void offload_idle(int id) {
  auto& q=checkpoints[id]; int s=q.idle;
  bool use_cpu=c.max_cpu_tail_slots>0; if(use_cpu) tail_room();
  if(use_cpu&&cpu_tails>=c.max_cpu_tail_slots) use_cpu=false;
  if(!use_cpu && (!c.max_disk_tail_slots || !disk_tail_room())) { remove_cp(id); return; }
  HostBuf tail,part; tail.resize(tbytes(),op); op.tail_d2h(s,tail.data(),static_cast<int>(q.tokens.size()));
  if(q.partial>=0) { part.resize(bbytes(),op); op.block_d2h(q.partial,part.data()); free_block(q.partial); q.partial=-1; }
  if(use_cpu) { q.tail=std::move(tail); q.part=std::move(part); ++cpu_tails; }
  else if(!save_disk_tail(q,tail,part)) { remove_cp(id); return; }
  q.idle=-1; q.used=++tick; slots[s]=Slot{};
 }
 bool disk_block_room() {
  if(disk_blocks<c.max_disk_blocks) return true;
  int victim=victim_in(disk_lru,&Node::dn);
  if(victim<0) return false;
  disk_remove(victim); op.disk_free_block(nodes[victim].disk); nodes[victim].disk=-1; --disk_blocks; ++counters.disk_evictions; gc_dirty=true; return true;
 }
 bool save_disk_block(Node& n,HostBuf& buf) {
  if(!c.max_disk_blocks||!disk_block_room()) return false;
  int id=op.disk_alloc_block(); if(id<0) return false;
  n.disk=id; disk_push(static_cast<int>(&n-nodes.data())); ++disk_blocks; op.disk_write_block_async(id,buf.detach(),host_release()); return true;
 }
 bool cpu_room() {
  if(cpu_blocks<c.max_cpu_blocks) return true;
  int victim=victim_in(cpu_lru,&Node::cn);
  if(victim<0) return false;
  auto& n=nodes[victim]; cpu_remove(victim); if(!save_disk_block(n,n.cpu)) { n.cpu.clear(); gc_dirty=true; } --cpu_blocks; ++counters.cpu_evictions; return true;
 }
 int available() const { return static_cast<int>(free_gpu_blocks.size())+gpu_evictable; }
 void alloc_batch(int count,std::vector<int>& out) {
  std::vector<std::pair<int,void*>> batch; std::vector<int> batch_nodes;
  auto flush=[&] { if(!batch.empty()) { if(op.blocks_d2h_batch) op.blocks_d2h_batch(batch); else for(auto [b,ptr]:batch) op.block_d2h(b,ptr); batch.clear(); } for(int n:batch_nodes) protected_nodes.erase(n); batch_nodes.clear(); };
  while(count-- > 0) {
   if(!free_gpu_blocks.empty()) { int b=free_gpu_blocks.back(); free_gpu_blocks.pop_back(); owner[b]=-2; out.push_back(b); continue; }
   int victim=victim_in(gpu_lru,&Node::gn); if(victim<0) throw std::logic_error("KV reservation invariant");
   gpu_remove(victim); auto& n=nodes[victim]; int b=n.gpu;
   if(n.live_cps) {
   bool room=false; if(c.max_cpu_blocks) { room=cpu_room(); if(!room && !batch.empty()) { flush(); room=cpu_room(); } }
   if(room) { n.cpu.resize(bbytes(),op); cpu_push(victim); ++cpu_blocks; batch.emplace_back(b,n.cpu.data()); protected_nodes.insert(victim); batch_nodes.push_back(victim); }
   if(!room && c.max_disk_blocks) { HostBuf temp; temp.resize(bbytes(),op); op.block_d2h(b,temp.data()); save_disk_block(n,temp); }
   }
   n.gpu=-1; if(n.cpu.empty()&&n.disk<0) gc_dirty=true; owner[b]=-2; ++counters.gpu_evictions; out.push_back(b);
  }
  flush();
 }
 int alloc() { std::vector<int> v; alloc_batch(1,v); return v[0]; }
 void unref(int node) { auto& n=nodes[node]; --n.refs; n.used=++tick; if(!n.refs && !n.restoring && n.gpu>=0) gpu_push(node); }
 bool valid_slot(int s) const { return s>=0&&s<(int)slots.size()&&slots[s].state==1; }
 bool alive(const Checkpoint& q) const { for(int n:q.nodes) if(nodes[n].gpu<0&&nodes[n].cpu.empty()&&nodes[n].disk<0) return false; return true; }
 int add_checkpoint(int slot,const std::vector<int32_t>& tokens,int len,bool idle) {
  std::vector<int32_t> prefix(tokens.begin(),tokens.begin()+len); uint64_t hash=0; for(int32_t t:prefix) hash=step(hash,t);
  auto it=cpindex.find(hash); if(it!=cpindex.end()) { auto ids=it->second; for(int id:ids) if(checkpoints[id].live&&checkpoints[id].tokens==prefix) { if(checkpoints[id].restore_pins) return -1; remove_cp(id); } }
  if(!idle) { if(!c.max_cpu_tail_slots&&!c.max_disk_tail_slots) return -1; if(c.max_cpu_tail_slots) tail_room(); }
  Checkpoint q; q.tokens=std::move(prefix); q.hash=hash; q.used=++tick; q.gen=++next_cp_gen;
  auto& s=slots[slot]; q.nodes.assign(s.nodes.begin(),s.nodes.begin()+len/32);
  if(idle) { q.idle=slot; if(len%32) q.partial=s.blocks[len/32]; }
  else { HostBuf tail,part; tail.resize(tbytes(),op); op.tail_d2h(slot,tail.data(),len); if(len%32) { part.resize(bbytes(),op); op.block_d2h(s.blocks[len/32],part.data()); }
   if(c.max_cpu_tail_slots && cpu_tails<c.max_cpu_tail_slots) { q.tail=std::move(tail); q.part=std::move(part); ++cpu_tails; }
   else if(!save_disk_tail(q,tail,part)) return -1;
  }
  int id; if(free_checkpoints.empty()) { id=static_cast<int>(checkpoints.size()); checkpoints.push_back(std::move(q)); } else { id=free_checkpoints.back(); free_checkpoints.pop_back(); checkpoints[id]=std::move(q); } cpindex[hash].push_back(id); account(checkpoints[id],1); ++lengths[len]; ++epoch; return id;
 }
 void gc() {
  ++epoch;
  // A block with a missing ancestor cannot belong to any intact checkpoint.
  std::vector<int> state(nodes.size(),0);
  for(int f:free_nodes) state[f]=3;
  auto intact=[&](int start) {
   std::vector<int> path; int n=start;
   while(n>=0 && state[n]==0) { path.push_back(n); auto parent=nodes[n].key.parent_hash; n=parent?static_cast<int>(parent-1):-1; }
   bool ok=n<0 || state[n]==1;
   while(!path.empty()) { int x=path.back(); path.pop_back(); ok=ok&&(nodes[x].gpu>=0||!nodes[x].cpu.empty()||nodes[x].disk>=0); state[x]=ok?1:2; }
  };
  for(int i=0;i<(int)nodes.size();++i) if(!state[i]) intact(i);
  for(int i=0;i<(int)nodes.size();++i) if(state[i]==2&&!nodes[i].restore_pins) {
   auto& n=nodes[i]; if(n.refs) throw std::logic_error("active block lost ancestor");
   if(n.gpu>=0) { gpu_remove(i); free_block(n.gpu); n.gpu=-1; }
   if(!n.cpu.empty()) { cpu_remove(i); n.cpu.clear(); --cpu_blocks; }
   if(n.disk>=0) { disk_remove(i); op.disk_free_block(n.disk); n.disk=-1; --disk_blocks; }
  }
  for(int i=0;i<(int)checkpoints.size();++i) if(checkpoints[i].live&&!alive(checkpoints[i])) remove_cp(i);
  for(int i=0;i<(int)nodes.size();++i) if(state[i]==2&&!nodes[i].restore_pins) { index.erase(nodes[i].key); nodes[i]=Node{}; free_nodes.push_back(i); }
 }
 void release(int slot,int keep_partial) {
  auto& s=slots[slot]; for(size_t i=0;i<s.blocks.size();++i) { if(i<s.nodes.size()&&s.nodes[i]>=0) unref(s.nodes[i]); else if(s.blocks[i]!=keep_partial) free_block(s.blocks[i]); }
  s.blocks.clear(); s.nodes.clear(); s.committed_blocks=0; s.committed_parent=0;
 }
};
KvPrefixCacheManager::KvPrefixCacheManager(KvCacheConfig c,KvTransferOps o):p_(std::make_unique<Impl>(c,std::move(o))) {}
KvPrefixCacheManager::~KvPrefixCacheManager()=default;
void KvPrefixCacheManager::compute_prefix_hashes(const std::vector<int32_t>& tokens,std::vector<uint64_t>& hashes) { hashes.assign(tokens.size()+1,0); for(size_t i=0;i<tokens.size();++i) hashes[i+1]=step(hashes[i],tokens[i]); }
AcquireResult KvPrefixCacheManager::acquire_slot_for_prompt(const std::vector<int32_t>& prompt,int initial) { std::vector<uint64_t> hashes; compute_prefix_hashes(prompt,hashes); return acquire_slot_for_prompt_hashed(prompt,hashes,initial); }
AcquireResult KvPrefixCacheManager::acquire_slot_for_prompt_hashed(const std::vector<int32_t>& prompt,const std::vector<uint64_t>& hashes,int initial) {
 auto begin=begin_acquire_slot_for_prompt_hashed(prompt,hashes,initial);
 if(!begin.needs_async_restore) return {begin.ok,begin.slot,begin.matched_tokens,std::move(begin.gpu_blocks)};
 auto& j=begin.job; auto& op=p_->op;
 if(!j.cpu_blocks.empty()&&op.blocks_h2d_batch) op.blocks_h2d_batch(j.cpu_blocks);
 else for(auto [b,ptr]:j.cpu_blocks) op.block_h2d(b,ptr);
 bool blocks_ok=j.disk_blocks.empty()||op.blocks_disk_to_gpu_batch(j.disk_blocks);
 bool tail_ok=true;
 if(blocks_ok&&j.disk_tail_slot>=0) tail_ok=op.tail_disk_to_gpu(j.slot,j.disk_tail_slot,j.partial_gpu_block,j.partial_len,j.matched_tokens);
 else if(blocks_ok&&j.cpu_tail_ptr) {
  if(j.cpu_part_ptr) op.block_partial_h2d(j.partial_gpu_block,j.cpu_part_ptr,j.partial_len);
  op.tail_h2d(j.slot,j.cpu_tail_ptr,j.matched_tokens);
 }
 return finish_acquire_slot(j,blocks_ok,tail_ok);
}
bool KvPrefixCacheManager::prefix_needs_disk(const std::vector<int32_t>& prompt,const std::vector<uint64_t>& hashes,int len) const {
 if(len<=0||size_t(len)>=prompt.size()) return false;
 auto it=p_->cpindex.find(hashes.at(len));
 if(it==p_->cpindex.end()) return false;
 for(int id:it->second) {
  auto& q=p_->checkpoints[id];
  if(int(q.tokens.size())!=len||!std::equal(q.tokens.begin(),q.tokens.end(),prompt.begin())||!p_->alive(q)) continue;
  if(q.disk_tail>=0) return true;
  for(int n:q.nodes) if(p_->nodes[n].disk>=0) return true;
 }
 return false;
}
bool KvPrefixCacheManager::is_prefix_restoring(const std::vector<int32_t>& prompt,const std::vector<uint64_t>& hashes) const {
 int len=peek_match_length_hashed(prompt,hashes);
 if(!len) return false;
 for(int id:p_->cpindex.at(hashes[len])) {
  auto& q=p_->checkpoints[id];
  if(int(q.tokens.size())!=len||!std::equal(q.tokens.begin(),q.tokens.end(),prompt.begin())||!p_->alive(q)) continue;
  if(q.restore_pins) return true;
  for(int n:q.nodes) if(p_->nodes[n].restoring) return true;
 }
 return false;
}
BeginAcquireResult KvPrefixCacheManager::begin_acquire_slot_for_prompt_hashed(const std::vector<int32_t>& prompt,const std::vector<uint64_t>& hashes,int initial) {
 auto& p=*p_; BeginAcquireResult out; if(initial<0||initial>p.c.max_context||prompt.size()>static_cast<size_t>(p.c.max_context)) return out;
 int free=-1, idle=-1; for(int i=0;i<(int)p.slots.size();++i) { if(p.slots[i].state==0&&free<0) free=i; if(p.slots[i].state==2&&(idle<0||p.checkpoints[p.slots[i].checkpoint].used<p.checkpoints[p.slots[idle].checkpoint].used)) idle=i; }
 if(free<0&&idle<0) return out;
 if(hashes.size()!=prompt.size()+1) throw std::invalid_argument("invalid prefix hashes");
 int match=-1; std::vector<int> dead;
 for(auto [len,count]:p.lengths) { (void)count; if(len>=(int)prompt.size()) continue; auto it=p.cpindex.find(hashes[len]); if(it==p.cpindex.end()) continue;
  for(int id:it->second) { auto& q=p.checkpoints[id]; if(q.tokens.size()!=static_cast<size_t>(len)||!std::equal(q.tokens.begin(),q.tokens.end(),prompt.begin())) continue; if(!p.alive(q)) { dead.push_back(id); continue; } match=id; break; } if(match>=0) break;
 }
 for(int id:dead) p.remove_cp(id);
 if(match>=0) {
  auto& q=p.checkpoints[match];
  if(q.restore_pins) return out;
  for(int n:q.nodes) if(p.nodes[n].restoring) return out;
 }
 int len=match<0?0:static_cast<int>(p.checkpoints[match].tokens.size()); int need=p.blocks(std::max(initial,len)); int missing=0, pinned=0;
 if(match>=0) for(int n:p.checkpoints[match].nodes) { if(p.nodes[n].gpu<0) ++missing; else if(p.nodes[n].refs==0) ++pinned; }
 int extra=need-len/32; int available=p.available()-pinned;
 for(auto& candidate:p.slots) if(candidate.state==2 && p.checkpoints[candidate.checkpoint].partial>=0) ++available;
 if(missing+extra>available) return out;
 p.protected_cp=match; if(match>=0) for(int n:p.checkpoints[match].nodes) if(p.nodes[n].gpu<0) p.protected_nodes.insert(n);
 int slot=match>=0&&p.checkpoints[match].idle>=0?p.checkpoints[match].idle:(free>=0?free:idle);
 if(p.slots[slot].state==2 && (match<0||p.slots[slot].checkpoint!=match)) p.offload_idle(p.slots[slot].checkpoint);
 // Reclaim partial blocks held by other idle slots before reserving blocks.
 int target=missing+extra;
 while(p.available()-pinned < target) {
  int victim=-1; for(int i=0;i<(int)p.slots.size();++i) if(i!=slot && p.slots[i].state==2 && p.checkpoints[p.slots[i].checkpoint].partial>=0 && (victim<0 || p.checkpoints[p.slots[i].checkpoint].used<p.checkpoints[p.slots[victim].checkpoint].used)) victim=i;
  if(victim<0) break;
  p.offload_idle(p.slots[victim].checkpoint);
 }
 auto& s=p.slots[slot]; s.state=1; s.checkpoint=-1; s.matched_cp=-1; s.matched_gen=0; s.prefill_cp=-1; s.prefill_gen=0; s.blocks.clear(); s.nodes.clear();
 auto& j=out.job;
 j.slot=out.slot=slot; j.match_cp=match; j.matched_tokens=out.matched_tokens=len;
 j.initial_tokens=initial; j.prompt_tokens=prompt.size();
 if(match>=0) {
  auto& q=p.checkpoints[match]; ++q.restore_pins;
  j.idle_gpu_hit=q.idle>=0;
  for(int n:q.nodes) {
   auto& node=p.nodes[n];
   if(node.gpu>=0) { p.ref(n); j.pinned_gpu_nodes.push_back(n); }
   else { node.restoring=true; ++node.restore_pins; j.restoring_nodes.push_back(n); }
  }
  p.alloc_batch(target-(j.idle_gpu_hit&&len%32),j.all_reserved_blocks);
  size_t next=0;
  for(int n:j.restoring_nodes) {
   auto& node=p.nodes[n]; int b=j.all_reserved_blocks[next++];
   if(node.disk>=0) j.disk_blocks.emplace_back(b,node.disk);
   else j.cpu_blocks.emplace_back(b,node.cpu.data());
  }
  if(!j.idle_gpu_hit) {
   j.partial_len=len%32;
   if(j.partial_len) j.partial_gpu_block=j.all_reserved_blocks[next];
   j.disk_tail_slot=q.disk_tail; j.cpu_tail_ptr=q.tail.data(); j.cpu_part_ptr=q.part.data();
  }
  out.needs_async_restore=missing||!j.idle_gpu_hit;
 }
 p.protected_cp=-1; p.protected_nodes.clear();
 out.ok=true;
 if(!out.needs_async_restore) {
  auto result=finish_acquire_slot(j,true,true);
  out.gpu_blocks=std::move(result.gpu_blocks);
 }
 return out;
}
AcquireResult KvPrefixCacheManager::finish_acquire_slot(KvRestoreJob& j,bool blocks_ok,bool tail_ok) {
 const bool transfer_ok=blocks_ok&&tail_ok;
 AcquireResult out; auto& p=*p_;
 int slot=std::exchange(j.slot,-1),match=j.match_cp,len=j.matched_tokens,initial=j.initial_tokens;
 auto& s=p.slots.at(slot); auto& reserved=j.all_reserved_blocks;
 int need=p.blocks(std::max(initial,len));
 if(match>=0) {
  auto& q=p.checkpoints[match]; --q.restore_pins;
  for(int n:j.restoring_nodes) {
   auto& node=p.nodes[n]; node.restoring=false; --node.restore_pins;
   // A parallel prefill can have committed this same block while we read it.
   if(!transfer_ok&&node.gpu>=0) {
    if(!node.cpu.empty()) { p.cpu_remove(n); node.cpu.clear(); --p.cpu_blocks; }
    if(!node.refs) p.gpu_push(n);
   }
  }
  if(!transfer_ok) {
   for(int n:j.pinned_gpu_nodes) p.unref(n);
   for(int n:j.restoring_nodes) {
    auto& node=p.nodes[n];
    if((!blocks_ok||node.gpu>=0)&&node.disk>=0) { p.disk_remove(n); p.op.disk_free_block(node.disk); node.disk=-1; --p.disk_blocks; }
   }
   for(int b:reserved) p.free_block(b);
   p.protected_cp=-1; p.protected_nodes.clear(); p.remove_cp(match); p.gc(); p.gc_dirty=false;
   int cold_need=p.blocks(initial);
   int reclaimable=0; for(auto& candidate:p.slots) if(candidate.state==2 && p.checkpoints[candidate.checkpoint].partial>=0) ++reclaimable;
   if(cold_need>p.available()+reclaimable) { s=Impl::Slot{}; return out; }
   while(cold_need>p.available()) { int victim=-1; for(int i=0;i<(int)p.slots.size();++i) if(p.slots[i].state==2 && p.checkpoints[p.slots[i].checkpoint].partial>=0 && (victim<0||p.checkpoints[p.slots[i].checkpoint].used<p.checkpoints[p.slots[victim].checkpoint].used)) victim=i; p.offload_idle(p.slots[victim].checkpoint); }
   s.state=1; s.checkpoint=-1; p.op.reset_slot(slot); std::vector<int> cold; p.alloc_batch(cold_need,cold); for(int b:cold) { s.blocks.push_back(b); s.nodes.push_back(-1); }
   p.table(slot); if(p.gc_dirty) {p.gc();p.gc_dirty=false;} out.ok=true; out.slot=slot; out.gpu_blocks=s.blocks; ++p.counters.prefix_misses; p.counters.total_prompt_tokens+=j.prompt_tokens; return out;
  }
  if(j.disk_tail_slot>=0) ++p.counters.disk_tail_restores;
  else if(j.cpu_tail_ptr) ++p.counters.cpu_tail_restores;
  size_t next=0;
  for(int n:q.nodes) { auto& node=p.nodes[n];
   if(next<j.restoring_nodes.size()&&j.restoring_nodes[next]==n) {
    int b=reserved[next++];
    if(node.gpu>=0) p.free_block(b);
    else { node.gpu=b; p.owner[b]=n; }
    p.ref(n);
    if(node.disk>=0) { p.disk_remove(n); p.op.disk_free_block(node.disk); node.disk=-1; --p.disk_blocks; ++p.counters.disk_block_restores; }
    else { p.cpu_remove(n); node.cpu.clear(); --p.cpu_blocks; ++p.counters.cpu_block_restores; }
   } node.used=++p.tick; s.blocks.push_back(node.gpu); s.nodes.push_back(n); }
  s.committed_blocks=static_cast<int>(q.nodes.size()); s.committed_parent=q.nodes.empty()?0:static_cast<uint64_t>(q.nodes.back())+1;
  if(len%32) { int b; if(q.idle>=0) { b=q.partial; q.partial=-1; p.owner[b]=-2; } else { b=reserved[next++]; } s.blocks.push_back(b); s.nodes.push_back(-1); }
  if(q.idle>=0) { if(q.partial>=0) p.free_block(q.partial); q.idle=-1;
   p.tail_room();
   if(p.cpu_tails<p.c.max_cpu_tail_slots) { q.tail.resize(p.tbytes(),p.op); p.op.tail_d2h(slot,q.tail.data(),len); ++p.cpu_tails; if(len%32) { q.part.resize(p.bbytes(),p.op); p.op.block_d2h(s.blocks[len/32],q.part.data()); } }
   else if(p.c.max_disk_tail_slots) { Impl::HostBuf tail,part; tail.resize(p.tbytes(),p.op); p.op.tail_d2h(slot,tail.data(),len); if(len%32) {part.resize(p.bbytes(),p.op);p.op.block_d2h(s.blocks[len/32],part.data());} if(!p.save_disk_tail(q,tail,part)) p.remove_cp(match); }
   else p.remove_cp(match);
  }
  while(next<reserved.size()) { s.blocks.push_back(reserved[next++]); s.nodes.push_back(-1); }
  if(p.checkpoints[match].live) { p.checkpoints[match].used=++p.tick; s.matched_cp=match; s.matched_gen=p.checkpoints[match].gen; }
 } else { p.op.reset_slot(slot); p.alloc_batch(need,reserved); for(int b:reserved) { s.blocks.push_back(b); s.nodes.push_back(-1); } }
 while((int)s.blocks.size()<need) { s.blocks.push_back(p.alloc()); s.nodes.push_back(-1); }
 p.protected_cp=-1; p.protected_nodes.clear();
 p.table(slot); if(p.gc_dirty) { p.gc(); p.gc_dirty=false; } out.ok=true; out.slot=slot; out.matched_tokens=len; out.gpu_blocks=s.blocks;
 ++(len?p.counters.prefix_hits:p.counters.prefix_misses); p.counters.total_matched_tokens+=len; p.counters.total_prompt_tokens+=j.prompt_tokens; return out;
}
void KvPrefixCacheManager::cancel_acquire_slot(KvRestoreJob& j) {
 auto& p=*p_;
 int slot=std::exchange(j.slot,-1),match=j.match_cp;
 if(slot<0) return;
 auto& s=p.slots.at(slot);
 if(match>=0) {
  auto& q=p.checkpoints[match]; --q.restore_pins;
  for(int n:j.restoring_nodes) {
   auto& node=p.nodes[n]; node.restoring=false; --node.restore_pins;
   if(node.gpu>=0) {
    if(!node.cpu.empty()) { p.cpu_remove(n); node.cpu.clear(); --p.cpu_blocks; }
    if(node.disk>=0) { p.disk_remove(n); p.op.disk_free_block(node.disk); node.disk=-1; --p.disk_blocks; }
    if(!node.refs) p.gpu_push(n);
   }
  }
  for(int n:j.pinned_gpu_nodes) p.unref(n);
  for(int b:j.all_reserved_blocks) p.free_block(b);
  if(j.idle_gpu_hit && q.live && q.idle==slot) { s=Impl::Slot{}; s.state=2; s.checkpoint=match; }
  else s=Impl::Slot{};
 } else {
  for(int b:j.all_reserved_blocks) p.free_block(b);
  s=Impl::Slot{};
 }
 p.protected_cp=-1; p.protected_nodes.clear();
 if(p.gc_dirty) { p.gc(); p.gc_dirty=false; }
}
int KvPrefixCacheManager::peek_match_length(const std::vector<int32_t>& prompt) const { std::vector<uint64_t> hashes; compute_prefix_hashes(prompt,hashes); return peek_match_length_hashed(prompt,hashes); }
int KvPrefixCacheManager::peek_match_length_hashed(const std::vector<int32_t>& prompt,const std::vector<uint64_t>& hashes) const {
 const auto& p=*p_; if(prompt.size()<=1 || p.lengths.empty()) return 0;
 if(hashes.size()!=prompt.size()+1) throw std::invalid_argument("invalid prefix hashes");
 for(auto [len,count]:p.lengths) { (void)count; if(len>=(int)prompt.size()) continue; auto it=p.cpindex.find(hashes[len]); if(it==p.cpindex.end()) continue;
  for(int id:it->second) { const auto& q=p.checkpoints[id]; if(q.live && q.tokens.size()==static_cast<size_t>(len) && p.alive(q) && std::equal(q.tokens.begin(),q.tokens.end(),prompt.begin())) return len; }
 }
 return 0;
}
bool KvPrefixCacheManager::has_checkpoint_prefix(const std::vector<int32_t>& tokens,int len) const {
 const auto& p=*p_; if(len<64 || len>(int)tokens.size() || !p.lengths.count(len)) return false;
 uint64_t hash=0; for(int i=0;i<len;++i) hash=step(hash,tokens[i]);
 auto it=p.cpindex.find(hash); if(it==p.cpindex.end()) return false;
 for(int id:it->second) { const auto& q=p.checkpoints[id]; if(q.live && q.tokens.size()==size_t(len) && p.alive(q) && std::equal(q.tokens.begin(),q.tokens.end(),tokens.begin())) return true; }
 return false;
}
void KvPrefixCacheManager::save_intermediate_checkpoint(int slot,const std::vector<int32_t>& tokens,bool keep_hot) {
 auto& p=*p_; int len=static_cast<int>(tokens.size()); if(len<64 || (!p.c.max_cpu_tail_slots&&!p.c.max_disk_tail_slots) || has_checkpoint_prefix(tokens,len)) return;
 commit_full_blocks(slot,tokens,len); int id=p.add_checkpoint(slot,tokens,len,false); if(id>=0) { auto& q=p.checkpoints[id];
  if(keep_hot) { q.shared_prefix=true; for(int n:q.nodes) { ++p.nodes[n].shared_cps; p.reclassify_node(n); } }
  else p.supersede(q); }
}
AcquireResult KvPrefixCacheManager::upgrade_empty_slot_prefix(int slot,const std::vector<int32_t>& prompt,int initial) {
 auto& p=*p_; if(!p.valid_slot(slot)||p.slots[slot].committed_blocks!=0) return {false,slot,0,{}};
 std::vector<uint64_t> hashes; compute_prefix_hashes(prompt,hashes); if(!peek_match_length_hashed(prompt,hashes)) return {false,slot,0,{}};
 p.release(slot,-1); p.slots[slot]=Impl::Slot{};
 if(p.counters.prefix_misses>0) --p.counters.prefix_misses;
 if(p.counters.total_prompt_tokens>=prompt.size()) p.counters.total_prompt_tokens-=prompt.size();
 auto res=acquire_slot_for_prompt_hashed(prompt,hashes,initial); if(res.ok) return res;
 auto& s=p.slots[slot]; s=Impl::Slot{}; s.state=1; p.op.reset_slot(slot); std::vector<int> blocks; p.alloc_batch(p.blocks(initial),blocks);
 for(int b:blocks) { s.blocks.push_back(b); s.nodes.push_back(-1); } p.table(slot); ++p.counters.prefix_misses; p.counters.total_prompt_tokens+=prompt.size();
 return {true,slot,0,s.blocks};
}
bool KvPrefixCacheManager::ensure_slot_capacity(int slot,int required) {
 auto& p=*p_; if(!p.valid_slot(slot)||required<0||required>p.c.max_context) return false; auto& s=p.slots[slot]; int add=p.blocks(required)-static_cast<int>(s.blocks.size()); if(add<=0) return true; int reclaimable=0; for(auto& candidate:p.slots) if(candidate.state==2 && p.checkpoints[candidate.checkpoint].partial>=0) ++reclaimable;
 if(add>p.available()+reclaimable) return false;
 while(add>p.available()) { int victim=-1; for(int i=0;i<(int)p.slots.size();++i) if(p.slots[i].state==2 && p.checkpoints[p.slots[i].checkpoint].partial>=0 && (victim<0||p.checkpoints[p.slots[i].checkpoint].used<p.checkpoints[p.slots[victim].checkpoint].used)) victim=i; p.offload_idle(p.slots[victim].checkpoint); }
 std::vector<int> reserved; p.alloc_batch(add,reserved); for(int b:reserved) { s.blocks.push_back(b); s.nodes.push_back(-1); } p.table(slot); if(p.gc_dirty) { p.gc(); p.gc_dirty=false; } return true;
}
void KvPrefixCacheManager::commit_full_blocks(int slot,const std::vector<int32_t>& tokens,int len) {
 auto& p=*p_; if(!p.valid_slot(slot)||len<0||len>p.c.max_context||static_cast<size_t>(len)>tokens.size()||p.blocks(len)>(int)p.slots[slot].blocks.size()) throw std::invalid_argument("invalid KV commit");
 auto& s=p.slots[slot]; int target_blocks=len/32; if(target_blocks<=s.committed_blocks) return; uint64_t parent=s.committed_parent; bool changed=false;
 for(int i=s.committed_blocks;i<target_blocks;++i) { BlockKey key; key.parent_hash=parent; std::copy_n(tokens.begin()+i*32,32,key.tokens.begin()); auto it=p.index.find(key); int n;
  if(it==p.index.end()) { if(p.free_nodes.empty()) { n=static_cast<int>(p.nodes.size()); p.nodes.emplace_back(); p.nodes[n].key=key; p.nodes[n].used=++p.tick; } else { n=p.free_nodes.back(); p.free_nodes.pop_back(); p.nodes[n]=Impl::Node{}; p.nodes[n].key=key; p.nodes[n].used=++p.tick; } p.index.emplace(key,n); } else n=it->second;
  if(s.nodes[i]>=0 && s.nodes[i]!=n) throw std::invalid_argument("committed tokens changed");
  if(s.nodes[i]<0) { auto& node=p.nodes[n]; int old=s.blocks[i]; if(node.gpu>=0) { p.free_block(old); s.blocks[i]=node.gpu; changed=true; } else { node.gpu=old; p.owner[old]=n; if(!node.restoring&&!node.cpu.empty()) { p.cpu_remove(n); node.cpu.clear(); --p.cpu_blocks; } if(!node.restoring&&node.disk>=0) { p.disk_remove(n); p.op.disk_free_block(node.disk); node.disk=-1; --p.disk_blocks; } } p.ref(n); node.used=++p.tick; s.nodes[i]=n; }
  parent=static_cast<uint64_t>(n)+1;
 }
 s.committed_blocks=target_blocks; s.committed_parent=parent;
 if(changed) p.table(slot);
}
void KvPrefixCacheManager::save_prefill_checkpoint(int slot,const std::vector<int32_t>& tokens) { auto& p=*p_; if(tokens.size()<64||(!p.c.max_cpu_tail_slots&&!p.c.max_disk_tail_slots)) return; commit_full_blocks(slot,tokens,static_cast<int>(tokens.size())); int id=p.add_checkpoint(slot,tokens,static_cast<int>(tokens.size()),false); if(id>=0) { auto& s=p.slots[slot]; s.prefill_cp=id; s.prefill_gen=p.checkpoints[id].gen; p.mark_superseded_lineage(s.matched_cp,s.matched_gen); } }
void KvPrefixCacheManager::release_slot(int slot,const std::vector<int32_t>& tokens,int len,bool save) {
 auto& p=*p_; if(!p.valid_slot(slot)) throw std::invalid_argument("invalid KV slot"); if(save&&len>=32) { commit_full_blocks(slot,tokens,len); int id=p.add_checkpoint(slot,tokens,len,true); if(id<0) { release_slot(slot,tokens,len,false); return; } auto& active=p.slots[slot]; p.checkpoints[id].base_cp=active.prefill_cp; p.checkpoints[id].base_gen=active.prefill_gen; p.mark_superseded_lineage(active.matched_cp,active.matched_gen); int part=p.checkpoints[id].partial; p.release(slot,part); if(part>=0) p.owner[part]=-3; p.slots[slot].state=2; p.slots[slot].checkpoint=id; p.slots[slot].matched_cp=-1; p.slots[slot].matched_gen=0; p.slots[slot].prefill_cp=-1; p.slots[slot].prefill_gen=0; } else { p.release(slot,-1); p.slots[slot]=Impl::Slot{}; } if(p.gc_dirty) { p.gc(); p.gc_dirty=false; }
}
bool KvPrefixCacheManager::preempt_slot_to_cpu(int slot,const std::vector<int32_t>& tokens,int len) {
 auto& p=*p_; if(!p.valid_slot(slot)) return false; bool saved=false; if(len>=32&&(p.c.max_cpu_tail_slots||p.c.max_disk_tail_slots)) { commit_full_blocks(slot,tokens,len); saved=p.add_checkpoint(slot,tokens,len,false)>=0; } p.release(slot,-1); p.slots[slot]=Impl::Slot{}; if(p.gc_dirty) { p.gc(); p.gc_dirty=false; } return saved;
}
uint64_t KvPrefixCacheManager::epoch() const { return p_->epoch; }
KvCacheStats KvPrefixCacheManager::stats() const {
 auto& p=*p_; auto s=p.counters; s.gpu_blocks_total=p.c.num_gpu_blocks; s.block_metadata_entries=p.index.size(); s.cpu_blocks_cached=p.cpu_blocks; s.cpu_blocks_max=p.c.max_cpu_blocks; s.cpu_tails_cached=p.cpu_tails; s.cpu_tails_max=p.c.max_cpu_tail_slots; s.disk_blocks_cached=p.disk_blocks; s.disk_blocks_max=p.c.max_disk_blocks; s.disk_tails_cached=p.disk_tails; s.disk_tails_max=p.c.max_disk_tail_slots;
 for(auto& slot:p.slots) { if(slot.state==0) ++s.free_slots; else if(slot.state==1) ++s.active_slots; else ++s.idle_cached_slots; }
 for(int o:p.owner) { if(o==-1) ++s.gpu_blocks_free; else if(o==-3) ++s.gpu_blocks_cached; else if(o==-2||p.nodes[o].refs>0) ++s.gpu_blocks_active; else ++s.gpu_blocks_cached; } return s;
}
}
