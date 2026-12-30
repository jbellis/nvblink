#include "disk_kv.hpp"
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <limits>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unistd.h>

namespace nvb {
namespace {
constexpr size_t alignment=4096;
size_t aligned(size_t n) {
 if(n>std::numeric_limits<size_t>::max()-(alignment-1)) throw std::overflow_error("disk KV size overflow");
 return (n+alignment-1)&~(alignment-1);
}
struct Buffer { void* p=nullptr; explicit Buffer(size_t n) { if(posix_memalign(&p,alignment,n)) throw std::bad_alloc(); } ~Buffer(){std::free(p);} };
}
struct DiskKvStore::Impl {
 struct Slab { int fd=-1; bool direct=false; size_t stride=0; std::vector<int> free; std::vector<bool> allocated, pending, failed; size_t active=0; };
 size_t block_bytes,tail_bytes,max_inflight_blocks_,max_inflight_tails_; Slab blocks,tails;
 std::mutex mu; std::condition_variable cv; std::deque<std::function<void()>> read_queue, write_queue; bool stopping=false; std::vector<std::thread> workers;
 static void open_slab(Slab& s,const std::string& dir,const char* name,size_t count,size_t stride) {
  s.stride=stride; if(!count) return;
  if(count>static_cast<size_t>(std::numeric_limits<int>::max()) || stride>static_cast<size_t>(std::numeric_limits<off_t>::max())/count) throw std::overflow_error("disk KV slab too large");
  static std::atomic<unsigned long> serial{0};
  for(int attempt=0;attempt<100;++attempt) {
   std::string path=dir+"/.nvb-"+name+"-"+std::to_string(getpid())+"-"+std::to_string(serial++);
   int flags=O_RDWR|O_CREAT|O_EXCL|O_CLOEXEC;
   s.fd=::open(path.c_str(),flags|O_DIRECT,0600); s.direct=s.fd>=0;
   if(s.fd<0 && errno==EINVAL) s.fd=::open(path.c_str(),flags,0600);
   if(s.fd<0 && errno==EEXIST) continue;
   if(s.fd<0) throw std::runtime_error(std::string("disk KV open: ")+std::strerror(errno));
   if(::unlink(path.c_str())!=0) { int e=errno; ::close(s.fd); s.fd=-1; throw std::runtime_error(std::string("disk KV unlink: ")+std::strerror(e)); }
   if(::ftruncate(s.fd,static_cast<off_t>(count*stride))!=0) { int e=errno; ::close(s.fd); s.fd=-1; throw std::runtime_error(std::string("disk KV truncate: ")+std::strerror(e)); }
   s.allocated.resize(count); s.pending.resize(count); s.failed.resize(count);
   for(size_t i=count;i>0;--i) s.free.push_back(static_cast<int>(i-1));
   return;
  }
  throw std::runtime_error("disk KV could not create unique slab");
 }
 Impl(const std::string& dir,size_t bb,size_t nb,size_t tb,size_t nt,int threads,size_t inflight_blocks,size_t inflight_tails):block_bytes(bb),tail_bytes(tb),max_inflight_blocks_(inflight_blocks?inflight_blocks:std::min<size_t>(512,std::max<size_t>(1,nb/4))),max_inflight_tails_(inflight_tails?inflight_tails:4) {
  if(threads<=0 || (nb&&!bb) || (nt&&!tb) || tb>std::numeric_limits<size_t>::max()-bb) throw std::invalid_argument("invalid disk KV dimensions");
  size_t ta=aligned(tb), ba=aligned(bb); if(ta>std::numeric_limits<size_t>::max()-ba) throw std::overflow_error("disk KV tail stride overflow");
  try { open_slab(blocks,dir,"blocks",nb,ba); open_slab(tails,dir,"tails",nt,ta+ba);
   for(int i=0;i<threads;++i) workers.emplace_back([this]{ for(;;) { std::function<void()> f; { std::unique_lock lock(mu); cv.wait(lock,[&]{return stopping||!read_queue.empty()||!write_queue.empty();}); if(read_queue.empty()&&write_queue.empty()&&stopping) return; auto& queue=read_queue.empty()?write_queue:read_queue; f=std::move(queue.front()); queue.pop_front(); } f(); } });
  } catch(...) { {std::lock_guard lock(mu); stopping=true;} cv.notify_all(); for(auto& t:workers)t.join(); if(blocks.fd>=0)close(blocks.fd); if(tails.fd>=0)close(tails.fd); throw; }
 }
 ~Impl() { {std::lock_guard lock(mu); stopping=true;} cv.notify_all(); for(auto& t:workers)t.join(); if(blocks.fd>=0)close(blocks.fd); if(tails.fd>=0)close(tails.fd); }
 int alloc(Slab& s) { std::lock_guard lock(mu); if(s.free.empty())return -1; int id=s.free.back(); s.free.pop_back(); s.allocated[id]=true; s.failed[id]=false; return id; }
 bool valid(Slab& s,int id) { return id>=0 && static_cast<size_t>(id)<s.allocated.size() && s.allocated[id]; }
 void release(Slab& s,int id) { std::unique_lock lock(mu); if(!valid(s,id)) throw std::invalid_argument("invalid disk KV slot"); cv.wait(lock,[&]{return !s.pending[id];}); s.allocated[id]=false; s.free.push_back(id); }
 bool io(Slab& s,bool write,int id,void* ptr,size_t size,size_t offset=0) {
  size_t done=0; off_t base=static_cast<off_t>(static_cast<size_t>(id)*s.stride+offset);
  while(done<size) { ssize_t n=write?::pwrite(s.fd,static_cast<char*>(ptr)+done,size-done,base+done): ::pread(s.fd,static_cast<char*>(ptr)+done,size-done,base+done); if(n<0&&errno==EINTR)continue; if(n<=0 || (s.direct && static_cast<size_t>(n)%alignment)) { std::fprintf(stderr,"disk KV %s failed: %s\n",write?"write":"read",n<0?std::strerror(errno):"short I/O"); return false; } done+=static_cast<size_t>(n); }
  if(!s.direct) {
   if(write) (void)::sync_file_range(s.fd,base,size,SYNC_FILE_RANGE_WRITE|SYNC_FILE_RANGE_WAIT_AFTER);
   posix_fadvise(s.fd,base,size,POSIX_FADV_DONTNEED);
  }
  return true;
 }
 // Each region has its own aligned disk offset; the last page is padded locally.
 bool region(Slab& s,bool write,int id,void* ptr,size_t len,size_t off) {
  if (!len) return true;
  size_t full=len & ~(alignment-1); auto* p=static_cast<char*>(ptr);
  if (full) {
   if (reinterpret_cast<uintptr_t>(p)%alignment==0) { if(!io(s,write,id,p,full,off)) return false; }
   else { Buffer tmp(full); if(write) std::memcpy(tmp.p,p,full); if(!io(s,write,id,tmp.p,full,off)) return false; if(!write) std::memcpy(p,tmp.p,full); }
  }
  if (len!=full) { Buffer last(alignment); std::memset(last.p,0,alignment); if(write) std::memcpy(last.p,p+full,len-full); if(!io(s,write,id,last.p,alignment,off+full)) return false; if(!write) std::memcpy(p+full,last.p,len-full); }
  return true;
 }
 struct Piece { void* ptr; size_t size,offset; };
 std::vector<Piece> pieces(void* tail,void* part) {
  std::vector<Piece> v; size_t pages=(tail_bytes+alignment-1)/alignment;
  size_t stripe=std::max<size_t>(1,(pages+workers.size()-1)/workers.size())*alignment;
  for(size_t off=0;off<tail_bytes;off+=stripe) v.push_back({static_cast<char*>(tail)+off,std::min(stripe,tail_bytes-off),off});
  if(part) v.push_back({part,block_bytes,aligned(tail_bytes)});
  return v;
 }
 struct BatchState final : DiskReadHandle {
  std::atomic<size_t> left; std::atomic<bool> success_{true}; std::mutex done_mu; std::condition_variable done_cv;
  explicit BatchState(size_t n):left(n) {}
  void finish(bool success) { std::lock_guard lock(done_mu); if(!success) success_=false; if(--left==0) done_cv.notify_all(); }
  bool is_done() const override { return left==0; }
  bool ok() const override { return is_done()&&success_; }
  static auto failed() { auto h=std::make_shared<BatchState>(0); h->success_=false; return h; }
  bool wait() override { std::unique_lock lock(done_mu); done_cv.wait(lock,[&]{return left==0;}); return ok(); }
 };
 static void publish(std::deque<std::function<void()>>& queue,std::vector<std::function<void()>>& tasks) {
  size_t orig=queue.size(); try { for(auto& task:tasks) queue.push_back(std::move(task)); } catch(...) { queue.resize(orig); throw; }
 }
 // Waiting readers must not starve the writes they depend on. Promote
 // already queued writes first, including every stripe of a pending tail.
 void publish_reads(bool pending,std::vector<std::function<void()>>& tasks) {
  if(pending) while(!write_queue.empty()) {
   read_queue.push_back(std::move(write_queue.front()));
   write_queue.pop_front();
  }
  publish(read_queue,tasks);
 }
 void write_tail(int id,void* tail,void* part,std::function<void(void*)> release_fn,std::function<void()> before_write) {
  auto v=pieces(tail,part);
  struct State { std::once_flag ready; std::function<void()> before_write; std::atomic<size_t> left; std::atomic<bool> ok{true}; std::function<void(void*)> release; void* tail; void* part; State(size_t n,std::function<void(void*)> f,void* a,void* b):left(n),release(std::move(f)),tail(a),part(b){} };
  auto state=std::make_shared<State>(v.size(),std::move(release_fn),tail,part);
  state->before_write=std::move(before_write);
  std::vector<std::function<void()>> tasks; tasks.reserve(v.size());
  for(auto piece:v) tasks.emplace_back([this,id,piece,state] {
   // All stripes must see prepared buffers, even if the first worker fails.
   std::call_once(state->ready,[&] {
    try { if(state->before_write) state->before_write(); }
    catch(...) { state->ok=false; }
   });
   try { if(state->ok&&!region(tails,true,id,piece.ptr,piece.size,piece.offset)) state->ok=false; } catch(...) {state->ok=false;}
   if(state->left.fetch_sub(1)==1) {
    try { state->release(state->tail); } catch(...) { std::fprintf(stderr,"disk KV release callback failed\n"); }
    if(state->part) try { state->release(state->part); } catch(...) { std::fprintf(stderr,"disk KV release callback failed\n"); }
    {std::lock_guard lock(mu); tails.failed[id]=!state->ok; tails.pending[id]=false; --tails.active;} cv.notify_all();
   }
  });
  std::unique_lock lock(mu); if(!valid(tails,id)||tails.pending[id]) throw std::invalid_argument("invalid or busy disk KV slot"); cv.wait(lock,[&]{return tails.active<max_inflight_tails_;}); if(!valid(tails,id)||tails.pending[id]) throw std::invalid_argument("invalid or busy disk KV slot");
  publish(write_queue,tasks); tails.pending[id]=true; ++tails.active; lock.unlock(); cv.notify_all();
 }
 std::shared_ptr<DiskReadHandle> read_tail(int id,void* tail,void* part) {
  auto v=pieces(tail,part); auto state=std::make_shared<BatchState>(v.size());
  std::vector<std::function<void()>> tasks; tasks.reserve(v.size());
  for(auto piece:v) tasks.emplace_back([this,id,piece,state]{bool ok=false; try {
   std::unique_lock lock(mu);
   cv.wait(lock,[&]{return !tails.pending[id];});
   bool ready=!tails.failed[id]; lock.unlock();
   ok=ready&&region(tails,false,id,piece.ptr,piece.size,piece.offset);}catch(...) {} state->finish(ok);});
  {std::unique_lock lock(mu); if(!valid(tails,id)) return BatchState::failed();
   publish_reads(tails.pending[id],tasks);}
  cv.notify_all(); return state;
 }
 void enqueue_write(Slab& s,int id,void* a,void* b,std::function<void(void*)> release,size_t limit,bool tail,std::function<void()> before_write) {
  std::vector<std::function<void()>> tasks;
  tasks.emplace_back([this,&s,id,a,b,release=std::move(release),tail,before_write=std::move(before_write)] {
   bool ok=false; try { if(before_write) before_write();
    size_t data=tail?tail_bytes+(b?block_bytes:0):block_bytes; size_t bytes=aligned(data); bool direct_ptr=!tail && bytes==block_bytes && reinterpret_cast<uintptr_t>(a)%alignment==0; if(direct_ptr) ok=io(s,true,id,a,bytes); else { Buffer tmp(bytes); std::memset(tmp.p,0,bytes); std::memcpy(tmp.p,a,tail?tail_bytes:block_bytes); if(tail&&b) std::memcpy(static_cast<char*>(tmp.p)+tail_bytes,b,block_bytes); ok=io(s,true,id,tmp.p,bytes); } } catch(...) { std::fprintf(stderr,"disk KV write preparation failed\n"); }
   try { release(a); if(b) release(b); } catch(...) { std::fprintf(stderr,"disk KV release callback failed\n"); }
   {std::lock_guard lock(mu); s.failed[id]=!ok; s.pending[id]=false; --s.active;} cv.notify_all();
  });
  std::unique_lock lock(mu); if(!valid(s,id)||s.pending[id]) throw std::invalid_argument("invalid or busy disk KV slot"); cv.wait(lock,[&]{return s.active<limit;}); if(!valid(s,id)||s.pending[id]) throw std::invalid_argument("invalid or busy disk KV slot");
  publish(write_queue,tasks); s.pending[id]=true; ++s.active; lock.unlock(); cv.notify_one();
 }
 bool read(Slab& s,int id,void* a,void* b,bool tail) {
  {std::unique_lock lock(mu); if(!valid(s,id))return false; cv.wait(lock,[&]{return !s.pending[id];}); if(s.failed[id])return false;}
  try { size_t data=tail?tail_bytes+(b?block_bytes:0):block_bytes; size_t bytes=aligned(data); if(!tail&&bytes==block_bytes&&reinterpret_cast<uintptr_t>(a)%alignment==0) return io(s,false,id,a,bytes); Buffer tmp(bytes); if(!io(s,false,id,tmp.p,bytes))return false; std::memcpy(a,tmp.p,tail?tail_bytes:block_bytes); if(tail&&b) std::memcpy(b,static_cast<char*>(tmp.p)+tail_bytes,block_bytes); return true; } catch(...) {return false;}
 }
};
DiskKvStore::DiskKvStore(const std::string& d,size_t b,size_t nb,size_t t,size_t nt,int n,size_t ib,size_t it):p_(std::make_unique<Impl>(d,b,nb,t,nt,n,ib,it)) {}
DiskKvStore::~DiskKvStore()=default;
int DiskKvStore::alloc_block_slot(){return p_->alloc(p_->blocks);} void DiskKvStore::free_block_slot(int s){p_->release(p_->blocks,s);}
int DiskKvStore::alloc_tail_slot(){return p_->alloc(p_->tails);} void DiskKvStore::free_tail_slot(int s){p_->release(p_->tails,s);}
void DiskKvStore::write_block_async(int s,void* b,std::function<void(void*)> f,std::function<void()> before_write){p_->enqueue_write(p_->blocks,s,b,nullptr,std::move(f),p_->max_inflight_blocks_,false,std::move(before_write));}
void DiskKvStore::write_tail_async(int s,void* t,void* b,std::function<void(void*)> f,std::function<void()> before_write){p_->write_tail(s,t,b,std::move(f),std::move(before_write));}
void DiskKvStore::wait_block(int s){std::unique_lock lock(p_->mu); if(p_->valid(p_->blocks,s)) p_->cv.wait(lock,[&]{return !p_->blocks.pending[s];});}
void DiskKvStore::wait_tail(int s){std::unique_lock lock(p_->mu); if(p_->valid(p_->tails,s)) p_->cv.wait(lock,[&]{return !p_->tails.pending[s];});}
std::shared_ptr<DiskReadHandle> DiskKvStore::read_blocks_batch_async(const std::vector<std::pair<int,void*>>& jobs){
 auto state=std::make_shared<Impl::BatchState>(jobs.size());
 std::vector<std::function<void()>> tasks; tasks.reserve(jobs.size());
 auto* impl=p_.get();
 for(auto [slot,dst]:jobs) tasks.emplace_back([impl,slot,dst,state] { bool ok=impl->read(impl->blocks,slot,dst,nullptr,false); state->finish(ok); });
 {std::unique_lock lock(p_->mu);
  bool pending=false;
  for(auto [slot,dst]:jobs) {
   if(!p_->valid(p_->blocks,slot)) return Impl::BatchState::failed();
   pending |= p_->blocks.pending[slot];
  }
  p_->publish_reads(pending,tasks);
 }
 p_->cv.notify_all(); return state;
}
bool DiskKvStore::read_blocks_batch(const std::vector<std::pair<int,void*>>& jobs){return read_blocks_batch_async(jobs)->wait();}
bool DiskKvStore::read_tail(int s,void* t,void* b){return read_tail_async(s,t,b)->wait();}
std::shared_ptr<DiskReadHandle> DiskKvStore::read_tail_async(int s,void* t,void* b){return p_->read_tail(s,t,b);}
}
