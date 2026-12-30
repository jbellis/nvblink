#include "disk_kv.hpp"
#include <cassert>
#include <atomic>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <vector>
#include <unistd.h>
#include <fcntl.h>
#include <cstdarg>
#include <cerrno>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <chrono>
static bool force_buffered=false;
extern "C" int __real_open(const char*,int,...);
extern "C" int __wrap_open(const char* path,int flags,...) {
 va_list args; va_start(args,flags); int mode=(flags&O_CREAT)?va_arg(args,int):0; va_end(args);
 if(force_buffered && (flags&O_DIRECT)) { errno=EINVAL; return -1; }
 return __real_open(path,flags,mode);
}
using namespace nvb;
static void run(const char* dir, bool require_direct=false, bool require_buffered=false) {
 auto before=std::distance(std::filesystem::directory_iterator(dir),std::filesystem::directory_iterator());
 std::atomic<int> released=0;
 {
  DiskKvStore store(dir, 5000, 8, 7000, 2, 4);
  if (require_direct || require_buffered) {
   int direct=0;
   for (const auto& entry : std::filesystem::directory_iterator("/proc/self/fd")) {
    std::error_code ec; auto path=std::filesystem::read_symlink(entry.path(),ec).string();
    if (!ec && path.find(std::string(dir)+"/.nvb-")==0) {
     int fd=std::stoi(entry.path().filename().string());
     if (fcntl(fd,F_GETFL)&O_DIRECT) ++direct;
    }
   }
   assert(direct==(require_direct?2:0));
  }
  int a=store.alloc_block_slot(), b=store.alloc_block_slot(), t=store.alloc_tail_slot();
  auto alloc=[](size_t n,int c) { auto p=std::malloc(n); assert(p); std::memset(p,c,n); return p; };
  auto release=[&](void* p) { std::free(p); ++released; };
  const auto caller=std::this_thread::get_id();
  auto block=alloc(5000,0);
  store.write_block_async(a,block,release,[=] {
   assert(std::this_thread::get_id()!=caller);
   std::memset(block,42,5000);
  });
  store.write_block_async(b,alloc(5000,43),release);
  auto snapshot=alloc(7000,0), partial=alloc(5000,0);
  std::atomic<int> prepared=0;
  store.write_tail_async(t,snapshot,partial,release,[&] {
   assert(std::this_thread::get_id()!=caller);
   assert(++prepared==1);
   std::memset(snapshot,44,7000);
   std::memset(partial,45,5000);
  });
  std::vector<char> x(5000),y(5000),tail(7000),part(5000);
  assert(!store.read_blocks_batch_async({{-1,x.data()}})->wait());
  assert(!store.read_tail_async(-1,tail.data(),nullptr)->wait());
  auto batch=store.read_blocks_batch_async({{a,x.data()},{b,y.data()}});
  auto stripe=store.read_tail_async(t,tail.data(),part.data());
  assert(batch->wait()&&stripe->wait());

  for(char v:x) assert(v==42);
  for(char v:y) assert(v==43);
  for(char v:tail) assert(v==44);
  for(char v:part) assert(v==45);
  auto fail=[] { throw std::runtime_error("preparation failed"); };
  store.write_block_async(a,alloc(5000,0),release,fail);
  store.write_tail_async(t,alloc(7000,0),alloc(5000,0),release,fail);
  store.wait_block(a);
  store.wait_tail(t);
  assert(released==7);
  assert(!store.read_blocks_batch_async({{a,x.data()}})->wait());
  assert(!store.read_tail_async(t,tail.data(),part.data())->wait());
  store.write_block_async(a,alloc(5000,46),release); store.free_block_slot(a);
  assert(store.alloc_block_slot()==a); store.free_block_slot(a); store.free_block_slot(b); store.free_tail_slot(t);
  assert(released==8);
  assert(before==std::distance(std::filesystem::directory_iterator(dir),std::filesystem::directory_iterator()));
 }
 assert(before==std::distance(std::filesystem::directory_iterator(dir),std::filesystem::directory_iterator()));
}
static void striped(const char* dir,bool unaligned) {
 const size_t tail_size=1024*1024+137, block_size=8192;
 DiskKvStore store(dir,block_size,1,tail_size,1,8); int slot=store.alloc_tail_slot();
 void* raw=nullptr; assert(posix_memalign(&raw,4096,tail_size+4096)==0);
 void* tail=static_cast<char*>(raw)+(unaligned?1:0); std::memset(tail,71,tail_size);
 void* part=nullptr; assert(posix_memalign(&part,4096,block_size)==0); std::memset(part,72,block_size);
 std::atomic<int> released=0; store.write_tail_async(slot,tail,part,[&](void*){++released;});
 std::vector<char> out(tail_size+1),pout(block_size+1);
 assert(store.read_tail(slot,out.data()+1,pout.data()+1));
 assert(released==2); for(size_t i=0;i<tail_size;++i) assert(out[i+1]==71); for(size_t i=0;i<block_size;++i) assert(pout[i+1]==72);
 store.free_tail_slot(slot); std::free(raw); std::free(part);
}
static void bounded(const char* dir) {
 DiskKvStore store(dir,4096,2,8192,2,4,1,1);
 int blocks[2]={store.alloc_block_slot(),store.alloc_block_slot()}; int tails[2]={store.alloc_tail_slot(),store.alloc_tail_slot()};
 auto make=[](size_t n,int value){void* p=std::malloc(n); assert(p); std::memset(p,value,n); return p;};
 for(bool tail:{false,true}) {
  std::mutex mu; std::condition_variable cv; bool entered=false,allow=false; std::atomic<bool> submitted=false;
  auto slow=[&](void* p){ {std::unique_lock lock(mu); entered=true; cv.notify_all(); cv.wait(lock,[&]{return allow;});} std::free(p); };
  auto release=[](void* p){std::free(p);};
  if(tail) store.write_tail_async(tails[0],make(8192,11),nullptr,slow); else store.write_block_async(blocks[0],make(4096,11),slow);
  {std::unique_lock lock(mu); assert(cv.wait_for(lock,std::chrono::seconds(10),[&]{return entered;}));}
  std::thread writer([&]{if(tail) store.write_tail_async(tails[1],make(8192,12),nullptr,release); else store.write_block_async(blocks[1],make(4096,12),release); submitted=true;});
  std::vector<char> first(tail?8192:4096),second(tail?8192:4096);
  auto empty=store.read_blocks_batch_async({});
  assert(empty->is_done()&&empty->ok()&&empty->wait());
  auto h=tail?store.read_tail_async(tails[0],first.data(),nullptr):store.read_blocks_batch_async({{blocks[0],first.data()}});
  assert(!h->is_done()&&!h->ok());
  std::this_thread::sleep_for(std::chrono::milliseconds(10)); assert(!submitted);
  {std::lock_guard lock(mu); allow=true;} cv.notify_all(); writer.join(); assert(h->wait()&&h->is_done()&&h->ok()); assert(submitted);
  if(tail) assert(store.read_tail(tails[1],second.data(),nullptr)); else assert(store.read_blocks_batch({{blocks[0],first.data()},{blocks[1],second.data()}}));
  for(char c:first) assert(c==11);
  for(char c:second) assert(c==12);
 }
 for(int s:blocks) store.free_block_slot(s);
 for(int s:tails) store.free_tail_slot(s);
}
static bool probe_direct(const char* dir) {
 if(access(dir,W_OK|X_OK)!=0) { int e=errno; assert(e==ENOENT||e==EACCES||e==EROFS||e==ENOTDIR); return false; }
 std::string t=std::string(dir)+"/nvb-direct-probe-XXXXXX";
 std::vector<char> path(t.begin(),t.end()); path.push_back('\0');
 assert(mkdtemp(path.data()));
 std::string file=std::string(path.data())+"/probe";
 int fd=::open(file.c_str(),O_RDWR|O_CREAT|O_EXCL|O_CLOEXEC|O_DIRECT,0600);
 int err=fd<0?errno:0;
 if(fd>=0) { assert(::unlink(file.c_str())==0); assert(::close(fd)==0); }
 assert(rmdir(path.data())==0);
 assert(fd>=0||err==EINVAL);
 return fd>=0;
}
int main() { const char* base=std::getenv("TMPDIR"); std::string tmpl=std::string(base&&*base?base:"/tmp")+"/nvb-disk-test-XXXXXX"; std::vector<char> tmp(tmpl.begin(),tmpl.end()); tmp.push_back('\0'); assert(mkdtemp(tmp.data())); run(tmp.data()); bounded(tmp.data()); striped(tmp.data(),false); striped(tmp.data(),true); force_buffered=true; run(tmp.data(),false,true); striped(tmp.data(),false); force_buffered=false; assert(rmdir(tmp.data())==0); const char* optane=probe_direct("/mnt/optane/kv")?"/mnt/optane/kv":(probe_direct("/mnt/optane/tmp")?"/mnt/optane/tmp":nullptr); if(optane) { std::string t=std::string(optane)+"/nvb-disk-test-XXXXXX"; std::vector<char> path(t.begin(),t.end()); path.push_back('\0'); assert(mkdtemp(path.data())); run(path.data(),true); striped(path.data(),false); striped(path.data(),true); assert(rmdir(path.data())==0); std::cout<<"optane I/O passed ("<<optane<<")\n"; } }
