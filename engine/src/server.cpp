#include "server.hpp"
#include "disk_kv.hpp"
#include "kv_cache.hpp"
#include "model.hpp"
#include "sampling_math.hpp"
#include "server_ipc.hpp"
#include "target_kv_layout.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iostream>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <stdexcept>
#include <utility>
#include <vector>

namespace nvb {
namespace {
volatile std::sig_atomic_t stop_requested = 0;
void stop_signal(int) { stop_requested = 1; }
struct Signals {
    using Handler = void (*)(int);
    Handler old_int, old_term;
    Signals() : old_int(std::signal(SIGINT, stop_signal)), old_term(std::signal(SIGTERM, stop_signal)) { stop_requested = 0; }
    ~Signals() { std::signal(SIGINT, old_int); std::signal(SIGTERM, old_term); }
};
using Clock = std::chrono::steady_clock;
double seconds(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b-a).count(); }
size_t capacity_bytes(float gb) {
    if (!std::isfinite(gb) || gb < 0 || double(gb)*1073741824.0 > double(SIZE_MAX))
        throw std::invalid_argument("invalid KV capacity");
    return static_cast<size_t>(double(gb)*1073741824.0);
}
struct D2hEvent {
    std::vector<int> devices;
    std::vector<cudaEvent_t> ev;
    ~D2hEvent() {
        for(size_t r=0;r<ev.size();++r) if(ev[r]) {
            cudaSetDevice(devices[r]);
            cudaEventDestroy(ev[r]);
        }
    }
    void wait() const {
        for(size_t r=0;r<ev.size();++r) {
            CUDA_CHECK(cudaSetDevice(devices[r]));
            auto status=cudaEventQuery(ev[r]);
            if(status==cudaErrorNotReady) CUDA_CHECK(cudaEventSynchronize(ev[r]));
            else CUDA_CHECK(status);
        }
    }
};
struct D2hPool : std::enable_shared_from_this<D2hPool> {
    std::mutex mu;
    std::vector<std::unique_ptr<D2hEvent>> free_list;
    bool shutting_down=false;
    std::shared_ptr<D2hEvent> acquire(GlimmerEngine& engine) {
        std::unique_ptr<D2hEvent> item;
        {
            std::lock_guard lock(mu);
            if(!free_list.empty()) {
                item=std::move(free_list.back());
                free_list.pop_back();
            }
        }
        if(!item) {
            item=std::make_unique<D2hEvent>();
            item->ev.resize(engine.tp_size());
            for(int r=0;r<engine.tp_size();++r) {
                item->devices.push_back(engine.worker(r).device_id);
                CUDA_CHECK(cudaSetDevice(item->devices.back()));
                CUDA_CHECK(cudaEventCreateWithFlags(&item->ev[r],cudaEventDisableTiming));
            }
        }
        return {item.release(),[pool=shared_from_this()](D2hEvent* p) {
            std::unique_ptr<D2hEvent> owned(p);
            std::lock_guard lock(pool->mu);
            if(!pool->shutting_down) {
                try { pool->free_list.push_back(std::move(owned)); }
                catch(const std::bad_alloc&) {} // Destroy the event if recycling fails.
            }
        }};
    }
    void shutdown() {
        std::lock_guard lock(mu);
        shutting_down=true;
        free_list.clear();
    }
};
struct Transfers {
    GlimmerEngine& engine;
    int tp;
    bool fp8;
    size_t bb, tb_target, tb_draft, tb;
    std::vector<__half*> stage;
    bool async_disabled=std::getenv("NVBLINK_DISABLE_ASYNC_KV")&&std::string(std::getenv("NVBLINK_DISABLE_ASYNC_KV"))=="1";
    struct Rank {
        cudaStream_t xfer_stream{};
        cudaEvent_t compute_ev{}, tail_stage_free[2]{}, block_stage_free{};
        std::vector<cudaEvent_t> restore_ev;
        char *tail_stage[2]{}, *block_stage=nullptr;
        bool tail_stage_busy[2]{}, block_stage_busy=false;
    };
    std::vector<Rank> ranks;
    int num_tail_stages=1, tail_stage_cursor=0;
    size_t block_stage_cap;
    std::shared_ptr<D2hPool> pool=std::make_shared<D2hPool>();
    std::mutex mu;
    std::unordered_map<const void*,std::shared_ptr<D2hEvent>> pending_d2h;
    Transfers(GlimmerEngine& e) : engine(e), tp(e.tp_size()), fp8(e.use_fp8_kv()), bb(e.global_block_bytes_active()), tb_target(fp8 ? e.local_slot_bytes_active() : local_tail_elements(kSlidingWindow,e.worker(0).shard.local_kv_heads)*sizeof(__half)), tb_draft(e.has_dflash2()?e.worker(0).dflash->ring_slot_bytes():0), tb(tb_target+tb_draft), stage(tp,nullptr), ranks(tp) {
        CUDA_CHECK(cudaSetDevice(e.worker(0).device_id));
        size_t avail,total;
        CUDA_CHECK(cudaMemGetInfo(&avail,&total));
        num_tail_stages=total<(24ULL<<30)?1:2;
        block_stage_cap=std::clamp<size_t>((16ULL<<20)/bb,16,128);
        try {
            for (int r=0;r<tp;++r) {
                auto& w=engine.worker(r);
                const size_t rank_bb = fp8 ? global_block_bytes_fp8(w.shard.local_kv_heads) : global_block_bytes(w.shard.local_kv_heads);
                const size_t rank_tb = fp8 ? local_slot_bytes_fp8(w.shard.local_kv_heads) : local_tail_elements(kSlidingWindow,w.shard.local_kv_heads)*sizeof(__half);
                if (rank_bb!=bb || rank_tb!=tb_target || (engine.has_dflash2() && w.dflash->ring_slot_bytes()!=tb_draft))
                    throw std::runtime_error("unequal KV shards are not supported");
                CUDA_CHECK(cudaSetDevice(w.device_id));
                if(!fp8) CUDA_CHECK(cudaMalloc(&stage[r],tb_target));
                if(async_disabled) continue;
                auto& a=ranks[r];
                CUDA_CHECK(cudaStreamCreateWithFlags(&a.xfer_stream,cudaStreamNonBlocking));
                auto event=[](cudaEvent_t& ev){CUDA_CHECK(cudaEventCreateWithFlags(&ev,cudaEventDisableTiming));};
                event(a.compute_ev);
                a.restore_ev.resize(e.max_batch());
                for(auto& ev:a.restore_ev) event(ev);
                for(int i=0;i<num_tail_stages;++i) {
                    CUDA_CHECK(cudaMalloc(&a.tail_stage[i],tb));
                    event(a.tail_stage_free[i]);
                }
                CUDA_CHECK(cudaMalloc(&a.block_stage,bb*block_stage_cap));
                event(a.block_stage_free);
            }
        } catch (...) { clear(); throw; }
    }
    ~Transfers() { clear(); }
    void clear() {
        for(int r=0;r<tp;++r) {
            cudaSetDevice(engine.worker(r).device_id);
            auto& a=ranks[r];
            if(a.xfer_stream) {
                cudaStreamSynchronize(a.xfer_stream);
                cudaStreamDestroy(a.xfer_stream);
            }
            auto destroy=[](cudaEvent_t ev){if(ev) cudaEventDestroy(ev);};
            destroy(a.compute_ev);
            for(auto ev:a.restore_ev) destroy(ev);
            destroy(a.block_stage_free);
            if(a.block_stage) cudaFree(a.block_stage);
            for(int i=0;i<num_tail_stages;++i) {
                destroy(a.tail_stage_free[i]);
                if(a.tail_stage[i]) cudaFree(a.tail_stage[i]);
            }
            if(stage[r]) cudaFree(stage[r]);
        }
        {
            std::lock_guard lock(mu);
            pending_d2h.clear();
        }
        pool->shutdown();
    }
    void sync_xfer() {
        for(int r=0;r<tp;++r) if(ranks[r].xfer_stream) {
            CUDA_CHECK(cudaSetDevice(engine.worker(r).device_id));
            CUDA_CHECK(cudaStreamSynchronize(ranks[r].xfer_stream));
        }
    }
    std::shared_ptr<D2hEvent> take_host_event(const void* p) {
        std::lock_guard lock(mu);
        auto entry=pending_d2h.extract(p);
        return entry.empty()?nullptr:std::move(entry.mapped());
    }
    void wait_host_ready(const void* p) {
        std::shared_ptr<D2hEvent> ev;
        {
            std::lock_guard lock(mu);
            auto it=pending_d2h.find(p);
            if(it==pending_d2h.end()) return;
            ev=it->second;
        }
        ev->wait();
        std::lock_guard lock(mu);
        auto it=pending_d2h.find(p);
        if(it!=pending_d2h.end()&&it->second==ev) pending_d2h.erase(it);
    }
    void depend(int r) {
        auto& a=ranks[r];
        CUDA_CHECK(cudaEventRecord(a.compute_ev,engine.worker(r).stream));
        CUDA_CHECK(cudaStreamWaitEvent(a.xfer_stream,a.compute_ev));
    }
    void sync() { for(int r=0;r<tp;++r) { auto& w=engine.worker(r); CUDA_CHECK(cudaSetDevice(w.device_id)); CUDA_CHECK(cudaStreamSynchronize(w.stream)); } }
    void* block(int r,int b) { return reinterpret_cast<char*>(engine.worker(r).d_global_pool)+size_t(b)*bb; }
    void batch_d2h(const std::vector<std::pair<int,void*>>& jobs) {
        if(!async_disabled) {
            for(size_t first=0;first<jobs.size();first+=block_stage_cap) {
                size_t count=std::min(block_stage_cap,jobs.size()-first);
                auto ev=pool->acquire(engine);
                for(int r=0;r<tp;++r) {
                    auto& a=ranks[r]; auto& w=engine.worker(r);
                    CUDA_CHECK(cudaSetDevice(w.device_id));
                    if(a.block_stage_busy) CUDA_CHECK(cudaStreamWaitEvent(w.stream,a.block_stage_free));
                    for(size_t i=0;i<count;++i)
                        CUDA_CHECK(cudaMemcpyAsync(a.block_stage+i*bb,block(r,jobs[first+i].first),bb,cudaMemcpyDeviceToDevice,w.stream));
                    depend(r);
                    for(size_t i=0;i<count;++i)
                        CUDA_CHECK(cudaMemcpyAsync(static_cast<char*>(jobs[first+i].second)+r*bb,a.block_stage+i*bb,bb,cudaMemcpyDeviceToHost,a.xfer_stream));
                    CUDA_CHECK(cudaEventRecord(a.block_stage_free,a.xfer_stream));
                    CUDA_CHECK(cudaEventRecord(ev->ev[r],a.xfer_stream));
                    a.block_stage_busy=true;
                }
                std::lock_guard lock(mu);
                for(size_t i=0;i<count;++i) pending_d2h[jobs[first+i].second]=ev;
            }
            return;
        }
        for(int r=0;r<tp;++r) { auto& w=engine.worker(r); CUDA_CHECK(cudaSetDevice(w.device_id)); for(auto [b,p]:jobs) CUDA_CHECK(cudaMemcpyAsync(static_cast<char*>(p)+r*bb,block(r,b),bb,cudaMemcpyDeviceToHost,w.stream)); } sync();
    }
    void batch_h2d(const std::vector<std::pair<int,const void*>>& jobs) {
        for(auto [b,p]:jobs) wait_host_ready(p);
        for(int r=0;r<tp;++r) { auto& w=engine.worker(r); CUDA_CHECK(cudaSetDevice(w.device_id)); for(auto [b,p]:jobs) CUDA_CHECK(cudaMemcpyAsync(block(r,b),static_cast<const char*>(p)+r*bb,bb,cudaMemcpyHostToDevice,w.stream)); } sync();
    }
    void block_d2h(int b,void* p) { batch_d2h({{b,p}}); }
    void block_h2d(int b,const void* p) { batch_h2d({{b,p}}); }
    void block_d2d(int d,int s) { for(int r=0;r<tp;++r) { auto& w=engine.worker(r); CUDA_CHECK(cudaSetDevice(w.device_id)); CUDA_CHECK(cudaMemcpyAsync(block(r,d),block(r,s),bb,cudaMemcpyDeviceToDevice,w.stream)); } sync(); }
    void partial(int d,int s,const void* host,int n) {
        wait_host_ready(host);
        for(int r=0;r<tp;++r) {
            auto& w=engine.worker(r); CUDA_CHECK(cudaSetDevice(w.device_id));
            copy_partial(r,d,s,host,n,w.stream);
        }
        sync();
    }
    void copy_partial(int r,int d,int s,const void* host,int n,cudaStream_t stream) {
            auto& w=engine.worker(r);
            const char* src=host?static_cast<const char*>(host)+r*bb:static_cast<const char*>(block(r,s)); char* dst=static_cast<char*>(block(r,d));
            if(fp8) {
                CUDA_CHECK(cudaMemcpyAsync(dst,src,bb,host?cudaMemcpyHostToDevice:cudaMemcpyDeviceToDevice,stream));
            } else {
                size_t row=size_t(w.shard.local_kv_heads)*kHeadDim*sizeof(__half), plane=kGlobalBlockTokens*row;
                for(int i=0;i<kNumGlobalLayers*2;++i) CUDA_CHECK(cudaMemcpyAsync(dst+i*plane,src+i*plane,size_t(n)*row,host?cudaMemcpyHostToDevice:cudaMemcpyDeviceToDevice,stream));
            }
    }
    char* draft(int r,int slot) {
        return reinterpret_cast<char*>(engine.worker(r).dflash->ring_ptr())+slot*tb_draft;
    }
    void tail_d2h(int slot,void* host,int len) {
        int i=tail_stage_cursor;
        tail_stage_cursor=(i+1)%num_tail_stages;
        auto ev=async_disabled?std::shared_ptr<D2hEvent>{}:pool->acquire(engine);
        for(int r=0;r<tp;++r) {
            auto& a=ranks[r]; auto& w=engine.worker(r);
            CUDA_CHECK(cudaSetDevice(w.device_id));
            char* dst=static_cast<char*>(host)+r*tb;
            auto kind=async_disabled?cudaMemcpyDeviceToHost:cudaMemcpyDeviceToDevice;
            if(a.tail_stage_busy[i]) CUDA_CHECK(cudaStreamWaitEvent(w.stream,a.tail_stage_free[i]));
            char* buf=async_disabled?dst:a.tail_stage[i];
            if(fp8) CUDA_CHECK(cudaMemcpyAsync(buf,reinterpret_cast<char*>(w.d_local_ring)+slot*tb_target,tb_target,kind,w.stream));
            else {
                auto* tmp=async_disabled?stage[r]:reinterpret_cast<__half*>(buf);
                launch_copy_ring_tail_f16(w.d_local_ring,tmp,slot,len,kNumLocalLayers,kLocalRingStride,kSlidingWindow,w.shard.local_kv_heads,false,w.stream);
                if(async_disabled) CUDA_CHECK(cudaMemcpyAsync(dst,tmp,tb_target,kind,w.stream));
            }
            if(tb_draft) CUDA_CHECK(cudaMemcpyAsync(buf+tb_target,draft(r,slot),tb_draft,kind,w.stream));
            if(async_disabled) continue;
            depend(r);
            CUDA_CHECK(cudaMemcpyAsync(dst,buf,tb,cudaMemcpyDeviceToHost,a.xfer_stream));
            CUDA_CHECK(cudaEventRecord(a.tail_stage_free[i],a.xfer_stream));
            CUDA_CHECK(cudaEventRecord(ev->ev[r],a.xfer_stream));
            a.tail_stage_busy[i]=true;
        }
        if(async_disabled) { sync(); return; }
        std::lock_guard lock(mu);
        pending_d2h[host]=ev;
    }
    void copy_tail(int r,int slot,const void* host,int len,cudaStream_t stream) {
        auto& w=engine.worker(r);
        auto* src=static_cast<const char*>(host)+r*tb;
        if(fp8) CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<char*>(w.d_local_ring)+slot*tb_target,src,tb_target,cudaMemcpyHostToDevice,stream));
        else {
            size_t n=local_tail_elements(len,w.shard.local_kv_heads)*sizeof(__half);
            CUDA_CHECK(cudaMemcpyAsync(stage[r],src,n,cudaMemcpyHostToDevice,stream));
            launch_copy_ring_tail_f16(w.d_local_ring,stage[r],slot,len,kNumLocalLayers,kLocalRingStride,kSlidingWindow,w.shard.local_kv_heads,true,stream);
        }
        if(tb_draft) CUDA_CHECK(cudaMemcpyAsync(draft(r,slot),src+tb_target,tb_draft,cudaMemcpyHostToDevice,stream));
    }
    void tail_h2d(int slot,const void* host,int len) {
        wait_host_ready(host);
        // Async FP16 unpack shares stage with synchronous prefix upgrades.
        if(!fp8) sync_xfer();
        for(int r=0;r<tp;++r) {
            auto& w=engine.worker(r); CUDA_CHECK(cudaSetDevice(w.device_id));
            copy_tail(r,slot,host,len,w.stream);
            if(tb_draft) w.dflash->set_ctx_len(slot,len);
        }
        sync();
    }
    using Sources=std::vector<std::pair<int,const void*>>;
    void start_restore_h2d(int slot,const Sources& cpu,const Sources& disk,int partial_gpu,
                           const void* part,int n,const void* tail,int len) {
        // Each rank reads its own D2H slice on the same FIFO xfer_stream
        // (including non-FP8 stage[r]). Restore pins keep buffers live until
        // poll_restore_h2d observes completion on every rank.
        for(int r=0;r<tp;++r) {
            CUDA_CHECK(cudaSetDevice(engine.worker(r).device_id));
            depend(r);
            auto& a=ranks[r]; auto stream=a.xfer_stream;
            for(auto jobs:{&cpu,&disk}) for(auto [b,p]:*jobs)
                CUDA_CHECK(cudaMemcpyAsync(block(r,b),static_cast<const char*>(p)+r*bb,bb,cudaMemcpyHostToDevice,stream));
            if(part) copy_partial(r,partial_gpu,0,part,n,stream);
            if(tail) copy_tail(r,slot,tail,len,stream);
            CUDA_CHECK(cudaEventRecord(a.restore_ev[slot],stream));
        }
    }
    bool poll_restore_h2d(int slot) {
        for(int r=0;r<tp;++r) {
            CUDA_CHECK(cudaSetDevice(engine.worker(r).device_id));
            auto status=cudaEventQuery(ranks[r].restore_ev[slot]);
            if(status==cudaErrorNotReady) return false;
            CUDA_CHECK(status);
        }
        for(int r=0;r<tp;++r) {
            auto& w=engine.worker(r); CUDA_CHECK(cudaSetDevice(w.device_id));
            CUDA_CHECK(cudaStreamWaitEvent(w.stream,ranks[r].restore_ev[slot]));
        }
        return true;
    }
    void wait_restore_h2d(int slot) {
        for(int r=0;r<tp;++r) {
            CUDA_CHECK(cudaSetDevice(engine.worker(r).device_id));
            CUDA_CHECK(cudaEventSynchronize(ranks[r].restore_ev[slot]));
        }
    }
    void tail_d2d(int d,int s) { if(d==s)return;for(int r=0;r<tp;++r) { auto& w=engine.worker(r); CUDA_CHECK(cudaSetDevice(w.device_id));
        size_t n=tb_target;CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<char*>(w.d_local_ring)+size_t(d)*n,reinterpret_cast<char*>(w.d_local_ring)+size_t(s)*n,n,cudaMemcpyDeviceToDevice,w.stream));
        if(tb_draft){n=w.dflash->ring_slot_bytes();auto* ring=reinterpret_cast<char*>(w.dflash->ring_ptr());CUDA_CHECK(cudaMemcpyAsync(ring+size_t(d)*n,ring+size_t(s)*n,n,cudaMemcpyDeviceToDevice,w.stream));}
    } sync(); }

};
struct Request {
    IpcCommand cmd;
    std::vector<int32_t> target, committed;
    std::vector<uint64_t> hashes;
    int slot=-1, pos=0, cached=0, emitted=0, decode_steps=0;
    int32_t pending=0;
    bool decoding=false, prefill_reported=false;
    bool draft_ready=false;
    int draft_ctx_len=0, draft_valid_from=0;
    int sys_ckpt_pos=0, next_interval_ckpt=0;
    double prefill_s=0, decode_s=0;
    // Matched a prior turn's checkpoint beyond the shared system prompt (warm Turn-1/2 request).
    bool is_returning_warm=false;
    Clock::time_point submitted_at{};
};
using Req = std::shared_ptr<Request>;
int find_system_checkpoint_pos(const std::vector<int32_t>& tokens) {
    for(int i=0;i<std::min<int>(tokens.size(),8192);++i) if(tokens[i]==200008) {
        int pos=((i+1)/32)*32; return pos>=64 && pos<=int(tokens.size())-64 ? pos : 0;
    }
    return 0;
}

// Exact target probability distribution over sorted top-64 softcapped logits (applying top_k, top_p, temperature).
struct TargetTopProbs {
    int count = 0;
    int32_t ids[64] = {};
    float probs[64] = {};
};

TargetTopProbs build_target_probs(const float* vals, const int32_t* ids, float temp, float top_p, int top_k) {
    TargetTopProbs out{};
    int n = (top_k > 0 && top_k < 64) ? top_k : 64;
    int valid = 0;
    for (int i = 0; i < n; ++i) {
        if (ids[i] < 0) break;
        valid = i + 1;
    }
    if (valid == 0) return out;
    float mx = vals[0];
    double sum = 0.0;
    double raw[64];
    for (int i = 0; i < valid; ++i) {
        raw[i] = std::exp(double(vals[i] - mx) / double(temp));
        sum += raw[i];
    }
    double kept_sum = 0.0;
    double cum = 0.0;
    int kept = 0;
    for (int i = 0; i < valid; ++i) {
        if (i > 0 && top_p < 1.0f && cum >= double(top_p) * sum) break;
        out.ids[kept] = ids[i];
        out.probs[kept] = static_cast<float>(raw[i]);
        cum += raw[i];
        kept_sum += raw[i];
        ++kept;
    }
    out.count = kept;
    if (kept_sum > 0.0) {
        float inv = static_cast<float>(1.0 / kept_sum);
        for (int i = 0; i < kept; ++i) out.probs[i] *= inv;
    }
    return out;
}

int32_t sample_categorical(const int32_t* ids, const float* probs, int count, double u) {
    if (count <= 0) return 0;
    double total = 0.0;
    for (int i = 0; i < count; ++i) total += std::max(0.0f, probs[i]);
    if (total <= 0.0) return ids[0];
    double target = u * total;
    double acc = 0.0;
    for (int i = 0; i < count; ++i) {
        acc += std::max(0.0f, probs[i]);
        if (target < acc) return ids[i];
    }
    return ids[count - 1];
}
} // namespace

int run_serve_daemon(const ServeConfig& sc) {
 try {
    if(sc.socket_path.empty() || sc.model_dir.empty() || sc.devices.empty() || sc.devices.size()>2 || sc.max_batch<1 || sc.max_context<2 || sc.prefill_chunk<1 || sc.cpu_tail_slots<0 || sc.disk_tail_slots<0)
        throw std::invalid_argument("invalid serving configuration");
    int ckpt_interval=sc.prefix_checkpoint_interval;
    if(const char* env=std::getenv("NVBLINK_PREFIX_CHECKPOINT_INTERVAL")) {
        char* end=nullptr; long n=std::strtol(env,&end,10);
        if(end==env || *end || n<0 || n>2147483647L) throw std::invalid_argument("invalid prefix checkpoint interval");
        ckpt_interval=int(n);
    }
    if(ckpt_interval<0) throw std::invalid_argument("invalid prefix checkpoint interval");
    ckpt_interval=(ckpt_interval/32)*32;
    const char* disable_sys=std::getenv("NVBLINK_DISABLE_SYS_CHECKPOINT");
    const bool sys_disabled=disable_sys && std::strcmp(disable_sys,"1")==0;
    const char* disable_packed=std::getenv("NVBLINK_DISABLE_PACKED_PREFILL");
    const bool packed_disabled=disable_packed && std::strcmp(disable_packed,"1")==0;
    const char* disable_mixed=std::getenv("NVBLINK_DISABLE_MIXED_FORWARD");
    const bool mixed_disabled=disable_mixed && std::strcmp(disable_mixed,"1")==0;
    const char* disable_warm_deadline=std::getenv("NVBLINK_DISABLE_WARM_DEADLINE");
    const bool warm_deadline_disabled=disable_warm_deadline && std::strcmp(disable_warm_deadline,"1")==0;
    const bool use_dflash = (sc.speculative == "dflash2");
    const char* ze_disable_env = std::getenv("NVBLINK_DISABLE_ZERO_ENTROPY");
    const bool ze_disabled = ze_disable_env && std::strcmp(ze_disable_env, "1") == 0;
    float ze_beta = 0.25f;
    int row_budget = 0;
    if (const char* rb_env = std::getenv("NVBLINK_DFLASH_MAX_VERIFY_ROWS")) {
        char* end = nullptr;
        const long v = std::strtol(rb_env, &end, 10);
        if (end != rb_env && *end == '\0' && v > 0 && v <= 1000000) row_budget = int(v);
    }
    const char* plain_overflow_env = std::getenv("NVBLINK_DF_PLAIN_OVERFLOW");
    const bool plain_overflow = plain_overflow_env && std::strcmp(plain_overflow_env, "1") == 0;
    size_t df_rr_cursor = 0;
    if (const char* beta_env = std::getenv("NVBLINK_ZE_BETA")) {
        char* end = nullptr;
        const float value = std::strtof(beta_env, &end);
        if (end != beta_env && *end == '\0' && std::isfinite(value) && value > 0.0f) ze_beta = value;
    }
    if(sc.speculative!="none" && !sc.speculative.empty() && !use_dflash)
        throw std::invalid_argument("unsupported speculative mode: " + sc.speculative);
    if(use_dflash && sc.draft_model_dir.empty())
        throw std::invalid_argument("dflash2 speculative mode requires --draft-model-dir");
    EngineOptions opts;
    opts.model_dir=sc.model_dir;
    opts.draft_model_dir=use_dflash ? sc.draft_model_dir : std::string{};
    opts.dflash_n_draft=std::clamp(sc.dflash_n_draft, 1, 15);
    opts.devices=sc.devices; opts.tp_split=sc.tp_split; opts.max_batch=sc.max_batch; opts.max_context=sc.max_context; opts.prefill_chunk=sc.prefill_chunk; opts.gpu_mem_util=sc.gpu_mem_util; opts.gpu_reserve_gb=sc.gpu_reserve_gb; opts.ar_blocks=sc.ar_blocks;
    GlimmerEngine engine; engine.init(opts);
    if(row_budget<=0) row_budget = sc.dflash_max_verify_rows>0 ? sc.dflash_max_verify_rows : (engine.all_sm120() ? 256 : 64);
    // Standalone/mixed verify batches of 9..15 lanes are shaped to exactly this many rows (lanes of 16 and 8 nodes)
    // to stay on the single M-tile T=128 graph; >=16 lanes step at width=8 up to row_budget (256 = 32x8). 0 disables.
    int mixed_cap = engine.all_sm120() ? 128 : 0;
    bool mixed_cap_explicit = false;
    if (const char* mc_env = std::getenv("NVBLINK_DFLASH_MIXED_WIDTH_CAP")) {
        char* end = nullptr;
        const long v = std::strtol(mc_env, &end, 10);
        if (end != mc_env && *end == '\0' && v >= 0 && v <= 1000000) {
            mixed_cap = int(v);
            mixed_cap_explicit = true;
        }
    }
    mixed_cap = std::min(mixed_cap, row_budget);
    struct PinnedSlabPool {
        struct Bucket {
            size_t slab_bytes = 0;
            std::vector<char*> arenas;
            std::vector<std::pair<char*, char*>> ranges;
            std::vector<void*> free_list;
            size_t max_count=0,allocated_count=0,chunk_count=0;
            void grow(size_t count) {
                size_t n=std::min(count,max_count-allocated_count);
                if(!n) return;
                char* base=nullptr;
                if(cudaHostAlloc(&base,slab_bytes*n,cudaHostAllocPortable)!=cudaSuccess) return;
                arenas.push_back(base);
                ranges.emplace_back(base,base+slab_bytes*n);
                for(size_t i=n;i>0;--i) free_list.push_back(base+(i-1)*slab_bytes);
                allocated_count+=n;
            }
            void init(size_t bytes,size_t count,size_t initial) {
                slab_bytes=bytes; max_count=count;
                chunk_count=std::max<size_t>(64,(64ULL<<20)/std::max<size_t>(bytes,1));
                grow(initial);
            }
            bool owns(void* p) const {
                for (auto [lo, hi] : ranges) if (p >= lo && p < hi) return true;
                return false;
            }
            void destroy() {
                for (char* a : arenas) cudaFreeHost(a);
                arenas.clear(); ranges.clear(); free_list.clear();
            }
        };
        Bucket tails, blocks;
        std::function<void(void*)> before_free;
        std::mutex mu;
        double alloc_s = 0.0, free_s = 0.0;
        void init(size_t tb, size_t n_tails, size_t bb, size_t n_blocks) {
            tails.init(tb,n_tails,n_tails);
            blocks.init(bb,n_blocks,512);
        }
        ~PinnedSlabPool() { tails.destroy(); blocks.destroy(); }
        void* alloc(size_t n) {
            auto t0 = Clock::now();
            void* p = nullptr;
            {
                std::lock_guard<std::mutex> lk(mu);
                if (n == tails.slab_bytes && !tails.free_list.empty()) {
                    p = tails.free_list.back(); tails.free_list.pop_back();
                    alloc_s += seconds(t0, Clock::now());
                    return p;
                }
                if(n==blocks.slab_bytes&&blocks.free_list.empty()) blocks.grow(blocks.chunk_count);
                if (n == blocks.slab_bytes && !blocks.free_list.empty()) {
                    p = blocks.free_list.back(); blocks.free_list.pop_back();
                    alloc_s += seconds(t0, Clock::now());
                    return p;
                }
            }
            CUDA_CHECK(cudaHostAlloc(&p, n, cudaHostAllocPortable));
            std::lock_guard<std::mutex> lk(mu);
            alloc_s += seconds(t0, Clock::now());
            return p;
        }
        void free(void* p) {
            if (!p) return;
            if(before_free) before_free(p);
            auto t0 = Clock::now();
            {
                std::lock_guard<std::mutex> lk(mu);
                if (tails.owns(p)) { tails.free_list.push_back(p); free_s += seconds(t0, Clock::now()); return; }
                if (blocks.owns(p)) { blocks.free_list.push_back(p); free_s += seconds(t0, Clock::now()); return; }
            }
            CUDA_CHECK(cudaFreeHost(p));
            std::lock_guard<std::mutex> lk(mu);
            free_s += seconds(t0, Clock::now());
        }
        std::pair<double, double> timings() {
            std::lock_guard<std::mutex> lk(mu);
            return {alloc_s, free_s};
        }
    } host_pool;
    Transfers x(engine);
    const size_t total_block=x.bb*x.tp, total_tail=x.tb*x.tp;
    KvCacheConfig cfg; cfg.tp_size=x.tp; cfg.max_batch=engine.max_batch(); cfg.max_context=engine.max_context(); cfg.num_gpu_blocks=engine.num_global_blocks(); cfg.kv_block_bytes=x.bb; cfg.tail_snapshot_bytes=x.tb;
    cfg.max_cpu_blocks=capacity_bytes(sc.cpu_kv_gb)/total_block; cfg.max_cpu_tail_slots=static_cast<size_t>(sc.cpu_tail_slots);
    if(!sc.disk_kv_dir.empty()) { cfg.max_disk_blocks=capacity_bytes(sc.disk_kv_gb)/total_block; cfg.max_disk_tail_slots=static_cast<size_t>(sc.disk_tail_slots); }
    else if(sc.disk_kv_gb>0 || sc.disk_tail_slots>0) throw std::invalid_argument("disk KV directory is required");
    cfg.tool_hold_ms=30000;
    if(auto env=std::getenv("NVBLINK_KV_TOOL_HOLD_MS")) cfg.tool_hold_ms=std::stoull(env);
    std::unique_ptr<DiskKvStore> disk;
    if(cfg.max_disk_blocks || cfg.max_disk_tail_slots) disk=std::make_unique<DiskKvStore>(sc.disk_kv_dir,total_block,cfg.max_disk_blocks,total_tail,cfg.max_disk_tail_slots);
    const size_t max_ctx_blocks = size_t(cfg.max_context / 32) + (cfg.max_context % 32 != 0);
    const size_t disk_block_slack = std::max<size_t>(4096, max_ctx_blocks + 512);
    const size_t max_inflight_disk_blocks = disk_block_slack - 512;
    host_pool.init(total_tail,cfg.max_cpu_tail_slots+(disk?6:2),total_block,cfg.max_cpu_blocks+(disk?disk_block_slack:64));
    host_pool.before_free=[&](void* p){if(auto ev=x.take_host_event(p)) ev->wait();};
    struct PhaseStats {
        double prefill_fwd_s = 0, prefill_ingest_s = 0;
        uint64_t prefill_fwd_tokens = 0, prefill_fwd_calls = 0;
        double draft_s = 0, verify_fwd_s = 0, verify_post_s = 0;
        uint64_t verify_steps = 0, verify_rows = 0;
        double plain_dec_s = 0; uint64_t plain_dec_steps = 0;
        double tail_d2h_s = 0, tail_h2d_s = 0;
        uint64_t tail_d2h_calls = 0, tail_h2d_calls = 0;
        double idle_s = 0;
        bool has_work = false;
        Clock::time_point first_work{}, last_work{};
    } ph;
    KvTransferOps op;
    op.alloc_host=[&](size_t n)->void* { return host_pool.alloc(n); };
    op.free_host=[&](void* p){ host_pool.free(p); };
    op.block_d2h=[&](int b,void* p){x.block_d2h(b,p);}; op.block_h2d=[&](int b,const void* p){x.block_h2d(b,p);}; op.block_d2d=[&](int d,int s){x.block_d2d(d,s);};
    op.blocks_d2h_batch=[&](const auto& jobs){x.batch_d2h(jobs);}; op.blocks_h2d_batch=[&](const auto& jobs){x.batch_h2d(jobs);};
    op.block_partial_d2d=[&](int d,int s,int n){x.partial(d,s,nullptr,n);}; op.block_partial_h2d=[&](int d,const void* p,int n){x.partial(d,0,p,n);};
    op.tail_d2h=[&](int s,void* p,int n){ auto t0=Clock::now(); x.tail_d2h(s,p,n); ph.tail_d2h_s+=seconds(t0,Clock::now()); ++ph.tail_d2h_calls; };
    op.tail_h2d=[&](int s,const void* p,int n){ auto t0=Clock::now(); x.tail_h2d(s,p,n); ph.tail_h2d_s+=seconds(t0,Clock::now()); ++ph.tail_h2d_calls; };
    op.tail_d2d=[&](int d,int s){x.tail_d2d(d,s);};
    op.reset_slot=[](int){};
    op.set_block_table=[&](int slot,const int32_t* blocks,int n){std::vector<int32_t> v; if(n) v.assign(blocks,blocks+n); for(int r=0;r<x.tp;++r) engine.worker(r).sync_block_table_slot(slot,v);};
    if(disk) {
        op.disk_alloc_block=[&]{return disk->alloc_block_slot();}; op.disk_free_block=[&](int i){disk->free_block_slot(i);};
        op.disk_alloc_tail=[&]{return disk->alloc_tail_slot();}; op.disk_free_tail=[&](int i){disk->free_tail_slot(i);};
        op.disk_write_block_async=[&](int i,void* p,auto release){
            disk->write_block_async(i,p,std::move(release),[ev=x.take_host_event(p)] {
                if(ev) ev->wait();
            });
        };
        op.disk_write_tail_async=[&](int i,void* p,void* part,auto release){
            disk->write_tail_async(i,p,part,std::move(release),[ev=x.take_host_event(p),partial=x.take_host_event(part)] {
                if(ev) ev->wait();
                if(partial) partial->wait();
            });
        };
        op.blocks_disk_to_gpu_batch=[&](const std::vector<std::pair<int,int>>& jobs){
            if(!x.async_disabled) throw std::logic_error("synchronous disk restore in async KV mode");
            Transfers::Sources sources;
            std::vector<std::pair<int,void*>> reads;
            for(auto [gpu,id]:jobs) {
                auto ptr=host_pool.alloc(total_block);
                reads.emplace_back(id,ptr); sources.emplace_back(gpu,ptr);
            }
            bool ok=disk->read_blocks_batch(reads);
            if(ok) x.batch_h2d(sources);
            for(auto [id,ptr]:reads) host_pool.free(ptr);
            return ok;
        };
        op.tail_disk_to_gpu=[&](int slot,int id,int partial,int n,int len){
            if(!x.async_disabled) throw std::logic_error("synchronous disk restore in async KV mode");
            auto tail=host_pool.alloc(total_tail);
            auto part=partial>=0?host_pool.alloc(total_block):nullptr;
            bool ok=disk->read_tail(id,tail,part);
            if(ok) {
                if(part) x.partial(partial,0,part,n);
                x.tail_h2d(slot,tail,len);
            }
            host_pool.free(tail); host_pool.free(part);
            return ok;
        };
    }
    KvPrefixCacheManager kv(cfg,std::move(op));
    ServerIpc ipc; IpcReadyInfo ready; ready.model=sc.model_dir; ready.max_batch=cfg.max_batch; ready.max_context=cfg.max_context; ready.gpu_kv_blocks=cfg.num_gpu_blocks; ready.gpu_kv_tokens=int64_t(cfg.num_gpu_blocks)*kGlobalBlockTokens; ready.cpu_kv_blocks=cfg.max_cpu_blocks; ipc.start(sc.socket_path,ready);
    Signals signals;
    std::deque<Req> waiting,preempted; std::vector<Req> active;
    uint64_t generated=0, verify_steps_total=0, verify_tokens_total=0;
    auto done=[&](const Req& r,const char* reason){ph.last_work=Clock::now();ipc.send_done(r->cmd.id,reason,int(r->cmd.tokens.size()),r->cached,r->emitted,r->decode_s>0?r->decode_steps/r->decode_s:0);};
    auto release=[&](const Req& r,bool save){if(r->slot>=0){kv.release_slot(r->slot,r->committed,int(r->committed.size()),save);r->slot=-1;}};
    auto remove=[&](const Req& r){active.erase(std::remove(active.begin(),active.end(),r),active.end());};
    struct RestoringReq {
        Req request;
        KvRestoreJob job;
        bool cancelled=false, transferring=false;
        std::shared_ptr<DiskReadHandle> blocks_h,tail_h;
        Transfers::Sources staged;
        void *tail=nullptr,*part=nullptr;
    };
    std::vector<RestoringReq> restoring;
    // An exception can bypass normal disconnect cleanup. Drain asynchronous
    // reads of cache-owned host memory before the manager releases it.
    struct TransferGuard {
        Transfers& x;
        ~TransferGuard() {
            try { x.sync_xfer(); } catch(...) {}
        }
    } transfer_guard{x};
    auto free_staged=[&](RestoringReq& rr) {
        for(auto [b,p]:rr.staged) host_pool.free(const_cast<void*>(p));
        host_pool.free(rr.tail); host_pool.free(rr.part);
    };
    auto cancel_restore=[&](RestoringReq& rr) {
        if(rr.blocks_h) rr.blocks_h->wait();
        if(rr.tail_h) rr.tail_h->wait();
        if(rr.transferring) x.wait_restore_h2d(rr.job.slot);
        free_staged(rr);
        kv.cancel_acquire_slot(rr.job);
    };
    auto drain_restores=[&] {
        for(auto& rr:restoring) cancel_restore(rr);
        restoring.clear();
        x.sync_xfer();
    };
    bool shutdown=false;
    auto handle=[&](bool idle){ std::vector<IpcCommand> cmds; if(idle&&!restoring.empty()) ipc.wait_for_commands(cmds,1); else if(idle){auto ti=Clock::now();ipc.wait_for_commands(cmds,50);ph.idle_s+=seconds(ti,Clock::now());}else ipc.drain_commands(cmds);
        for(auto& c:cmds){
            if(c.type==IpcCommandType::Shutdown){shutdown=true;break;}
            if(c.type==IpcCommandType::ClientDisconnected){drain_restores();for(auto& r:active)release(r,false);active.clear();waiting.clear();preempted.clear();continue;}
            if(c.type==IpcCommandType::Cancel){for(auto& rr:restoring) if(rr.request->cmd.id==c.id) rr.cancelled=true; for(auto* q:{&waiting,&preempted})for(auto it=q->begin();it!=q->end();)if((*it)->cmd.id==c.id){done(*it,"cancelled");it=q->erase(it);}else ++it; for(size_t i=0;i<active.size();)if(active[i]->cmd.id==c.id){auto r=active[i];release(r,false);done(r,"cancelled");active.erase(active.begin()+i);}else ++i;continue;}
            if(c.type==IpcCommandType::Stats){auto s=kv.stats();IpcStatsPayload p;p.active_prefill=int(restoring.size());for(auto& r:active)(r->decoding?p.active_decode:p.active_prefill)++;p.waiting=int(waiting.size()+preempted.size());p.gpu_blocks_active=s.gpu_blocks_active;p.gpu_blocks_cached=s.gpu_blocks_cached;p.gpu_blocks_free=s.gpu_blocks_free;p.gpu_blocks_total=s.gpu_blocks_total;p.cpu_blocks_cached=s.cpu_blocks_cached;p.cpu_blocks_max=s.cpu_blocks_max;p.cpu_tails_cached=s.cpu_tails_cached;p.cpu_tails_max=s.cpu_tails_max;p.disk_blocks_cached=s.disk_blocks_cached;p.disk_blocks_max=s.disk_blocks_max;p.disk_tails_cached=s.disk_tails_cached;p.disk_tails_max=s.disk_tails_max;p.disk_block_restores=s.disk_block_restores;p.disk_tail_restores=s.disk_tail_restores;p.disk_evictions=s.disk_evictions;p.prefix_hits=s.prefix_hits;p.prefix_misses=s.prefix_misses;p.cpu_block_restores=s.cpu_block_restores;p.cpu_tail_restores=s.cpu_tail_restores;p.cached_tokens_total=s.total_matched_tokens;p.prompt_tokens_total=s.total_prompt_tokens;p.gen_tokens_total=generated;p.mean_accept_len=verify_steps_total?double(verify_tokens_total)/double(verify_steps_total):1.0;p.prefill_fwd_s=ph.prefill_fwd_s;p.prefill_ingest_s=ph.prefill_ingest_s;p.prefill_fwd_tokens=ph.prefill_fwd_tokens;p.prefill_fwd_calls=ph.prefill_fwd_calls;p.draft_s=ph.draft_s;p.verify_fwd_s=ph.verify_fwd_s;p.verify_post_s=ph.verify_post_s;p.verify_steps=ph.verify_steps;p.verify_rows=ph.verify_rows;p.plain_dec_s=ph.plain_dec_s;p.plain_dec_steps=ph.plain_dec_steps;{auto [as,fs]=host_pool.timings();p.tail_alloc_s=as;p.tail_free_s=fs;}p.tail_d2h_s=ph.tail_d2h_s;p.tail_h2d_s=ph.tail_h2d_s;p.tail_d2h_calls=ph.tail_d2h_calls;p.tail_h2d_calls=ph.tail_h2d_calls;for(int r=0;r<engine.tp_size();++r){p.cublas_tune_s+=engine.worker(r).cublas.nvfp4_tune_s;p.cublas_tune_calls+=engine.worker(r).cublas.nvfp4_tune_calls;}p.idle_s=ph.idle_s;p.active_span_s=ph.has_work?seconds(ph.first_work,ph.last_work):0.0;ipc.send_stats(p);continue;}
            if(c.type!=IpcCommandType::Submit)continue;
            bool duplicate=std::any_of(restoring.begin(),restoring.end(),[&](auto& rr){return rr.request->cmd.id==c.id;})||std::any_of(active.begin(),active.end(),[&](auto& r){return r->cmd.id==c.id;})||std::any_of(waiting.begin(),waiting.end(),[&](auto& r){return r->cmd.id==c.id;})||std::any_of(preempted.begin(),preempted.end(),[&](auto& r){return r->cmd.id==c.id;});
            if(!c.parse_error.empty() || duplicate || c.tokens.empty() || c.tokens.size()>=size_t(cfg.max_context) || c.max_tokens<1 || !std::isfinite(c.temperature) || c.temperature<0 || !std::isfinite(c.top_p) || c.top_p<=0 || c.top_p>1 || std::any_of(c.tokens.begin(),c.tokens.end(),[&](int t){return t<0||t>=engine.config().vocab_size;})){ipc.send_error(c.id,c.parse_error.empty()?"invalid request parameters":c.parse_error);continue;}
            auto r=std::make_shared<Request>();r->cmd=std::move(c);r->target=r->cmd.tokens;r->submitted_at=Clock::now();if(!ph.has_work){ph.has_work=true;ph.first_work=ph.last_work=Clock::now();}waiting.push_back(r);
        }
    };
    auto capacity=[&](const Req& r,int need) {
        while(!kv.ensure_slot_capacity(r->slot,need)) {
            Req victim;
            for(auto& v:active) if(v!=r&&(!victim || (victim->decoding&&!v->decoding) ||
                    (v->decoding==victim->decoding && v->cmd.id>victim->cmd.id))) victim=v;
            if(!victim) {
                if(restoring.empty()) return false;
                auto rr=std::move(restoring.back());
                restoring.pop_back();
                cancel_restore(rr);
                if(rr.cancelled) done(rr.request,"cancelled");
                else preempted.push_front(rr.request);
                continue;
            }
            kv.preempt_slot_to_cpu(victim->slot,victim->committed,int(victim->committed.size()));
            victim->slot=-1;
            remove(victim);
            if(victim->decoding) {
                victim->hashes.clear();
                victim->target=victim->committed;
                victim->target.push_back(victim->pending);
                victim->decoding=false;
            }
            victim->pos=0;
            victim->draft_ctx_len=0;
            victim->draft_valid_from=0;
            victim->draft_ready=false;
            victim->committed.clear();
            preempted.push_back(victim);
        }
        return true;
    };
    auto sample=[&](const Req& r,uint64_t pos){return ServeSampleParams{r->cmd.temperature,r->cmd.top_p,r->cmd.top_k,r->cmd.seed,pos};};
    auto emit=[&](const Req& r,int32_t token){ipc.send_tokens(r->cmd.id,{token});++r->emitted;++generated;bool stop=std::find(r->cmd.stop_token_ids.begin(),r->cmd.stop_token_ids.end(),token)!=r->cmd.stop_token_ids.end();if(stop||r->emitted>=r->cmd.max_tokens || int(r->committed.size())>=cfg.max_context){release(r,true);done(r,stop?"stop":"length");remove(r);return;}r->pending=token;r->decoding=true;};
    auto mark_returning_warm=[&](const Req& r){ if(r->pos>0 && r->pos>find_system_checkpoint_pos(r->target)) r->is_returning_warm=true; };
    auto try_upgrade_empty_slot=[&](const Req& r) {
        if(r->pos!=0 || r->prefill_reported) return;
        // Keep hot GPU/CPU Turn-0 upgrades synchronous. Skip disk and in-flight
        // matches in async mode so lazy upgrades never block on disk restores.
        if(!x.async_disabled) {
            if(r->hashes.empty()) kv.compute_prefix_hashes(r->target,r->hashes);
            int match=kv.peek_match_length_hashed(r->target,r->hashes);
            if(!match || kv.is_prefix_restoring(r->target,r->hashes) ||
               kv.prefix_needs_disk(r->target,r->hashes,match)) return;
        }
        auto up=kv.upgrade_empty_slot_prefix(r->slot,r->target,std::min(int(r->target.size()),sc.prefill_chunk));
        if(up.ok && up.matched_tokens>0) {
            r->slot=up.slot; r->pos=up.matched_tokens;
            if(engine.has_dflash2()) { engine.dflash2_set_ctx_len(r->slot,r->pos); r->draft_ctx_len=r->pos; r->draft_valid_from=std::max(0,r->pos-kSlidingWindow); }
            r->cached=r->pos; r->committed.assign(r->target.begin(),r->target.begin()+r->pos);
            if(r->sys_ckpt_pos<=r->pos) r->sys_ckpt_pos=0;
            if(ckpt_interval>=64) r->next_interval_ckpt=r->pos/ckpt_interval < (2147483647/ckpt_interval)-1 ? (r->pos/ckpt_interval+1)*ckpt_interval : 0;
            mark_returning_warm(r);
        } else if(up.ok) r->slot=up.slot;
    };
    const int watermark=std::max(1,int(int64_t(cfg.num_gpu_blocks)*92/100));
    int head_skips=0;
    int warm_full_streak=0;
    // DFlash-2 capture rows one forward can hold on every rank.
    int cap_budget=0;
    if(engine.has_dflash2()) { cap_budget=engine.worker(0).max_capture_T; for(int r=1;r<engine.tp_size();++r) cap_budget=std::min(cap_budget,engine.worker(r).max_capture_T); }
    const int max_nd = engine.has_dflash2() ? std::min(engine.dflash_n_draft(), 15) : 0;

    // ---- Prefill planning -------------------------------------------------------------------------------
    struct Pick { Req r; int take; bool save; bool sys; int ckpt; bool cap; int cap_T; };
    // Orders prefill candidates for one packed chunk of `chunk` rows: short warm continuations ride with (or cut in
    // front of) a long head, and an overdue returning-warm request gets one bounded quantum so it cannot starve behind
    // cold heads. Updates the 1:1 head/warm alternation counter.
    auto order_prefill=[&](const std::vector<Req>& pre_cands,const Req& head,int chunk,int cap_eff)->std::vector<Req> {
        const int head_rem=int(head->target.size())-head->pos;
        const bool head_needs_cap=engine.has_dflash2() && (head->pos+std::min(chunk,head_rem)>std::max(0,int(head->target.size())-kSlidingWindow));
        const bool can_pack_with_head=!head->sys_ckpt_pos && (!head_needs_cap || cap_eff>=chunk);
        const bool prefill_backlogged=pre_cands.size()>=10 || !waiting.empty();
        const bool cut_ok=!head->sys_ckpt_pos && head_rem>chunk && warm_full_streak<1;
        const auto now=Clock::now();
        // Oldest returning-warm request (never the head) with more than `min_tail` rows left, at least `min_age` s old.
        auto oldest_warm=[&](int min_tail,double min_age)->Req {
            Req best;
            for(const auto& r:pre_cands) {
                if(r==head || !r->is_returning_warm || r->pos<=0) continue;
                if(int(r->target.size())-r->pos<=min_tail || seconds(r->submitted_at,now)<min_age) continue;
                if(!best || r->submitted_at<best->submitted_at) best=r;
            }
            return best;
        };
        std::vector<Req> ordered;
        bool did_warm_full_cut=false;
        const Req overdue=(!prefill_backlogged && !warm_deadline_disabled && cut_ok) ? oldest_warm(0,2.0) : Req{};
        if(prefill_backlogged && cut_ok) {
            int warm_tokens=0;
            for(const auto& r:pre_cands) {
                int tail=int(r->target.size())-r->pos;
                if(r!=head && r->pos>0 && tail>0 && tail<=chunk && warm_tokens+tail<=chunk) { ordered.push_back(r); warm_tokens+=tail; }
            }
            if(warm_tokens>chunk/2) did_warm_full_cut=true;
            else if(!warm_deadline_disabled && ordered.empty()) {
                // No short warm work: give the oldest multi-chunk returning-warm request one quantum.
                if(Req w=oldest_warm(chunk,0.0)) { ordered.push_back(w); did_warm_full_cut=true; }
            }
            else if(!can_pack_with_head) ordered.clear();
        } else if(overdue) {
            // Light load: only an already-overdue (>= 2 s) returning-warm request cuts in; younger ones wait for think-time gaps.
            ordered.push_back(overdue);
            did_warm_full_cut=true;
        } else if(can_pack_with_head) {
            int warm_tokens=0;
            for(const auto& r:pre_cands) {
                int tail=int(r->target.size())-r->pos;
                if(r!=head && r->pos>0 && tail>0 && tail<=chunk/2 && warm_tokens+tail<=chunk/2) { ordered.push_back(r); warm_tokens+=tail; }
            }
        }
        if(did_warm_full_cut) ++warm_full_streak; else warm_full_streak=0;
        ordered.push_back(head);
        for(const auto& r:pre_cands) if(std::find(ordered.begin(),ordered.end(),r)==ordered.end()) ordered.push_back(r);
        return ordered;
    };
    // Picks the requests and row counts of one packed prefill chunk (`budget_init` rows, `cap_eff` capture rows).
    // `mixed` plans the prefill half of a mixed prefill+verify forward: it never changes checkpoint state to
    // work around a capture shortfall and defers finishing requests the host cannot sample; if that would
    // defer the head it returns no picks so the separate prefill path handles it.
    auto plan_prefill=[&](int budget_init,int cap_eff,bool mixed)->std::vector<Pick> {
        std::vector<Req> pre_cands;
        for(const auto& r:active) if(!r->decoding) pre_cands.push_back(r);
        std::vector<Pick> picked;
        if(pre_cands.empty()) return picked;
        for(size_t i=0;i<pre_cands.size() && i<kMaxChunkSegs;++i) {
            try_upgrade_empty_slot(pre_cands[i]);
        }
        Req head=pre_cands.front();
        if(head->sys_ckpt_pos>0 && (head->sys_ckpt_pos<=head->pos || head->sys_ckpt_pos>=int(head->target.size()) || kv.has_checkpoint_prefix(head->target,head->sys_ckpt_pos))) head->sys_ckpt_pos=0;
        const std::vector<Req> ordered=order_prefill(pre_cands,head,budget_init,cap_eff);
        int budget=budget_init, cap_used=0;
        for(const auto& r:ordered) {
            if(budget<=0 || picked.size()==kMaxChunkSegs) break;
            if(r->slot<0 || r->decoding) continue;
            if(r->sys_ckpt_pos>0 && (r->sys_ckpt_pos<=r->pos || r->sys_ckpt_pos>=int(r->target.size()) || kv.has_checkpoint_prefix(r->target,r->sys_ckpt_pos))) r->sys_ckpt_pos=0;
            while(ckpt_interval>=64 && r->next_interval_ckpt>0 && r->next_interval_ckpt<int(r->target.size()) && (r->next_interval_ckpt<=r->pos || kv.has_checkpoint_prefix(r->target,r->next_interval_ckpt))) {
                if(r->next_interval_ckpt>2147483647-ckpt_interval) r->next_interval_ckpt=0; else r->next_interval_ckpt+=ckpt_interval;
            }
            int ckpt=0; bool sys=false;
            if(r->sys_ckpt_pos>0 && (!r->next_interval_ckpt || r->sys_ckpt_pos<=r->next_interval_ckpt)) {ckpt=r->sys_ckpt_pos;sys=true;}
            else if(r->next_interval_ckpt>0 && r->next_interval_ckpt<int(r->target.size())) ckpt=r->next_interval_ckpt;
            int take=std::min(budget,int(r->target.size())-r->pos);
            if(ckpt>r->pos && r->pos+take>ckpt) take=ckpt-r->pos;
            bool save=ckpt>r->pos && r->pos+take==ckpt && ckpt<int(r->target.size());
            if(save && engine.has_dflash2() && (r->draft_ctx_len!=r->pos || cap_eff<take || r->draft_valid_from>std::max(0,ckpt-kSlidingWindow)) && std::min(take,cap_eff)<std::min(ckpt,kSlidingWindow)) {
                // The draft tail for this checkpoint cannot be reconstructed.
                if(mixed) { if(r==head) return {}; continue; }
                save=false;
                if(sys) r->sys_ckpt_pos=0;
                if(r->next_interval_ckpt==ckpt) r->next_interval_ckpt=ckpt>2147483647-ckpt_interval?0:ckpt+ckpt_interval;
                take=std::min(budget,int(r->target.size())-r->pos);
                ckpt=0;
            }
            if(take<=0) throw std::logic_error("invalid prefill position");
            if(mixed && r->pos+take==int(r->target.size()) && r->cmd.temperature>0.0f && (r->cmd.top_k<=0 || r->cmd.top_k>64)) {
                // Mixed forwards return top-64 rows only; defer a finishing request that needs a wider sampler.
                if(r==head) return {};
                continue;
            }
            // Capture the draft context for the final window and for the window leading into the next checkpoint,
            // starting at the first chunk that touches it, so a checkpoint saved later has a contiguous draft tail.
            const int ckpt_win_start=ckpt>r->pos ? std::max(0,ckpt-kSlidingWindow) : int(r->target.size());
            bool cap=engine.has_dflash2() && (r->pos+take>std::max(0,int(r->target.size())-kSlidingWindow) || r->pos+take>ckpt_win_start || save);
            int cap_T=cap?std::min({take,kSlidingWindow,cap_eff}):0;
            if(cap_used+cap_T>cap_eff) continue;
            bool ok=capacity(r,r->pos+take);
            for(auto it=picked.begin();it!=picked.end();) {
                if(it->r->slot<0 || it->r->decoding) {budget+=it->take;cap_used-=it->cap_T;it=picked.erase(it);} else ++it;
            }
            if(!ok) {ipc.send_error(r->cmd.id,"insufficient KV capacity");release(r,false);remove(r);continue;}
            if(r->slot<0 || r->decoding) continue;
            picked.push_back({r,take,save,sys,ckpt,cap,cap_T}); budget-=take; cap_used+=cap_T;
        }
        return picked;
    };
    struct PackedBuild {
        std::vector<int32_t> tokens,slots,positions,logit_indices,capture_indices;
        std::vector<ForwardRequest::PrefillChunkSpec> chunks;
        std::vector<ServeSampleParams> params;  // one per finishing request (logit row)
        std::vector<DFlash2IngestItem> ingest_items;
    };
    auto build_packed=[&](const std::vector<Pick>& picked)->PackedBuild {
        PackedBuild pb;
        for(const auto& p:picked) {
            const auto& r=p.r; int row0=int(pb.tokens.size());
            pb.chunks.push_back({row0,p.take,r->slot,r->pos});
            for(int i=0;i<p.take;++i) {pb.tokens.push_back(r->target[r->pos+i]);pb.slots.push_back(r->slot);pb.positions.push_back(r->pos+i);}
            if(r->pos+p.take==int(r->target.size())) {pb.logit_indices.push_back(row0+p.take-1);pb.params.push_back(sample(r,uint64_t(r->pos+p.take)));}
            if(p.cap) {
                int offset=int(pb.capture_indices.size());
                for(int i=p.take-p.cap_T;i<p.take;++i)pb.capture_indices.push_back(row0+i);
                pb.ingest_items.push_back({r->slot,r->pos+p.take-p.cap_T,p.cap_T,offset});
            }
        }
        return pb;
    };
    // Post-forward bookkeeping for packed prefill picks. `token_of(k,r)` yields the first generated token of the
    // k-th finishing request.
    auto finish_picks=[&](const std::vector<Pick>& picked,double prefill_elapsed,int prefill_rows,auto&& token_of) {
        int logit_slot=0;
        for(const auto& p:picked) {
            const auto& r=p.r;
            if(p.cap) {int cap_start=r->pos+p.take-p.cap_T;if(r->draft_ctx_len!=cap_start)r->draft_valid_from=cap_start;r->draft_ctx_len=r->pos+p.take;}
            r->prefill_s+=prefill_elapsed*double(p.take)/double(prefill_rows);
            r->committed.insert(r->committed.end(),r->target.begin()+r->pos,r->target.begin()+r->pos+p.take);r->pos+=p.take;
            kv.commit_full_blocks(r->slot,r->committed,r->pos);
            if(p.save) {
                kv.save_intermediate_checkpoint(r->slot,r->committed,p.sys);
                if(p.sys) r->sys_ckpt_pos=0;
                if(ckpt_interval>=64 && r->next_interval_ckpt>0 && r->pos>=r->next_interval_ckpt) r->next_interval_ckpt=r->pos/ckpt_interval < (2147483647/ckpt_interval)-1 ? (r->pos/ckpt_interval+1)*ckpt_interval : 0;
            }
            if(r->pos==int(r->target.size())) {
                r->draft_ready=engine.has_dflash2();
                if(!r->prefill_reported){kv.save_prefill_checkpoint(r->slot,r->committed);ipc.send_prefill_done(r->cmd.id,int(r->cmd.tokens.size()),r->cached,r->prefill_s>0?double(r->cmd.tokens.size()-r->cached)/r->prefill_s:0);r->prefill_reported=true;}
                emit(r,token_of(logit_slot++,r));
            }
        }
    };

    // ---- Decode planning --------------------------------------------------------------------------------
    struct DecodePlan { std::vector<Req> df_group, plain_group; int step_nd=1; int mix_cap=0; };
    auto reserve_decode=[&](const Req& r,int need_toks){
        if(r->slot<0 || !r->decoding) return; // preempted by an earlier reservation
        const int bounded=std::min(cfg.max_context,need_toks);
        if(!capacity(r,bounded)){ipc.send_error(r->cmd.id,"insufficient KV capacity");release(r,false);remove(r);}
    };
    // Classifies decoding requests, selects the DFlash-2 verify group (uniform {16,8,4} width against row_budget, or
    // the standalone-verify 16/8 mix that lands exactly on mixed_cap rows) and optionally reserves KV capacity.
    // Requests in `skip` already stepped this iteration.
    auto plan_decode=[&](bool want_df,bool want_plain,bool mix_width,bool do_reserve,const std::vector<Req>& skip,bool avoid_cliff=false)->DecodePlan {
        DecodePlan dp;
        std::vector<Req> candidates; for(auto& r:active) if(r->decoding) candidates.push_back(r);
        std::vector<Req> df_eligible, plain_only;
        for(auto& r:candidates){
            if(r->slot<0) continue;
            if(!skip.empty() && std::find(skip.begin(),skip.end(),r)!=skip.end()) continue;
            if(int(r->committed.size())>=cfg.max_context){release(r,true);done(r,"length");remove(r);continue;}
            const bool can_df = engine.has_dflash2() && r->draft_ready &&
                          (r->cmd.temperature <= 0.0f || (r->cmd.top_k > 0 && r->cmd.top_k <= 64)) &&
                          (r->cmd.max_tokens - r->emitted >= 2) &&
                          (cfg.max_context - int(r->committed.size()) >= 5);
            if(can_df) { if(want_df) df_eligible.push_back(r); }
            else plain_only.push_back(r);
        }
        std::vector<Req> df_selected;
        if(!df_eligible.empty()){
            const int N = int(df_eligible.size());
            if(mix_width && mixed_cap>=16 && mixed_cap%8==0 && max_nd>=15 && N*16>mixed_cap && N*8<mixed_cap) {
                // 9..15 lanes: a mix of 16- and 8-node lanes totalling exactly mixed_cap rows (one T=128 graph).
                dp.step_nd = 15; dp.mix_cap = mixed_cap;
                df_selected = df_eligible;
            } else if(mix_width && mixed_cap>=16 && mixed_cap%8==0 && max_nd>=7 && N*8>=mixed_cap) {
                // >=16 lanes: if NVBLINK_DFLASH_MIXED_WIDTH_CAP was explicitly set, honor it as the row cap;
                // otherwise step at width=8 up to row_budget (256 = 32x8 graphed), keeping standalone 17..19 lanes
                // on T=128 (16x8) so we don't cross the M=128 tile cliff for 1-3 extra lanes.
                const int width = 8;
                dp.step_nd = 7;
                const int cap_lanes = mixed_cap_explicit
                    ? std::max(1, mixed_cap / width)
                    : ((avoid_cliff && mixed_cap == 128 && N > 16 && N < 20) ? 16 : std::max(1, row_budget / width));
                const int max_in_step = std::max(1, cap_lanes);
                const int take = std::min(N, max_in_step);
                const size_t start = df_rr_cursor % size_t(N);
                for(int i=0;i<N;++i){
                    Req& r = df_eligible[(start + size_t(i)) % size_t(N)];
                    if(i < take) df_selected.push_back(r);
                    else if(plain_overflow) plain_only.push_back(r);
                }
                if(N > max_in_step) df_rr_cursor = (start + size_t(max_in_step)) % size_t(N);
            } else {
                // Uniform quantized draft width {16,8,4} chosen against the shared verify-row budget
                // (or explicit mixed_cap when configured).
                const int eff_budget = (mix_width && mixed_cap_explicit && mixed_cap > 0) ? mixed_cap : row_budget;
                int width = (eff_budget >= 128 && max_nd >= 7) ? 8 : std::min(4, max_nd + 1);
                for(const int cand : {16, 8, 4}){
                    if(cand < width) break;
                    if(cand <= max_nd + 1 && N * cand <= eff_budget){ width = cand; break; }
                }
                dp.step_nd = std::max(1, width - 1);
                const int max_in_step = std::max(1, eff_budget / width);
                const int take = std::min(N, max_in_step);
                const size_t start = df_rr_cursor % size_t(N);
                for(int i=0;i<N;++i){
                    Req& r = df_eligible[(start + size_t(i)) % size_t(N)];
                    if(i < take) df_selected.push_back(r);
                    else if(plain_overflow) plain_only.push_back(r);
                }
                if(N > max_in_step) df_rr_cursor = (start + size_t(max_in_step)) % size_t(N);
            }
        }
        if(do_reserve){
            for(auto& r:df_selected) reserve_decode(r, int(r->committed.size()) + dp.step_nd + 2);
            if(want_plain) for(auto& r:plain_only) reserve_decode(r, int(r->committed.size()) + 1);
        }
        // Capacity allocation for a later request can preempt an earlier candidate.
        for(auto& r:df_selected) if(r->slot>=0 && r->decoding) dp.df_group.push_back(r);
        if(want_plain) for(auto& r:plain_only) if(r->slot>=0 && r->decoding) dp.plain_group.push_back(r);
        return dp;
    };

    // ---- DFlash-2 draft + verify ------------------------------------------------------------------------
    struct VerifyBatch {
        std::vector<Req> group;
        std::vector<DFlash2DraftRequest> dreqs;
        std::vector<DFlash2DraftResult> drafts;
        bool any_stoch=false, ze_tree=false, tree=false;
        std::vector<int32_t> tokens, slots, positions, tree_prefix_len, tree_group_base, tree_group_len;
        std::vector<uint16_t> tree_mask;
        std::vector<int> row_offsets;
        Clock::time_point t0;
    };
    // Drafts for `group` and lays out the verify rows. `force_tree` always emits tree metadata (mixed forwards, where
    // verify KV goes through the tree scratch). `mix_cap` > 0 truncates the lanes with the least value in nodes [8,16)
    // to 8 nodes so the batch totals exactly mix_cap rows with every lane at 8 or 16 nodes.
    auto draft_batch=[&](const std::vector<Req>& group,int step_nd,bool force_tree,int mix_cap)->VerifyBatch {
        VerifyBatch vb;
        vb.group=group;
        vb.dreqs.reserve(group.size());
        vb.any_stoch = std::any_of(group.begin(), group.end(), [](const Req& r) { return r->cmd.temperature > 0.0f; });
        vb.ze_tree = vb.any_stoch && !ze_disabled;
        vb.tree = vb.ze_tree || force_tree;
        for(auto& r:group){
            // Uniform nd across the batch keeps tree node counts equal so batched verify graphs stay valid;
            // emission loops stop at max_tokens regardless.
            int remain_ctx = cfg.max_context - int(r->committed.size()) - 1;
            int nd = std::min(step_nd, remain_ctx);
            if(nd < 1) nd = 1;
            DFlash2DraftRequest dr{};
            dr.slot = r->slot;
            dr.anchor_id = r->pending;
            dr.start_pos = int(r->committed.size());
            dr.ctx_len = r->draft_ctx_len;
            dr.n_draft = nd;
            dr.temperature = r->cmd.temperature;
            dr.seed = r->cmd.seed;
            dr.ze_beta = ze_beta;
            dr.use_tree = vb.ze_tree && r->cmd.temperature > 0.0f;
            vb.dreqs.push_back(dr);
        }
        vb.t0 = Clock::now();
        vb.drafts = engine.dflash2_draft(vb.dreqs);
        ph.draft_s += seconds(vb.t0, Clock::now());
        const int N = int(group.size());
        if(mix_cap > 0 && N*8 <= mix_cap && N*16 > mix_cap) {
            const int n_16 = std::min(N, (mix_cap - N*8) / 8);
            // Rank lanes by the expected number of extra accepted tokens that nodes [8,16) would add.
            // Only ZE trees (whose target draw is independent of the draft tree) and deterministic greedy chains
            // may rank on draft outputs; non-ZE stochastic chains truncate independent of sampled draft tokens
            // so the Leviathan acceptance/residual distribution stays exact.
            std::vector<std::pair<float,int>> value(N);
            for(int b=0;b<N;++b){
                const auto& dr = vb.drafts[b];
                float v = 0.0f;
                if(dr.is_tree){ for(int k=8;k<dr.num_nodes;++k) v += std::exp(dr.node_logp[k]); }
                else if(group[b]->cmd.temperature <= 0.0f){ v = float(std::max(0, dr.n_draft - 7)); }
                value[b] = {v, b};
            }
            std::stable_sort(value.begin(), value.end(), [](const auto& a, const auto& b){ return a.first > b.first; });
            for(int rank=n_16; rank<N; ++rank){
                auto& dr = vb.drafts[value[rank].second];
                if(dr.is_tree && dr.num_nodes > 8){
                    // Nodes are appended parent-before-child, so the first 8 form a valid subtree.
                    dr.num_nodes = 8; dr.n_draft = 7;
                    for(int k=0;k<8;++k) dr.node_mask[k] &= 0xFFu;
                } else if(!dr.is_tree && dr.n_draft > 7) dr.n_draft = 7;
            }
        }
        for(size_t b=0;b<group.size();++b){
            vb.row_offsets.push_back(int(vb.tokens.size()));
            const auto& d = vb.drafts[b];
            const int p0 = vb.dreqs[b].start_pos;
            if (vb.tree) {
                const int off = vb.row_offsets.back();
                const int nodes = d.is_tree ? d.num_nodes : 1 + d.n_draft;
                for (int n = 0; n < nodes; ++n) {
                    vb.tokens.push_back(d.is_tree ? d.node_tokens[n] : (n == 0 ? vb.dreqs[b].anchor_id : d.draft_ids[n - 1]));
                    vb.slots.push_back(vb.dreqs[b].slot);
                    vb.positions.push_back(p0 + (d.is_tree ? d.node_depth[n] : n));
                    vb.tree_prefix_len.push_back(p0);
                    vb.tree_group_base.push_back(off);
                    vb.tree_group_len.push_back(nodes);
                    vb.tree_mask.push_back(d.is_tree ? d.node_mask[n] : uint16_t((1u << (n + 1)) - 1));
                }
            } else {
                vb.tokens.push_back(vb.dreqs[b].anchor_id);
                vb.slots.push_back(vb.dreqs[b].slot);
                vb.positions.push_back(p0);
                for(int j=0;j<d.n_draft;++j){
                    vb.tokens.push_back(d.draft_ids[j]);
                    vb.slots.push_back(vb.dreqs[b].slot);
                    vb.positions.push_back(p0 + j + 1);
                }
            }
        }
        return vb;
    };
    auto set_tree_request=[&](ForwardRequest& fr,const VerifyBatch& vb) {
        if(!vb.tree) return;
        fr.is_tree = true;
        fr.tree_prefix_len = vb.tree_prefix_len.data();
        fr.tree_group_base = vb.tree_group_base.data();
        fr.tree_group_len = vb.tree_group_len.data();
        fr.tree_mask = vb.tree_mask.data();
    };
    // Acceptance, KV commit and draft-context ingest for a verified batch. Verify rows start at logit row `lo` of
    // `vres` and capture row `feat_off`. `extra_ingest` (prefill capture ingest of a mixed forward) is batched into
    // the same ingest call; returns the share of ingest time attributable to it.
    auto finish_verify=[&](VerifyBatch& vb,const ForwardResult& vres,int lo,int feat_off,double elapsed,std::vector<DFlash2IngestItem>& extra_ingest)->double {
        auto& df_group = vb.group;
        auto& drafts = vb.drafts;
        auto& dreqs = vb.dreqs;
        auto& row_offsets = vb.row_offsets;
        if (!vb.tree) {
            std::vector<DFlash2IngestItem> ingest_items = extra_ingest;
            std::vector<std::pair<Req,const char*>> finished_reqs;
            for(size_t b=0;b<df_group.size();++b){
                auto& r = df_group[b];
                const auto& dr = drafts[b];
                const int nd = dr.n_draft;
                const int off = lo + row_offsets[b];
                const int p0 = dreqs[b].start_pos;
                int accepted = 0;
                int32_t replacement = 0;
                if(r->cmd.temperature <= 0.0f){
                    while(accepted < nd && vres.argmax_ids[off + accepted] == dr.draft_ids[accepted]) ++accepted;
                    replacement = vres.argmax_ids[off + accepted];
                } else {
                    bool rejected = false;
                    for(int e=0;e<nd;++e){
                        const float* row_v = vres.topk64_vals.data() + size_t(off + e) * 64;
                        const int32_t* row_i = vres.topk64_ids.data() + size_t(off + e) * 64;
                        TargetTopProbs tp = build_target_probs(row_v, row_i, r->cmd.temperature, r->cmd.top_p, r->cmd.top_k);
                        float p_d = 0.0f;
                        for(int k=0;k<tp.count;++k) if(tp.ids[k] == dr.draft_ids[e]){ p_d = tp.probs[k]; break; }
                        float q_d = dr.q_probs[e];
                        double u_acc = rng_u01(r->cmd.seed, uint64_t(p0 + e + 1), 0xACC35701ULL);
                        if(q_d > 0.0f && u_acc * double(q_d) <= double(p_d)){
                            ++accepted;
                        } else {
                            // Exact Leviathan et al. residual distribution norm(max(0, p - q))
                            float res_p[64];
                            for(int k=0;k<tp.count;++k){
                                float q_k = 0.0f;
                                for(int c=0;c<16;++c) if(dr.cand_ids[e][c] == tp.ids[k]){ q_k = dr.cand_q[e][c]; break; }
                                res_p[k] = std::max(0.0f, tp.probs[k] - q_k);
                            }
                            double u_res = rng_u01(r->cmd.seed, uint64_t(p0 + e + 1), 0x5E5A102ULL);
                            replacement = sample_categorical(tp.ids, res_p, tp.count, u_res);
                            rejected = true;
                            break;
                        }
                    }
                    if(!rejected){
                        const float* row_v = vres.topk64_vals.data() + size_t(off + nd) * 64;
                        const int32_t* row_i = vres.topk64_ids.data() + size_t(off + nd) * 64;
                        TargetTopProbs tp = build_target_probs(row_v, row_i, r->cmd.temperature, r->cmd.top_p, r->cmd.top_k);
                        double u_bon = rng_u01(r->cmd.seed, uint64_t(p0 + nd + 1), 0xB040503ULL);
                        replacement = sample_categorical(tp.ids, tp.probs, tp.count, u_bon);
                    }
                }
                const int advance = accepted + 1;
                ++verify_steps_total;
                verify_tokens_total += uint64_t(advance);
                r->decode_s += elapsed;
                r->decode_steps += advance;

                // Emit accepted draft tokens + replacement/bonus, stopping at first stop token or max_tokens
                std::vector<int32_t> batch_emit;
                bool finished = false;
                const char* finish_reason = "length";
                r->committed.push_back(r->pending);
                int committed_draft = 0;
                auto push_tok = [&](int32_t tok, bool is_accepted_draft) {
                    batch_emit.push_back(tok);
                    ++r->emitted;
                    ++generated;
                    if(is_accepted_draft){ r->committed.push_back(tok); ++committed_draft; }
                    bool is_stop = std::find(r->cmd.stop_token_ids.begin(), r->cmd.stop_token_ids.end(), tok) != r->cmd.stop_token_ids.end();
                    if(is_stop || r->emitted >= r->cmd.max_tokens || int(r->committed.size()) >= cfg.max_context){
                        finished = true;
                        finish_reason = is_stop ? "stop" : "length";
                    }
                };
                for(int j=0;j<accepted && !finished;++j) push_tok(dr.draft_ids[j], true);
                if(!finished) push_tok(replacement, false);
                kv.commit_full_blocks(r->slot, r->committed, int(r->committed.size()));
                if(!batch_emit.empty()) ipc.send_tokens(r->cmd.id, batch_emit);
                ingest_items.push_back({r->slot,p0,1+committed_draft,feat_off+row_offsets[b]});
                r->draft_ctx_len=p0+1+committed_draft;
                if(finished) finished_reqs.emplace_back(r,finish_reason);
                else { r->pending=replacement; r->decoding=true; }
            }
            if(!ingest_items.empty())engine.dflash2_ingest_batch(ingest_items);
            for(auto& f:finished_reqs){release(f.first,true);done(f.first,f.second);remove(f.first);}
            return 0.0;
        }
        std::vector<DFlash2IngestItem> ingest_items;
        std::vector<TreeCommitItem> tree_commits;
        std::vector<std::pair<Req,const char*>> finished_reqs;
        std::vector<std::vector<int32_t>> tree_emissions(df_group.size());
        for (size_t b = 0; b < df_group.size(); ++b) {
            auto& r = df_group[b];
            const auto& dr = drafts[b];
            const int off = row_offsets[b];
            const int p0 = dreqs[b].start_pos;
            int accepted = 0;
            int32_t replacement = 0;
            bool finished = false;
            const char* finish_reason = "length";
            std::vector<int> path;
            std::vector<int32_t>& batch_emit = tree_emissions[b];
            r->committed.push_back(r->pending);
            if (dr.is_tree) {
                path.push_back(0);
                int u = 0;
                while (true) {
                    const float* row_v = vres.topk64_vals.data() + size_t(lo + off + u) * 64;
                    const int32_t* row_i = vres.topk64_ids.data() + size_t(lo + off + u) * 64;
                    TargetTopProbs tp = build_target_probs(row_v, row_i, r->cmd.temperature,
                                                           r->cmd.top_p, r->cmd.top_k);
                    const int32_t z = sample_exp_race(tp.ids, tp.probs, tp.count, r->cmd.seed,
                                                      uint64_t(p0 + dr.node_depth[u] + 1));
                    batch_emit.push_back(z);
                    ++r->emitted;
                    ++generated;
                    const bool is_stop = std::find(r->cmd.stop_token_ids.begin(), r->cmd.stop_token_ids.end(), z) != r->cmd.stop_token_ids.end();
                    if (is_stop || r->emitted >= r->cmd.max_tokens || int(r->committed.size()) >= cfg.max_context) {
                        finished = true;
                        finish_reason = is_stop ? "stop" : "length";
                        replacement = z;
                        break;
                    }
                    int v = -1;
                    for (int n = 1; n < dr.num_nodes; ++n) {
                        if (dr.node_parent[n] == u && dr.node_tokens[n] == z) {
                            v = n;
                            break;
                        }
                    }
                    if (v < 0) {
                        replacement = z;
                        break;
                    }
                    r->committed.push_back(z);
                    path.push_back(v);
                    u = v;
                    ++accepted;
                }
            } else {
                const int nd = dr.n_draft;
                while (accepted < nd && vres.argmax_ids[lo + off + accepted] == dr.draft_ids[accepted]) ++accepted;
                replacement = vres.argmax_ids[lo + off + accepted];
                path.push_back(0);
                auto push_tok = [&](int32_t tok, bool is_accepted_draft, int node) {
                    batch_emit.push_back(tok);
                    ++r->emitted;
                    ++generated;
                    if (is_accepted_draft) {
                        r->committed.push_back(tok);
                        path.push_back(node);
                    }
                    const bool is_stop = std::find(r->cmd.stop_token_ids.begin(), r->cmd.stop_token_ids.end(), tok) != r->cmd.stop_token_ids.end();
                    if (is_stop || r->emitted >= r->cmd.max_tokens || int(r->committed.size()) >= cfg.max_context) {
                        finished = true;
                        finish_reason = is_stop ? "stop" : "length";
                    }
                };
                for (int j = 0; j < accepted && !finished; ++j) push_tok(dr.draft_ids[j], true, j + 1);
                if (!finished) push_tok(replacement, false, 0);
            }
            const int advance = accepted + 1;
            ++verify_steps_total;
            verify_tokens_total += uint64_t(advance);
            r->decode_s += elapsed;
            r->decode_steps += advance;
            for (size_t j = 0; j < path.size(); ++j) {
                tree_commits.push_back({off + path[j], r->slot, p0 + int(j)});
                ingest_items.push_back({r->slot, p0 + int(j), 1, feat_off + off + path[j]});
            }
            r->draft_ctx_len = p0 + int(path.size());
            if (finished) finished_reqs.emplace_back(r, finish_reason);
            else {
                r->pending = replacement;
                r->decoding = true;
            }
        }
        auto t_vp0 = Clock::now();
        engine.commit_tree_kv(tree_commits);
        for (size_t b = 0; b < df_group.size(); ++b) {
            auto& r = df_group[b];
            kv.commit_full_blocks(r->slot, r->committed, int(r->committed.size()));
            if (!tree_emissions[b].empty()) ipc.send_tokens(r->cmd.id, tree_emissions[b]);
        }
        int extra_rows = 0, verify_rows_in = 0;
        for (const auto& it : extra_ingest) extra_rows += it.count;
        for (const auto& it : ingest_items) verify_rows_in += it.count;
        ingest_items.insert(ingest_items.begin(), extra_ingest.begin(), extra_ingest.end());
        auto t_ing0 = Clock::now();
        if (!ingest_items.empty()) engine.dflash2_ingest_batch(ingest_items);
        auto t_end = Clock::now();
        const double ingest_s = seconds(t_ing0, t_end);
        const int ingest_rows = extra_rows + verify_rows_in;
        const double extra_ingest_s = ingest_rows > 0 ? ingest_s * double(extra_rows) / double(ingest_rows) : 0.0;
        ph.verify_post_s += seconds(t_vp0, t_end) - extra_ingest_s;
        for (auto& f : finished_reqs) {
            release(f.first, true);
            done(f.first, f.second);
            remove(f.first);
        }
        return extra_ingest_s;
    };

    // Plain batched decode for requests that cannot use DFlash-2.
    auto run_plain=[&](const std::vector<Req>& plain_group) {
        std::vector<Req> decoding;std::vector<int32_t> tokens,slots,positions;std::vector<ServeSampleParams> params;
        for(auto& r:plain_group)if(r->slot>=0 && r->decoding){decoding.push_back(r);tokens.push_back(r->pending);slots.push_back(r->slot);positions.push_back(int(r->committed.size()));params.push_back(sample(r,uint64_t(r->committed.size()+1)));}
        if(decoding.empty()) return;
        ForwardRequest req;req.token_ids=tokens.data();req.slots=slots.data();req.positions=positions.data();req.T=int(tokens.size());req.num_logits=req.T;req.capture_dflash_feats=engine.has_dflash2();
        auto start=Clock::now();auto result=engine.forward_sample(req,params);double elapsed=seconds(start,Clock::now());
        ph.plain_dec_s+=elapsed; ++ph.plain_dec_steps;
        if(result.argmax_ids.size()!=decoding.size())throw std::runtime_error("invalid decode result");
        if(engine.has_dflash2()){std::vector<DFlash2IngestItem> items;for(size_t i=0;i<decoding.size();++i){items.push_back({decoding[i]->slot,positions[i],1,int(i)});decoding[i]->draft_ctx_len=positions[i]+1;}engine.dflash2_ingest_batch(items);}
        for(size_t i=0;i<decoding.size();++i){auto& r=decoding[i];r->decode_s+=elapsed;++r->decode_steps;r->committed.push_back(r->pending);kv.commit_full_blocks(r->slot,r->committed,int(r->committed.size()));emit(r,result.argmax_ids[i]);}
    };

    // ---- Mixed prefill + verify -------------------------------------------------------------------------
    // One forward over [packed prefill chunks | tree-verify rows] so the verify step shares the prefill's weight
    // stream: T_pre + T_dec <= prefill_chunk, so a full chunk lands on exactly M = prefill_chunk. Returns false (with
    // all planning side effects that matter undone) when it cannot run; the caller then runs the separate paths.
    auto try_mixed=[&](std::vector<Req>& verified)->bool {
        if(mixed_disabled || packed_disabled || !engine.has_dflash2() || cap_budget<=kSlidingWindow) return false;
        const size_t saved_cursor=df_rr_cursor; const int saved_streak=warm_full_streak;
        auto fallback=[&]()->bool { df_rr_cursor=saved_cursor; warm_full_streak=saved_streak; return false; };
        DecodePlan dp=plan_decode(true,false,true,false,{});
        if(dp.df_group.empty()) return fallback();
        if(ze_disabled && std::any_of(dp.df_group.begin(),dp.df_group.end(),[](const Req& r){return r->cmd.temperature>0.0f;})) return fallback();
        const int T_est=dp.mix_cap>0 ? dp.mix_cap : int(dp.df_group.size())*(dp.step_nd+1);
        // The prefill half keeps enough capture rows for a full draft window.
        if(T_est>=sc.prefill_chunk || cap_budget-T_est<kSlidingWindow) return fallback();
        std::vector<Pick> picked=plan_prefill(sc.prefill_chunk-T_est,cap_budget-T_est,true);
        if(picked.empty()) return fallback();
        // Reserve decode KV only once both halves are feasible; filter out anything preempted by either side.
        for(auto& r:dp.df_group) reserve_decode(r, int(r->committed.size()) + dp.step_nd + 2);
        dp.df_group.erase(std::remove_if(dp.df_group.begin(),dp.df_group.end(),[](const Req& r){return r->slot<0 || !r->decoding;}),dp.df_group.end());
        picked.erase(std::remove_if(picked.begin(),picked.end(),[](const Pick& p){return p.r->slot<0 || p.r->decoding;}),picked.end());
        if(picked.empty() || dp.df_group.empty()) return fallback();

        VerifyBatch vb=draft_batch(dp.df_group,dp.step_nd,true,dp.mix_cap);
        PackedBuild pb=build_packed(picked);
        const int T_pre=int(pb.tokens.size()), T_dec=int(vb.tokens.size());
        if(T_dec>T_est || T_pre+T_dec>sc.prefill_chunk) return fallback();
        const int pre_logits=int(pb.logit_indices.size()), pre_cap_rows=int(pb.capture_indices.size());
        bool pre_stoch=false;
        for(const auto& p:pb.params) pre_stoch=pre_stoch || p.temperature>0.0f;
        std::vector<int32_t> tokens=pb.tokens, slots=pb.slots, positions=pb.positions, logit_indices=pb.logit_indices, capture_indices=pb.capture_indices;
        tokens.insert(tokens.end(),vb.tokens.begin(),vb.tokens.end());
        slots.insert(slots.end(),vb.slots.begin(),vb.slots.end());
        positions.insert(positions.end(),vb.positions.begin(),vb.positions.end());
        for(int k=0;k<T_dec;++k) { logit_indices.push_back(T_pre+k); capture_indices.push_back(T_pre+k); }
        ForwardRequest mreq{};
        mreq.token_ids=tokens.data(); mreq.slots=slots.data(); mreq.positions=positions.data(); mreq.T=T_pre+T_dec;
        mreq.chunks=pb.chunks.data(); mreq.num_chunks=int(pb.chunks.size()); mreq.mixed_prefill_T=T_pre;
        mreq.logit_indices=logit_indices.data(); mreq.num_logits=int(logit_indices.size());
        mreq.capture_dflash_feats=true; mreq.capture_indices=capture_indices.data(); mreq.num_capture_rows=int(capture_indices.size());
        // Top-64 rows serve both the stochastic verify rows and any stochastic finishing prefill row.
        mreq.return_topk64=vb.any_stoch || pre_stoch;
        set_tree_request(mreq,vb);
        auto t_f0=Clock::now();
        ForwardResult vres=engine.forward(mreq);
        auto t_f1=Clock::now();
        const double fwd_s=seconds(t_f0,t_f1);
        ph.prefill_fwd_s+=fwd_s*double(T_pre)/double(mreq.T); ph.verify_fwd_s+=fwd_s*double(T_dec)/double(mreq.T);
        ph.prefill_fwd_tokens+=uint64_t(T_pre); ++ph.prefill_fwd_calls;
        ++ph.verify_steps; ph.verify_rows+=uint64_t(T_dec);
        if(int(vres.argmax_ids.size())!=mreq.num_logits || (mreq.return_topk64 && vres.topk64_ids.size()!=size_t(mreq.num_logits)*64)) throw std::runtime_error("invalid mixed forward result");
        const double pre_ingest_s=finish_verify(vb,vres,pre_logits,pre_cap_rows,seconds(vb.t0,t_f1),pb.ingest_items);
        ph.prefill_ingest_s+=pre_ingest_s;
        // Finishing prefill rows sample on the host with the device top-k/top-p Gumbel-max rule.
        finish_picks(picked,fwd_s*double(T_pre)/double(mreq.T)+pre_ingest_s,T_pre,[&](int k,const Req& r)->int32_t {
            if(r->cmd.temperature<=0.0f) return vres.argmax_ids[k];
            return sample_topk_gumbel_host(vres.topk64_vals.data()+size_t(k)*64,vres.topk64_ids.data()+size_t(k)*64,64,
                                           r->cmd.temperature,r->cmd.top_p,r->cmd.top_k,r->cmd.seed,uint64_t(r->pos));
        });
        verified=std::move(vb.group);
        return true;
    };
    auto activate=[&](const Req& r,const AcquireResult& acquired) {
        r->slot=acquired.slot;r->pos=acquired.matched_tokens;
        r->sys_ckpt_pos=sys_disabled?0:find_system_checkpoint_pos(r->target);r->is_returning_warm=false;mark_returning_warm(r);
        if(r->sys_ckpt_pos<=r->pos) r->sys_ckpt_pos=0;
        r->next_interval_ckpt=ckpt_interval>=64 && r->pos/ckpt_interval < (2147483647/ckpt_interval)-1 ? (r->pos/ckpt_interval+1)*ckpt_interval : 0;
        if(engine.has_dflash2()){engine.dflash2_set_ctx_len(r->slot,r->pos);r->draft_ctx_len=r->pos;r->draft_valid_from=std::max(0,r->pos-kSlidingWindow);}
        if(!r->prefill_reported)r->cached=acquired.matched_tokens;
        r->committed.assign(r->target.begin(),r->target.begin()+r->pos);
        active.push_back(r);
    };
    auto start_h2d=[&](RestoringReq& rr) {
        auto& j=rr.job;
        auto t0=Clock::now();
        x.start_restore_h2d(j.slot,j.cpu_blocks,rr.staged,j.partial_gpu_block,
                            rr.part?rr.part:j.cpu_part_ptr,j.partial_len,
                            rr.tail?rr.tail:j.cpu_tail_ptr,j.matched_tokens);
        if(!j.idle_gpu_hit) {
            ph.tail_h2d_s+=seconds(t0,Clock::now());
            ++ph.tail_h2d_calls;
        }
        rr.transferring=true;
    };
    auto poll_restores=[&] {
        for(auto it=restoring.begin();it!=restoring.end();) {
            auto& rr=*it;
            if((rr.blocks_h&&!rr.blocks_h->is_done())||(rr.tail_h&&!rr.tail_h->is_done())) { ++it; continue; }
            const bool blocks_ok=!rr.blocks_h||rr.blocks_h->ok();
            const bool tail_ok=!rr.tail_h||rr.tail_h->ok();
            if(!rr.transferring&&!rr.cancelled&&blocks_ok&&tail_ok) start_h2d(rr);
            if(rr.transferring&&!x.poll_restore_h2d(rr.job.slot)) { ++it; continue; }
            free_staged(rr);
            auto r=rr.request;
            if(rr.cancelled) {
                kv.cancel_acquire_slot(rr.job);
                done(r,"cancelled");
            } else {
                auto res=kv.finish_acquire_slot(rr.job,blocks_ok,tail_ok);
                if(res.ok) activate(r,res);
                else if(!active.empty()||restoring.size()>1) preempted.push_front(r);
                else ipc.send_error(r->cmd.id,"insufficient KV capacity");
            }
            it=restoring.erase(it);
        }
    };
    bool stalled=false;
    while(!shutdown && !stop_requested) {
        handle(active.empty() && ((waiting.empty() && preempted.empty()) || stalled));
        stalled=false;
        if(shutdown||stop_requested)break;
        poll_restores();
        int projected=0, inflight_disk=0;
        size_t inflight_disk_blocks=0;
        for(auto& r:active) projected+=(int(r->decoding?r->committed.size()+1:r->target.size())+31)/32;
        for(auto& rr:restoring) {
            projected+=(int(rr.request->target.size())+31)/32;
            if(rr.tail_h||rr.blocks_h) {
                ++inflight_disk;
                inflight_disk_blocks+=rr.staged.size()+(rr.part?1:0);
            }
        }
        while(active.size()+restoring.size()<size_t(cfg.max_batch) && (!preempted.empty()||!waiting.empty())) {
            auto& q=preempted.empty()?waiting:preempted;
            size_t pick=q.size(); int best=-1;
            for(size_t i=0;i<q.size() && i<96;++i) {
                const bool force_head=i==0&&head_skips>=16;
                auto& r=q[i];
                int blocks=(int(r->target.size())+31)/32;
                if((!active.empty()||!restoring.empty())&&projected+blocks>watermark) { if(force_head) break; continue; }
                if(r->hashes.empty()) kv.compute_prefix_hashes(r->target,r->hashes);
                if(!restoring.empty()&&kv.is_prefix_restoring(r->target,r->hashes)) { if(force_head) break; continue; }
                int match=kv.peek_match_length_hashed(r->target,r->hashes);
                if(match&&kv.prefix_needs_disk(r->target,r->hashes,match)) {
                    const size_t est_disk_blocks=size_t(match/32)+(match%32!=0);
                    if(inflight_disk>=2||(inflight_disk>0&&inflight_disk_blocks+est_disk_blocks>max_inflight_disk_blocks)) {
                        if(force_head) break;
                        continue;
                    }
                }
                if(force_head) { pick=0; break; }
                if(pick==q.size() || match>best){pick=i;best=match;}
            }
            if(pick==q.size())break;
            if(pick==0) head_skips=0; else ++head_skips;
            Req r=q[pick]; int initial=std::min(int(r->target.size()),sc.prefill_chunk);
            BeginAcquireResult begin;
            AcquireResult acquired;
            if(x.async_disabled) acquired=kv.acquire_slot_for_prompt_hashed(r->target,r->hashes,initial);
            else {
                begin=kv.begin_acquire_slot_for_prompt_hashed(r->target,r->hashes,initial);
                acquired={begin.ok,begin.slot,begin.matched_tokens,std::move(begin.gpu_blocks)};
            }
            if(!acquired.ok) {
                if(active.empty()&&restoring.empty()) { ipc.send_error(r->cmd.id,"insufficient KV capacity"); q.erase(q.begin()+pick); continue; }
                break;
            }
            q.erase(q.begin()+pick);
            projected+=(int(r->target.size())+31)/32;
            if(!begin.needs_async_restore) { activate(r,acquired); continue; }
            auto& rr=restoring.emplace_back();
            rr.request=r; rr.job=std::move(begin.job);
            auto& j=rr.job;
            if(!j.disk_blocks.empty()) {
                std::vector<std::pair<int,void*>> reads;
                for(auto [gpu,id]:j.disk_blocks) {
                    auto ptr=host_pool.alloc(total_block);
                    reads.emplace_back(id,ptr); rr.staged.emplace_back(gpu,ptr);
                }
                rr.blocks_h=disk->read_blocks_batch_async(reads);
            }
            if(j.disk_tail_slot>=0) {
                rr.tail=host_pool.alloc(total_tail);
                if(j.partial_gpu_block>=0) rr.part=host_pool.alloc(total_block);
                rr.tail_h=disk->read_tail_async(j.disk_tail_slot,rr.tail,rr.part);
            }
            if(rr.blocks_h||rr.tail_h) {
                ++inflight_disk;
                inflight_disk_blocks+=rr.staged.size()+(rr.part?1:0);
            } else start_h2d(rr);
        }
        if(active.empty()) {
            stalled=!restoring.empty();
            continue;
        }
        Req prefill; for(auto& r:active)if(!r->decoding){prefill=r;break;}
        // Try one forward over prefill chunks + tree-verify rows before the separate paths.
        std::vector<Req> mixed_verified;
        if(prefill && !packed_disabled && try_mixed(mixed_verified)) {
            DecodePlan dp=plan_decode(false,true,false,true,mixed_verified);
            run_plain(dp.plain_group);
            continue;
        }
        if(prefill && !packed_disabled) {
            std::vector<Pick> picked=plan_prefill(sc.prefill_chunk,cap_budget,false);
            if (!picked.empty()) {
                PackedBuild pb=build_packed(picked);
                ForwardRequest req; req.token_ids=pb.tokens.data();req.slots=pb.slots.data();req.positions=pb.positions.data();req.T=int(pb.tokens.size());
                req.chunks=pb.chunks.data();req.num_chunks=int(pb.chunks.size());req.logit_indices=pb.logit_indices.data();req.num_logits=int(pb.logit_indices.size());
                req.capture_dflash_feats=!pb.capture_indices.empty();req.capture_indices=pb.capture_indices.data();req.num_capture_rows=int(pb.capture_indices.size());
                auto start=Clock::now();ForwardResult result;
                if(!pb.params.empty()) result=engine.forward_sample(req,pb.params); else engine.forward(req);
                auto t_mid=Clock::now();
                if(!pb.ingest_items.empty()) engine.dflash2_ingest_batch(pb.ingest_items);
                auto t_end=Clock::now();
                ph.prefill_fwd_s+=seconds(start,t_mid); ph.prefill_ingest_s+=seconds(t_mid,t_end);
                ph.prefill_fwd_tokens+=uint64_t(req.T); ++ph.prefill_fwd_calls;
                if(result.argmax_ids.size()!=pb.params.size()) throw std::runtime_error("invalid packed prefill result");
                finish_picks(picked,seconds(start,t_end),req.T,[&](int k,const Req&)->int32_t{return result.argmax_ids[k];});
            }
        }
        if(prefill && packed_disabled) {
            try_upgrade_empty_slot(prefill);
            if(prefill->sys_ckpt_pos>0 && (prefill->sys_ckpt_pos<=prefill->pos || prefill->sys_ckpt_pos>=int(prefill->target.size()) || kv.has_checkpoint_prefix(prefill->target,prefill->sys_ckpt_pos))) prefill->sys_ckpt_pos=0;
            while(ckpt_interval>=64 && prefill->next_interval_ckpt>0 && prefill->next_interval_ckpt<int(prefill->target.size()) && (prefill->next_interval_ckpt<=prefill->pos || kv.has_checkpoint_prefix(prefill->target,prefill->next_interval_ckpt))) {
                if(prefill->next_interval_ckpt>2147483647-ckpt_interval) prefill->next_interval_ckpt=0; else prefill->next_interval_ckpt+=ckpt_interval;
            }
            int target_ckpt=0; bool target_is_sys=false;
            if(prefill->sys_ckpt_pos>0 && (!prefill->next_interval_ckpt || prefill->sys_ckpt_pos<=prefill->next_interval_ckpt)) { target_ckpt=prefill->sys_ckpt_pos; target_is_sys=true; }
            else if(prefill->next_interval_ckpt>0 && prefill->next_interval_ckpt<int(prefill->target.size())) target_ckpt=prefill->next_interval_ckpt;
            int take=std::min(sc.prefill_chunk,int(prefill->target.size())-prefill->pos);
            if(target_ckpt>prefill->pos && prefill->pos+take>target_ckpt) take=target_ckpt-prefill->pos;
            bool will_save_mid_ckpt=target_ckpt>prefill->pos && prefill->pos+take==target_ckpt && target_ckpt<int(prefill->target.size());
            if(will_save_mid_ckpt && engine.has_dflash2() && (prefill->draft_ctx_len!=prefill->pos || cap_budget<take || prefill->draft_valid_from>std::max(0,target_ckpt-kSlidingWindow)) && std::min(take,cap_budget)<std::min(target_ckpt,kSlidingWindow)) {
                will_save_mid_ckpt=false;
                if(target_is_sys) prefill->sys_ckpt_pos=0;
                if(prefill->next_interval_ckpt==target_ckpt) prefill->next_interval_ckpt=target_ckpt>2147483647-ckpt_interval?0:target_ckpt+ckpt_interval;
                take=std::min(sc.prefill_chunk,int(prefill->target.size())-prefill->pos);
            }
            if(take<=0)throw std::logic_error("invalid prefill position");
            if(!capacity(prefill,prefill->pos+take)){ipc.send_error(prefill->cmd.id,"insufficient KV capacity");release(prefill,false);remove(prefill);}
            else {
                std::vector<int32_t> slots(take,prefill->slot),positions(take); for(int i=0;i<take;++i)positions[i]=prefill->pos+i;
                const int df_win_start = std::max(0, int(prefill->target.size()) - kSlidingWindow);
                // Also capture the window leading into the next checkpoint so it can be saved with a contiguous draft tail.
                const int ckpt_win_start = target_ckpt > prefill->pos ? std::max(0, target_ckpt - kSlidingWindow) : int(prefill->target.size());
                const bool need_cap = engine.has_dflash2() && (prefill->pos + take > df_win_start || prefill->pos + take > ckpt_win_start || will_save_mid_ckpt);
                ForwardRequest req;req.token_ids=prefill->target.data()+prefill->pos;req.slots=slots.data();req.positions=positions.data();req.T=take;req.use_sliding_chunk=true;req.chunk_slot=prefill->slot;req.chunk_start_pos=prefill->pos;req.capture_dflash_feats=need_cap;
                const bool is_last_chunk=(prefill->pos+take==int(prefill->target.size()));
                auto start=Clock::now();ForwardResult result;
                if(is_last_chunk)result=engine.forward_sample(req,{sample(prefill,uint64_t(prefill->pos+take))});
                else{req.num_logits=0;engine.forward(req);}
                if(need_cap){int cap_T=std::min({take,kSlidingWindow,cap_budget});int cap_start=prefill->pos+(take-cap_T);engine.dflash2_ingest(prefill->slot,cap_start,cap_T,0);if(prefill->draft_ctx_len!=cap_start) prefill->draft_valid_from=cap_start;prefill->draft_ctx_len=prefill->pos+take;}
                prefill->prefill_s+=seconds(start,Clock::now());
                prefill->committed.insert(prefill->committed.end(),prefill->target.begin()+prefill->pos,prefill->target.begin()+prefill->pos+take);prefill->pos+=take;
                kv.commit_full_blocks(prefill->slot,prefill->committed,prefill->pos);
                if(will_save_mid_ckpt) {
                    kv.save_intermediate_checkpoint(prefill->slot,prefill->committed,target_is_sys);
                    if(target_is_sys) prefill->sys_ckpt_pos=0;
                    if(ckpt_interval>=64 && prefill->next_interval_ckpt>0 && prefill->pos>=prefill->next_interval_ckpt) prefill->next_interval_ckpt=prefill->pos/ckpt_interval < (2147483647/ckpt_interval)-1 ? (prefill->pos/ckpt_interval+1)*ckpt_interval : 0;
                }
                if(prefill->pos==int(prefill->target.size())){
                    if(result.argmax_ids.size()!=1)throw std::runtime_error("invalid prefill result");
                    prefill->draft_ready = engine.has_dflash2();
                    if(!prefill->prefill_reported){kv.save_prefill_checkpoint(prefill->slot,prefill->committed);ipc.send_prefill_done(prefill->cmd.id,int(prefill->cmd.tokens.size()),prefill->cached,prefill->prefill_s>0?double(prefill->cmd.tokens.size()-prefill->cached)/prefill->prefill_s:0);prefill->prefill_reported=true;}
                    emit(prefill,result.argmax_ids[0]);
                }
            }
        }
        DecodePlan dp=plan_decode(true,true,true,true,{},true);
        // DFlash-2 speculative batched draft + verify (lossless greedy & stochastic!)
        if(!dp.df_group.empty()){
            VerifyBatch vb=draft_batch(dp.df_group,dp.step_nd,false,dp.mix_cap);
            ForwardRequest vreq{};
            vreq.token_ids = vb.tokens.data();
            vreq.slots = vb.slots.data();
            vreq.positions = vb.positions.data();
            vreq.T = int(vb.tokens.size());
            vreq.num_logits = vreq.T;
            vreq.use_sliding_chunk = false;
            vreq.capture_dflash_feats = true;
            vreq.return_topk64 = vb.any_stoch;
            set_tree_request(vreq, vb);
            auto t_vf0 = Clock::now();
            ForwardResult vres = engine.forward(vreq);
            auto t_vf1 = Clock::now();
            ph.verify_fwd_s += seconds(t_vf0, t_vf1);
            ++ph.verify_steps;
            ph.verify_rows += uint64_t(vreq.T);
            std::vector<DFlash2IngestItem> no_extra_ingest;
            finish_verify(vb, vres, 0, 0, seconds(vb.t0, t_vf1), no_extra_ingest);
        }
        run_plain(dp.plain_group);
    }
    for(auto& r:active)release(r,false);
    drain_restores();
    ipc.stop();
    return 0;
 } catch(const std::exception& e) { std::cerr<<"serve: "<<e.what()<<'\n'; return 1; }
}
} // namespace nvb
