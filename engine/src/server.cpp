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
struct Pinned {
    void* p = nullptr;
    explicit Pinned(size_t n) { if (n) CUDA_CHECK(cudaHostAlloc(&p,n,cudaHostAllocPortable)); }
    ~Pinned() { if (p) cudaFreeHost(p); }
    Pinned(const Pinned&) = delete;
    Pinned& operator=(const Pinned&) = delete;
};
struct Transfers {
    GlimmerEngine& engine;
    int tp;
    bool fp8;
    size_t bb, tb_target, tb_draft, tb;
    std::vector<__half*> stage;
    Transfers(GlimmerEngine& e) : engine(e), tp(e.tp_size()), fp8(e.use_fp8_kv()), bb(e.global_block_bytes_active()), tb_target(fp8 ? e.local_slot_bytes_active() : local_tail_elements(kSlidingWindow,e.worker(0).shard.local_kv_heads)*sizeof(__half)), tb_draft(e.has_dflash2()?draft_tail_elements(kSlidingWindow,e.worker(0).dflash->local_kv_heads())*sizeof(__half):0), tb(tb_target+tb_draft), stage(tp,nullptr) {
        try {
            for (int r=0;r<tp;++r) {
                auto& w=engine.worker(r);
                const size_t rank_bb = fp8 ? global_block_bytes_fp8(w.shard.local_kv_heads) : global_block_bytes(w.shard.local_kv_heads);
                const size_t rank_tb = fp8 ? local_slot_bytes_fp8(w.shard.local_kv_heads) : local_tail_elements(kSlidingWindow,w.shard.local_kv_heads)*sizeof(__half);
                if (rank_bb!=bb || rank_tb!=tb_target || (engine.has_dflash2() && draft_tail_elements(kSlidingWindow,w.dflash->local_kv_heads())*sizeof(__half)!=tb_draft))
                    throw std::runtime_error("unequal KV shards are not supported");
                CUDA_CHECK(cudaSetDevice(w.device_id));
                CUDA_CHECK(cudaMalloc(&stage[r],tb));
            }
        } catch (...) { clear(); throw; }
    }
    ~Transfers() { clear(); }
    void clear() { for(int r=0;r<tp;++r) if(stage[r]) { cudaSetDevice(engine.worker(r).device_id); cudaFree(stage[r]); stage[r]=nullptr; } }
    void sync() { for(int r=0;r<tp;++r) { auto& w=engine.worker(r); CUDA_CHECK(cudaSetDevice(w.device_id)); CUDA_CHECK(cudaStreamSynchronize(w.stream)); } }
    void* block(int r,int b) { return reinterpret_cast<char*>(engine.worker(r).d_global_pool)+size_t(b)*bb; }
    void batch_d2h(const std::vector<std::pair<int,void*>>& jobs) {
        for(int r=0;r<tp;++r) { auto& w=engine.worker(r); CUDA_CHECK(cudaSetDevice(w.device_id)); for(auto [b,p]:jobs) CUDA_CHECK(cudaMemcpyAsync(static_cast<char*>(p)+r*bb,block(r,b),bb,cudaMemcpyDeviceToHost,w.stream)); } sync();
    }
    void batch_h2d(const std::vector<std::pair<int,const void*>>& jobs) {
        for(int r=0;r<tp;++r) { auto& w=engine.worker(r); CUDA_CHECK(cudaSetDevice(w.device_id)); for(auto [b,p]:jobs) CUDA_CHECK(cudaMemcpyAsync(block(r,b),static_cast<const char*>(p)+r*bb,bb,cudaMemcpyHostToDevice,w.stream)); } sync();
    }
    void block_d2h(int b,void* p) { for(int r=0;r<tp;++r) { auto& w=engine.worker(r); CUDA_CHECK(cudaSetDevice(w.device_id)); CUDA_CHECK(cudaMemcpyAsync(static_cast<char*>(p)+r*bb,block(r,b),bb,cudaMemcpyDeviceToHost,w.stream)); } sync(); }
    void block_h2d(int b,const void* p) { for(int r=0;r<tp;++r) { auto& w=engine.worker(r); CUDA_CHECK(cudaSetDevice(w.device_id)); CUDA_CHECK(cudaMemcpyAsync(block(r,b),static_cast<const char*>(p)+r*bb,bb,cudaMemcpyHostToDevice,w.stream)); } sync(); }
    void block_d2d(int d,int s) { for(int r=0;r<tp;++r) { auto& w=engine.worker(r); CUDA_CHECK(cudaSetDevice(w.device_id)); CUDA_CHECK(cudaMemcpyAsync(block(r,d),block(r,s),bb,cudaMemcpyDeviceToDevice,w.stream)); } sync(); }
    void partial(int d,int s,const void* host,int n) {
        if(n<0||n>kGlobalBlockTokens) throw std::invalid_argument("invalid partial block");
        for(int r=0;r<tp;++r) { auto& w=engine.worker(r); CUDA_CHECK(cudaSetDevice(w.device_id));
            const char* src=host?static_cast<const char*>(host)+r*bb:static_cast<const char*>(block(r,s)); char* dst=static_cast<char*>(block(r,d));
            if(fp8) {
                CUDA_CHECK(cudaMemcpyAsync(dst,src,bb,host?cudaMemcpyHostToDevice:cudaMemcpyDeviceToDevice,w.stream));
            } else {
                size_t row=size_t(w.shard.local_kv_heads)*kHeadDim*sizeof(__half), plane=kGlobalBlockTokens*row;
                for(int i=0;i<kNumGlobalLayers*2;++i) CUDA_CHECK(cudaMemcpyAsync(dst+i*plane,src+i*plane,size_t(n)*row,host?cudaMemcpyHostToDevice:cudaMemcpyDeviceToDevice,w.stream));
            }
        } sync();
    }
    void tail_d2h(int slot,void* host,int len) {
        for(int r=0;r<tp;++r) { auto& w=engine.worker(r); CUDA_CHECK(cudaSetDevice(w.device_id));
            if(fp8) {
                CUDA_CHECK(cudaMemcpyAsync(static_cast<char*>(host)+r*tb,reinterpret_cast<const char*>(w.d_local_ring)+size_t(slot)*tb_target,tb_target,cudaMemcpyDeviceToHost,w.stream));
            } else {
                launch_copy_ring_tail_f16(w.d_local_ring,stage[r],slot,len,kNumLocalLayers,kLocalRingStride,kSlidingWindow,w.shard.local_kv_heads,false,w.stream);
                size_t n=local_tail_elements(len,w.shard.local_kv_heads)*sizeof(__half);
                CUDA_CHECK(cudaMemcpyAsync(static_cast<char*>(host)+r*tb,stage[r],n,cudaMemcpyDeviceToHost,w.stream));
            }
            if(tb_draft){int h=w.dflash->local_kv_heads();auto* t=stage[r]+tb_target/sizeof(__half);
                launch_copy_ring_tail_f16(w.dflash->ring_ptr(),t,slot,len,kDraftNumLayers,kLocalRingStride,kSlidingWindow,h,false,w.stream);
                CUDA_CHECK(cudaMemcpyAsync(static_cast<char*>(host)+r*tb+tb_target,t,draft_tail_elements(len,h)*sizeof(__half),cudaMemcpyDeviceToHost,w.stream));}
        } sync();
    }
    void tail_h2d(int slot,const void* host,int len) {
        for(int r=0;r<tp;++r) { auto& w=engine.worker(r); CUDA_CHECK(cudaSetDevice(w.device_id));
            if(fp8) {
                CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<char*>(w.d_local_ring)+size_t(slot)*tb_target,static_cast<const char*>(host)+r*tb,tb_target,cudaMemcpyHostToDevice,w.stream));
            } else {
                size_t n=local_tail_elements(len,w.shard.local_kv_heads)*sizeof(__half);
                CUDA_CHECK(cudaMemcpyAsync(stage[r],static_cast<const char*>(host)+r*tb,n,cudaMemcpyHostToDevice,w.stream));
                launch_copy_ring_tail_f16(w.d_local_ring,stage[r],slot,len,kNumLocalLayers,kLocalRingStride,kSlidingWindow,w.shard.local_kv_heads,true,w.stream);
            }
            if(tb_draft){int h=w.dflash->local_kv_heads();auto* t=stage[r]+tb_target/sizeof(__half);
                CUDA_CHECK(cudaMemcpyAsync(t,static_cast<const char*>(host)+r*tb+tb_target,draft_tail_elements(len,h)*sizeof(__half),cudaMemcpyHostToDevice,w.stream));
                launch_copy_ring_tail_f16(w.dflash->ring_ptr(),t,slot,len,kDraftNumLayers,kLocalRingStride,kSlidingWindow,h,true,w.stream);w.dflash->set_ctx_len(slot,len);}
        } sync();
    }
    void tail_d2d(int d,int s) { if(d==s)return;for(int r=0;r<tp;++r) { auto& w=engine.worker(r); CUDA_CHECK(cudaSetDevice(w.device_id));
        size_t n=tb_target;CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<char*>(w.d_local_ring)+size_t(d)*n,reinterpret_cast<char*>(w.d_local_ring)+size_t(s)*n,n,cudaMemcpyDeviceToDevice,w.stream));
        if(tb_draft){n=draft_slot_bytes(w.dflash->local_kv_heads());auto* ring=reinterpret_cast<char*>(w.dflash->ring_ptr());CUDA_CHECK(cudaMemcpyAsync(ring+size_t(d)*n,ring+size_t(s)*n,n,cudaMemcpyDeviceToDevice,w.stream));}
    } sync(); }

};
struct Request {
    IpcCommand cmd;
    std::vector<int32_t> target, committed;
    int slot=-1, pos=0, cached=0, emitted=0, decode_steps=0;
    int32_t pending=0;
    bool decoding=false, prefill_reported=false;
    bool draft_ready=false;
    int draft_ctx_len=0, draft_valid_from=0;
    int sys_ckpt_pos=0, next_interval_ckpt=0;
    double prefill_s=0, decode_s=0;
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
    opts.target_nvfp4_policy = sc.target_nvfp4_policy;
    opts.attn_static_scales_path = sc.attn_static_scales_path;
    opts.nvfp4_residual_mode = sc.nvfp4_residual_mode;
    opts.verify_nvfp4_policy = sc.verify_nvfp4_policy;
    opts.prefill_nvfp4_policy = sc.prefill_nvfp4_policy;
    opts.draft_nvfp4_policy = sc.draft_nvfp4_policy;
    opts.model_dir=sc.model_dir;
    opts.draft_model_dir=use_dflash ? sc.draft_model_dir : std::string{};
    opts.dflash_n_draft=std::clamp(sc.dflash_n_draft, 1, 15);
    opts.devices=sc.devices; opts.tp_split=sc.tp_split; opts.max_batch=sc.max_batch; opts.max_context=sc.max_context; opts.prefill_chunk=sc.prefill_chunk; opts.gpu_mem_util=sc.gpu_mem_util; opts.gpu_reserve_gb=sc.gpu_reserve_gb; opts.ar_blocks=sc.ar_blocks;
    GlimmerEngine engine; engine.init(opts);
    if(row_budget<=0) row_budget = sc.dflash_max_verify_rows>0 ? sc.dflash_max_verify_rows : (engine.all_sm120() ? 192 : 64);
    Transfers x(engine);
    const size_t total_block=x.bb*x.tp, total_tail=x.tb*x.tp;
    KvCacheConfig cfg; cfg.tp_size=x.tp; cfg.max_batch=engine.max_batch(); cfg.max_context=engine.max_context(); cfg.num_gpu_blocks=engine.num_global_blocks(); cfg.kv_block_bytes=x.bb; cfg.tail_snapshot_bytes=x.tb;
    cfg.max_cpu_blocks=capacity_bytes(sc.cpu_kv_gb)/total_block; cfg.max_cpu_tail_slots=static_cast<size_t>(sc.cpu_tail_slots);
    if(!sc.disk_kv_dir.empty()) { cfg.max_disk_blocks=capacity_bytes(sc.disk_kv_gb)/total_block; cfg.max_disk_tail_slots=static_cast<size_t>(sc.disk_tail_slots); }
    else if(sc.disk_kv_gb>0 || sc.disk_tail_slots>0) throw std::invalid_argument("disk KV directory is required");
    struct PinnedSlabPool {
        struct Bucket {
            size_t slab_bytes = 0;
            std::vector<char*> arenas;
            std::vector<std::pair<char*, char*>> ranges;
            std::vector<void*> free_list;
            void init(size_t bytes, size_t count) {
                slab_bytes = bytes;
                if (!bytes || !count) return;
                free_list.reserve(count);
                constexpr size_t kChunk = 16;
                for (size_t done = 0; done < count; ) {
                    const size_t n = std::min(kChunk, count - done);
                    void* raw = nullptr;
                    if (cudaHostAlloc(&raw, bytes * n, cudaHostAllocPortable) != cudaSuccess || !raw) break;
                    char* base = static_cast<char*>(raw);
                    arenas.push_back(base);
                    ranges.emplace_back(base, base + bytes * n);
                    for (size_t i = n; i > 0; --i) free_list.push_back(base + (i - 1) * bytes);
                    done += n;
                }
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
        std::mutex mu;
        double alloc_s = 0.0, free_s = 0.0;
        void init(size_t tb, size_t n_tails, size_t bb, size_t n_blocks) {
            tails.init(tb, n_tails);
            blocks.init(bb, n_blocks);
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
    host_pool.init(total_tail, cfg.max_cpu_tail_slots ? cfg.max_cpu_tail_slots + 4 : 0,
                   total_block, cfg.max_cpu_tail_slots ? cfg.max_cpu_tail_slots + 32 : 0);
    std::unique_ptr<DiskKvStore> disk;
    if(cfg.max_disk_blocks || cfg.max_disk_tail_slots) disk=std::make_unique<DiskKvStore>(sc.disk_kv_dir,total_block,cfg.max_disk_blocks,total_tail,cfg.max_disk_tail_slots);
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
    op.set_block_table=[&](int slot,const int32_t* blocks,int n){std::vector<int32_t> v; if(n) v.assign(blocks,blocks+n); for(int r=0;r<x.tp;++r) engine.worker(r).sync_block_table_slot(slot,v); x.sync();};
    if(disk) {
        op.disk_alloc_block=[&]{return disk->alloc_block_slot();}; op.disk_free_block=[&](int i){disk->free_block_slot(i);};
        op.disk_alloc_tail=[&]{return disk->alloc_tail_slot();}; op.disk_free_tail=[&](int i){disk->free_tail_slot(i);};
        op.disk_write_block_async=[&](int i,void* p,auto release){disk->write_block_async(i,p,std::move(release));};
        op.disk_write_tail_async=[&](int i,void* p,void* part,auto release){disk->write_tail_async(i,p,part,std::move(release));};
        op.blocks_disk_to_gpu_batch=[&](const std::vector<std::pair<int,int>>& jobs){ std::vector<std::unique_ptr<Pinned>> bufs; std::vector<std::pair<int,void*>> reads; for(auto [gpu,id]:jobs){(void)gpu; bufs.push_back(std::make_unique<Pinned>(total_block)); reads.emplace_back(id,bufs.back()->p);} if(!disk->read_blocks_batch(reads))return false; for(size_t i=0;i<jobs.size();++i)x.block_h2d(jobs[i].first,bufs[i]->p); return true; };
        op.tail_disk_to_gpu=[&](int slot,int id,int partial,int n,int len){Pinned tail(total_tail),part(partial>=0?total_block:0); if(!disk->read_tail(id,tail.p,part.p))return false; if(partial>=0)x.partial(partial,0,part.p,n); x.tail_h2d(slot,tail.p,len); return true;};
    }
    KvPrefixCacheManager kv(cfg,std::move(op));
    ServerIpc ipc; IpcReadyInfo ready; ready.model=sc.model_dir; ready.max_batch=cfg.max_batch; ready.max_context=cfg.max_context; ready.gpu_kv_blocks=cfg.num_gpu_blocks; ready.gpu_kv_tokens=int64_t(cfg.num_gpu_blocks)*kGlobalBlockTokens; ready.cpu_kv_blocks=cfg.max_cpu_blocks; ipc.start(sc.socket_path,ready);
    Signals signals;
    std::deque<Req> waiting,preempted; std::vector<Req> active;
    uint64_t generated=0, verify_steps_total=0, verify_tokens_total=0, verify_accepted_draft_tokens=0;
    // The historical mean counts the full advance even when a stop truncates emission.
    uint64_t verify_advance_total = 0;
    auto done=[&](const Req& r,const char* reason){ph.last_work=Clock::now();ipc.send_done(r->cmd.id,reason,int(r->cmd.tokens.size()),r->cached,r->emitted,r->decode_s>0?r->decode_steps/r->decode_s:0);};
    auto release=[&](const Req& r,bool save){if(r->slot>=0){kv.release_slot(r->slot,r->committed,int(r->committed.size()),save);r->slot=-1;}};
    auto remove=[&](const Req& r){active.erase(std::remove(active.begin(),active.end(),r),active.end());};
    bool shutdown=false;
    auto handle=[&](bool idle){ std::vector<IpcCommand> cmds; if(idle){auto ti=Clock::now();ipc.wait_for_commands(cmds,50);ph.idle_s+=seconds(ti,Clock::now());}else ipc.drain_commands(cmds);
        for(auto& c:cmds){
            if(c.type==IpcCommandType::Shutdown){shutdown=true;break;}
            if(c.type==IpcCommandType::ClientDisconnected){for(auto& r:active)release(r,false);active.clear();waiting.clear();preempted.clear();continue;}
            if(c.type==IpcCommandType::Cancel){for(auto* q:{&waiting,&preempted})for(auto it=q->begin();it!=q->end();)if((*it)->cmd.id==c.id){done(*it,"cancelled");it=q->erase(it);}else ++it; for(size_t i=0;i<active.size();)if(active[i]->cmd.id==c.id){auto r=active[i];release(r,false);done(r,"cancelled");active.erase(active.begin()+i);}else ++i;continue;}
            if(c.type==IpcCommandType::Stats){auto s=kv.stats();IpcStatsPayload p;for(auto& r:active)(r->decoding?p.active_decode:p.active_prefill)++;p.waiting=int(waiting.size()+preempted.size());p.gpu_blocks_active=s.gpu_blocks_active;p.gpu_blocks_cached=s.gpu_blocks_cached;p.gpu_blocks_free=s.gpu_blocks_free;p.gpu_blocks_total=s.gpu_blocks_total;p.cpu_blocks_cached=s.cpu_blocks_cached;p.cpu_blocks_max=s.cpu_blocks_max;p.cpu_tails_cached=s.cpu_tails_cached;p.cpu_tails_max=s.cpu_tails_max;p.disk_blocks_cached=s.disk_blocks_cached;p.disk_blocks_max=s.disk_blocks_max;p.disk_tails_cached=s.disk_tails_cached;p.disk_tails_max=s.disk_tails_max;p.disk_block_restores=s.disk_block_restores;p.disk_tail_restores=s.disk_tail_restores;p.disk_evictions=s.disk_evictions;p.prefix_hits=s.prefix_hits;p.prefix_misses=s.prefix_misses;p.cpu_block_restores=s.cpu_block_restores;p.cpu_tail_restores=s.cpu_tail_restores;p.cached_tokens_total=s.total_matched_tokens;p.prompt_tokens_total=s.total_prompt_tokens;p.gen_tokens_total=generated;p.mean_accept_len=verify_steps_total?double(verify_advance_total)/double(verify_steps_total):1.0;p.prefill_fwd_s=ph.prefill_fwd_s;p.prefill_ingest_s=ph.prefill_ingest_s;p.prefill_fwd_tokens=ph.prefill_fwd_tokens;p.prefill_fwd_calls=ph.prefill_fwd_calls;p.draft_s=ph.draft_s;p.verify_fwd_s=ph.verify_fwd_s;p.verify_post_s=ph.verify_post_s;p.verify_steps=ph.verify_steps;p.verify_rows=ph.verify_rows;p.plain_dec_s=ph.plain_dec_s;p.plain_dec_steps=ph.plain_dec_steps;{auto [as,fs]=host_pool.timings();p.tail_alloc_s=as;p.tail_free_s=fs;}p.tail_d2h_s=ph.tail_d2h_s;p.tail_h2d_s=ph.tail_h2d_s;p.tail_d2h_calls=ph.tail_d2h_calls;p.tail_h2d_calls=ph.tail_h2d_calls;for(int r=0;r<engine.tp_size();++r){p.cublas_tune_s+=engine.worker(r).cublas.nvfp4_tune_s;p.cublas_tune_calls+=engine.worker(r).cublas.nvfp4_tune_calls;if(engine.worker(r).dflash){p.cublas_tune_s+=engine.worker(r).dflash->tune_s();p.cublas_tune_calls+=engine.worker(r).dflash->tune_calls();}}p.idle_s=ph.idle_s;p.active_span_s=ph.has_work?seconds(ph.first_work,ph.last_work):0.0;
                p.verify_steps_total = verify_steps_total;
                p.verify_tokens_total = verify_tokens_total;
                p.verify_accepted_draft_tokens = verify_accepted_draft_tokens;
                p.target_nvfp4_policy = nvfp4_policy_name(engine.worker(0).target_nvfp4_policy);
                p.nvfp4_residual_mode = nvfp4_residual_mode_name(engine.worker(0).nvfp4_residual_mode);
                p.verify_nvfp4_policy = nvfp4_policy_name(engine.worker(0).verify_nvfp4_policy);
                p.prefill_nvfp4_policy = nvfp4_policy_name(engine.worker(0).prefill_nvfp4_policy);
                p.draft_nvfp4_policy = nvfp4_policy_name(engine.worker(0).draft_nvfp4_policy);
                int previous;
                CUDA_CHECK(cudaGetDevice(&previous));
                for (int device : opts.devices) {
                    CUDA_CHECK(cudaSetDevice(device));
                    size_t free_bytes, total_bytes;
                    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
                    p.vram_used_bytes += total_bytes - free_bytes;
                    p.vram_total_bytes += total_bytes;
                }
                CUDA_CHECK(cudaSetDevice(previous));
                ipc.send_stats(p);
                continue;
            }
            if(c.type!=IpcCommandType::Submit)continue;
            bool duplicate=std::any_of(active.begin(),active.end(),[&](auto& r){return r->cmd.id==c.id;})||std::any_of(waiting.begin(),waiting.end(),[&](auto& r){return r->cmd.id==c.id;})||std::any_of(preempted.begin(),preempted.end(),[&](auto& r){return r->cmd.id==c.id;});
            if(!c.parse_error.empty() || duplicate || c.tokens.empty() || c.tokens.size()>=size_t(cfg.max_context) || c.max_tokens<1 || !std::isfinite(c.temperature) || c.temperature<0 || !std::isfinite(c.top_p) || c.top_p<=0 || c.top_p>1 || std::any_of(c.tokens.begin(),c.tokens.end(),[&](int t){return t<0||t>=engine.config().vocab_size;})){ipc.send_error(c.id,c.parse_error.empty()?"invalid request parameters":c.parse_error);continue;}
            auto r=std::make_shared<Request>();r->cmd=std::move(c);r->target=r->cmd.tokens;if(!ph.has_work){ph.has_work=true;ph.first_work=ph.last_work=Clock::now();}waiting.push_back(r);
        }
    };
    auto capacity=[&](const Req& r,int need){while(!kv.ensure_slot_capacity(r->slot,need)){Req victim;for(auto& v:active)if(v!=r&&(!victim || (victim->decoding&&!v->decoding) || (v->decoding==victim->decoding && v->cmd.id>victim->cmd.id)))victim=v;if(!victim)return false;kv.preempt_slot_to_cpu(victim->slot,victim->committed,int(victim->committed.size()));victim->slot=-1;remove(victim);if(victim->decoding){victim->target=victim->committed;victim->target.push_back(victim->pending);victim->decoding=false;}victim->pos=0;victim->draft_ctx_len=0;victim->draft_valid_from=0;victim->draft_ready=false;victim->committed.clear();preempted.push_back(victim);}return true;};
    auto sample=[&](const Req& r,uint64_t pos){return ServeSampleParams{r->cmd.temperature,r->cmd.top_p,r->cmd.top_k,r->cmd.seed,pos};};
    auto emit=[&](const Req& r,int32_t token){ipc.send_tokens(r->cmd.id,{token});++r->emitted;++generated;bool stop=std::find(r->cmd.stop_token_ids.begin(),r->cmd.stop_token_ids.end(),token)!=r->cmd.stop_token_ids.end();if(stop||r->emitted>=r->cmd.max_tokens || int(r->committed.size())>=cfg.max_context){release(r,true);done(r,stop?"stop":"length");remove(r);return;}r->pending=token;r->decoding=true;};
    const int watermark=std::max(1,int(int64_t(cfg.num_gpu_blocks)*92/100));
    int head_skips=0;
    while(!shutdown && !stop_requested) {
        handle(active.empty() && waiting.empty() && preempted.empty());
        if(shutdown||stop_requested)break;
        int projected=0; for(auto& r:active)projected+=(int(r->decoding?r->committed.size()+1:r->target.size())+31)/32;
        while(active.size()<size_t(cfg.max_batch) && (!preempted.empty()||!waiting.empty())) {
            auto& q=preempted.empty()?waiting:preempted;
            size_t pick=q.size(); int best=-1;
            for(size_t i=0;i<q.size() && i<96;++i) {
                int blocks=(int(q[i]->target.size())+31)/32;
                if(!active.empty() && projected+blocks>watermark)continue;
                int match=kv.peek_match_length(q[i]->target);
                if(pick==q.size() || match>best){pick=i;best=match;}
            }
            if(head_skips>=16 && pick!=0) {
                int first_blocks=(int(q.front()->target.size())+31)/32;
                if(!active.empty() && projected+first_blocks>watermark) break;
                pick=0;
            }
            if(pick==q.size())break;
            if(pick==0) head_skips=0; else ++head_skips;
            Req r=q[pick]; int initial=std::min(int(r->target.size()),sc.prefill_chunk);
            auto acquired=kv.acquire_slot_for_prompt(r->target,initial);
            if(!acquired.ok){if(active.empty()){ipc.send_error(r->cmd.id,"insufficient KV capacity");q.erase(q.begin()+pick);continue;}break;}
            q.erase(q.begin()+pick);r->slot=acquired.slot;r->pos=acquired.matched_tokens;
            r->sys_ckpt_pos=sys_disabled?0:find_system_checkpoint_pos(r->target);
            if(r->sys_ckpt_pos<=r->pos) r->sys_ckpt_pos=0;
            r->next_interval_ckpt=ckpt_interval>=64 && r->pos/ckpt_interval < (2147483647/ckpt_interval)-1 ? (r->pos/ckpt_interval+1)*ckpt_interval : 0;
            if(engine.has_dflash2() && r->pos>0){engine.dflash2_set_ctx_len(r->slot,r->pos);r->draft_ctx_len=r->pos;r->draft_valid_from=std::max(0,r->pos-kSlidingWindow);}
            if(!r->prefill_reported)r->cached=acquired.matched_tokens;
            r->committed.assign(r->target.begin(),r->target.begin()+r->pos);
            active.push_back(r);projected+=(int(r->target.size())+31)/32;
        }
        Req prefill; for(auto& r:active)if(!r->decoding){prefill=r;break;}
        if(prefill && !packed_disabled) {
            std::vector<Req> pre_cands;
            for (const auto& r : active) if (!r->decoding) pre_cands.push_back(r);
            for (size_t i = 0; i < pre_cands.size() && i < kMaxChunkSegs; ++i) {
                const auto& r = pre_cands[i];
                if (r->pos != 0 || r->prefill_reported) continue;
                auto up=kv.upgrade_empty_slot_prefix(r->slot,r->target,std::min(int(r->target.size()),sc.prefill_chunk));
                if (up.ok && up.matched_tokens > 0) {
                    r->slot=up.slot; r->pos=up.matched_tokens;
                    if(engine.has_dflash2()) { engine.dflash2_set_ctx_len(r->slot,r->pos); r->draft_ctx_len=r->pos; r->draft_valid_from=std::max(0,r->pos-kSlidingWindow); }
                    r->cached=r->pos; r->committed.assign(r->target.begin(),r->target.begin()+r->pos);
                    if(r->sys_ckpt_pos<=r->pos) r->sys_ckpt_pos=0;
                    if(ckpt_interval>=64) r->next_interval_ckpt=r->pos/ckpt_interval < (2147483647/ckpt_interval)-1 ? (r->pos/ckpt_interval+1)*ckpt_interval : 0;
                } else if(up.ok) r->slot=up.slot;
            }
            Req head=pre_cands.front();
            if(head->sys_ckpt_pos>0 && (head->sys_ckpt_pos<=head->pos || head->sys_ckpt_pos>=int(head->target.size()) || kv.has_checkpoint_prefix(head->target,head->sys_ckpt_pos))) head->sys_ckpt_pos=0;
            const int head_rem = int(head->target.size()) - head->pos;
            const bool head_needs_cap = engine.has_dflash2() && (head->pos + std::min(sc.prefill_chunk, head_rem) > std::max(0, int(head->target.size()) - kSlidingWindow));
            std::vector<Req> ordered;
            if (!head->sys_ckpt_pos && !head_needs_cap) {
                int warm_tokens=0;
                for (const auto& r:pre_cands) {
                    int tail=int(r->target.size())-r->pos;
                    if (r!=head && r->pos>0 && tail>0 && tail<=sc.prefill_chunk/2 && warm_tokens+tail<=sc.prefill_chunk/2) {
                        ordered.push_back(r); warm_tokens+=tail;
                    }
                }
            }
            ordered.push_back(head);
            for (const auto& r:pre_cands) if (std::find(ordered.begin(),ordered.end(),r)==ordered.end()) ordered.push_back(r);
            struct Pick { Req r; int take; bool save; bool sys; int ckpt; bool cap; int cap_T; };
            std::vector<Pick> picked;
            int budget=sc.prefill_chunk, cap_used=0;
            const int cap_budget=engine.has_dflash2()?engine.worker(0).max_capture_T:0;
            for (const auto& r:ordered) {
                if (budget<=0 || picked.size()==kMaxChunkSegs) break;
                if (r->slot<0 || r->decoding) continue;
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
                if(save && engine.has_dflash2() && (r->draft_ctx_len!=r->pos || engine.worker(0).max_capture_T<take || r->draft_valid_from>std::max(0,ckpt-kSlidingWindow)) && std::min(take,engine.worker(0).max_capture_T)<std::min(ckpt,kSlidingWindow)) {
                    save=false;
                    if(sys) r->sys_ckpt_pos=0;
                    if(r->next_interval_ckpt==ckpt) r->next_interval_ckpt=ckpt>2147483647-ckpt_interval?0:ckpt+ckpt_interval;
                    take=std::min(budget,int(r->target.size())-r->pos);
                }
                if(take<=0) throw std::logic_error("invalid prefill position");
                bool cap=engine.has_dflash2() && (r->pos+take>std::max(0,int(r->target.size())-kSlidingWindow) || save);
                int cap_T=cap?std::min(take,cap_budget):0;
                if(cap_used+cap_T>cap_budget) continue;
                bool ok=capacity(r,r->pos+take);
                for (auto it=picked.begin();it!=picked.end();) {
                    if(it->r->slot<0 || it->r->decoding) {budget+=it->take;cap_used-=it->cap_T;it=picked.erase(it);} else ++it;
                }
                if(!ok) {ipc.send_error(r->cmd.id,"insufficient KV capacity");release(r,false);remove(r);continue;}
                if(r->slot<0 || r->decoding) continue;
                picked.push_back({r,take,save,sys,ckpt,cap,cap_T}); budget-=take; cap_used+=cap_T;
            }
            if (!picked.empty()) {
                std::vector<int32_t> tokens,slots,positions,logit_indices,capture_indices;
                std::vector<ForwardRequest::PrefillChunkSpec> chunks;
                std::vector<ServeSampleParams> params;
                std::vector<DFlash2IngestItem> ingest_items;
                for (const auto& p:picked) {
                    const auto& r=p.r; int row0=int(tokens.size());
                    chunks.push_back({row0,p.take,r->slot,r->pos});
                    for(int i=0;i<p.take;++i) {tokens.push_back(r->target[r->pos+i]);slots.push_back(r->slot);positions.push_back(r->pos+i);}
                    if(r->pos+p.take==int(r->target.size())) {logit_indices.push_back(row0+p.take-1);params.push_back(sample(r,uint64_t(r->pos+p.take)));}
                    if(p.cap) {
                        int offset=int(capture_indices.size());
                        for(int i=p.take-p.cap_T;i<p.take;++i)capture_indices.push_back(row0+i);
                        ingest_items.push_back({r->slot,r->pos+p.take-p.cap_T,p.cap_T,offset});
                    }
                }
                ForwardRequest req; req.phase = ForwardPhase::Prefill; req.token_ids=tokens.data();req.slots=slots.data();req.positions=positions.data();req.T=int(tokens.size());
                req.chunks=chunks.data();req.num_chunks=int(chunks.size());req.logit_indices=logit_indices.data();req.num_logits=int(logit_indices.size());
                req.capture_dflash_feats=!capture_indices.empty();req.capture_indices=capture_indices.data();req.num_capture_rows=int(capture_indices.size());
                auto start=Clock::now();ForwardResult result;
                if(!params.empty()) result=engine.forward_sample(req,params); else engine.forward(req);
                auto t_mid=Clock::now();
                if(!ingest_items.empty()) engine.dflash2_ingest_batch(ingest_items);
                auto t_end=Clock::now();
                ph.prefill_fwd_s+=seconds(start,t_mid); ph.prefill_ingest_s+=seconds(t_mid,t_end);
                ph.prefill_fwd_tokens+=uint64_t(req.T); ++ph.prefill_fwd_calls;
                double elapsed=seconds(start,t_end);int logit_slot=0;
                if(result.argmax_ids.size()!=params.size()) throw std::runtime_error("invalid packed prefill result");
                for (const auto& p:picked) {
                    const auto& r=p.r;
                    if(p.cap) {int cap_start=r->pos+p.take-p.cap_T;if(r->draft_ctx_len!=cap_start)r->draft_valid_from=cap_start;r->draft_ctx_len=r->pos+p.take;}
                    r->prefill_s+=elapsed*double(p.take)/double(req.T);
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
                        emit(r,result.argmax_ids[logit_slot++]);
                    }
                }
            }
        }
        if(prefill && packed_disabled) {
            if(prefill->pos==0 && !prefill->prefill_reported) {
                auto up=kv.upgrade_empty_slot_prefix(prefill->slot,prefill->target,std::min(int(prefill->target.size()),sc.prefill_chunk));
                if(up.ok && up.matched_tokens>0) {
                    prefill->slot=up.slot; prefill->pos=up.matched_tokens;
                    if(engine.has_dflash2()) { engine.dflash2_set_ctx_len(prefill->slot,prefill->pos); prefill->draft_ctx_len=prefill->pos; prefill->draft_valid_from=std::max(0,prefill->pos-kSlidingWindow); }
                    prefill->cached=prefill->pos; prefill->committed.assign(prefill->target.begin(),prefill->target.begin()+prefill->pos);
                    if(prefill->sys_ckpt_pos<=prefill->pos) prefill->sys_ckpt_pos=0;
                    if(ckpt_interval>=64) prefill->next_interval_ckpt=prefill->pos/ckpt_interval < (2147483647/ckpt_interval)-1 ? (prefill->pos/ckpt_interval+1)*ckpt_interval : 0;
                } else if(up.ok) prefill->slot=up.slot;
            }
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
            if(will_save_mid_ckpt && engine.has_dflash2() && (prefill->draft_ctx_len!=prefill->pos || engine.worker(0).max_capture_T<take || prefill->draft_valid_from>std::max(0,target_ckpt-kSlidingWindow)) && std::min(take,engine.worker(0).max_capture_T)<std::min(target_ckpt,kSlidingWindow)) {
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
                const bool need_cap = engine.has_dflash2() && (prefill->pos + take > df_win_start || will_save_mid_ckpt);
                ForwardRequest req; req.phase = ForwardPhase::Prefill;req.token_ids=prefill->target.data()+prefill->pos;req.slots=slots.data();req.positions=positions.data();req.T=take;req.use_sliding_chunk=true;req.chunk_slot=prefill->slot;req.chunk_start_pos=prefill->pos;req.capture_dflash_feats=need_cap;
                const bool is_last_chunk=(prefill->pos+take==int(prefill->target.size()));
                auto start=Clock::now();ForwardResult result;
                if(is_last_chunk)result=engine.forward_sample(req,{sample(prefill,uint64_t(prefill->pos+take))});
                else{req.num_logits=0;engine.forward(req);}
                if(need_cap){int cap_T=std::min(take,engine.worker(0).max_capture_T);int cap_start=prefill->pos+(take-cap_T);engine.dflash2_ingest(prefill->slot,cap_start,cap_T,0);if(prefill->draft_ctx_len!=cap_start) prefill->draft_valid_from=cap_start;prefill->draft_ctx_len=prefill->pos+take;}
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
        std::vector<Req> candidates;for(auto& r:active)if(r->decoding)candidates.push_back(r);
        std::vector<Req> df_group, plain_group;
        const int max_nd = engine.has_dflash2() ? std::min(engine.dflash_n_draft(), 15) : 0;
        std::vector<Req> df_eligible, plain_only;
        for(auto& r:candidates){
            if(r->slot<0) continue;
            if(int(r->committed.size())>=cfg.max_context){release(r,true);done(r,"length");remove(r);continue;}
            const bool can_df = engine.has_dflash2() && r->draft_ready &&
                          (r->cmd.temperature <= 0.0f || (r->cmd.top_k > 0 && r->cmd.top_k <= 64)) &&
                          (r->cmd.max_tokens - r->emitted >= 2) &&
                          (cfg.max_context - int(r->committed.size()) >= 5);
            if(can_df) df_eligible.push_back(r);
            else plain_only.push_back(r);
        }
        // Uniform quantized draft width {16,8,4} chosen against the shared verify-row budget.
        int step_nd = 1;
        std::vector<Req> df_selected;
        if(!df_eligible.empty()){
            const int N = int(df_eligible.size());
            int width = std::min(4, max_nd + 1);
            for(const int cand : {16, 8, 4}){
                if(cand <= max_nd + 1 && N * cand <= row_budget){ width = cand; break; }
            }
            step_nd = std::max(1, width - 1);
            const int max_in_step = std::max(1, row_budget / width);
            const int take = std::min(N, max_in_step);
            const size_t start = df_rr_cursor % size_t(N);
            for(int i=0;i<N;++i){
                Req& r = df_eligible[(start + size_t(i)) % size_t(N)];
                if(i < take) df_selected.push_back(r);
                else if(plain_overflow) plain_only.push_back(r);
            }
            if(N > max_in_step) df_rr_cursor = (start + size_t(max_in_step)) % size_t(N);
        }
        auto reserve=[&](const Req& r,int need_toks)->bool{
            if(r->slot<0 || !r->decoding) return true; // preempted by an earlier reservation
            if(!capacity(r, need_toks)){ipc.send_error(r->cmd.id,"insufficient KV capacity");release(r,false);remove(r);return false;}
            return true;
        };
        for(auto& r:df_selected) reserve(r, int(r->committed.size()) + step_nd + 2);
        for(auto& r:plain_only) reserve(r, int(r->committed.size()) + 1);
        for(auto& r:df_selected) if(r->slot>=0 && r->decoding) df_group.push_back(r);
        for(auto& r:plain_only) if(r->slot>=0 && r->decoding) plain_group.push_back(r);
        // Capacity allocation for a later request can preempt an earlier candidate.
        df_group.erase(std::remove_if(df_group.begin(),df_group.end(),[](const Req& r){return r->slot<0 || !r->decoding;}),df_group.end());
        plain_group.erase(std::remove_if(plain_group.begin(),plain_group.end(),[](const Req& r){return r->slot<0 || !r->decoding;}),plain_group.end());
        // DFlash-2 speculative batched draft + verify (lossless greedy & stochastic!)
        if(!df_group.empty()){
            std::vector<DFlash2DraftRequest> dreqs;
            dreqs.reserve(df_group.size());
            const bool any_stoch = std::any_of(df_group.begin(), df_group.end(), [](const Req& r) {
                return r->cmd.temperature > 0.0f;
            });
            const bool use_ze_tree = any_stoch && !ze_disabled;
            for(auto& r:df_group){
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
                dr.use_tree = use_ze_tree && r->cmd.temperature > 0.0f;
                dreqs.push_back(dr);
            }
            auto t0 = Clock::now();
            auto drafts = engine.dflash2_draft(dreqs);
            auto t_dr = Clock::now();
            ph.draft_s += seconds(t0, t_dr);
            std::vector<int32_t> blk_tokens, blk_slots, blk_positions;
            std::vector<int32_t> tree_prefix_len, tree_group_base, tree_group_len;
            std::vector<uint16_t> tree_mask;
            std::vector<int> row_offsets;
            for(size_t b=0;b<df_group.size();++b){
                row_offsets.push_back(int(blk_tokens.size()));
                int p0 = dreqs[b].start_pos;
                if (use_ze_tree) {
                    const int off = row_offsets.back();
                    const int nodes = drafts[b].is_tree ? drafts[b].num_nodes : 1 + drafts[b].n_draft;
                    for (int n = 0; n < nodes; ++n) {
                        blk_tokens.push_back(drafts[b].is_tree ? drafts[b].node_tokens[n]
                                                               : (n == 0 ? dreqs[b].anchor_id : drafts[b].draft_ids[n - 1]));
                        blk_slots.push_back(dreqs[b].slot);
                        const int depth = drafts[b].is_tree ? drafts[b].node_depth[n] : n;
                        blk_positions.push_back(p0 + depth);
                        tree_prefix_len.push_back(p0);
                        tree_group_base.push_back(off);
                        tree_group_len.push_back(nodes);
                        tree_mask.push_back(drafts[b].is_tree ? drafts[b].node_mask[n]
                                                              : uint16_t((1u << (n + 1)) - 1));
                    }
                } else {
                    blk_tokens.push_back(dreqs[b].anchor_id);
                    blk_slots.push_back(dreqs[b].slot);
                    blk_positions.push_back(p0);
                    for(int j=0;j<drafts[b].n_draft;++j){
                        blk_tokens.push_back(drafts[b].draft_ids[j]);
                        blk_slots.push_back(dreqs[b].slot);
                        blk_positions.push_back(p0 + j + 1);
                    }
                }
            }
            ForwardRequest vreq{};
            vreq.phase = ForwardPhase::Verify;
            vreq.token_ids = blk_tokens.data();
            vreq.slots = blk_slots.data();
            vreq.positions = blk_positions.data();
            vreq.T = int(blk_tokens.size());
            vreq.num_logits = vreq.T;
            vreq.use_sliding_chunk = false;
            vreq.capture_dflash_feats = true;
            vreq.return_topk64 = any_stoch;
            if (use_ze_tree) {
                vreq.is_tree = true;
                vreq.tree_prefix_len = tree_prefix_len.data();
                vreq.tree_group_base = tree_group_base.data();
                vreq.tree_group_len = tree_group_len.data();
                vreq.tree_mask = tree_mask.data();
            }
            auto t_vf0 = Clock::now();
            ForwardResult vres = engine.forward(vreq);
            auto t_vf1 = Clock::now();
            ph.verify_fwd_s += seconds(t_vf0, t_vf1);
            ++ph.verify_steps;
            ph.verify_rows += uint64_t(vreq.T);
            double elapsed = seconds(t0, t_vf1);

            if (!use_ze_tree) {
            std::vector<DFlash2IngestItem> ingest_items;
            std::vector<std::pair<Req,const char*>> finished_reqs;
            for(size_t b=0;b<df_group.size();++b){
                auto& r = df_group[b];
                const auto& dr = drafts[b];
                const int nd = dr.n_draft;
                const int off = row_offsets[b];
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
                verify_advance_total += uint64_t(advance);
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
                verify_tokens_total += batch_emit.size();
                verify_accepted_draft_tokens += uint64_t(committed_draft);
                kv.commit_full_blocks(r->slot, r->committed, int(r->committed.size()));
                if(!batch_emit.empty()) ipc.send_tokens(r->cmd.id, batch_emit);
                ingest_items.push_back({r->slot,p0,1+committed_draft,off});
                r->draft_ctx_len=p0+1+committed_draft;
                if(finished) finished_reqs.emplace_back(r,finish_reason);
                else { r->pending=replacement; r->decoding=true; }
            }
            if(!ingest_items.empty())engine.dflash2_ingest_batch(ingest_items);
            for(auto& f:finished_reqs){release(f.first,true);done(f.first,f.second);remove(f.first);}
            } else {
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
                            const float* row_v = vres.topk64_vals.data() + size_t(off + u) * 64;
                            const int32_t* row_i = vres.topk64_ids.data() + size_t(off + u) * 64;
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
                        while (accepted < nd && vres.argmax_ids[off + accepted] == dr.draft_ids[accepted]) ++accepted;
                        replacement = vres.argmax_ids[off + accepted];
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
                    verify_tokens_total += batch_emit.size();
                    ++verify_steps_total;
                    verify_accepted_draft_tokens += uint64_t(path.size() - 1);
                    verify_advance_total += uint64_t(advance);
                    r->decode_s += elapsed;
                    r->decode_steps += advance;
                    for (size_t j = 0; j < path.size(); ++j) {
                        tree_commits.push_back({off + path[j], r->slot, p0 + int(j)});
                        ingest_items.push_back({r->slot, p0 + int(j), 1, off + path[j]});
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
                if (!ingest_items.empty()) engine.dflash2_ingest_batch(ingest_items);
                ph.verify_post_s += seconds(t_vp0, Clock::now());
                for (auto& f : finished_reqs) {
                    release(f.first, true);
                    done(f.first, f.second);
                    remove(f.first);
                }
            }
        }
        // Plain batched decode for remaining requests
        std::vector<Req> decoding;std::vector<int32_t> tokens,slots,positions;std::vector<ServeSampleParams> params;
        for(auto& r:plain_group)if(r->slot>=0 && r->decoding){decoding.push_back(r);tokens.push_back(r->pending);slots.push_back(r->slot);positions.push_back(int(r->committed.size()));params.push_back(sample(r,uint64_t(r->committed.size()+1)));}
        if(!decoding.empty()){
            ForwardRequest req; req.phase = ForwardPhase::Verify; req.token_ids=tokens.data();req.slots=slots.data();req.positions=positions.data();req.T=int(tokens.size());req.num_logits=req.T;req.capture_dflash_feats=engine.has_dflash2();
            auto start=Clock::now();auto result=engine.forward_sample(req,params);double elapsed=seconds(start,Clock::now());
            ph.plain_dec_s+=elapsed; ++ph.plain_dec_steps;
            if(result.argmax_ids.size()!=decoding.size())throw std::runtime_error("invalid decode result");
            if(engine.has_dflash2()){std::vector<DFlash2IngestItem> items;for(size_t i=0;i<decoding.size();++i){items.push_back({decoding[i]->slot,positions[i],1,int(i)});decoding[i]->draft_ctx_len=positions[i]+1;}engine.dflash2_ingest_batch(items);}
            for(size_t i=0;i<decoding.size();++i){auto& r=decoding[i];r->decode_s+=elapsed;++r->decode_steps;r->committed.push_back(r->pending);kv.commit_full_blocks(r->slot,r->committed,int(r->committed.size()));emit(r,result.argmax_ids[i]);}
        }
    }
    for(auto& r:active)release(r,false);
    ipc.stop();
    return 0;
 } catch(const std::exception& e) { std::cerr<<"serve: "<<e.what()<<'\n'; return 1; }
}
} // namespace nvb
