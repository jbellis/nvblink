#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>
#include <utility>

namespace nvb {
struct KvTransferOps {
 std::function<int()> disk_alloc_block, disk_alloc_tail;
 std::function<void(int)> disk_free_block, disk_free_tail;
 std::function<void(int,void*,std::function<void(void*)>)> disk_write_block_async;
 std::function<bool(const std::vector<std::pair<int,int>>&)> blocks_disk_to_gpu_batch;
 std::function<void(int,void*,void*,std::function<void(void*)>)> disk_write_tail_async;
 std::function<bool(int,int,int,int,int)> tail_disk_to_gpu; // slot, disk slot, partial block, partial tokens, sequence length
 std::function<void*(size_t)> alloc_host;
 std::function<void(void*)> free_host;
 std::function<void(const std::vector<std::pair<int,void*>>&)> blocks_d2h_batch;
 std::function<void(const std::vector<std::pair<int,const void*>>&)> blocks_h2d_batch;
 std::function<void(int,void*)> block_d2h;
 std::function<void(int,const void*)> block_h2d;
 std::function<void(int,int)> block_d2d;
 std::function<void(int,int,int)> block_partial_d2d;
 std::function<void(int,const void*,int)> block_partial_h2d;
 std::function<void(int,void*,int)> tail_d2h; // slot, buffer, sequence length
 std::function<void(int,const void*,int)> tail_h2d;
 std::function<void(int,int)> tail_d2d;
 std::function<void(int)> reset_slot;
 std::function<void(int,const int32_t*,int)> set_block_table;
};
struct KvCacheConfig {
 int tp_size=2, max_batch=24, max_context=131072, block_size=32, num_gpu_blocks=0;
 size_t kv_block_bytes=0, tail_snapshot_bytes=0, max_cpu_blocks=0, max_cpu_tail_slots=0;
 size_t max_disk_blocks=0, max_disk_tail_slots=0;
 uint64_t tool_hold_ms=0;
};
struct KvCacheStats {
 int active_slots=0,idle_cached_slots=0,free_slots=0;
 int gpu_blocks_active=0,gpu_blocks_cached=0,gpu_blocks_free=0,gpu_blocks_total=0;
 size_t cpu_blocks_cached=0,cpu_blocks_max=0,cpu_tails_cached=0,cpu_tails_max=0,block_metadata_entries=0;
 size_t disk_blocks_cached=0,disk_blocks_max=0,disk_tails_cached=0,disk_tails_max=0;
 uint64_t disk_block_restores=0,disk_tail_restores=0,disk_evictions=0;
 uint64_t prefix_hits=0,prefix_misses=0,cpu_block_restores=0,cpu_tail_restores=0,gpu_evictions=0,cpu_evictions=0,total_matched_tokens=0,total_prompt_tokens=0;
};
struct BlockKey {
 uint64_t parent_hash=0;
 std::array<int32_t,32> tokens{};
 bool operator==(const BlockKey&) const = default;
};
struct BlockKeyHash { size_t operator()(const BlockKey&) const noexcept; };
struct AcquireResult { bool ok=false; int slot=-1; int matched_tokens=0; std::vector<int32_t> gpu_blocks; };
struct KvRestoreJob {
 int slot=-1, match_cp=-1, matched_tokens=0, initial_tokens=0;
 int partial_gpu_block=-1, partial_len=0, disk_tail_slot=-1;
 const void *cpu_tail_ptr=nullptr, *cpu_part_ptr=nullptr;
 bool idle_gpu_hit=false;
 std::vector<std::pair<int,const void*>> cpu_blocks;
 std::vector<std::pair<int,int>> disk_blocks;
 std::vector<int> restoring_nodes, all_reserved_blocks, pinned_gpu_nodes;
 size_t prompt_tokens=0;
};
struct BeginAcquireResult {
 bool ok=false, needs_async_restore=false;
 int slot=-1, matched_tokens=0;
 std::vector<int32_t> gpu_blocks;
 KvRestoreJob job;
};
class KvPrefixCacheManager {
public:
 KvPrefixCacheManager(KvCacheConfig config, KvTransferOps ops);
 ~KvPrefixCacheManager();
 KvPrefixCacheManager(const KvPrefixCacheManager&)=delete;
 KvPrefixCacheManager& operator=(const KvPrefixCacheManager&)=delete;
 static void compute_prefix_hashes(const std::vector<int32_t>&,std::vector<uint64_t>&);
 int peek_match_length_hashed(const std::vector<int32_t>&,const std::vector<uint64_t>&) const;
 bool prefix_needs_disk(const std::vector<int32_t>&,const std::vector<uint64_t>&,int match) const;
 bool is_prefix_restoring(const std::vector<int32_t>&,const std::vector<uint64_t>&) const;
 // Complete or cancel every pending job exactly once, after its transfers have drained.
 BeginAcquireResult begin_acquire_slot_for_prompt_hashed(const std::vector<int32_t>&,const std::vector<uint64_t>&,int);
 AcquireResult finish_acquire_slot(KvRestoreJob&,bool blocks_ok,bool tail_ok);
 void cancel_acquire_slot(KvRestoreJob&);
 AcquireResult acquire_slot_for_prompt_hashed(const std::vector<int32_t>&,const std::vector<uint64_t>&,int);
 AcquireResult acquire_slot_for_prompt(const std::vector<int32_t>& prompt_tokens,int initial_alloc_tokens);
 int peek_match_length(const std::vector<int32_t>& prompt_tokens) const;
 bool ensure_slot_capacity(int slot,int required_num_tokens);
 void commit_full_blocks(int slot,const std::vector<int32_t>& tokens,int committed_len);
 bool has_checkpoint_prefix(const std::vector<int32_t>& tokens,int len) const;
 void save_intermediate_checkpoint(int slot,const std::vector<int32_t>& tokens,bool keep_hot);
 AcquireResult upgrade_empty_slot_prefix(int slot,const std::vector<int32_t>& prompt,int initial);
 void save_prefill_checkpoint(int slot,const std::vector<int32_t>& prompt_tokens);
 void release_slot(int slot,const std::vector<int32_t>& full_tokens,int committed_len,bool save_checkpoint);
 bool preempt_slot_to_cpu(int slot,const std::vector<int32_t>& full_tokens,int committed_len);
 uint64_t epoch() const;
 KvCacheStats stats() const;
private:
 struct Impl; std::unique_ptr<Impl> p_;
};
}
