#pragma once
#include <cstddef>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace nvb {
struct DiskReadHandle {
 virtual ~DiskReadHandle() = default;
 virtual bool is_done() const = 0;
 virtual bool ok() const = 0;
 virtual bool wait() = 0;
};
// Fixed-size, private scratch slabs. Slots must not be reused until freed.
class DiskKvStore {
public:
 DiskKvStore(const std::string& dir, size_t block_bytes, size_t max_blocks,
             size_t tail_bytes, size_t max_tails, int num_threads = 8,
             size_t max_inflight_blocks = 0, size_t max_inflight_tails = 0);
 ~DiskKvStore();
 DiskKvStore(const DiskKvStore&) = delete;
 DiskKvStore& operator=(const DiskKvStore&) = delete;
 int alloc_block_slot();
 void free_block_slot(int slot);
 int alloc_tail_slot();
 void free_tail_slot(int slot);
 void write_block_async(int slot, void* host_buf, std::function<void(void*)> release_fn, std::function<void()> before_write = {});
 void write_tail_async(int slot, void* tail_buf, void* part_buf, std::function<void(void*)> release_fn, std::function<void()> before_write = {});
 void wait_block(int slot);
 void wait_tail(int slot);
 // Keep slots and destination buffers alive until completion.
 std::shared_ptr<DiskReadHandle> read_blocks_batch_async(const std::vector<std::pair<int,void*>>& jobs);
 std::shared_ptr<DiskReadHandle> read_tail_async(int slot,void* tail_dst,void* part_dst);
 bool read_blocks_batch(const std::vector<std::pair<int, void*>>& jobs);
 bool read_tail(int slot, void* tail_dst, void* part_dst);
private:
 struct Impl;
 std::unique_ptr<Impl> p_;
};
}
