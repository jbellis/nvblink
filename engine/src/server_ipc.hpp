#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace nvb {

struct IpcReadyInfo {
    std::string model;
    int max_batch = 24;
    int max_context = 131072;
    int gpu_kv_blocks = 0;
    int64_t gpu_kv_tokens = 0;
    size_t cpu_kv_blocks = 0;
    int block_size = 32;
};

struct IpcStatsPayload {
    int active_decode = 0;
    int active_prefill = 0;
    int waiting = 0;
    int gpu_blocks_active = 0;
    int gpu_blocks_cached = 0;
    int gpu_blocks_free = 0;
    int gpu_blocks_total = 0;
    size_t cpu_blocks_cached = 0;
    size_t cpu_blocks_max = 0;
    size_t cpu_tails_cached = 0;
    size_t cpu_tails_max = 0;
    size_t disk_blocks_cached = 0, disk_blocks_max = 0, disk_tails_cached = 0, disk_tails_max = 0;
    uint64_t disk_block_restores = 0, disk_tail_restores = 0, disk_evictions = 0;
    uint64_t prefix_hits = 0;
    uint64_t prefix_misses = 0;
    uint64_t cpu_block_restores = 0;
    uint64_t cpu_tail_restores = 0;
    uint64_t cached_tokens_total = 0;
    uint64_t prompt_tokens_total = 0;
    uint64_t gen_tokens_total = 0;
    uint64_t verify_steps_total = 0, verify_tokens_total = 0, verify_accepted_draft_tokens = 0;
    uint64_t vram_used_bytes = 0, vram_total_bytes = 0;
    std::string target_nvfp4_policy = "baseline", draft_nvfp4_policy = "baseline";
    std::string nvfp4_residual_mode = "none";
    std::string verify_nvfp4_policy = "baseline";
    std::string prefill_nvfp4_policy = "baseline";
    double mean_accept_len = 1.0;
    // Per-phase wall-clock accounting (seconds & counts)
    double prefill_fwd_s = 0.0;
    double prefill_ingest_s = 0.0;
    uint64_t prefill_fwd_tokens = 0;
    uint64_t prefill_fwd_calls = 0;
    double draft_s = 0.0;
    double verify_fwd_s = 0.0;
    double verify_post_s = 0.0;
    uint64_t verify_steps = 0;
    uint64_t verify_rows = 0;
    double plain_dec_s = 0.0;
    uint64_t plain_dec_steps = 0;
    double tail_alloc_s = 0.0;
    double tail_free_s = 0.0;
    double tail_d2h_s = 0.0;
    double tail_h2d_s = 0.0;
    uint64_t tail_d2h_calls = 0;
    uint64_t tail_h2d_calls = 0;
    double cublas_tune_s = 0.0;
    uint64_t cublas_tune_calls = 0;
    double idle_s = 0.0;
    double active_span_s = 0.0;
};

enum class IpcCommandType {
    Submit,
    Cancel,
    Stats,
    Shutdown,
    ClientDisconnected,
};

struct IpcCommand {
    IpcCommandType type = IpcCommandType::Shutdown;
    uint64_t id = 0;
    std::vector<int32_t> tokens;
    int max_tokens = 1;
    float temperature = 1.0f;
    float top_p = 1.0f;
    int top_k = 64;
    uint64_t seed = 0;
    std::vector<int32_t> stop_token_ids{200001, 200008};
    std::string parse_error; // non-empty if a Submit message was malformed
};

class ServerIpc {
public:
    ServerIpc();
    ~ServerIpc();

    ServerIpc(const ServerIpc&) = delete;
    ServerIpc& operator=(const ServerIpc&) = delete;

    // Binds and listens on Unix domain socket `socket_path` and starts the I/O thread.
    // Throws std::runtime_error on socket/bind/listen failure.
    void start(const std::string& socket_path, const IpcReadyInfo& ready_info);

    // Stops the I/O thread, closes descriptors, and unlinks the socket path.
    void stop();

    // Non-blocking drain of all pending incoming commands.
    void drain_commands(std::vector<IpcCommand>& out);

    // Blocks until at least one command arrives, timeout_ms elapses, or stop/signal requested.
    void wait_for_commands(std::vector<IpcCommand>& out, int timeout_ms);

    // Thread-safe outgoing NDJSON senders (enqueue to I/O thread & wake poll).
    void send_prefill_done(uint64_t id, int prompt_tokens, int cached_tokens, double prefill_tok_s = 0.0);
    void send_tokens(uint64_t id, const std::vector<int32_t>& tokens);
    void send_done(uint64_t id, const std::string& finish_reason,
                   int prompt_tokens, int cached_tokens, int completion_tokens, double decode_tok_s = 0.0);
    void send_error(uint64_t id, const std::string& message);
    void send_stats(const IpcStatsPayload& stats);

    // Exposed for unit testing NDJSON parsing/serialization directly.
    static bool parse_incoming_line(const std::string& line, IpcCommand& out, std::string& err);
    static std::string format_ready(const IpcReadyInfo& info);
    static std::string format_stats(const IpcStatsPayload& stats);
    static std::string json_escape(const std::string& s);

private:
    void io_loop();
    void enqueue_outgoing(std::string line);
    void wake_io();
    void push_command(IpcCommand cmd);

    std::string socket_path_;
    IpcReadyInfo ready_info_;
    int listen_fd_ = -1;
    int wake_pipe_[2]{-1, -1};
    std::atomic<bool> running_{false};
    std::thread io_thread_;

    std::mutex in_mu_;
    std::condition_variable in_cv_;
    std::deque<IpcCommand> inbox_;

    std::mutex out_mu_;
    std::deque<std::string> outbox_;
};

} // namespace nvb
