#pragma once

#include "json_minimal.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace nvb {

struct TensorInfo {
    std::string dtype;           // safetensors dtype string: "BF16", "F32", "U8", "F8_E4M3", ...
    std::vector<int64_t> shape;  // empty for scalars
    const uint8_t* ptr = nullptr; // points into the read-only mmap of the owning shard
    size_t nbytes = 0;

    int64_t numel() const {
        int64_t n = 1;
        for (int64_t d : shape) n *= d;
        return n;
    }
};

// Read-only view over a safetensors checkpoint: either a single `model.safetensors`
// or several shards listed in `model.safetensors.index.json`. Every shard is mapped with
// mmap(PROT_READ, MAP_PRIVATE); tensor pointers stay valid until destruction.
class ShardedSafetensors {
public:
    ShardedSafetensors() = default;
    explicit ShardedSafetensors(const std::string& model_dir) { open(model_dir); }
    ~ShardedSafetensors() { close(); }

    ShardedSafetensors(const ShardedSafetensors&) = delete;
    ShardedSafetensors& operator=(const ShardedSafetensors&) = delete;
    ShardedSafetensors(ShardedSafetensors&& o) noexcept { *this = std::move(o); }
    ShardedSafetensors& operator=(ShardedSafetensors&& o) noexcept {
        if (this != &o) {
            close();
            maps_ = std::move(o.maps_);
            tensors_ = std::move(o.tensors_);
            o.maps_.clear();
            o.tensors_.clear();
        }
        return *this;
    }

    void open(const std::string& model_dir) {
        close();
        namespace fs = std::filesystem;
        std::vector<std::string> files;
        const fs::path dir(model_dir);
        const fs::path index = dir / "model.safetensors.index.json";
        const fs::path single = dir / "model.safetensors";
        if (fs::exists(index)) {
            std::ifstream f(index, std::ios::binary);
            std::ostringstream ss;
            ss << f.rdbuf();
            const JsonValue root = parse_json(ss.str());
            std::set<std::string> uniq;
            for (const auto& kv : root.at("weight_map").as_object()) uniq.insert(kv.second.as_string());
            for (const auto& name : uniq) files.push_back((dir / name).string());
        } else if (fs::exists(single)) {
            files.push_back(single.string());
        } else {
            for (const auto& e : fs::directory_iterator(dir)) {
                if (e.path().extension() == ".safetensors") files.push_back(e.path().string());
            }
            std::sort(files.begin(), files.end());
        }
        if (files.empty()) throw std::runtime_error("ShardedSafetensors: no safetensors files in " + model_dir);
        for (const auto& f : files) map_shard(f);
    }

    bool has(const std::string& name) const { return tensors_.find(name) != tensors_.end(); }

    const TensorInfo& info(const std::string& name) const {
        auto it = tensors_.find(name);
        if (it == tensors_.end()) throw std::runtime_error("safetensors: missing tensor " + name);
        return it->second;
    }

    size_t num_tensors() const { return tensors_.size(); }

    // Accepts shape [] and shape [1] (any single-element tensor) in F32, F16 or BF16.
    float read_f32_scalar(const std::string& name) const {
        const TensorInfo& t = info(name);
        if (t.numel() != 1) throw std::runtime_error("safetensors: " + name + " is not a scalar");
        if (t.dtype == "F32") {
            float v;
            std::memcpy(&v, t.ptr, sizeof(v));
            return v;
        }
        if (t.dtype == "BF16") {
            uint16_t b;
            std::memcpy(&b, t.ptr, sizeof(b));
            uint32_t u = static_cast<uint32_t>(b) << 16;
            float v;
            std::memcpy(&v, &u, sizeof(v));
            return v;
        }
        if (t.dtype == "F16") {
            uint16_t h;
            std::memcpy(&h, t.ptr, sizeof(h));
            return half_to_float(h);
        }
        throw std::runtime_error("safetensors: " + name + " has unsupported scalar dtype " + t.dtype);
    }

    void close() {
        for (auto& m : maps_) {
            if (m.base && m.base != MAP_FAILED) munmap(m.base, m.size);
        }
        maps_.clear();
        tensors_.clear();
    }

private:
    struct Mapping {
        void* base = nullptr;
        size_t size = 0;
    };
    std::vector<Mapping> maps_;
    std::unordered_map<std::string, TensorInfo> tensors_;

    static float half_to_float(uint16_t h) {
        const uint32_t sign = (h >> 15) & 1u;
        const uint32_t exp = (h >> 10) & 0x1fu;
        const uint32_t man = h & 0x3ffu;
        float v;
        if (exp == 0) v = std::ldexp(static_cast<float>(man), -24);
        else if (exp == 31) v = man ? std::numeric_limits<float>::quiet_NaN() : std::numeric_limits<float>::infinity();
        else v = std::ldexp(static_cast<float>(man | 0x400u), static_cast<int>(exp) - 25);
        return sign ? -v : v;
    }

    void map_shard(const std::string& path) {
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("safetensors: cannot open " + path);
        struct stat st {};
        if (::fstat(fd, &st) != 0) {
            ::close(fd);
            throw std::runtime_error("safetensors: fstat failed for " + path);
        }
        const size_t size = static_cast<size_t>(st.st_size);
        if (size < 8) {
            ::close(fd);
            throw std::runtime_error("safetensors: file too small: " + path);
        }
        void* base = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (base == MAP_FAILED) throw std::runtime_error("safetensors: mmap failed for " + path);
        maps_.push_back({base, size});

        const uint8_t* bytes = static_cast<const uint8_t*>(base);
        uint64_t header_len = 0;
        std::memcpy(&header_len, bytes, sizeof(header_len)); // little-endian host assumed (x86/ARM Linux)
        if (header_len > size - 8) throw std::runtime_error("safetensors: bad header length in " + path);
        const JsonValue header = parse_json(std::string_view(reinterpret_cast<const char*>(bytes + 8), header_len));
        const uint8_t* data = bytes + 8 + header_len;
        const size_t data_size = size - 8 - header_len;

        for (const auto& kv : header.as_object()) {
            if (kv.first == "__metadata__") continue;
            const JsonValue& v = kv.second;
            TensorInfo t;
            t.dtype = v.at("dtype").as_string();
            for (const auto& d : v.at("shape").as_array()) t.shape.push_back(d.as_int());
            const auto& off = v.at("data_offsets").as_array();
            if (off.size() != 2) throw std::runtime_error("safetensors: bad data_offsets for " + kv.first);
            const uint64_t b = static_cast<uint64_t>(off[0].as_int());
            const uint64_t e = static_cast<uint64_t>(off[1].as_int());
            if (b > e || e > data_size) throw std::runtime_error("safetensors: out-of-range offsets for " + kv.first);
            t.ptr = data + b;
            t.nbytes = static_cast<size_t>(e - b);
            tensors_[kv.first] = std::move(t);
        }
    }
};

} // namespace nvb
