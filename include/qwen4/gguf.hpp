#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <variant>
#include <vector>

namespace qwen4 {

enum class GgmlType : uint32_t {
    F32     = 0,
    F16     = 1,
    Q4_0    = 2,
    Q4_1    = 3,
    Q5_0    = 6,
    Q5_1    = 7,
    Q8_0    = 8,
    Q8_1    = 9,
    Q2_K    = 10,
    Q3_K    = 11,
    Q4_K    = 12,
    Q5_K    = 13,
    Q6_K    = 14,
    Q8_K    = 15,
    IQ2_XXS = 16,
    IQ2_XS  = 17,
    IQ3_XXS = 18,
    IQ1_S   = 19,
    IQ4_NL  = 20,
    IQ3_S   = 21,
    IQ2_S   = 22,
    IQ4_XS  = 23,
    I8      = 24,
    I16     = 25,
    I32     = 26,
    I64     = 27,
    F64     = 28,
    IQ1_M   = 29,
    BF16    = 30,
};

enum class GgufMetaType : uint32_t {
    UINT8   = 0,
    INT8    = 1,
    UINT16  = 2,
    INT16   = 3,
    UINT32  = 4,
    INT32   = 5,
    FLOAT32 = 6,
    BOOL    = 7,
    STRING  = 8,
    ARRAY   = 9,
    UINT64  = 10,
    INT64   = 11,
    FLOAT64 = 12,
};

struct GgufMetaValue {
    GgufMetaType type = GgufMetaType::UINT32;
    GgufMetaType array_type = GgufMetaType::UINT32;

    using Variant = std::variant<
        std::monostate,
        uint64_t,
        int64_t,
        double,
        bool,
        std::string,
        std::vector<uint64_t>,
        std::vector<int64_t>,
        std::vector<double>,
        std::vector<bool>,
        std::vector<std::string>
    >;
    Variant data;

    std::string summary(size_t max_chars = 120) const;
};

struct TensorView {
    std::string name;
    uint32_t n_dims = 0;
    uint64_t ne[4] = {1, 1, 1, 1};
    GgmlType type = GgmlType::F32;
    uint32_t shard_index = 0;
    uint64_t offset = 0;       // relative to shard data_start
    uint64_t file_offset = 0;  // absolute byte offset inside shard
    uint64_t nbytes = 0;
    const uint8_t* data = nullptr;

    uint64_t element_count() const {
        return ne[0] * ne[1] * ne[2] * ne[3];
    }
    uint64_t row_bytes() const;
    const uint8_t* row_ptr(uint64_t row) const;
    const uint8_t* slice3d_row_ptr(uint64_t idx2, uint64_t row) const;
};

class MappedFile {
public:
    MappedFile() = default;
    ~MappedFile();

    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;
    MappedFile(MappedFile&& other) noexcept;
    MappedFile& operator=(MappedFile&& other) noexcept;

    static MappedFile open_readonly(const std::string& path);

    const uint8_t* data() const { return view_; }
    uint64_t size() const { return size_; }
    const std::string& path() const { return path_; }
    bool is_open() const { return view_ != nullptr; }
    void close();

private:

    std::string path_;
    void* file_handle_ = nullptr;
    void* map_handle_ = nullptr;
    const uint8_t* view_ = nullptr;
    uint64_t size_ = 0;
};

struct ShardHeaderInfo {
    std::string path;
    uint64_t file_size = 0;
    uint32_t version = 0;
    uint64_t n_tensors = 0;
    uint64_t n_kv = 0;
    uint64_t alignment = 32;
    uint64_t header_bytes = 0;
    uint64_t data_start = 0;
    std::optional<uint64_t> split_no;
    std::optional<uint64_t> split_count;
    std::optional<uint64_t> split_tensors_count;
};

class GgufArchive {
public:
    static GgufArchive open(const std::vector<std::string>& paths);

    const std::vector<ShardHeaderInfo>& shards() const { return shards_; }
    const std::vector<TensorView>& tensors() const { return tensors_; }
    const std::map<std::string, GgufMetaValue>& metadata() const { return meta_; }

    const TensorView* find_tensor(std::string_view name) const;
    const TensorView& require_tensor(std::string_view name) const;

    const GgufMetaValue* find_meta(std::string_view key) const;
    std::optional<uint64_t> get_u64(std::string_view key) const;
    std::optional<int64_t> get_i64(std::string_view key) const;
    std::optional<double> get_f64(std::string_view key) const;
    std::optional<bool> get_bool(std::string_view key) const;
    std::optional<std::string> get_str(std::string_view key) const;

    const std::vector<uint64_t>* get_u64_array(std::string_view key) const;
    const std::vector<int64_t>* get_i64_array(std::string_view key) const;
    const std::vector<bool>* get_bool_array(std::string_view key) const;
    const std::vector<std::string>* get_str_array(std::string_view key) const;

    std::optional<std::vector<uint64_t>> get_u64_list(std::string_view key) const;
    std::optional<std::vector<int64_t>> get_i64_list(std::string_view key) const;

    uint64_t total_file_bytes() const;
    uint64_t total_tensor_bytes() const;

    // Unmaps a shard's read-only file mapping and nulls TensorView::data for tensors
    // belonging to that shard (safe only once callers copied all needed tensors out).
    uint64_t release_shard_mapping(size_t shard_idx);

private:
    std::vector<MappedFile> mapped_shards_;
    std::vector<ShardHeaderInfo> shards_;
    std::map<std::string, GgufMetaValue> meta_;
    std::vector<TensorView> tensors_;
    std::unordered_map<std::string, size_t> tensor_index_;
};

} // namespace qwen4
