#include "qwen4/gguf.hpp"
#include "qwen4/quant.hpp"

#include <windows.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

namespace qwen4 {
namespace {

std::wstring utf8_to_wide(const std::string& utf8) {
    if (utf8.empty()) return {};
    int needed = MultiByteToWideChar(CP_UTF8, 0, utf8.data(), static_cast<int>(utf8.size()), nullptr, 0);
    if (needed <= 0) {
        throw std::runtime_error("MultiByteToWideChar failed for path: " + utf8);
    }
    std::wstring out(static_cast<size_t>(needed), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, utf8.data(), static_cast<int>(utf8.size()), out.data(), needed);
    return out;
}

std::string win32_error_message(DWORD code) {
    LPSTR buf = nullptr;
    DWORD len = FormatMessageA(
        FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
        nullptr, code, MAKELANGID(LANG_NEUTRAL, SUBLANG_DEFAULT),
        reinterpret_cast<LPSTR>(&buf), 0, nullptr);
    std::string msg = len ? std::string(buf, len) : ("Win32 error " + std::to_string(code));
    if (buf) LocalFree(buf);
    while (!msg.empty() && (msg.back() == '\r' || msg.back() == '\n')) msg.pop_back();
    return msg;
}

class BinaryCursor {
public:
    BinaryCursor(const uint8_t* base, uint64_t size) : base_(base), size_(size) {}

    uint64_t pos() const { return pos_; }

    template <typename T>
    T read() {
        if (pos_ + sizeof(T) > size_) {
            throw std::runtime_error("GGUF truncated while reading scalar at offset " + std::to_string(pos_));
        }
        T val;
        std::memcpy(&val, base_ + pos_, sizeof(T));
        pos_ += sizeof(T);
        return val;
    }

    std::string read_string() {
        uint64_t len = read<uint64_t>();
        if (pos_ + len > size_) {
            throw std::runtime_error("GGUF truncated while reading string of length " + std::to_string(len));
        }
        std::string s(reinterpret_cast<const char*>(base_ + pos_), static_cast<size_t>(len));
        pos_ += len;
        return s;
    }

private:
    const uint8_t* base_ = nullptr;
    uint64_t size_ = 0;
    uint64_t pos_ = 0;
};

template <typename T>
void read_scalar_into_array(BinaryCursor& cur, GgufMetaType elem_type, std::vector<T>& out) {
    switch (elem_type) {
        case GgufMetaType::UINT8:   out.push_back(static_cast<T>(cur.read<uint8_t>())); break;
        case GgufMetaType::INT8:    out.push_back(static_cast<T>(cur.read<int8_t>())); break;
        case GgufMetaType::UINT16:  out.push_back(static_cast<T>(cur.read<uint16_t>())); break;
        case GgufMetaType::INT16:   out.push_back(static_cast<T>(cur.read<int16_t>())); break;
        case GgufMetaType::UINT32:  out.push_back(static_cast<T>(cur.read<uint32_t>())); break;
        case GgufMetaType::INT32:   out.push_back(static_cast<T>(cur.read<int32_t>())); break;
        case GgufMetaType::UINT64:  out.push_back(static_cast<T>(cur.read<uint64_t>())); break;
        case GgufMetaType::INT64:   out.push_back(static_cast<T>(cur.read<int64_t>())); break;
        case GgufMetaType::FLOAT32: out.push_back(static_cast<T>(cur.read<float>())); break;
        case GgufMetaType::FLOAT64: out.push_back(static_cast<T>(cur.read<double>())); break;
        case GgufMetaType::BOOL:    out.push_back(static_cast<T>(cur.read<uint8_t>() != 0)); break;
        default:
            throw std::runtime_error("Unsupported scalar array element type");
    }
}

GgufMetaValue read_meta_value(BinaryCursor& cur, GgufMetaType type) {
    GgufMetaValue mv;
    mv.type = type;
    switch (type) {
        case GgufMetaType::UINT8:   mv.data = static_cast<uint64_t>(cur.read<uint8_t>()); break;
        case GgufMetaType::INT8:    mv.data = static_cast<int64_t>(cur.read<int8_t>()); break;
        case GgufMetaType::UINT16:  mv.data = static_cast<uint64_t>(cur.read<uint16_t>()); break;
        case GgufMetaType::INT16:   mv.data = static_cast<int64_t>(cur.read<int16_t>()); break;
        case GgufMetaType::UINT32:  mv.data = static_cast<uint64_t>(cur.read<uint32_t>()); break;
        case GgufMetaType::INT32:   mv.data = static_cast<int64_t>(cur.read<int32_t>()); break;
        case GgufMetaType::UINT64:  mv.data = cur.read<uint64_t>(); break;
        case GgufMetaType::INT64:   mv.data = cur.read<int64_t>(); break;
        case GgufMetaType::FLOAT32: mv.data = static_cast<double>(cur.read<float>()); break;
        case GgufMetaType::FLOAT64: mv.data = cur.read<double>(); break;
        case GgufMetaType::BOOL:    mv.data = (cur.read<uint8_t>() != 0); break;
        case GgufMetaType::STRING:  mv.data = cur.read_string(); break;
        case GgufMetaType::ARRAY: {
            auto elem_type = static_cast<GgufMetaType>(cur.read<uint32_t>());
            uint64_t count = cur.read<uint64_t>();
            mv.array_type = elem_type;
            switch (elem_type) {
                case GgufMetaType::UINT8:
                case GgufMetaType::UINT16:
                case GgufMetaType::UINT32:
                case GgufMetaType::UINT64: {
                    std::vector<uint64_t> arr;
                    arr.reserve(static_cast<size_t>(count));
                    for (uint64_t i = 0; i < count; ++i) read_scalar_into_array(cur, elem_type, arr);
                    mv.data = std::move(arr);
                    break;
                }
                case GgufMetaType::INT8:
                case GgufMetaType::INT16:
                case GgufMetaType::INT32:
                case GgufMetaType::INT64: {
                    std::vector<int64_t> arr;
                    arr.reserve(static_cast<size_t>(count));
                    for (uint64_t i = 0; i < count; ++i) read_scalar_into_array(cur, elem_type, arr);
                    mv.data = std::move(arr);
                    break;
                }
                case GgufMetaType::FLOAT32:
                case GgufMetaType::FLOAT64: {
                    std::vector<double> arr;
                    arr.reserve(static_cast<size_t>(count));
                    for (uint64_t i = 0; i < count; ++i) read_scalar_into_array(cur, elem_type, arr);
                    mv.data = std::move(arr);
                    break;
                }
                case GgufMetaType::BOOL: {
                    std::vector<bool> arr;
                    arr.reserve(static_cast<size_t>(count));
                    for (uint64_t i = 0; i < count; ++i) arr.push_back(cur.read<uint8_t>() != 0);
                    mv.data = std::move(arr);
                    break;
                }
                case GgufMetaType::STRING: {
                    std::vector<std::string> arr;
                    arr.reserve(static_cast<size_t>(count));
                    for (uint64_t i = 0; i < count; ++i) arr.push_back(cur.read_string());
                    mv.data = std::move(arr);
                    break;
                }
                default:
                    throw std::runtime_error("Unsupported GGUF array element type: " +
                                             std::to_string(static_cast<uint32_t>(elem_type)));
            }
            break;
        }
        default:
            throw std::runtime_error("Unknown GGUF metadata type: " +
                                     std::to_string(static_cast<uint32_t>(type)));
    }
    return mv;
}

uint64_t align_up(uint64_t v, uint64_t align) {
    if (align <= 1) return v;
    return ((v + align - 1) / align) * align;
}

std::optional<uint64_t> meta_as_u64(const GgufMetaValue& mv) {
    if (auto* u = std::get_if<uint64_t>(&mv.data)) return *u;
    if (auto* i = std::get_if<int64_t>(&mv.data)) {
        if (*i >= 0) return static_cast<uint64_t>(*i);
    }
    return std::nullopt;
}

} // namespace

std::string GgufMetaValue::summary(size_t max_chars) const {
    std::ostringstream oss;
    std::visit(
        [&](const auto& val) {
            using T = std::decay_t<decltype(val)>;
            if constexpr (std::is_same_v<T, std::monostate>) {
                oss << "<empty>";
            } else if constexpr (std::is_same_v<T, uint64_t> || std::is_same_v<T, int64_t> ||
                                 std::is_same_v<T, double>) {
                oss << val;
            } else if constexpr (std::is_same_v<T, bool>) {
                oss << (val ? "true" : "false");
            } else if constexpr (std::is_same_v<T, std::string>) {
                oss << val;
            } else {
                oss << "[array len=" << val.size() << "]";
            }
        },
        data);
    std::string s = oss.str();
    if (s.size() > max_chars) {
        s.resize(max_chars);
        s += "...";
    }
    return s;
}

uint64_t TensorView::row_bytes() const {
    return ggml_row_bytes(type, ne[0]);
}

const uint8_t* TensorView::row_ptr(uint64_t row) const {
    return data + row * row_bytes();
}

const uint8_t* TensorView::slice3d_row_ptr(uint64_t idx2, uint64_t row) const {
    return data + (idx2 * ne[1] + row) * row_bytes();
}

MappedFile::~MappedFile() { close(); }

MappedFile::MappedFile(MappedFile&& other) noexcept
    : path_(std::move(other.path_)),
      file_handle_(other.file_handle_),
      map_handle_(other.map_handle_),
      view_(other.view_),
      size_(other.size_) {
    other.file_handle_ = nullptr;
    other.map_handle_ = nullptr;
    other.view_ = nullptr;
    other.size_ = 0;
}

MappedFile& MappedFile::operator=(MappedFile&& other) noexcept {
    if (this != &other) {
        close();
        path_ = std::move(other.path_);
        file_handle_ = other.file_handle_;
        map_handle_ = other.map_handle_;
        view_ = other.view_;
        size_ = other.size_;
        other.file_handle_ = nullptr;
        other.map_handle_ = nullptr;
        other.view_ = nullptr;
        other.size_ = 0;
    }
    return *this;
}

void MappedFile::close() {
    if (view_) {
        UnmapViewOfFile(view_);
        view_ = nullptr;
    }
    if (map_handle_) {
        CloseHandle(static_cast<HANDLE>(map_handle_));
        map_handle_ = nullptr;
    }
    if (file_handle_) {
        CloseHandle(static_cast<HANDLE>(file_handle_));
        file_handle_ = nullptr;
    }
    size_ = 0;
}

MappedFile MappedFile::open_readonly(const std::string& path) {
    std::wstring wpath = utf8_to_wide(path);
    HANDLE fh = CreateFileW(
        wpath.c_str(),
        GENERIC_READ,
        FILE_SHARE_READ,
        nullptr,
        OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS,
        nullptr);
    if (fh == INVALID_HANDLE_VALUE) {
        throw std::runtime_error("CreateFileW failed for '" + path + "': " +
                                 win32_error_message(GetLastError()));
    }

    LARGE_INTEGER fsize{};
    if (!GetFileSizeEx(fh, &fsize) || fsize.QuadPart <= 0) {
        DWORD err = GetLastError();
        CloseHandle(fh);
        throw std::runtime_error("GetFileSizeEx failed for '" + path + "': " +
                                 win32_error_message(err));
    }

    HANDLE mh = CreateFileMappingW(fh, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (mh == nullptr) {
        DWORD err = GetLastError();
        CloseHandle(fh);
        throw std::runtime_error("CreateFileMappingW failed for '" + path + "': " +
                                 win32_error_message(err));
    }

    void* view = MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0);
    if (view == nullptr) {
        DWORD err = GetLastError();
        CloseHandle(mh);
        CloseHandle(fh);
        throw std::runtime_error("MapViewOfFile failed for '" + path + "': " +
                                 win32_error_message(err));
    }

    MappedFile mf;
    mf.path_ = path;
    mf.file_handle_ = fh;
    mf.map_handle_ = mh;
    mf.view_ = static_cast<const uint8_t*>(view);
    mf.size_ = static_cast<uint64_t>(fsize.QuadPart);
    return mf;
}

GgufArchive GgufArchive::open(const std::vector<std::string>& paths) {
    if (paths.empty()) {
        throw std::runtime_error("GgufArchive::open: no shard paths provided");
    }

    GgufArchive arch;
    arch.mapped_shards_.reserve(paths.size());
    arch.shards_.reserve(paths.size());

    for (uint32_t shard_idx = 0; shard_idx < paths.size(); ++shard_idx) {
        MappedFile mf = MappedFile::open_readonly(paths[shard_idx]);
        BinaryCursor cur(mf.data(), mf.size());

        const uint32_t magic = cur.read<uint32_t>();
        if (magic != 0x46554747u) { // "GGUF" little-endian
            throw std::runtime_error("Invalid GGUF magic in '" + paths[shard_idx] + "'");
        }
        const uint32_t version = cur.read<uint32_t>();
        if (version != 3 && version != 2) {
            throw std::runtime_error("Unsupported GGUF version " + std::to_string(version) +
                                     " in '" + paths[shard_idx] + "'");
        }
        const uint64_t n_tensors = cur.read<uint64_t>();
        const uint64_t n_kv = cur.read<uint64_t>();

        ShardHeaderInfo hdr;
        hdr.path = paths[shard_idx];
        hdr.file_size = mf.size();
        hdr.version = version;
        hdr.n_tensors = n_tensors;
        hdr.n_kv = n_kv;

        uint64_t alignment = 32;
        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string key = cur.read_string();
            auto vtype = static_cast<GgufMetaType>(cur.read<uint32_t>());
            GgufMetaValue mv = read_meta_value(cur, vtype);

            if (key == "general.alignment") {
                if (auto a = meta_as_u64(mv); a && *a > 0) alignment = *a;
            } else if (key == "split.no") {
                hdr.split_no = meta_as_u64(mv);
            } else if (key == "split.count") {
                hdr.split_count = meta_as_u64(mv);
            } else if (key == "split.tensors.count") {
                hdr.split_tensors_count = meta_as_u64(mv);
            }

            if (shard_idx == 0) {
                arch.meta_.insert_or_assign(std::move(key), std::move(mv));
            } else {
                // Keep shard 0 metadata authoritative; only add keys not already present
                if (!key.starts_with("split.")) {
                    arch.meta_.try_emplace(std::move(key), std::move(mv));
                }
            }
        }

        hdr.alignment = alignment;

        std::vector<TensorView> local_tensors;
        local_tensors.reserve(static_cast<size_t>(n_tensors));
        for (uint64_t i = 0; i < n_tensors; ++i) {
            TensorView tv;
            tv.name = cur.read_string();
            tv.n_dims = cur.read<uint32_t>();
            if (tv.n_dims == 0 || tv.n_dims > 4) {
                throw std::runtime_error("Tensor '" + tv.name + "' has invalid n_dims=" +
                                         std::to_string(tv.n_dims));
            }
            for (uint32_t d = 0; d < 4; ++d) {
                tv.ne[d] = (d < tv.n_dims) ? cur.read<uint64_t>() : 1;
            }
            tv.type = static_cast<GgmlType>(cur.read<uint32_t>());
            tv.offset = cur.read<uint64_t>();
            tv.shard_index = shard_idx;
            tv.nbytes = ggml_tensor_bytes(tv.type, tv.ne, tv.n_dims);
            local_tensors.push_back(std::move(tv));
        }

        hdr.header_bytes = cur.pos();
        hdr.data_start = align_up(hdr.header_bytes, hdr.alignment);
        if (hdr.data_start > mf.size()) {
            throw std::runtime_error("GGUF data_start past EOF in '" + paths[shard_idx] + "'");
        }

        for (auto& tv : local_tensors) {
            tv.file_offset = hdr.data_start + tv.offset;
            if (tv.file_offset > mf.size() || tv.nbytes > mf.size() - tv.file_offset) {
                throw std::runtime_error("Tensor '" + tv.name + "' exceeds shard EOF in '" +
                                         paths[shard_idx] + "'");
            }
            tv.data = mf.data() + tv.file_offset;

            auto [it, inserted] = arch.tensor_index_.emplace(tv.name, arch.tensors_.size());
            if (!inserted) {
                throw std::runtime_error("Duplicate tensor name across shards: '" + tv.name + "'");
            }
            arch.tensors_.push_back(std::move(tv));
        }

        arch.shards_.push_back(std::move(hdr));
        arch.mapped_shards_.push_back(std::move(mf));
    }

    // Validate multi-shard split consistency when multiple shards are loaded.
    if (arch.shards_.size() > 1) {
        std::unordered_set<uint64_t> seen_split_no;
        std::optional<uint64_t> expected_count;
        std::optional<uint64_t> expected_tensors;
        for (const auto& s : arch.shards_) {
            if (s.split_count) {
                if (expected_count && *expected_count != *s.split_count) {
                    throw std::runtime_error("Mismatched split.count across GGUF shards");
                }
                expected_count = *s.split_count;
            }
            if (s.split_tensors_count) {
                if (expected_tensors && *expected_tensors != *s.split_tensors_count) {
                    throw std::runtime_error("Mismatched split.tensors.count across GGUF shards");
                }
                expected_tensors = *s.split_tensors_count;
            }
            if (s.split_no) {
                if (!seen_split_no.insert(*s.split_no).second) {
                    throw std::runtime_error("Duplicate split.no across GGUF shards");
                }
            }
        }
        if (expected_count && arch.shards_.size() == *expected_count && expected_tensors) {
            if (arch.tensors_.size() != *expected_tensors) {
                throw std::runtime_error("Total loaded tensors (" + std::to_string(arch.tensors_.size()) +
                                         ") != split.tensors.count (" + std::to_string(*expected_tensors) + ")");
            }
        }
    }

    return arch;
}

const TensorView* GgufArchive::find_tensor(std::string_view name) const {
    auto it = tensor_index_.find(std::string(name));
    if (it == tensor_index_.end()) return nullptr;
    return &tensors_[it->second];
}

const TensorView& GgufArchive::require_tensor(std::string_view name) const {
    const TensorView* tv = find_tensor(name);
    if (!tv) {
        throw std::runtime_error("Missing required tensor: '" + std::string(name) + "'");
    }
    return *tv;
}

const GgufMetaValue* GgufArchive::find_meta(std::string_view key) const {
    auto it = meta_.find(std::string(key));
    if (it == meta_.end()) return nullptr;
    return &it->second;
}

std::optional<uint64_t> GgufArchive::get_u64(std::string_view key) const {
    const GgufMetaValue* mv = find_meta(key);
    if (!mv) return std::nullopt;
    return meta_as_u64(*mv);
}

std::optional<int64_t> GgufArchive::get_i64(std::string_view key) const {
    const GgufMetaValue* mv = find_meta(key);
    if (!mv) return std::nullopt;
    if (auto* i = std::get_if<int64_t>(&mv->data)) return *i;
    if (auto* u = std::get_if<uint64_t>(&mv->data)) return static_cast<int64_t>(*u);
    return std::nullopt;
}

std::optional<double> GgufArchive::get_f64(std::string_view key) const {
    const GgufMetaValue* mv = find_meta(key);
    if (!mv) return std::nullopt;
    if (auto* d = std::get_if<double>(&mv->data)) return *d;
    if (auto* u = std::get_if<uint64_t>(&mv->data)) return static_cast<double>(*u);
    if (auto* i = std::get_if<int64_t>(&mv->data)) return static_cast<double>(*i);
    return std::nullopt;
}

std::optional<bool> GgufArchive::get_bool(std::string_view key) const {
    const GgufMetaValue* mv = find_meta(key);
    if (!mv) return std::nullopt;
    if (auto* b = std::get_if<bool>(&mv->data)) return *b;
    return std::nullopt;
}

std::optional<std::string> GgufArchive::get_str(std::string_view key) const {
    const GgufMetaValue* mv = find_meta(key);
    if (!mv) return std::nullopt;
    if (auto* s = std::get_if<std::string>(&mv->data)) return *s;
    return std::nullopt;
}

const std::vector<uint64_t>* GgufArchive::get_u64_array(std::string_view key) const {
    const GgufMetaValue* mv = find_meta(key);
    if (!mv) return nullptr;
    return std::get_if<std::vector<uint64_t>>(&mv->data);
}

const std::vector<int64_t>* GgufArchive::get_i64_array(std::string_view key) const {
    const GgufMetaValue* mv = find_meta(key);
    if (!mv) return nullptr;
    return std::get_if<std::vector<int64_t>>(&mv->data);
}

const std::vector<bool>* GgufArchive::get_bool_array(std::string_view key) const {
    const GgufMetaValue* mv = find_meta(key);
    if (!mv) return nullptr;
    return std::get_if<std::vector<bool>>(&mv->data);
}

const std::vector<std::string>* GgufArchive::get_str_array(std::string_view key) const {
    const GgufMetaValue* mv = find_meta(key);
    if (!mv) return nullptr;
    return std::get_if<std::vector<std::string>>(&mv->data);
}

std::optional<std::vector<uint64_t>> GgufArchive::get_u64_list(std::string_view key) const {
    const GgufMetaValue* mv = find_meta(key);
    if (!mv) return std::nullopt;
    if (auto* u = std::get_if<std::vector<uint64_t>>(&mv->data)) return *u;
    if (auto* i = std::get_if<std::vector<int64_t>>(&mv->data)) {
        std::vector<uint64_t> out;
        out.reserve(i->size());
        for (int64_t v : *i) {
            if (v < 0) return std::nullopt;
            out.push_back(static_cast<uint64_t>(v));
        }
        return out;
    }
    return std::nullopt;
}

std::optional<std::vector<int64_t>> GgufArchive::get_i64_list(std::string_view key) const {
    const GgufMetaValue* mv = find_meta(key);
    if (!mv) return std::nullopt;
    if (auto* i = std::get_if<std::vector<int64_t>>(&mv->data)) return *i;
    if (auto* u = std::get_if<std::vector<uint64_t>>(&mv->data)) {
        std::vector<int64_t> out;
        out.reserve(u->size());
        for (uint64_t v : *u) out.push_back(static_cast<int64_t>(v));
        return out;
    }
    return std::nullopt;
}

uint64_t GgufArchive::release_shard_mapping(size_t shard_idx) {
    if (shard_idx >= mapped_shards_.size() || !mapped_shards_[shard_idx].is_open()) {
        return 0;
    }
    for (TensorView& tv : tensors_) {
        if (tv.shard_index == shard_idx) {
            tv.data = nullptr;
        }
    }
    const uint64_t bytes = mapped_shards_[shard_idx].size();
    mapped_shards_[shard_idx].close();
    return bytes;
}

uint64_t GgufArchive::total_file_bytes() const {
    uint64_t sum = 0;
    for (const auto& s : shards_) sum += s.file_size;
    return sum;
}

uint64_t GgufArchive::total_tensor_bytes() const {
    uint64_t sum = 0;
    for (const auto& t : tensors_) sum += t.nbytes;
    return sum;
}

} // namespace qwen4
