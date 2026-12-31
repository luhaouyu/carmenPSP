#include "iso9660.hpp"

#define XXH_INLINE_ALL
#include <xxhash.h>

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace mhf::psp {

namespace {
constexpr std::uint64_t kBlockSize = 64 * 1024;

std::size_t iso_cache_blocks() {
    if (const char *e = std::getenv("MHF_ISO_CACHE_MB"); e != nullptr && e[0] != '\0') {
        const int mb = std::atoi(e);
        if (mb <= 0) return 0;
        return static_cast<std::size_t>(mb) * (1u << 20) / kBlockSize;
    }
    return 16u * (1u << 20) / kBlockSize; // 16 MB default LRU disc cache
}

bool iso_cache_verify() {
    const char *e = std::getenv("MHF_ISO_CACHE_VERIFY");
    return e != nullptr && e[0] == '1';
}
} // namespace

namespace {

std::uint32_t read_le32(const std::uint8_t* p) {
    return static_cast<std::uint32_t>(p[0]) | (static_cast<std::uint32_t>(p[1]) << 8) |
           (static_cast<std::uint32_t>(p[2]) << 16) | (static_cast<std::uint32_t>(p[3]) << 24);
}

std::string upper(std::string_view s) {
    std::string out{s};
    std::transform(out.begin(), out.end(), out.begin(), [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
    return out;
}

constexpr int kMaxDepth = 16;

} // namespace

IsoImage::IsoImage(const std::filesystem::path& path) : file_(path, std::ios::binary), cache_capacity_(iso_cache_blocks()) {
    if (!file_) {
        throw std::runtime_error("cannot open image: " + path.string());
    }
    file_.seekg(0, std::ios::end);
    image_size_ = static_cast<std::uint64_t>(file_.tellg());

    const auto pvd = read_bytes(16ull * kSectorSize, kSectorSize);
    if (pvd[0] != 1 || std::string_view(reinterpret_cast<const char*>(pvd.data() + 1), 5) != "CD001") {
        throw std::runtime_error("not an ISO9660 image (no primary volume descriptor)");
    }
    const std::uint8_t* root = pvd.data() + 156;
    walk_directory(read_le32(root + 2), read_le32(root + 10), "", 0);

    entries_by_path_.reserve(entries_.size());
    for (std::size_t i = 0; i < entries_.size(); ++i) {
        // Keep the first directory record if multiple records normalize to the same path.
        entries_by_path_.try_emplace(upper(entries_[i].path), i);
    }
}

void IsoImage::walk_directory(std::uint32_t lba, std::uint32_t size, const std::string& prefix, int depth) {
    if (depth > kMaxDepth) {
        throw std::runtime_error("ISO directory tree too deep");
    }
    const auto data = read_bytes(static_cast<std::uint64_t>(lba) * kSectorSize, size);
    std::size_t pos = 0;
    while (pos < data.size()) {
        const std::uint8_t record_length = data[pos];
        if (record_length == 0) {
            // Records never cross sector boundaries; skip to the next sector.
            pos = (pos / kSectorSize + 1) * kSectorSize;
            continue;
        }
        if (record_length < 34 || pos + record_length > data.size()) {
            throw std::runtime_error("malformed ISO directory record");
        }
        const std::uint8_t* rec = data.data() + pos;
        const std::uint8_t name_length = rec[32];
        if (33u + name_length > record_length) {
            throw std::runtime_error("malformed ISO directory record name");
        }
        pos += record_length;

        std::string name(reinterpret_cast<const char*>(rec + 33), name_length);
        if (name_length == 1 && (name[0] == '\0' || name[0] == '\1')) {
            continue; // "." and ".."
        }
        if (const auto semicolon = name.find(';'); semicolon != std::string::npos) {
            name.resize(semicolon);
        }
        Entry entry;
        entry.path = prefix + "/" + name;
        entry.lba = read_le32(rec + 2);
        entry.size = read_le32(rec + 10);
        entry.is_directory = (rec[25] & 0x02) != 0;
        entries_.push_back(entry);
        if (entry.is_directory) {
            walk_directory(entry.lba, entry.size, entry.path, depth + 1);
        }
    }
}

std::optional<IsoImage::Entry> IsoImage::find(std::string_view path) const {
    if (const auto it = entries_by_path_.find(upper(path)); it != entries_by_path_.end()) {
        return entries_[it->second];
    }
    return std::nullopt;
}

std::vector<std::uint8_t> IsoImage::read_cached(std::uint64_t offset, std::size_t size) {
    std::vector<std::uint8_t> buffer(size);
    std::lock_guard lock(cache_mutex_);
    std::size_t written = 0;
    const std::uint64_t first = offset / kBlockSize;
    const std::uint64_t last = (offset + size - 1) / kBlockSize;
    for (std::uint64_t index = first; index <= last; ++index) {
        const std::uint64_t block_offset = index * kBlockSize;
        const std::size_t want = static_cast<std::size_t>(std::min<std::uint64_t>(kBlockSize, image_size_ - block_offset));
        Block *block = nullptr;
        if (const auto it = cache_index_.find(index); it != cache_index_.end()) {
            cache_lru_.splice(cache_lru_.begin(), cache_lru_, it->second);
            block = &cache_lru_.front();
            if (iso_cache_verify() && XXH64(block->data.data(), block->data.size(), 0) != block->hash) {
                cache_index_.erase(index);
                cache_lru_.pop_front();
                block = nullptr; // corrupted cache entry: reload from the ISO
            }
        }
        if (block == nullptr) {
            file_.clear();
            file_.seekg(static_cast<std::streamoff>(block_offset));
            std::vector<std::uint8_t> data(want);
            file_.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(want));
            if (!file_) throw std::runtime_error("I/O error while reading the image");
            cache_lru_.push_front(Block{index, std::move(data), 0});
            Block &fresh = cache_lru_.front();
            if (iso_cache_verify()) {
                fresh.hash = XXH64(fresh.data.data(), fresh.data.size(), 0);
            }
            cache_index_[index] = cache_lru_.begin();
            while (cache_lru_.size() > cache_capacity_) {
                cache_index_.erase(cache_lru_.back().index);
                cache_lru_.pop_back();
            }
            block = &fresh;
        }
        const std::size_t in_block = static_cast<std::size_t>(offset + written - block_offset);
        const std::size_t take = std::min<std::size_t>(block->data.size() - in_block, size - written);
        std::memcpy(buffer.data() + written, block->data.data() + in_block, take);
        written += take;
    }
    return buffer;
}

std::vector<std::uint8_t> IsoImage::read_bytes(std::uint64_t offset, std::size_t size) {
    if (offset > image_size_ || size > image_size_ - offset) {
        throw std::runtime_error("read past the end of the image");
    }
    if (size == 0) return {};
    if (cache_capacity_ != 0 && size < kBlockSize * 4) return read_cached(offset, size);
    std::vector<std::uint8_t> buffer(size);
    std::lock_guard lock(cache_mutex_);
    file_.clear();
    file_.seekg(static_cast<std::streamoff>(offset));
    file_.read(reinterpret_cast<char*>(buffer.data()), static_cast<std::streamsize>(size));
    if (!file_) {
        throw std::runtime_error("I/O error while reading the image");
    }
    return buffer;
}

std::vector<std::uint8_t> IsoImage::read_file(const Entry& entry, std::uint64_t offset, std::size_t size) {
    if (offset > entry.size || size > entry.size - offset) {
        throw std::runtime_error("read past the end of " + entry.path);
    }
    return read_bytes(static_cast<std::uint64_t>(entry.lba) * kSectorSize + offset, size);
}

} // namespace mhf::psp
