#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>
#include <memory>

namespace battlemage {

// Raw device memory allocation
class Buffer {
public:
    Buffer() = default;
    Buffer(std::size_t size_bytes);
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    Buffer(Buffer&&) noexcept = default;
    Buffer& operator=(Buffer&&) noexcept = default;
    ~Buffer();

    std::size_t size() const { return size_; }
    void* data() { return ptr_; }
    const void* data() const { return ptr_; }

    // Host access (maps device memory)
    void* map();
    void unmap();

    // Host-to-device / device-to-host copy
    void host_to_device(const void* src, std::size_t bytes);
    void device_to_host(void* dst, std::size_t bytes) const;

private:
    void* ptr_ = nullptr;
    std::size_t size_ = 0;
    bool mapped_ = false;
};

// Paged KV-cache block manager (continuous batching)
class KVCache {
public:
    struct Page {
        void* ptr = nullptr;       // device pointer
        std::size_t size = 0;      // bytes per page
        bool free = true;
        std::uint32_t ref_count = 0;
    };

    KVCache(std::size_t total_bytes, std::size_t page_bytes);
    ~KVCache();

    // Allocate a free page, returns index or -1 if none available
    int allocate_page();
    void free_page(int index);

    Page& page_at(int index);
    std::size_t page_size() const { return page_bytes_; }
    std::size_t num_pages() const { return pages_.size(); }
    std::size_t free_pages() const { return free_count_; }

private:
    std::vector<Page> pages_;
    std::size_t page_bytes_;
    std::size_t free_count_;
};

} // namespace battlemage
