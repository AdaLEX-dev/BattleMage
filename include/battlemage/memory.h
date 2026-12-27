#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>
#include <memory>

namespace battlemage {

class Buffer {
public:
    Buffer() = default;
    explicit Buffer(std::size_t size_bytes);
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    Buffer(Buffer&& other) noexcept;
    Buffer& operator=(Buffer&& other) noexcept;
    ~Buffer();

    std::size_t size() const { return size_; }
    bool is_device() const { return is_device_; }
    void* data() { return ptr_; }
    const void* data() const { return ptr_; }

    void* map();
    void unmap();
    void host_to_device(const void* src, std::size_t bytes);
    void host_to_device_async(const void* src, std::size_t bytes);
    void device_to_host(void* dst, std::size_t bytes) const;

private:
    void release() noexcept;

    void* ptr_ = nullptr;
    void* host_stage_ = nullptr;
    std::size_t size_ = 0;
    bool mapped_ = false;
    bool is_device_ = false;
};

class KVCache {
public:
    struct Page {
        void* ptr = nullptr;
        std::size_t size = 0;
        bool free = true;
        std::uint32_t ref_count = 0;
    };

    KVCache(std::size_t total_bytes, std::size_t page_bytes);
    ~KVCache();
    KVCache(const KVCache&) = delete;
    KVCache& operator=(const KVCache&) = delete;

    int allocate_page();
    void retain_page(int index);
    void free_page(int index);

    Page& page_at(int index);
    const Page& page_at(int index) const;
    std::size_t page_size() const { return page_bytes_; }
    std::size_t num_pages() const { return pages_.size(); }
    std::size_t free_pages() const { return free_count_; }
    void* pool_base() { return pool_.data(); }
    const void* pool_base() const { return pool_.data(); }
    bool is_device() const { return pool_.is_device(); }

private:
    Buffer pool_;
    std::vector<Page> pages_;
    std::size_t page_bytes_;
    std::size_t free_count_;
};

} // namespace battlemage
