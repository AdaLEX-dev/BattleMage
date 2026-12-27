#include <battlemage/memory.h>

#include <cstring>
#include <iostream>

namespace battlemage {

Buffer::Buffer(std::size_t size_bytes) : size_(size_bytes) {
    // Default: host-allocated; device subclasses override
    ptr_ = std::malloc(size_bytes);
    if (!ptr_) throw std::runtime_error("Buffer: failed to allocate host memory");
}

Buffer::~Buffer() {
    if (mapped_) unmap();
    if (ptr_) std::free(ptr_);
}

void* Buffer::map() {
    if (mapped_) return ptr_;
    mapped_ = true;
    return ptr_;
}

void Buffer::unmap() {
    mapped_ = false;
}

void Buffer::host_to_device(const void* src, std::size_t bytes) {
    if (bytes > size_) throw std::runtime_error("Buffer: host_to_device overflow");
    std::memcpy(ptr_, src, bytes);
}

void Buffer::device_to_host(void* dst, std::size_t bytes) const {
    if (bytes > size_) throw std::runtime_error("Buffer: device_to_host overflow");
    std::memcpy(dst, ptr_, bytes);
}

// ----- KVCache -----

KVCache::KVCache(std::size_t total_bytes, std::size_t page_bytes)
    : page_bytes_(page_bytes), free_count_(0) {
    std::size_t num_pages = total_bytes / page_bytes;
    if (num_pages == 0) throw std::runtime_error("KVCache: total_bytes < page_bytes");

    pages_.reserve(num_pages);
    for (std::size_t i = 0; i < num_pages; ++i) {
        Page p;
        p.size = page_bytes_;
        p.ptr = std::malloc(page_bytes_);
        if (!p.ptr) throw std::runtime_error("KVCache: failed to allocate page");
        p.free = true;
        pages_.push_back(std::move(p));
        ++free_count_;
    }
}

KVCache::~KVCache() {
    for (auto& p : pages_) {
        if (p.ptr) std::free(p.ptr);
    }
}

int KVCache::allocate_page() {
    for (std::size_t i = 0; i < pages_.size(); ++i) {
        if (pages_[i].free) {
            pages_[i].free = false;
            pages_[i].ref_count = 1;
            --free_count_;
            return static_cast<int>(i);
        }
    }
    return -1; // no free pages
}

void KVCache::free_page(int index) {
    if (index < 0 || index >= static_cast<int>(pages_.size())) return;
    auto& p = pages_[index];
    if (!p.free && --p.ref_count == 0) {
        p.free = true;
        ++free_count_;
    }
}

KVCache::Page& KVCache::page_at(int index) {
    if (index < 0 || index >= static_cast<int>(pages_.size())) {
        throw std::runtime_error("KVCache: page index out of range");
    }
    return pages_[index];
}

} // namespace battlemage
