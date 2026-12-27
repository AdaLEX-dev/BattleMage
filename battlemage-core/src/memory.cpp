#include <battlemage/memory.h>
#ifdef BATTLEMAGE_USE_SYCL
#include <battlemage/sycl_context.h>
#endif

#include <cstdlib>
#include <cstring>
#include <iostream>
#include <utility>

namespace battlemage {

Buffer::Buffer(std::size_t size_bytes) : size_(size_bytes) {
    if (size_bytes == 0) {
        return;
    }
#ifdef BATTLEMAGE_USE_SYCL
    if (has_sycl_gpu()) {
        ptr_ = sycl::malloc_device(size_bytes, get_sycl_queue());
        if (!ptr_) {
            throw std::runtime_error("Buffer: sycl::malloc_device failed");
        }
        is_device_ = true;
        return;
    }
#endif
    ptr_ = std::malloc(size_bytes);
    if (!ptr_) throw std::runtime_error("Buffer: failed to allocate host memory");
    is_device_ = false;
}

Buffer::Buffer(Buffer&& other) noexcept
    : ptr_(std::exchange(other.ptr_, nullptr)),
      host_stage_(std::exchange(other.host_stage_, nullptr)),
      size_(std::exchange(other.size_, 0)),
      mapped_(std::exchange(other.mapped_, false)),
      is_device_(std::exchange(other.is_device_, false)) {}

Buffer& Buffer::operator=(Buffer&& other) noexcept {
    if (this != &other) {
        release();
        ptr_ = std::exchange(other.ptr_, nullptr);
        host_stage_ = std::exchange(other.host_stage_, nullptr);
        size_ = std::exchange(other.size_, 0);
        mapped_ = std::exchange(other.mapped_, false);
        is_device_ = std::exchange(other.is_device_, false);
    }
    return *this;
}

void Buffer::release() noexcept {
    if (host_stage_) {
        std::free(host_stage_);
        host_stage_ = nullptr;
    }
    mapped_ = false;
    if (ptr_) {
#ifdef BATTLEMAGE_USE_SYCL
        if (is_device_ && has_sycl_gpu()) {
            sycl::free(ptr_, get_sycl_queue());
        } else {
            std::free(ptr_);
        }
#else
        std::free(ptr_);
#endif
        ptr_ = nullptr;
    }
    size_ = 0;
    is_device_ = false;
}

Buffer::~Buffer() {
    release();
}

void* Buffer::map() {
    if (mapped_) {
        return is_device_ ? host_stage_ : ptr_;
    }
    if (size_ == 0 || !ptr_) {
        return nullptr;
    }
    if (is_device_) {
        host_stage_ = std::malloc(size_);
        if (!host_stage_) throw std::runtime_error("Buffer: failed to allocate staging buffer");
        device_to_host(host_stage_, size_);
        mapped_ = true;
        return host_stage_;
    }
    mapped_ = true;
    return ptr_;
}

void Buffer::unmap() {
    if (!mapped_) return;
    if (is_device_ && host_stage_) {
        host_to_device(host_stage_, size_);
        std::free(host_stage_);
        host_stage_ = nullptr;
    }
    mapped_ = false;
}

void Buffer::host_to_device(const void* src, std::size_t bytes) {
    if (bytes > size_) throw std::runtime_error("Buffer: host_to_device overflow");
    if (bytes == 0) return;
#ifdef BATTLEMAGE_USE_SYCL
    if (is_device_) {
        get_sycl_queue().memcpy(ptr_, src, bytes).wait();
        return;
    }
#endif
    std::memcpy(ptr_, src, bytes);
}

void Buffer::host_to_device_async(const void* src, std::size_t bytes) {
    if (bytes > size_) throw std::runtime_error("Buffer: host_to_device_async overflow");
    if (bytes == 0) return;
#ifdef BATTLEMAGE_USE_SYCL
    if (is_device_) {
        get_sycl_queue().memcpy(ptr_, src, bytes);
        return;
    }
#endif
    std::memcpy(ptr_, src, bytes);
}

void Buffer::device_to_host(void* dst, std::size_t bytes) const {
    if (bytes > size_) throw std::runtime_error("Buffer: device_to_host overflow");
    if (bytes == 0) return;
#ifdef BATTLEMAGE_USE_SYCL
    if (is_device_) {
        get_sycl_queue().memcpy(dst, ptr_, bytes).wait();
        return;
    }
#endif
    std::memcpy(dst, ptr_, bytes);
}

// ----- KVCache (contiguous GPU USM pool when SYCL GPU is active) -----

KVCache::KVCache(std::size_t total_bytes, std::size_t page_bytes)
    : page_bytes_(page_bytes), free_count_(0) {
    if (page_bytes == 0) throw std::runtime_error("KVCache: page_bytes must be > 0");
    std::size_t num_pages = total_bytes / page_bytes;
    if (num_pages == 0) throw std::runtime_error("KVCache: total_bytes < page_bytes");

    pool_ = Buffer(num_pages * page_bytes_);
    if (pool_.data() && pool_.size() > 0) {
#ifdef BATTLEMAGE_USE_SYCL
        if (pool_.is_device() && has_sycl_gpu()) {
            get_sycl_queue().memset(pool_.data(), 0, pool_.size()).wait();
        } else {
            std::memset(pool_.data(), 0, pool_.size());
        }
#else
        std::memset(pool_.data(), 0, pool_.size());
#endif
    }
    auto* base = static_cast<std::uint8_t*>(pool_.data());

    pages_.reserve(num_pages);
    for (std::size_t i = 0; i < num_pages; ++i) {
        Page p;
        p.size = page_bytes_;
        p.ptr = base + i * page_bytes_;
        p.free = true;
        p.ref_count = 0;
        pages_.push_back(std::move(p));
        ++free_count_;
    }
}

KVCache::~KVCache() = default;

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

void KVCache::retain_page(int index) {
    if (index < 0 || index >= static_cast<int>(pages_.size())) return;
    auto& p = pages_[index];
    if (!p.free) {
        ++p.ref_count;
    }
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

const KVCache::Page& KVCache::page_at(int index) const {
    if (index < 0 || index >= static_cast<int>(pages_.size())) {
        throw std::runtime_error("KVCache: page index out of range");
    }
    return pages_[index];
}

} // namespace battlemage
