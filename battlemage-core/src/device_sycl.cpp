#include <battlemage/sycl_context.h>

#include <algorithm>
#include <cctype>
#include <stdexcept>
#include <sycl/ext/intel/info/device.hpp>
#include <sycl/ext/oneapi/experimental/device_architecture.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>

namespace battlemage {

namespace {

std::string to_lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return s;
}

bool is_battlemage_device(const sycl::device& dev,
                          std::uint32_t vendor_id,
                          std::uint32_t device_id,
                          const std::string& name) {
    if (vendor_id != 0x8086u) {
        return false;
    }

    try {
        auto arch = dev.get_info<sycl::ext::oneapi::experimental::info::device::architecture>();
        using arch_t = sycl::ext::oneapi::experimental::architecture;
        if (arch == arch_t::intel_gpu_bmg_g21 || arch == arch_t::intel_gpu_bmg_g31) {
            return true;
        }
    } catch (...) {
        // Fall back to PCI device ID / name heuristics
    }

    if ((device_id & 0xFF00u) == 0xE200u) {
        return true;
    }

    std::string lower_name = to_lower(name);
    if (lower_name.find("arc(tm) b") != std::string::npos ||
        lower_name.find("battlemage") != std::string::npos ||
        lower_name.find("bmg") != std::string::npos) {
        return true;
    }

    return false;
}

class SYCLDevice final : public Device {
public:
    explicit SYCLDevice(const sycl::device& dev) : dev_(dev) {
        name_ = dev_.get_info<sycl::info::device::name>();
        driver_version_ = dev_.get_info<sycl::info::device::driver_version>();
        vendor_id_ = dev_.get_info<sycl::info::device::vendor_id>();
        global_mem_size_ = dev_.get_info<sycl::info::device::global_mem_size>();
        local_mem_size_ = dev_.get_info<sycl::info::device::local_mem_size>();
        max_compute_units_ = dev_.get_info<sycl::info::device::max_compute_units>();
        max_work_group_size_ =
            static_cast<std::uint32_t>(dev_.get_info<sycl::info::device::max_work_group_size>());

        if (dev_.has(sycl::aspect::ext_intel_device_id)) {
            try {
                device_id_ = dev_.get_info<sycl::ext::intel::info::device::device_id>();
            } catch (...) {
                device_id_ = 0;
            }
        }

        try {
            auto sg_sizes = dev_.get_info<sycl::info::device::sub_group_sizes>();
            std::uint32_t best_sg = 1;
            bool found_16 = false;
            for (auto s : sg_sizes) {
                auto su = static_cast<std::uint32_t>(s);
                if (su == 16) found_16 = true;
                if (su > best_sg) best_sg = su;
            }
            subgroup_size_ = found_16 ? 16u : best_sg;
        } catch (...) {
            subgroup_size_ = 1;
        }

        if (is_battlemage_device(dev_, vendor_id_, device_id_, name_)) {
            type_ = Type::IntelBattlemage;
        } else if (vendor_id_ == 0x8086u && dev_.is_gpu()) {
            type_ = Type::IntelOther;
        } else {
            type_ = Type::Unknown;
        }

        try {
            namespace mat = sycl::ext::oneapi::experimental::matrix;
            auto combs =
                dev_.get_info<sycl::ext::oneapi::experimental::info::device::matrix_combinations>();
            for (const auto& c : combs) {
                if (c.atype == mat::matrix_type::fp16 &&
                    c.btype == mat::matrix_type::fp16 &&
                    c.ctype == mat::matrix_type::fp32) {
                    has_xmx_ = true;
                    std::size_t n = c.nsize ? c.nsize : c.max_nsize;
                    if (n > xmx_vector_size_) {
                        xmx_vector_size_ = static_cast<std::uint32_t>(n);
                    }
                }
            }
        } catch (...) {
            has_xmx_ = false;
            xmx_vector_size_ = 0;
        }
    }

    Type type() const override { return type_; }
    std::string name() const override { return name_; }
    std::uint32_t vendor_id() const override { return vendor_id_; }
    std::uint32_t device_id() const override { return device_id_; }
    std::size_t global_memory_size() const override { return global_mem_size_; }
    std::size_t local_memory_size() const override { return local_mem_size_; }
    std::uint32_t max_compute_units() const override { return max_compute_units_; }
    std::uint32_t max_work_group_size() const override { return max_work_group_size_; }
    std::string driver_version() const override { return driver_version_; }
    std::uint32_t subgroup_size() const override { return subgroup_size_; }
    bool has_xmx() const override { return has_xmx_; }
    std::uint32_t xmx_vector_size() const override { return xmx_vector_size_; }

private:
    sycl::device dev_;
    Type type_ = Type::Unknown;
    std::string name_;
    std::string driver_version_;
    std::uint32_t vendor_id_ = 0;
    std::uint32_t device_id_ = 0;
    std::size_t global_mem_size_ = 0;
    std::size_t local_mem_size_ = 0;
    std::uint32_t max_compute_units_ = 0;
    std::uint32_t max_work_group_size_ = 0;
    std::uint32_t subgroup_size_ = 1;
    bool has_xmx_ = false;
    std::uint32_t xmx_vector_size_ = 0;
};

std::vector<sycl::device> collect_preferred_gpus() {
    std::vector<sycl::device> l0_gpus;
    std::vector<sycl::device> other_gpus;

    try {
        auto platforms = sycl::platform::get_platforms();
        for (const auto& p : platforms) {
            auto backend = p.get_backend();
            for (const auto& dev : p.get_devices(sycl::info::device_type::gpu)) {
                if (backend == sycl::backend::ext_oneapi_level_zero) {
                    l0_gpus.push_back(dev);
                } else {
                    other_gpus.push_back(dev);
                }
            }
        }
    } catch (...) {
        // Return whatever was gathered
    }

    if (!l0_gpus.empty()) {
        return l0_gpus;
    }
    return other_gpus;
}

struct SYCLContext {
    bool available = false;
    std::unique_ptr<sycl::queue> queue;
    void* scratch_ptr = nullptr;
    std::size_t scratch_bytes = 0;
    std::size_t scratch_offset = 0;
    bool scratch_bump = false;
    std::size_t scratch_bump_off = 0;

    SYCLContext() {
        auto gpus = collect_preferred_gpus();
        if (gpus.empty()) {
            return;
        }

        std::size_t best_idx = 0;
        for (std::size_t i = 0; i < gpus.size(); ++i) {
            SYCLDevice probe(gpus[i]);
            if (probe.type() == Device::Type::IntelBattlemage) {
                best_idx = i;
                break;
            }
            if (probe.type() == Device::Type::IntelOther) {
                best_idx = i;
            }
        }

        try {
            queue = std::make_unique<sycl::queue>(
                gpus[best_idx],
                sycl::property::queue::in_order{});
            available = true;
        } catch (...) {
            queue.reset();
            available = false;
        }
    }

    ~SYCLContext() {
        if (scratch_ptr && queue) {
            try {
                queue->wait();
                sycl::free(scratch_ptr, *queue);
            } catch (...) {
            }
            scratch_ptr = nullptr;
            scratch_bytes = 0;
        }
    }
};

SYCLContext& get_context() {
    static SYCLContext ctx;
    return ctx;
}

} // namespace

bool has_sycl_gpu() {
    return get_context().available;
}

sycl::queue& get_sycl_queue() {
    auto& ctx = get_context();
    if (!ctx.available || !ctx.queue) {
        throw std::runtime_error("SYCL GPU queue requested, but no usable GPU was found");
    }
    return *ctx.queue;
}

void sycl_sync() {
    auto& ctx = get_context();
    if (ctx.available && ctx.queue) {
        ctx.queue->wait_and_throw();
    }
}

void* get_sycl_scratch(std::size_t bytes) {
    auto& ctx = get_context();
    if (!ctx.available || !ctx.queue) {
        throw std::runtime_error("get_sycl_scratch: no usable SYCL GPU");
    }
    if (ctx.scratch_bump) {
        const std::size_t off = (ctx.scratch_bump_off + 255u) & ~std::size_t(255u);
        const std::size_t end = off + bytes;
        if (end > ctx.scratch_bytes) {
            throw std::runtime_error("get_sycl_scratch: graph scratch reserve exceeded");
        }
        ctx.scratch_bump_off = end;
        return static_cast<void*>(static_cast<std::uint8_t*>(ctx.scratch_ptr) + off);
    }
    if (bytes == 0) {
        return ctx.scratch_ptr;
    }
    const std::size_t total = ctx.scratch_offset + bytes;
    if (total > ctx.scratch_bytes) {
        ctx.queue->wait_and_throw();
        if (ctx.scratch_ptr) {
            sycl::free(ctx.scratch_ptr, *ctx.queue);
            ctx.scratch_ptr = nullptr;
            ctx.scratch_bytes = 0;
        }
        ctx.scratch_ptr = sycl::malloc_device(total, *ctx.queue);
        if (!ctx.scratch_ptr) {
            throw std::runtime_error("get_sycl_scratch: sycl::malloc_device failed");
        }
        ctx.scratch_bytes = total;
    }
    return static_cast<void*>(static_cast<std::uint8_t*>(ctx.scratch_ptr) + ctx.scratch_offset);
}

std::size_t set_sycl_scratch_offset(std::size_t offset_bytes) {
    auto& ctx = get_context();
    const std::size_t prev = ctx.scratch_offset;
    ctx.scratch_offset = offset_bytes;
    return prev;
}

void ensure_sycl_scratch_capacity(std::size_t bytes) {
    auto& ctx = get_context();
    if (!ctx.available || !ctx.queue || bytes <= ctx.scratch_bytes) return;
    ctx.queue->wait_and_throw();
    if (ctx.scratch_ptr) {
        sycl::free(ctx.scratch_ptr, *ctx.queue);
        ctx.scratch_ptr = nullptr;
        ctx.scratch_bytes = 0;
    }
    ctx.scratch_ptr = sycl::malloc_device(bytes, *ctx.queue);
    if (!ctx.scratch_ptr) {
        throw std::runtime_error("ensure_sycl_scratch_capacity: sycl::malloc_device failed");
    }
    ctx.scratch_bytes = bytes;
}

std::size_t sycl_scratch_capacity() {
    auto& ctx = get_context();
    return ctx.scratch_bytes;
}

void sycl_scratch_begin_bump(std::size_t reserve_bytes) {
    auto& ctx = get_context();
    if (!ctx.available || !ctx.queue) return;
    ensure_sycl_scratch_capacity(reserve_bytes);
    ctx.scratch_bump_off = 0;
    ctx.scratch_bump = true;
}

std::size_t sycl_scratch_end_bump() {
    auto& ctx = get_context();
    ctx.scratch_bump = false;
    return ctx.scratch_bump_off;
}

std::vector<std::unique_ptr<Device>> enumerate_sycl_devices() {
    std::vector<std::unique_ptr<Device>> out;
    auto gpus = collect_preferred_gpus();
    out.reserve(gpus.size());
    for (const auto& d : gpus) {
        out.push_back(std::make_unique<SYCLDevice>(d));
    }
    return out;
}

} // namespace battlemage
