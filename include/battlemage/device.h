#pragma once

#include <cstdint>
#include <string>
#include <vector>
#include <memory>

namespace battlemage {

class Device {
public:
    enum class Type {
        Unknown,
        CPU,
        IntelBattlemage,
        IntelOther,
    };

    virtual ~Device() = default;

    virtual Type type() const = 0;
    virtual std::string name() const = 0;
    virtual std::uint32_t vendor_id() const = 0;
    virtual std::uint32_t device_id() const = 0;
    virtual std::size_t global_memory_size() const = 0;
    virtual std::size_t local_memory_size() const = 0;
    virtual std::uint32_t max_compute_units() const = 0;
    virtual std::uint32_t max_work_group_size() const = 0;

    virtual bool has_xmx() const { return false; }
    virtual std::uint32_t xmx_vector_size() const { return 0; }
};

std::vector<std::unique_ptr<Device>> enumerate_devices();
std::unique_ptr<Device> select_best_device();
std::string device_info(const Device& dev);

} // namespace battlemage
