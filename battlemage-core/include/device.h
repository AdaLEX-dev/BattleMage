#pragma once

#include <cstdint>
#include <string>
#include <vector>
#include <memory>

namespace battlemage {

// Device abstraction - Intel Battlemage (Xe HPG) primary target
class Device {
public:
    enum class Type {
        Unknown,
        CPU,
        IntelBattlemage,   // Xe HPG / Arc
        IntelOther,        // Other Intel iGPU/dGPU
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

    // Battlemage-specific: XMX matrix engine availability
    virtual bool has_xmx() const { return false; }
    virtual std::uint32_t xmx_vector_size() const { return 0; }  // elements per XMX op
};

// Enumerate available devices
std::vector<std::unique_ptr<Device>> enumerate_devices();

// Select the best available device (prefers Intel Battlemage)
std::unique_ptr<Device> select_best_device();

// Print device info
std::string device_info(const Device& dev);

} // namespace battlemage
