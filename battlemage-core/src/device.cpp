#include <battlemage/device.h>
#include <battlemage/memory.h>
#ifdef BATTLEMAGE_USE_SYCL
#include <battlemage/sycl_context.h>
#endif

#include <iomanip>
#include <iostream>
#include <sstream>

namespace battlemage {

namespace {

struct CPUDevice : Device {
    Type type() const override { return Type::CPU; }
    std::string name() const override { return "CPU (reference)"; }
    std::uint32_t vendor_id() const override { return 0; }
    std::uint32_t device_id() const override { return 0; }
    std::size_t global_memory_size() const override { return 0; }
    std::size_t local_memory_size() const override { return 0; }
    std::uint32_t max_compute_units() const override { return 1; }
    std::uint32_t max_work_group_size() const override { return 1; }
};

} // namespace

std::vector<std::unique_ptr<Device>> enumerate_devices() {
    std::vector<std::unique_ptr<Device>> devs;
#ifdef BATTLEMAGE_USE_SYCL
    auto sycl_devs = enumerate_sycl_devices();
    for (auto& d : sycl_devs) {
        devs.push_back(std::move(d));
    }
#endif
    devs.push_back(std::make_unique<CPUDevice>());
    return devs;
}

std::unique_ptr<Device> select_best_device() {
    auto devs = enumerate_devices();
    if (devs.empty()) return nullptr;
    for (auto& d : devs) {
        if (d->type() == Device::Type::IntelBattlemage) return std::move(d);
    }
    for (auto& d : devs) {
        if (d->type() == Device::Type::IntelOther) return std::move(d);
    }
    return std::move(devs[0]);
}

std::string device_info(const Device& dev) {
    std::ostringstream os;
    os << "Device: " << dev.name() << "\n";
    os << "  Type: ";
    switch (dev.type()) {
        case Device::Type::CPU: os << "CPU"; break;
        case Device::Type::IntelBattlemage: os << "Intel Battlemage (Xe2-HPG)"; break;
        case Device::Type::IntelOther: os << "Intel Other"; break;
        default: os << "Unknown"; break;
    }
    os << "\n";
    os << "  Vendor ID: 0x" << std::hex << dev.vendor_id() << std::dec << "\n";
    os << "  Device ID: 0x" << std::hex << dev.device_id() << std::dec << "\n";
    if (!dev.driver_version().empty()) {
        os << "  Driver Version: " << dev.driver_version() << "\n";
    }
    os << "  Global Memory: " << dev.global_memory_size() << " bytes";
    if (dev.global_memory_size() >= 1024 * 1024) {
        os << " (" << (dev.global_memory_size() / (1024 * 1024)) << " MiB)";
    }
    os << "\n";
    os << "  Local Memory: " << dev.local_memory_size() << " bytes\n";
    os << "  Compute Units: " << dev.max_compute_units() << "\n";
    os << "  Max Work Group Size: " << dev.max_work_group_size() << "\n";
    os << "  Sub-group Size: " << dev.subgroup_size() << "\n";
    os << "  XMX Matrix Engine: " << (dev.has_xmx() ? "yes" : "no");
    if (dev.has_xmx() && dev.xmx_vector_size() > 0) {
        os << " (width " << dev.xmx_vector_size() << ")";
    }
    os << "\n";
    return os.str();
}

void device_synchronize() {
#ifdef BATTLEMAGE_USE_SYCL
    sycl_sync();
#endif
}

} // namespace battlemage
