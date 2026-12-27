#pragma once

#ifdef BATTLEMAGE_USE_SYCL

#include <battlemage/device.h>
#include <memory>
#include <sycl/sycl.hpp>
#include <vector>

namespace battlemage {

// Returns the singleton in-order SYCL queue bound to the best Intel GPU.
// Throws std::runtime_error if no SYCL GPU is available.
sycl::queue& get_sycl_queue();

// Returns true if a usable SYCL GPU device (preferring Level Zero Battlemage) was found.
bool has_sycl_gpu();

// Blocks until all queued GPU work on the singleton queue finishes.
void sycl_sync();

// Returns a reusable device USM scratch buffer of at least `bytes` size.
// Owned by the singleton SYCLContext and freed safely before the queue shuts down.
void* get_sycl_scratch(std::size_t bytes);

// Enumerates SYCL GPU devices (prefers Level Zero to avoid OpenCL duplicates).
std::vector<std::unique_ptr<Device>> enumerate_sycl_devices();

} // namespace battlemage

#endif // BATTLEMAGE_USE_SYCL
