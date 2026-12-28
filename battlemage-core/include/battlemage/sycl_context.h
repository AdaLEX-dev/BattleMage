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

// Graph-capture support: sets a byte offset applied inside get_sycl_scratch so concurrent
// kernel invocations during command_graph recording receive disjoint scratch regions.
// Returns the previous offset (pass 0 when done recording).
std::size_t set_sycl_scratch_offset(std::size_t offset_bytes);
void ensure_sycl_scratch_capacity(std::size_t bytes);
std::size_t sycl_scratch_capacity();

// Enables per-call automatic bump allocation inside the scratch buffer so every kernel
// recorded into a command_graph receives a distinct scratch slice. `reserve_bytes` is the
// minimum scratch capacity to pre-allocate (grows if needed before recording begins).
void sycl_scratch_begin_bump(std::size_t reserve_bytes);
std::size_t sycl_scratch_end_bump();

// Enumerates SYCL GPU devices (prefers Level Zero to avoid OpenCL duplicates).
std::vector<std::unique_ptr<Device>> enumerate_sycl_devices();

} // namespace battlemage

#endif // BATTLEMAGE_USE_SYCL
