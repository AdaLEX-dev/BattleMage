#pragma once

#include <cstdint>
#include <vector>
#include <string>

namespace battlemage {

// Inference request: one prompt + generation config
struct InferenceRequest {
    std::string model_path;
    std::string prompt;
    std::vector<std::int32_t> input_tokens;
    std::int32_t max_tokens = 128;
    float temperature = 0.7f;
    float top_p = 0.9f;
};

// Inference response
struct InferenceResponse {
    std::vector<std::int32_t> output_tokens;
    std::string text;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    std::uint64_t total_tokens = 0;
};

// Scheduler: manages request queue, continuous batching, KV cache allocation
class Scheduler {
public:
    Scheduler() = default;
    virtual ~Scheduler() = default;

    // Submit a request; returns request id
    virtual int submit(const InferenceRequest& req) = 0;

    // Tick: advance the scheduler by one decode step
    virtual void tick() = 0;

    // Check if a request is complete
    virtual bool is_complete(int req_id) const = 0;

    // Retrieve a completed response
    virtual InferenceResponse take_response(int req_id) = 0;

    virtual std::size_t pending_requests() const = 0;
    virtual std::size_t active_requests() const = 0;
};

} // namespace battlemage
