#pragma once

#include <battlemage/scheduler.h>
#include "runtime.h"

#include <cstddef>
#include <cstdint>
#include <deque>
#include <map>
#include <vector>

namespace battlemage {

// Iteration-level continuous batching scheduler backed by Runtime::forward_batch_paged.
// Mixes newly admitted prefill prompts with ongoing 1-token decode sequences in one GPU pass,
// gates admission on available physical KV pages, and reclaims pages immediately on completion.
class ContinuousBatchScheduler final : public Scheduler {
public:
    explicit ContinuousBatchScheduler(Runtime& runtime,
                                      std::size_t max_active_seqs = 8,
                                      std::int32_t eos_token = 2);

    int submit(const InferenceRequest& req) override;
    void tick() override;
    bool is_complete(int req_id) const override;
    InferenceResponse take_response(int req_id) override;

    std::size_t pending_requests() const override { return pending_.size(); }
    std::size_t active_requests() const override { return active_.size(); }
    std::size_t completed_requests() const { return completed_.size(); }

private:
    struct PendingItem {
        int req_id = 0;
        InferenceRequest req;
    };

    struct ActiveSlot {
        int req_id = 0;
        int seq_id = -1;
        bool is_prefill = true;
        std::int32_t last_token = 0;
        InferenceRequest req;
        InferenceResponse resp;
    };

    Runtime& runtime_;
    std::size_t max_active_seqs_;
    std::int32_t eos_token_;
    int next_req_id_ = 1;

    std::deque<PendingItem> pending_;
    std::vector<ActiveSlot> active_;
    std::map<int, InferenceResponse> completed_;
};

} // namespace battlemage
