#include "batch_scheduler.h"

#include <algorithm>
#include <chrono>
#include <iostream>

namespace battlemage {

namespace {

std::int32_t sample_next_token(const std::vector<float>& logits, const InferenceRequest& req) {
    if (logits.empty()) return 0;
    if (req.temperature <= 0.0f) {
        auto it = std::max_element(logits.begin(), logits.end());
        return static_cast<std::int32_t>(std::distance(logits.begin(), it));
    }
    SamplingParams p;
    p.temperature = req.temperature;
    p.top_p = req.top_p;
    return sample_token(logits.data(), static_cast<int>(logits.size()), p);
}

} // namespace

ContinuousBatchScheduler::ContinuousBatchScheduler(Runtime& runtime,
                                                   std::size_t max_active_seqs,
                                                   std::int32_t eos_token)
    : runtime_(runtime),
      max_active_seqs_(std::max<std::size_t>(1, max_active_seqs)),
      eos_token_(eos_token) {}

int ContinuousBatchScheduler::submit(const InferenceRequest& req) {
    int id = next_req_id_++;
    pending_.push_back(PendingItem{id, req});
    return id;
}

void ContinuousBatchScheduler::tick() {
    // 1. Admit pending requests while slots and physical KV pages allow
    const std::size_t page_tokens = std::max<std::size_t>(1, runtime_.kv_page_tokens());
    std::size_t reserved_pages = 0;
    for (const auto& slot : active_) {
        if (!slot.is_prefill && (runtime_.sequence_length(slot.seq_id) % page_tokens == 0)) {
            ++reserved_pages;
        }
    }

    while (active_.size() < max_active_seqs_ && !pending_.empty()) {
        const auto& front = pending_.front();
        if (front.req.input_tokens.empty()) {
            completed_[front.req_id] = InferenceResponse{};
            pending_.pop_front();
            continue;
        }
        const std::size_t prompt_pages = (front.req.input_tokens.size() + page_tokens - 1) / page_tokens;
        const std::size_t free_pages = runtime_.kv_free_pages();
        if (prompt_pages + reserved_pages > free_pages) {
            break;
        }

        int seq_id = runtime_.create_sequence();
        if (seq_id < 0) {
            break;
        }

        ActiveSlot slot;
        slot.req_id = front.req_id;
        slot.seq_id = seq_id;
        slot.is_prefill = true;
        slot.req = front.req;
        active_.push_back(std::move(slot));
        reserved_pages += prompt_pages;
        pending_.pop_front();
    }

    if (active_.empty()) {
        return;
    }

    // 2. Build unified mixed prefill + decode batch window
    BatchStepInput batch;
    batch.seq_ids.reserve(active_.size());
    batch.token_chunks.reserve(active_.size());

    for (const auto& slot : active_) {
        batch.seq_ids.push_back(slot.seq_id);
        if (slot.is_prefill) {
            batch.token_chunks.push_back(slot.req.input_tokens);
        } else {
            batch.token_chunks.push_back({slot.last_token});
        }
    }

    auto t0 = std::chrono::high_resolution_clock::now();
    std::vector<std::vector<float>> logits_per_seq;
    bool ok = runtime_.forward_batch_paged(batch, logits_per_seq);
    auto t1 = std::chrono::high_resolution_clock::now();
    double step_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    if (!ok || logits_per_seq.size() != active_.size()) {
        std::cerr << "ContinuousBatchScheduler: forward_batch_paged failed\n";
        return;
    }

    // 3. Sample per slot and reclaim finished sequences immediately
    std::vector<ActiveSlot> next_active;
    next_active.reserve(active_.size());

    for (std::size_t i = 0; i < active_.size(); ++i) {
        auto& slot = active_[i];
        if (slot.is_prefill) {
            slot.resp.prefill_ms += step_ms;
            slot.is_prefill = false;
        } else {
            slot.resp.decode_ms += step_ms;
        }

        std::int32_t next_tok = sample_next_token(logits_per_seq[i], slot.req);
        slot.last_token = next_tok;
        slot.resp.output_tokens.push_back(next_tok);
        slot.resp.total_tokens++;

        bool done = (next_tok == eos_token_) ||
                    (static_cast<std::int32_t>(slot.resp.output_tokens.size()) >= slot.req.max_tokens);
        if (done) {
            runtime_.free_sequence(slot.seq_id);
            completed_[slot.req_id] = std::move(slot.resp);
        } else {
            next_active.push_back(std::move(slot));
        }
    }

    active_ = std::move(next_active);
}

bool ContinuousBatchScheduler::is_complete(int req_id) const {
    return completed_.find(req_id) != completed_.end();
}

InferenceResponse ContinuousBatchScheduler::take_response(int req_id) {
    auto it = completed_.find(req_id);
    if (it == completed_.end()) return InferenceResponse{};
    InferenceResponse r = std::move(it->second);
    completed_.erase(it);
    return r;
}

} // namespace battlemage
