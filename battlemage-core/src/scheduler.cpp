#include <battlemage/scheduler.h>

namespace battlemage {

class ReferenceScheduler : public Scheduler {
public:
    int submit(const InferenceRequest& req) override {
        int id = static_cast<int>(requests_.size());
        requests_.push_back(req);
        responses_[id] = InferenceResponse{};
        return id;
    }

    void tick() override {
        for (std::size_t i = 0; i < requests_.size(); ++i) {
            int id = static_cast<int>(i);
            auto it = responses_.find(id);
            if (it == responses_.end()) continue;
            auto& resp = it->second;
            resp.output_tokens.push_back(0);
            resp.total_tokens++;
        }
    }

    bool is_complete(int req_id) const override {
        auto it = responses_.find(req_id);
        if (it == responses_.end()) return true;
        return it->second.total_tokens >= 10;
    }

    InferenceResponse take_response(int req_id) override {
        auto it = responses_.find(req_id);
        if (it == responses_.end()) return InferenceResponse{};
        InferenceResponse r = it->second;
        responses_.erase(it);
        return r;
    }

    std::size_t pending_requests() const override { return 0; }
    std::size_t active_requests() const override { return requests_.size(); }

private:
    std::vector<InferenceRequest> requests_;
    std::map<int, InferenceResponse> responses_;
};

} // namespace battlemage
