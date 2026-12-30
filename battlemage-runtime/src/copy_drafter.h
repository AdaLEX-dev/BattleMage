#pragma once
// Zero-allocation multi-order open-addressed suffix copy drafter + history-only adaptive backoff
// for Qwen4-35B-A3B speculative decoding (SPEC_MODE=2/3).
//
// Algorithmic inspiration:
//   - itstxl/arcangel (MIT): server/inkling_server.py PromptLookupDrafter (copy-first dynamic ramp)
//   - SergiioB/xe-serve (Apache-2.0): src/qwen4_solospec.hpp (flat open-addressed multi-order table
//     with zero hot-path heap allocations + history-only adaptive backoff)

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace battlemage {

struct CopyDrafterConfig {
    int max_draft = 7;          // clamped to [1..31] (default 7 keeps graphed M=2..8; wide copy-verify uses up to 31)
    int table_bits = 16;        // 2^16 = 65,536 flat slots (~1.0 MiB)
    int hist_bits = 17;         // 2^17 = 131,072 token history ring (~512 KiB)
    int min_order = 4;          // minimum matching suffix order (higher avoids noise)
};

class CopySuffixDrafter {
public:
    static constexpr int kNumOrders = 5;
    static constexpr std::array<int, kNumOrders> kOrders = {16, 8, 6, 4, 3};
    static constexpr int kProbeWindow = 8;

    struct Entry {
        std::uint64_t key = 0;  // 0 = empty slot
        std::int32_t next_tok = -1;
        std::uint32_t stamp = 0;
        std::uint8_t order = 0;
    };

    explicit CopySuffixDrafter(CopyDrafterConfig cfg = {})
        : cfg_(sanitize(cfg)),
          table_mask_((std::size_t{1} << cfg_.table_bits) - 1u),
          hist_mask_((std::size_t{1} << cfg_.hist_bits) - 1u),
          table_(std::size_t{1} << cfg_.table_bits),
          hist_(std::size_t{1} << cfg_.hist_bits, -1) {}

    void reset() noexcept {
        std::fill(table_.begin(), table_.end(), Entry{});
        hist_len_ = 0;
        stamp_ = 0;
        cur_k_ = std::min(4, cfg_.max_draft);
        last_order_ = 0;
    }

    void set_max_draft(int max_draft) noexcept {
        cfg_.max_draft = std::clamp(max_draft, 1, 31);
        cur_k_ = std::clamp(cur_k_, 1, cfg_.max_draft);
    }

    void set_min_order(int min_order) noexcept {
        cfg_.min_order = std::clamp(min_order, 3, 16);
    }

    int cur_k() const noexcept { return cur_k_; }
    int last_order() const noexcept { return last_order_; }
    std::size_t observed_count() const noexcept { return hist_len_; }

    void ingest_prompt(const std::int32_t* tokens, std::size_t n) noexcept {
        if (!tokens || n == 0) return;
        for (std::size_t i = 0; i < n; ++i) append_and_learn(tokens[i]);
    }

    void observe_token(std::int32_t tok) noexcept {
        append_and_learn(tok);
    }

    void observe_tokens(const std::int32_t* tokens, std::size_t n) noexcept {
        if (!tokens || n == 0) return;
        for (std::size_t i = 0; i < n; ++i) append_and_learn(tokens[i]);
    }

    // Propose up to min(k_cap, cur_k_) continuation tokens following anchor_tok.
    // Caller must NOT have pushed anchor_tok into observed history yet.
    int propose(std::int32_t anchor_tok, int k_cap, std::vector<std::int32_t>& out_drafts) noexcept {
        out_drafts.clear();
        last_order_ = 0;
        const int lim = std::min({k_cap, cur_k_, cfg_.max_draft});
        if (lim <= 0) return 0;

        // Stack context tail: last 16 committed tokens + anchor_tok + up to 31 drafts = 48 ints max.
        std::int32_t ctx[16 + 1 + 31];
        int ctx_len = 0;
        const std::size_t keep = std::min<std::size_t>(hist_len_, 16u);
        for (std::size_t i = 0; i < keep; ++i) {
            ctx[ctx_len++] = hist_at(hist_len_ - keep + i);
        }
        ctx[ctx_len++] = anchor_tok;

        for (int step = 0; step < lim; ++step) {
            std::int32_t pred = -1;
            int matched_order = 0;
            if (!lookup_longest(ctx, ctx_len, cfg_.min_order, pred, matched_order) || pred < 0) {
                break;
            }
            if (step == 0) last_order_ = matched_order;
            if (step >= 2 && pred == out_drafts[static_cast<std::size_t>(step - 1)] &&
                pred == out_drafts[static_cast<std::size_t>(step - 2)]) {
                break;
            }
            out_drafts.push_back(pred);
            ctx[ctx_len++] = pred;
        }
        return static_cast<int>(out_drafts.size());
    }

    // Dynamic copy-width ramp adapted from itstxl/arcangel (MIT):
    // full match ramps up to max_draft; <50% acceptance shrinks toward 3.
    void record_copy_outcome(int drafted, int accepted) noexcept {
        if (drafted <= 0) return;
        if (accepted == drafted) {
            cur_k_ = std::min(cfg_.max_draft, std::max(cur_k_ + 2, drafted * 2));
        } else if (accepted * 2 < drafted) {
            cur_k_ = std::min(cfg_.max_draft, std::max(3, cur_k_ - 1));
        }
    }

private:
    static CopyDrafterConfig sanitize(CopyDrafterConfig cfg) noexcept {
        cfg.max_draft = std::clamp(cfg.max_draft, 1, 31);
        cfg.table_bits = std::clamp(cfg.table_bits, 10, 20);
        cfg.hist_bits = std::clamp(cfg.hist_bits, 12, 20);
        cfg.min_order = std::clamp(cfg.min_order, 3, 16);
        return cfg;
    }

    static std::uint64_t splitmix64(std::uint64_t x) noexcept {
        x += 0x9E3779B97F4A7C15ull;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
        return x ^ (x >> 31);
    }

    static std::uint64_t hash_suffix(const std::int32_t* ctx, int len, int order) noexcept {
        std::uint64_t h = 0x517CC1B727220A95ull ^ (static_cast<std::uint64_t>(order) * 0x9E3779B97F4A7C15ull);
        for (int i = len - order; i < len; ++i) {
            h = splitmix64(h ^ static_cast<std::uint64_t>(static_cast<std::uint32_t>(ctx[i])));
        }
        return h == 0 ? 1ull : h;
    }

    std::int32_t hist_at(std::size_t idx) const noexcept {
        return hist_[idx & hist_mask_];
    }

    void insert_entry(std::uint64_t key, std::int32_t next_tok, std::uint8_t order) noexcept {
        const std::size_t base = static_cast<std::size_t>(key) & table_mask_;
        std::size_t victim = base;
        std::uint32_t oldest = 0xFFFFFFFFu;
        for (int p = 0; p < kProbeWindow; ++p) {
            const std::size_t slot = (base + static_cast<std::size_t>(p)) & table_mask_;
            Entry& e = table_[slot];
            if (e.key == key && e.order == order) {
                e.next_tok = next_tok;
                e.stamp = ++stamp_;
                return;
            }
            if (e.key == 0) {
                e.key = key;
                e.next_tok = next_tok;
                e.stamp = ++stamp_;
                e.order = order;
                return;
            }
            if (e.stamp < oldest) {
                oldest = e.stamp;
                victim = slot;
            }
        }
        table_[victim] = Entry{key, next_tok, ++stamp_, order};
    }

    void append_and_learn(std::int32_t tok) noexcept {
        // Index prior suffixes predicting `tok` before appending `tok`.
        if (hist_len_ >= 3u) {
            std::int32_t tail[16];
            const std::size_t avail = std::min<std::size_t>(hist_len_, 16u);
            for (std::size_t i = 0; i < avail; ++i) {
                tail[i] = hist_at(hist_len_ - avail + i);
            }
            for (int order : kOrders) {
                if (static_cast<std::size_t>(order) <= avail) {
                    const std::uint64_t k = hash_suffix(tail, static_cast<int>(avail), order);
                    insert_entry(k, tok, static_cast<std::uint8_t>(order));
                }
            }
        }
        hist_[hist_len_ & hist_mask_] = tok;
        ++hist_len_;
    }

    bool lookup_longest(const std::int32_t* ctx, int ctx_len, int min_order,
                        std::int32_t& out_tok, int& out_order) const noexcept {
        for (int order : kOrders) {
            if (order < min_order || order > ctx_len) continue;
            const std::uint64_t key = hash_suffix(ctx, ctx_len, order);
            const std::size_t base = static_cast<std::size_t>(key) & table_mask_;
            std::int32_t best_tok = -1;
            std::uint32_t best_stamp = 0;
            bool found = false;
            for (int p = 0; p < kProbeWindow; ++p) {
                const Entry& e = table_[(base + static_cast<std::size_t>(p)) & table_mask_];
                if (e.key == 0) break;
                if (e.key == key && e.order == static_cast<std::uint8_t>(order) && e.stamp >= best_stamp) {
                    best_stamp = e.stamp;
                    best_tok = e.next_tok;
                    found = true;
                }
            }
            if (found && best_tok >= 0) {
                out_tok = best_tok;
                out_order = order;
                return true;
            }
        }
        return false;
    }

    CopyDrafterConfig cfg_;
    std::size_t table_mask_;
    std::size_t hist_mask_;
    std::vector<Entry> table_;
    std::vector<std::int32_t> hist_;
    std::size_t hist_len_ = 0;
    std::uint32_t stamp_ = 0;
    int cur_k_ = 4;
    int last_order_ = 0;
};

}  // namespace battlemage
