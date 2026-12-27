#pragma once
// Several conversations share one GPU. Each runs in its own slot (its own recurrent state), and
// the engine does one step at a time, in the order the requests asked for it, so replies
// advance side by side.
#include "runtime/trex_engine.hpp"

#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <vector>

namespace trex {

// Tokens a slot's state holds, so a follow-up request that starts with them only needs to
// process what is new.
struct Session {
    std::vector<int32_t> fed;
};

class Scheduler {
    struct Card;
public:
    // One engine per GPU; every slot of every engine can hold one conversation.
    explicit Scheduler(const std::vector<TrexEngine*>& engines) : cards_(engines.size()) {
        for (size_t c = 0; c < engines.size(); ++c) {
            cards_[c].engine = engines[c];
            for (int i = 0; i < engines[c]->slots(); ++i) {
                Slot slot;
                slot.card = static_cast<int>(c);
                slot.local = i;
                slots_.push_back(std::move(slot));
            }
        }
    }

    // Exclusive use of one engine for one step, first come, first served.
    class Turn {
    public:
        explicit Turn(Scheduler& s, int slot = -1)
            : s_(s), card_(s.cards_[slot < 0 ? 0 : s.slots_[slot].card]) {
            {
                std::unique_lock<std::mutex> lock(s_.m_);
                const uint64_t ticket = card_.next_ticket++;
                s_.turn_free_.wait(lock, [&] { return card_.serving == ticket; });
            }
            cudaSetDevice(card_.engine->options().device); // each connection has its own thread
            if (slot >= 0) card_.engine->use_slot(s_.slots_[slot].local);
        }
        ~Turn() {
            { std::lock_guard<std::mutex> lock(s_.m_); card_.serving++; }
            s_.turn_free_.notify_all();
        }
        Turn(const Turn&) = delete;
        Turn& operator=(const Turn&) = delete;

    private:
        Scheduler& s_;
        Card& card_;
    };

    // One slot for one request. Waits while every slot is busy; prefers the slot that already
    // holds the start of this prompt, then the least busy GPU, then the slot unused longest.
    class Lease {
    public:
        Lease(Scheduler& s, const std::vector<int32_t>& prompt) : s_(s) {
            std::unique_lock<std::mutex> lock(s_.m_);
            s_.waiting_++;
            s_.slot_free_.wait(lock, [&] { return s_.idle_slots() > 0; });
            s_.waiting_--;
            size_t best_match = 0;
            int best_load = 0;
            for (int i = 0; i < static_cast<int>(s_.slots_.size()); ++i) {
                const Slot& slot = s_.slots_[i];
                if (slot.busy) continue;
                const std::vector<int32_t>& fed = slot.session.fed;
                const bool match = !fed.empty() && fed.size() < prompt.size() &&
                                   std::equal(fed.begin(), fed.end(), prompt.begin());
                const size_t length = match ? fed.size() : 0;
                const int load = s_.busy_on(slot.card);
                if (index_ < 0 || length > best_match ||
                    (length == best_match && (load < best_load ||
                        (load == best_load && slot.last_used < s_.slots_[index_].last_used)))) {
                    index_ = i;
                    best_match = length;
                    best_load = load;
                }
            }
            s_.slots_[index_].busy = true;
        }
        ~Lease() {
            {
                std::lock_guard<std::mutex> lock(s_.m_);
                s_.slots_[index_].busy = false;
                s_.slots_[index_].last_used = ++s_.clock_;
            }
            s_.slot_free_.notify_one();
        }
        Lease(const Lease&) = delete;
        Lease& operator=(const Lease&) = delete;

        int slot() const { return index_; }
        Session& session() { return s_.slots_[index_].session; }
        TrexEngine& engine() { return *s_.cards_[s_.slots_[index_].card].engine; }

    private:
        Scheduler& s_;
        int index_ = -1;
    };

    int slot_count() const { return static_cast<int>(slots_.size()); }
    int engine_count() const { return static_cast<int>(cards_.size()); }
    int busy_slots() { std::lock_guard<std::mutex> lock(m_); return static_cast<int>(slots_.size()) - idle_slots(); }
    int waiting() { std::lock_guard<std::mutex> lock(m_); return waiting_; }

    // Forget every slot that no request is using; returns how many were busy.
    int reset_idle() {
        int busy = 0;
        for (int i = 0; i < static_cast<int>(slots_.size()); ++i) {
            {
                std::lock_guard<std::mutex> lock(m_);
                if (slots_[i].busy) { busy++; continue; }
                slots_[i].busy = true; // keep requests off it while it is cleared
            }
            {
                Turn turn(*this, i);
                cards_[slots_[i].card].engine->reset();
            }
            std::lock_guard<std::mutex> lock(m_);
            slots_[i].session.fed.clear();
            slots_[i].busy = false;
            slot_free_.notify_one();
        }
        return busy;
    }

    // The first engine: its tokenizer and limits are the same on every GPU.
    TrexEngine& engine() { return *cards_[0].engine; }

private:
    struct Card {
        TrexEngine* engine = nullptr;
        uint64_t next_ticket = 0, serving = 0;
    };
    struct Slot {
        Session session;
        int card = 0, local = 0;
        bool busy = false;
        uint64_t last_used = 0;
    };
    int idle_slots() const {
        int n = 0;
        for (const Slot& slot : slots_) n += slot.busy ? 0 : 1;
        return n;
    }
    int busy_on(int card) const {
        int n = 0;
        for (const Slot& slot : slots_) n += slot.busy && slot.card == card ? 1 : 0;
        return n;
    }

    std::vector<Card> cards_;
    std::vector<Slot> slots_;
    std::mutex m_;
    std::condition_variable turn_free_, slot_free_;
    uint64_t clock_ = 0;
    int waiting_ = 0;
};
} // namespace trex