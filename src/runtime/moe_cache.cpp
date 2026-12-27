#include "runtime/moe_cache.hpp"
#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <numeric>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#include "core/os_file.hpp"

namespace trex {

MoECache::~MoECache() {
    destroy();
}

void MoECache::destroy() {
    if (d_cache_) { cudaFree(d_cache_); d_cache_ = nullptr; }
    if (d_stage_) { cudaFree(d_stage_); d_stage_ = nullptr; }
    if (h_bounce_) { cudaFreeHost(h_bounce_); h_bounce_ = nullptr; }
    for (auto& ev : bounce_ev_) if (ev) { cudaEventDestroy(ev); ev = nullptr; }
    copier_.reset();
    bounce_next_ = 0;
    cache_bytes_ = 0;
    stage_bytes_ = 0;
    bounce_cap_ = 0;
    cached_count_ = 0;
}

bool MoECache::init(
    const std::vector<MoELayerHost>& layers,
    size_t total_budget_bytes,
    size_t max_slab_bytes,
    int topk,
    cudaStream_t dma_stream,
    const std::string& profile_path
) {
    destroy();
    layers_ = &layers;
    n_layers_ = static_cast<int>(layers.size());
    E_ = n_layers_ > 0 ? static_cast<int>(layers[0].experts.size()) : 512;
    topk_ = topk;
    max_slab_bytes_ = (max_slab_bytes + 255u) & ~size_t(255u);

    // 16-slot staging ring (~42.7 MiB)
    stage_bytes_ = size_t(STAGE_SLOTS) * max_slab_bytes_;
    if (cudaMalloc(&d_stage_, stage_bytes_) != cudaSuccess) {
        std::fprintf(stderr, "[moe_cache] cudaMalloc(%.1f MiB) staging failed\n", stage_bytes_ / 1048576.0);
        return false;
    }

    bool need_bounce = false;
    for (const auto& ml : layers) if (!ml.pinned) { need_bounce = true; break; }
    if (need_bounce) {
        bounce_cap_ = stage_bytes_;
        if (cudaHostAlloc(reinterpret_cast<void**>(&h_bounce_), bounce_cap_ * BOUNCE_REGIONS, cudaHostAllocDefault) != cudaSuccess) {
            (void)cudaGetLastError();
            h_bounce_ = nullptr;
            bounce_cap_ = 0;
        } else {
            for (auto& ev : bounce_ev_) cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
            copier_ = std::make_unique<CopyThreads>(CopyThreads::default_threads() - 1);
        }
    }

    heat_.assign(n_layers_, std::vector<float>(E_, 0.0f));
    bool loaded_prof = false;
    if (!profile_path.empty()) {
        loaded_prof = load_profile(profile_path);
        if (loaded_prof) std::printf("[moe_cache] Loaded heat profile from %s\n", profile_path.c_str());
    }
    if (!loaded_prof) {
        // Leave heat_ at 0.0f for all experts; init_priority is only used for warm_preload ordering.
        // (Setting 0.5 + 0.1*prio here previously blocked active challengers via the hysteresis gate.)
    }

    size_t cache_budget = (total_budget_bytes > stage_bytes_) ? (total_budget_bytes - stage_bytes_) : 0;
    if (n_layers_ > 0 && cache_budget >= size_t(n_layers_) * max_slab_bytes_) {
        size_t per_layer = (cache_budget / size_t(n_layers_)) & ~size_t(255u);
        // Never reserve more than one layer's experts can fill (matters on 24/32 GB cards).
        size_t layer_need = 0;
        for (const auto& ml : layers) {
            size_t sum = 0;
            for (const auto& em : ml.experts) sum += em.slab_bytes;
            layer_need = std::max(layer_need, (sum + 255u) & ~size_t(255u));
        }
        per_layer = std::min(per_layer, layer_need);
        // cudaMalloc can fail below the reported free size; shrink until it fits.
        while (per_layer >= max_slab_bytes_) {
            cache_bytes_ = per_layer * size_t(n_layers_);
            if (cudaMalloc(&d_cache_, cache_bytes_) == cudaSuccess) break;
            (void)cudaGetLastError();
            d_cache_ = nullptr;
            per_layer = (per_layer - per_layer / 8) & ~size_t(255u);
        }
        if (!d_cache_) cache_bytes_ = 0;
        if (d_cache_) {
            layer_base_.resize(n_layers_);
            layer_cap_.resize(n_layers_, static_cast<uint32_t>(per_layer));
            e2off_.assign(n_layers_, std::vector<int32_t>(E_, -1));
            prev_.assign(n_layers_, std::vector<int16_t>(E_, -1));
            next_.assign(n_layers_, std::vector<int16_t>(E_, -1));
            head_.assign(n_layers_, -1);
            tail_.assign(n_layers_, -1);
            free_.resize(n_layers_);
            for (int mi = 0; mi < n_layers_; ++mi) {
                layer_base_[mi] = d_cache_ + size_t(mi) * per_layer;
                free_[mi].push_back({ 0u, static_cast<uint32_t>(per_layer) });
            }
        }
    }

    if (d_cache_ && dma_stream) {
        warm_preload(dma_stream, loaded_prof);
    }

    std::printf("[moe_cache] VRAM cache=%.1f MiB (%.1f MiB/layer, %d preloaded) + staging=%.1f MiB%s\n",
        cache_bytes_ / 1048576.0,
        (n_layers_ && cache_bytes_) ? (cache_bytes_ / (1048576.0 * n_layers_)) : 0.0,
        cached_count_,
        stage_bytes_ / 1048576.0,
        h_bounce_ ? " + pinned bounce" : "");
    return true;
}

uint8_t* MoECache::borrow(size_t bytes) {
    if (!d_cache_ || bytes > cache_bytes_) return nullptr;
    cudaDeviceSynchronize(); // copies into the cache may still be in flight
    for (int mi = 0; mi < n_layers_; ++mi) {
        std::fill(e2off_[mi].begin(), e2off_[mi].end(), -1);
        std::fill(prev_[mi].begin(), prev_[mi].end(), int16_t(-1));
        std::fill(next_[mi].begin(), next_[mi].end(), int16_t(-1));
        head_[mi] = tail_[mi] = -1;
        free_[mi].assign(1, { 0u, layer_cap_[mi] });
    }
    cached_count_ = 0;
    return d_cache_;
}
void MoECache::warm_preload(cudaStream_t dma_stream, bool loaded_profile) {
    auto t0 = std::chrono::steady_clock::now();
    std::vector<int> order(E_);
    for (int mi = 0; mi < n_layers_; ++mi) {
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            float pa = loaded_profile ? heat_[mi][a] : (*layers_)[mi].experts[a].init_priority;
            float pb = loaded_profile ? heat_[mi][b] : (*layers_)[mi].experts[b].init_priority;
            if (pa != pb) return pa > pb;
            return a < b;
        });
        const auto& ml = (*layers_)[mi];
        for (int e : order) {
            const auto& em = ml.experts[e];
            int32_t off = alloc_gap(mi, em.slab_bytes);
            if (off < 0) continue; // try smaller expert to pack tightly
            e2off_[mi][e] = off;
            if (!loaded_profile) heat_[mi][e] = 0.01f;
            lru_push_head(mi, e);
            cached_count_++;
            if (ml.pinned) {
                cudaMemcpyAsync(layer_base_[mi] + off, ml.data + em.slab_off, em.slab_bytes, cudaMemcpyHostToDevice, dma_stream);
            } else {
                cudaMemcpy(layer_base_[mi] + off, ml.data + em.slab_off, em.slab_bytes, cudaMemcpyHostToDevice);
            }
        }
    }
    cudaStreamSynchronize(dma_stream);
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[moe_cache] Warm-preloaded %d hottest experts in %.1f ms\n", cached_count_, ms);
}

void MoECache::step_decay(float decay) {
    for (int mi = 0; mi < n_layers_; ++mi) {
        auto& h = heat_[mi];
        for (int e = 0; e < E_; ++e) h[e] *= decay;
    }
}

void MoECache::lru_unlink(int mi, int e) {
    int16_t p = prev_[mi][e], nx = next_[mi][e];
    if (p >= 0) next_[mi][p] = nx; else head_[mi] = nx;
    if (nx >= 0) prev_[mi][nx] = p; else tail_[mi] = p;
    prev_[mi][e] = next_[mi][e] = -1;
}

void MoECache::lru_push_head(int mi, int e) {
    int16_t h = head_[mi];
    prev_[mi][e] = -1;
    next_[mi][e] = h;
    if (h >= 0) prev_[mi][h] = static_cast<int16_t>(e); else tail_[mi] = static_cast<int16_t>(e);
    head_[mi] = static_cast<int16_t>(e);
}

void MoECache::lru_touch(int mi, int e) {
    if (head_[mi] == e) return;
    lru_unlink(mi, e);
    lru_push_head(mi, e);
}

void MoECache::free_gap(int mi, uint32_t off, uint32_t size) {
    auto& fv = free_[mi];
    size_t pos = 0;
    while (pos < fv.size() && fv[pos].off < off) ++pos;
    fv.insert(fv.begin() + static_cast<ptrdiff_t>(pos), Gap{ off, size });
    if (pos + 1 < fv.size() && fv[pos].off + fv[pos].size == fv[pos + 1].off) {
        fv[pos].size += fv[pos + 1].size;
        fv.erase(fv.begin() + static_cast<ptrdiff_t>(pos + 1));
    }
    if (pos > 0 && fv[pos - 1].off + fv[pos - 1].size == fv[pos].off) {
        fv[pos - 1].size += fv[pos].size;
        fv.erase(fv.begin() + static_cast<ptrdiff_t>(pos));
    }
}

int32_t MoECache::alloc_gap(int mi, uint32_t need) {
    auto& fv = free_[mi];
    for (size_t i = 0; i < fv.size(); ++i) {
        if (fv[i].size >= need) {
            uint32_t off = fv[i].off;
            if (fv[i].size == need) fv.erase(fv.begin() + static_cast<ptrdiff_t>(i));
            else { fv[i].off += need; fv[i].size -= need; }
            return static_cast<int32_t>(off);
        }
    }
    return -1;
}

void MoECache::evict_one(int mi, int e) {
    uint32_t off = static_cast<uint32_t>(e2off_[mi][e]);
    uint32_t sz = (*layers_)[mi].experts[e].slab_bytes;
    e2off_[mi][e] = -1;
    lru_unlink(mi, e);
    free_gap(mi, off, sz);
    cached_count_--;
    evicts_++;
}

bool MoECache::try_admit_heat_gated(
    int mi, int e, uint32_t need, const int32_t* protect_ids, int n_protect, int32_t& out_off
) {
    if (!d_cache_ || need > layer_cap_[mi]) return false;

    out_off = alloc_gap(mi, need);
    if (out_off >= 0) {
        e2off_[mi][e] = out_off;
        lru_push_head(mi, e);
        cached_count_++;
        return true;
    }

    auto is_protected = [&](int cand) {
        for (int j = 0; j < n_protect; ++j) if (protect_ids[j] == cand) return true;
        return false;
    };

    const float e_heat = heat_[mi][e];
    // Bypass only when every non-protected cached expert is far hotter than the challenger.
    const float gate = e_heat * 2.0f;
    struct Vic { int id; float h; int lru; };
    Vic vics[64];
    int nv = 0;
    float min_h = FLT_MAX;
    for (int cur = tail_[mi]; cur >= 0 && nv < 64; cur = prev_[mi][cur]) {
        if (!is_protected(cur)) {
            float h = heat_[mi][cur];
            vics[nv] = { cur, h, nv };
            if (h < min_h) min_h = h;
            nv++;
        }
    }
    if (nv == 0 || min_h > gate) return false;
    std::sort(vics, vics + nv, [](const Vic& a, const Vic& b) {
        return (a.h != b.h) ? (a.h < b.h) : (a.lru < b.lru);
    });

    auto span_with_gaps = [&](uint32_t off, uint32_t sz) -> std::pair<uint32_t, uint32_t> {
        uint32_t lo = off, hi = off + sz;
        for (const auto& g : free_[mi]) {
            if (g.off + g.size == off) lo = g.off;
            if (g.off == off + sz)     hi = g.off + g.size;
        }
        return { lo, hi };
    };

    auto commit_insert = [&](int32_t off) {
        e2off_[mi][e] = off;
        lru_push_head(mi, e);
        cached_count_++;
    };

    // Pass 1 (single-victim zero-frag): coldest eligible victim whose merged span fits `need`.
    for (int k = 0; k < nv && vics[k].h <= gate; ++k) {
        int vid = vics[k].id;
        uint32_t off = static_cast<uint32_t>(e2off_[mi][vid]);
        uint32_t sz  = (*layers_)[mi].experts[vid].slab_bytes;
        auto sp = span_with_gaps(off, sz);
        if (sp.second - sp.first >= need) {
            evict_one(mi, vid);
            out_off = alloc_gap(mi, need);
            if (out_off >= 0) {
                commit_insert(out_off);
                return true;
            }
            break;
        }
    }

    // Pass 2 (adjacent-pair zero-frag for 2.5-2.67 MB slabs): pick pair with lowest max heat.
    struct VicOff { int id; float h; uint32_t off; uint32_t sz; };
    VicOff elig[64];
    int ne = 0;
    for (int k = 0; k < nv && vics[k].h <= gate; ++k) {
        int vid = vics[k].id;
        if (e2off_[mi][vid] < 0) continue;
        elig[ne++] = { vid, vics[k].h,
                       static_cast<uint32_t>(e2off_[mi][vid]),
                       (*layers_)[mi].experts[vid].slab_bytes };
    }
    if (ne >= 2) {
        std::sort(elig, elig + ne, [](const VicOff& a, const VicOff& b) { return a.off < b.off; });
        int best_i = -1;
        float best_max_h = FLT_MAX;
        for (int i = 0; i + 1 < ne; ++i) {
            auto sa = span_with_gaps(elig[i].off, elig[i].sz);
            auto sb = span_with_gaps(elig[i + 1].off, elig[i + 1].sz);
            if (sa.second >= sb.first && (sb.second - sa.first) >= need) {
                float mh = std::max(elig[i].h, elig[i + 1].h);
                if (mh < best_max_h) {
                    best_max_h = mh;
                    best_i = i;
                }
            }
        }
        if (best_i >= 0) {
            evict_one(mi, elig[best_i].id);
            evict_one(mi, elig[best_i + 1].id);
            out_off = alloc_gap(mi, need);
            if (out_off >= 0) {
                commit_insert(out_off);
                return true;
            }
        }
    }

    // Pass 3 (rare fallback): evict up to 6 coldest eligible victims until a gap fits.
    int max_ev = std::min(6, nv);
    for (int k = 0; k < max_ev; ++k) {
        if (vics[k].h > gate) break;
        if (e2off_[mi][vics[k].id] < 0) continue;
        evict_one(mi, vics[k].id);
        out_off = alloc_gap(mi, need);
        if (out_off >= 0) {
            commit_insert(out_off);
            return true;
        }
    }
    return false;
}

void MoECache::fill_descs(const uint8_t* d_slab, const ExpertHostMeta& em, int tok_idx, ExpertDescW1& d1, ExpertDescW2& d2) const {
    d1.ptr     = d_slab + em.off_w1_soa;
    d1.alpha   = reinterpret_cast<const float*>(d_slab + em.off_w1_alpha);
    d1.rate_id = em.w1_rid;
    d1.w1_seed = em.w1_seed;
    d1.tok_idx = tok_idx;

    d2.ptr     = d_slab + em.off_w2_soa;
    d2.shifts  = d_slab + em.off_w2_shifts;
    d2.alpha   = reinterpret_cast<const float*>(d_slab + em.off_w2_alpha);
    d2.rate_id = em.w2_rid;
}

void MoECache::fill_descs_v2(const uint8_t* d_slab, const ExpertHostMeta& em, int tok_idx, ExpertDescV2W1& d1, ExpertDescV2W2& d2) const {
    d1.tiles   = d_slab + em.off_w1_soa;
    d1.su      = reinterpret_cast<const __half*>(d_slab + em.off_w1_alpha);
    d1.sv      = reinterpret_cast<const __half*>(d_slab + em.off_w1_sv);
    d1.rate_id = em.w1_rid;
    d1.l_bits  = em.w1_lbits;
    d1.tok_idx = tok_idx;

    d2.tiles   = d_slab + em.off_w2_soa;
    d2.su      = reinterpret_cast<const __half*>(d_slab + em.off_w2_shifts);
    d2.sv      = reinterpret_cast<const __half*>(d_slab + em.off_w2_alpha);
    d2.rate_id = em.w2_rid;
    d2.l_bits  = em.w2_lbits;
}

const uint8_t* MoECache::lookup_and_touch(int mi, int e, bool add_heat) {
    if (add_heat) heat_[mi][e] += 1.0f;
    if (d_cache_ && e2off_[mi][e] >= 0) {
        lru_touch(mi, e);
        hits_++;
        return layer_base_[mi] + e2off_[mi][e];
    }
    return nullptr;
}

namespace {
constexpr size_t COPY_PIECE = 256u << 10;
} // namespace

bool MoECache::stage_misses_async(
    int mi, const int32_t* miss_ids, int n, const int32_t* protect_ids, int n_protect,
    const uint8_t** out_ptrs, cudaStream_t dma_stream, cudaEvent_t dma_done,
    int slot_base, bool allow_admit
) {
    const auto& ml = (*layers_)[mi];
    int stage_slot = slot_base;
    size_t bounce_off = 0;
    uint8_t* bounce = nullptr;
    int region = -1;
    if (!ml.pinned && h_bounce_) {
        region = bounce_next_;
        bounce_next_ = (bounce_next_ + 1) % BOUNCE_REGIONS;
        cudaEventSynchronize(bounce_ev_[region]); // no-op until first recorded
        bounce = h_bounce_ + size_t(region) * bounce_cap_;
    }
#ifdef _WIN32
    // File-mapped layers: ask for all missing experts in one request, so the drive
    // reads them together instead of one page fault at a time.
    if (!ml.pinned && n > 0 && n <= 64) {
        WIN32_MEMORY_RANGE_ENTRY ranges[64];
        for (int i = 0; i < n; ++i) {
            const auto& em = ml.experts[miss_ids[i]];
            ranges[i] = { ml.data + em.slab_off, em.slab_bytes };
        }
        PrefetchVirtualMemory(GetCurrentProcess(), static_cast<ULONG_PTR>(n), ranges, 0);
    }
#else
    if (!ml.pinned) {
        for (int i = 0; i < n; ++i) {
            const auto& em = ml.experts[miss_ids[i]];
            os::prefetch(ml.data + em.slab_off, em.slab_bytes);
        }
    }
#endif

    struct Dma { uint8_t* dst; const uint8_t* src; size_t n; };
    std::vector<CopyPiece> pieces;
    std::vector<Dma> bounced; // issued once the bounce buffer is filled

    for (int i = 0; i < n; ++i) {
        int e = miss_ids[i];
        const auto& em = ml.experts[e];
        const uint8_t* h_src = ml.data + em.slab_off;
        misses_++;

        int32_t off = -1;
        uint8_t* d_dst = nullptr;
        if (allow_admit && try_admit_heat_gated(mi, e, em.slab_bytes, protect_ids, n_protect, off)) {
            d_dst = layer_base_[mi] + off;
        } else {
            staged_bypass_++;
            d_dst = d_stage_ + size_t(stage_slot++) * max_slab_bytes_;
        }

        if (ml.pinned) {
            cudaMemcpyAsync(d_dst, h_src, em.slab_bytes, cudaMemcpyHostToDevice, dma_stream);
        } else if (bounce && bounce_off + em.slab_bytes <= bounce_cap_) {
            for (size_t at = 0; at < em.slab_bytes; at += COPY_PIECE)
                pieces.push_back({ bounce + bounce_off + at, h_src + at, std::min<size_t>(COPY_PIECE, em.slab_bytes - at) });
            bounced.push_back({ d_dst, bounce + bounce_off, em.slab_bytes });
            bounce_off += em.slab_bytes;
        } else {
            // Stay ordered behind the waits already queued on the DMA stream.
            cudaStreamSynchronize(dma_stream);
            cudaMemcpy(d_dst, h_src, em.slab_bytes, cudaMemcpyHostToDevice);
        }
        out_ptrs[i] = d_dst;
    }

    if (!pieces.empty()) {
        copier_->run(pieces.data(), static_cast<int>(pieces.size()));
        for (const auto& d : bounced) cudaMemcpyAsync(d.dst, d.src, d.n, cudaMemcpyHostToDevice, dma_stream);
    }

    if (region >= 0) cudaEventRecord(bounce_ev_[region], dma_stream);
    cudaEventRecord(dma_done, dma_stream);
    (void)cudaStreamQuery(dma_stream);
    return true;
}

bool MoECache::prepare_experts_async(
    int mi, const int32_t* h_ids, int n, ExpertDescW1* h_out_w1, ExpertDescW2* h_out_w2,
    cudaStream_t dma_stream, cudaEvent_t dma_done
) {
    const auto& ml = (*layers_)[mi];
    int32_t miss_ids[16];
    int miss_pos[16];
    const uint8_t* miss_ptrs[16];
    int n_miss = 0;

    for (int i = 0; i < n; ++i) {
        int e = h_ids[i];
        const uint8_t* dp = lookup_and_touch(mi, e, true);
        if (dp) {
            fill_descs(dp, ml.experts[e], 0, h_out_w1[i], h_out_w2[i]);
        } else {
            miss_ids[n_miss] = e;
            miss_pos[n_miss] = i;
            n_miss++;
        }
    }

    if (n_miss > 0) {
        stage_misses_async(mi, miss_ids, n_miss, h_ids, n, miss_ptrs, dma_stream, dma_done);
        for (int j = 0; j < n_miss; ++j) {
            int i = miss_pos[j];
            fill_descs(miss_ptrs[j], ml.experts[h_ids[i]], 0, h_out_w1[i], h_out_w2[i]);
        }
    } else {
        cudaEventRecord(dma_done, dma_stream);
    }
    return true;
}

int MoECache::plan_experts_v2(
    int mi, const int32_t* h_ids, int n, bool* hit_flags,
    ExpertDescV2W1* h_hit_w1, ExpertDescV2W2* h_hit_w2, int32_t* miss_ids
) {
    const auto& ml = (*layers_)[mi];
    int nh = 0, nm = 0;
    for (int i = 0; i < n; ++i) {
        int e = h_ids[i];
        const uint8_t* dp = lookup_and_touch(mi, e, true);
        if (hit_flags) hit_flags[i] = (dp != nullptr);
        if (dp) {
            fill_descs_v2(dp, ml.experts[e], 0, h_hit_w1[nh], h_hit_w2[nh]);
            nh++;
        } else {
            miss_ids[nm++] = e;
        }
    }
    return nm;
}

bool MoECache::stage_miss_experts_v2(
    int mi, const int32_t* protect_ids, int n_protect,
    const int32_t* miss_ids, int n_miss,
    ExpertDescV2W1* h_miss_w1, ExpertDescV2W2* h_miss_w2,
    cudaStream_t dma_stream, cudaEvent_t dma_done
) {
    const auto& ml = (*layers_)[mi];
    const uint8_t* miss_ptrs[16];
    if (n_miss > 0) {
        stage_misses_async(mi, miss_ids, n_miss, protect_ids, n_protect,
                           miss_ptrs, dma_stream, dma_done, 0);
        for (int j = 0; j < n_miss; ++j) {
            fill_descs_v2(miss_ptrs[j], ml.experts[miss_ids[j]], 0, h_miss_w1[j], h_miss_w2[j]);
        }
    } else {
        cudaEventRecord(dma_done, dma_stream);
    }
    return true;
}

bool MoECache::prepare_experts_v2_async(
    int mi, const int32_t* h_ids, int n, ExpertDescV2W1* h_out_w1, ExpertDescV2W2* h_out_w2,
    cudaStream_t dma_stream, cudaEvent_t dma_done, bool* hit_flags
) {
    const auto& ml = (*layers_)[mi];
    int32_t miss_ids[16];
    int miss_pos[16];
    const uint8_t* miss_ptrs[16];
    int n_miss = 0;

    for (int i = 0; i < n; ++i) {
        int e = h_ids[i];
        const uint8_t* dp = lookup_and_touch(mi, e, true);
        if (hit_flags) hit_flags[i] = (dp != nullptr);
        if (dp) {
            fill_descs_v2(dp, ml.experts[e], 0, h_out_w1[i], h_out_w2[i]);
        } else {
            miss_ids[n_miss] = e;
            miss_pos[n_miss] = i;
            n_miss++;
        }
    }

    if (n_miss > 0) {
        stage_misses_async(mi, miss_ids, n_miss, h_ids, n, miss_ptrs, dma_stream, dma_done);
        for (int j = 0; j < n_miss; ++j) {
            int i = miss_pos[j];
            fill_descs_v2(miss_ptrs[j], ml.experts[h_ids[i]], 0, h_out_w1[i], h_out_w2[i]);
        }
    } else {
        cudaEventRecord(dma_done, dma_stream);
    }
    return true;
}

bool MoECache::save_profile(const std::string& path) const {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    uint32_t hdr[2] = { static_cast<uint32_t>(n_layers_), static_cast<uint32_t>(E_) };
    f.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
    for (int mi = 0; mi < n_layers_; ++mi) {
        f.write(reinterpret_cast<const char*>(heat_[mi].data()), heat_[mi].size() * sizeof(float));
    }
    return f.good();
}

bool MoECache::load_profile(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    uint32_t hdr[2] = {};
    f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    if (!f.good() || hdr[0] != static_cast<uint32_t>(n_layers_) || hdr[1] != static_cast<uint32_t>(E_)) return false;
    for (int mi = 0; mi < n_layers_; ++mi) {
        f.read(reinterpret_cast<char*>(heat_[mi].data()), heat_[mi].size() * sizeof(float));
    }
    return f.good();
}

} // namespace trex
