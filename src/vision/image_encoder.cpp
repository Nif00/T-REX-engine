#include "vision/image_encoder.hpp"
#include "vision/vision_kernels.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <stdexcept>

#include "third_party/json.hpp"

namespace trex::vision {
namespace {

constexpr int PATCH = 14;
constexpr int PATCH_VALUES = 3 * PATCH * PATCH;
constexpr int WIDTH = 2048;     // vision hidden size
constexpr int MLP_WIDTH = 6144;
constexpr int HEAD = 128;
constexpr float EPS = 1e-5f;
constexpr float ROPE_THETA = 10000.0f;

size_t align_up(size_t n) { return (n + 4095) & ~size_t(4095); }

struct Arena {
    uint8_t* base;
    size_t used = 0;
    template <class T>
    T* take(size_t count) {
        T* p = reinterpret_cast<T*>(base + used);
        used += align_up(count * sizeof(T));
        return p;
    }
};

void check_cuda(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("image encoding failed (") + what + "): " + cudaGetErrorString(e));
}

} // namespace

ImageEncoder::ImageEncoder(TrexEngine& engine) : engine_(engine) {
    const std::string& header = engine_.model_data().vision_json();
    if (header.empty()) return;
    const nlohmann::json jv = nlohmann::json::parse(header);
    length_ = jv.at("length").get<uint64_t>();
    for (const auto& [name, info] : jv.at("index").items()) {
        Tensor t;
        const std::string fmt = info.at("fmt");
        const auto& shape = info.at("shape");
        t.rows = shape.at(0).get<int>();
        t.cols = 1;
        for (size_t i = 1; i < shape.size(); ++i) t.cols *= shape[i].get<int>();
        auto span = [&](const char* key) {
            const uint64_t off = info.at(key).at(0).get<uint64_t>();
            t.end = std::max(t.end, off + info.at(key).at(1).get<uint64_t>());
            return off;
        };
        if (fmt == "cptc16_dense") {
            t.cptc = true;
            t.rate_id = info.at("rate_id");
            t.l_bits = info.at("l_bits");
            t.a = span("tiles");
            t.su = span("su");
            t.sv = span("sv");
        } else if (fmt == "raw" && info.at("dtype") == "bfloat16") {
            t.a = span("data");
        } else {
            throw std::runtime_error("unsupported vision weight format " + fmt);
        }
        if (t.end > length_) throw std::runtime_error("vision weight " + name + " lies outside its section");
        tensors_.emplace(name, t);
    }
    while (tensors_.count("model.vision_tower.layers." + std::to_string(layers_) + ".attention_norm.weight")) ++layers_;
}

ImageEncoder::~ImageEncoder() {
    if (weights_) {
        if (pinned_) cudaHostUnregister(weights_);
        delete[] weights_;
    }
    if (stream_) cudaStreamDestroy(stream_);
}

bool ImageEncoder::available() const { return !tensors_.empty(); }

const ImageEncoder::Tensor& ImageEncoder::tensor(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) throw std::runtime_error("the model file lacks the vision weight " + name);
    return it->second;
}

void ImageEncoder::load_weights() {
    if (weights_) return;
    const auto t0 = std::chrono::steady_clock::now();
    const auto& data = engine_.model_data();
    std::ifstream file(std::filesystem::path(data.container_path()), std::ios::binary);
    std::unique_ptr<uint8_t[]> buffer(new uint8_t[length_]);
    file.seekg(static_cast<std::streamoff>(data.vision_offset()));
    if (!file || !file.read(reinterpret_cast<char*>(buffer.get()), static_cast<std::streamsize>(length_))) {
        throw std::runtime_error("could not read the vision weights from the model file");
    }
    weights_ = buffer.release();
    pinned_ = cudaHostRegister(weights_, length_, cudaHostRegisterDefault) == cudaSuccess;
    if (!pinned_) (void)cudaGetLastError();
    if (!stream_) cudaStreamCreate(&stream_);
    std::printf("[vision] loaded %.2f GB of image encoder weights in %.1fs\n", length_ / 1e9,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    std::fflush(stdout);
}

std::vector<uint16_t> ImageEncoder::encode(const PreparedImage& image) {
    load_weights();
    const auto t0 = std::chrono::steady_clock::now();
    const int grid_w = image.width / PATCH, grid_h = image.height / PATCH;
    const int n = grid_w * grid_h;
    const int out_tokens = image.tokens_w * image.tokens_h;
    const int dim = engine_.params().dim;

    // Weights are uploaded one group at a time into a slot sized for the largest.
    auto group_span = [&](const std::string& prefix) {
        uint64_t begin = UINT64_MAX, end = 0;
        for (auto it = tensors_.lower_bound(prefix); it != tensors_.end() && it->first.rfind(prefix, 0) == 0; ++it) {
            begin = std::min(begin, it->second.a);
            end = std::max(end, it->second.end);
        }
        if (end == 0) throw std::runtime_error("the model file lacks vision weights " + prefix);
        return std::pair<uint64_t, uint64_t>(begin, end);
    };
    std::vector<std::string> groups;
    groups.push_back("model.vision_tower.patch_conv.");
    groups.push_back("model.vision_tower.ln_pre.");
    for (int i = 0; i < layers_; ++i) groups.push_back("model.vision_tower.layers." + std::to_string(i) + ".");
    groups.push_back("model.multi_modal_projector.pre_mm_projector_norm.");
    groups.push_back("model.multi_modal_projector.patch_merger.");
    groups.push_back("model.multi_modal_projector.w_in.");
    groups.push_back("model.multi_modal_projector.w_out.");
    size_t slot = 0;
    for (const auto& g : groups) {
        const auto [begin, end] = group_span(g);
        slot = std::max<size_t>(slot, end - begin);
    }

    const size_t n_sz = static_cast<size_t>(n);
    uint8_t* d_weights = nullptr;
    __nv_bfloat16 *x = nullptr, *h = nullptr, *q = nullptr, *k = nullptr, *v = nullptr, *w1 = nullptr, *w3 = nullptr;
    int8_t* xi8 = nullptr;
    float* xsc = nullptr;
    float* parts = nullptr;
    float* d_pixels = nullptr;
    auto carve = [&](uint8_t* base) {
        Arena a{ base };
        d_weights = a.take<uint8_t>(slot);
        x = a.take<__nv_bfloat16>(n_sz * WIDTH);
        h = a.take<__nv_bfloat16>(n_sz * WIDTH);
        q = a.take<__nv_bfloat16>(n_sz * WIDTH);
        k = a.take<__nv_bfloat16>(n_sz * WIDTH);
        v = a.take<__nv_bfloat16>(n_sz * WIDTH);
        w1 = a.take<__nv_bfloat16>(n_sz * MLP_WIDTH);
        w3 = a.take<__nv_bfloat16>(n_sz * MLP_WIDTH);
        constexpr size_t C = CPTC16_PRECISE_CHUNK; // two rounding levels, up to 8192 columns
        xi8 = a.take<int8_t>(2 * C * 8192);
        xsc = a.take<float>(2 * C * 128);
        parts = a.take<float>(2 * C * 8192);
        d_pixels = a.take<float>(n_sz * PATCH_VALUES);
        return a.used;
    };
    const size_t need = carve(nullptr);

    uint8_t* scratch = engine_.borrow_scratch(need);
    uint8_t* owned = nullptr;
    if (!scratch) {
        if (cudaMalloc(&owned, need) != cudaSuccess) {
            (void)cudaGetLastError();
            throw chat::RequestError("not enough VRAM for an image this large (" + std::to_string(need >> 20) +
                                     " MiB needed): send a smaller one or lower --ctx");
        }
        scratch = owned;
    }
    struct Free {
        uint8_t* p;
        ~Free() { if (p) cudaFree(p); }
    } free_owned{ owned };
    carve(scratch);
    const cudaStream_t s = stream_;

    uint64_t group_begin = 0;
    auto upload = [&](const std::string& prefix) {
        const auto [begin, end] = group_span(prefix);
        group_begin = begin;
        cudaStreamSynchronize(s); // the slot may still be in use
        cudaMemcpyAsync(d_weights, weights_ + begin, end - begin, cudaMemcpyHostToDevice, s);
    };
    auto raw = [&](const std::string& name) {
        return reinterpret_cast<const __nv_bfloat16*>(d_weights + (tensor(name).a - group_begin));
    };
    auto linear = [&](const std::string& name, const __nv_bfloat16* in, __nv_bfloat16* out, int count) {
        const Tensor& t = tensor(name);
        Cptc16Weight w{ d_weights + (t.a - group_begin),
                        reinterpret_cast<const __half*>(d_weights + (t.su - group_begin)),
                        reinterpret_cast<const __half*>(d_weights + (t.sv - group_begin)),
                        t.rows, t.cols, t.rate_id, t.l_bits };
        launch_cptc16_dense_gemm_bf16_precise(w, in, out, count, xi8, xsc, parts, s);
    };

    // Patches as [n, channel * 14 * 14] rows, then the patch convolution as a matrix product.
    std::vector<float> patches(n_sz * PATCH_VALUES);
    const size_t plane = static_cast<size_t>(image.width) * image.height;
    for (int py = 0; py < grid_h; ++py) {
        for (int px = 0; px < grid_w; ++px) {
            float* dst = patches.data() + static_cast<size_t>(py * grid_w + px) * PATCH_VALUES;
            for (int c = 0; c < 3; ++c) {
                for (int y = 0; y < PATCH; ++y) {
                    const float* src = image.pixels.data() + c * plane + static_cast<size_t>(py * PATCH + y) * image.width + px * PATCH;
                    std::memcpy(dst + (c * PATCH + y) * PATCH, src, PATCH * sizeof(float));
                }
            }
        }
    }
    cudaMemcpyAsync(d_pixels, patches.data(), patches.size() * sizeof(float), cudaMemcpyHostToDevice, s);
    upload("model.vision_tower.patch_conv.");
    launch_patch_embed(raw("model.vision_tower.patch_conv.weight"), d_pixels, h, n, PATCH_VALUES, WIDTH, s);
    upload("model.vision_tower.ln_pre.");
    launch_rmsnorm(h, raw("model.vision_tower.ln_pre.weight"), x, n, WIDTH, EPS, s);
    check_cuda("patch embedding");

    for (int i = 0; i < layers_; ++i) {
        const std::string p = "model.vision_tower.layers." + std::to_string(i) + ".";
        upload(p);
        launch_rmsnorm(x, raw(p + "attention_norm.weight"), h, n, WIDTH, EPS, s);
        linear(p + "attention.q_proj.weight", h, q, n);
        linear(p + "attention.k_proj.weight", h, k, n);
        linear(p + "attention.v_proj.weight", h, v, n);
        launch_rope_2d(q, k, grid_w, n, WIDTH, HEAD, ROPE_THETA, s);
        launch_attention(q, k, v, h, n, WIDTH, s);
        linear(p + "attention.o_proj.weight", h, q, n);
        launch_add(x, q, n_sz * WIDTH, s);

        launch_rmsnorm(x, raw(p + "ffn_norm.weight"), h, n, WIDTH, EPS, s);
        linear(p + "feed_forward.w1.weight", h, w1, n);
        linear(p + "feed_forward.w3.weight", h, w3, n);
        launch_silu_gate(w1, w3, n_sz * MLP_WIDTH, s);
        linear(p + "feed_forward.w2.weight", w1, h, n);
        launch_add(x, h, n_sz * WIDTH, s);
        cudaStreamSynchronize(s);
        check_cuda("vision layer");
    }

    // 2x2 patches -> one token -> the text model's width.
    upload("model.multi_modal_projector.pre_mm_projector_norm.");
    launch_rmsnorm(x, raw("model.multi_modal_projector.pre_mm_projector_norm.weight"), h, n, WIDTH, EPS, s);
    launch_merge(h, w1, grid_w, image.tokens_w, out_tokens, WIDTH, s);
    upload("model.multi_modal_projector.patch_merger.");
    linear("model.multi_modal_projector.patch_merger.weight", w1, x, out_tokens);
    upload("model.multi_modal_projector.w_in.");
    linear("model.multi_modal_projector.w_in.weight", x, w3, out_tokens);
    launch_gelu_tanh(w3, static_cast<size_t>(out_tokens) * dim, s);
    upload("model.multi_modal_projector.w_out.");
    linear("model.multi_modal_projector.w_out.weight", w3, w1, out_tokens);

    std::vector<uint16_t> out(static_cast<size_t>(out_tokens) * dim);
    cudaMemcpyAsync(out.data(), w1, out.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, s);
    cudaStreamSynchronize(s);
    check_cuda("projector");
    std::printf("[vision] %dx%d image -> %d tokens in %.1fs\n", image.width, image.height, out_tokens,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    std::fflush(stdout);
    return out;
}

void ImageEncoder::trim() {
    const size_t limit = std::max<size_t>(2 * static_cast<size_t>(engine_.max_ctx()), 32768);
    while (stored_tokens_ > limit && order_.size() > 1) {
        const Seen& old = seen_.at(order_.front());
        stored_tokens_ -= static_cast<size_t>(old.tokens_w) * old.tokens_h;
        engine_.remove_embeddings(old.first_id);
        seen_.erase(order_.front());
        order_.pop_front();
    }
}

void ImageEncoder::append(const std::string& image_data, std::vector<int32_t>& ids) {
    const std::string key = std::to_string(image_data.size()) + ":" +
                            std::to_string(std::hash<std::string>{}(image_data));
    auto it = seen_.find(key);
    if (it == seen_.end()) {
        PreparedImage image;
        try {
            image = prepare_image(image_data);
        } catch (const std::exception& e) {
            throw chat::RequestError(e.what());
        }
        const size_t tokens = static_cast<size_t>(image.tokens_w) * image.tokens_h;
        if (tokens >= static_cast<size_t>(engine_.max_ctx())) {
            throw chat::RequestError("this image needs " + std::to_string(tokens) + " tokens but the context holds " +
                                     std::to_string(engine_.max_ctx()) + ": send a smaller one or raise --ctx");
        }
        const int32_t first = engine_.add_embeddings(encode(image));
        it = seen_.emplace(key, Seen{ first, image.tokens_w, image.tokens_h }).first;
        order_.push_back(key);
        stored_tokens_ += tokens;
    }
    const Seen& image = it->second;
    const int32_t img_break = engine_.tokenizer().special_id("[IMG_BREAK]");
    const int32_t img_end = engine_.tokenizer().special_id("[IMG_END]");
    int32_t id = image.first_id;
    for (int y = 0; y < image.tokens_h; ++y) {
        for (int x = 0; x < image.tokens_w; ++x) ids.push_back(id--);
        ids.push_back(y + 1 < image.tokens_h ? img_break : img_end);
    }
}

} // namespace trex::vision
