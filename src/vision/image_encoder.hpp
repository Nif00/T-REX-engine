// image_encoder.hpp - the model's vision tower (Pixtral-style encoder, 2x2 patch merger and MLP).
// Its weights stay in system RAM; each image borrows the expert cache's VRAM while it is encoded.
#pragma once
#include "chat/chat_format.hpp"
#include "runtime/trex_engine.hpp"
#include "vision/image_prep.hpp"
#include <list>
#include <map>
#include <string>
#include <vector>

namespace trex::vision {

class ImageEncoder : public chat::ImageHandler {
public:
    explicit ImageEncoder(TrexEngine& engine);
    ~ImageEncoder() override;
    ImageEncoder(const ImageEncoder&) = delete;
    ImageEncoder& operator=(const ImageEncoder&) = delete;

    bool available() const; // the model file has vision weights

    // Appends the image's tokens: one negative id per image token (an added embedding), with
    // [IMG_BREAK] after each row and [IMG_END] after the last.
    void append(const std::string& image_data, std::vector<int32_t>& ids) override;
    void trim() override;

    // Runs the vision tower: [tokens_h * tokens_w, dim] bf16.
    std::vector<uint16_t> encode(const PreparedImage& image);

private:
    struct Tensor {
        bool cptc = false;
        int rows = 0, cols = 0, rate_id = 0, l_bits = 12;
        uint64_t a = 0, su = 0, sv = 0; // offsets in the vision section (a = data or tiles)
        uint64_t end = 0;
    };
    struct Seen {
        int32_t first_id;
        int tokens_w, tokens_h;
    };

    void load_weights(); // reads the section into RAM on first use
    const Tensor& tensor(const std::string& name) const;

    TrexEngine& engine_;
    std::map<std::string, Tensor> tensors_;
    uint8_t* weights_ = nullptr; // the whole vision section, page-locked when possible
    bool pinned_ = false;
    uint64_t length_ = 0;
    int layers_ = 0;
    cudaStream_t stream_ = nullptr;
    std::map<std::string, Seen> seen_; // key: the image bytes' length and hash
    std::list<std::string> order_;     // oldest first
    size_t stored_tokens_ = 0;
};

} // namespace trex::vision
