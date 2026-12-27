// image_prep.hpp - turns an image file into model input, following mistral_common's ImageEncoder:
// longest side capped, grid of 28x28 pixel tokens, cubic resize (OpenCV's), CLIP mean/std.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace trex::vision {

struct PreparedImage {
    int tokens_w = 0, tokens_h = 0;   // image tokens per row / column
    int width = 0, height = 0;        // resized size in pixels (tokens * 28)
    std::vector<float> pixels;        // [3, height, width], normalized
};

// `bytes` is an encoded PNG, JPEG, BMP, GIF or other format the system can decode.
// Throws std::runtime_error when it cannot be decoded.
PreparedImage prepare_image(const std::string& bytes);

} // namespace trex::vision
