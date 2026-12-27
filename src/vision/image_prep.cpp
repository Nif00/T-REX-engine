#include "vision/image_prep.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#ifdef _WIN32
#include <windows.h>
#include <wincodec.h>
#endif

namespace trex::vision {
namespace {

constexpr int TOKEN_PIXELS = 28;      // patch 14 x merge 2
constexpr int MAX_IMAGE_SIZE = 1540;
constexpr float MEAN[3] = { 0.48145466f, 0.4578275f, 0.40821073f };
constexpr float STD[3] = { 0.26862954f, 0.26130258f, 0.27577711f };

struct Rgb {
    int width = 0, height = 0;
    std::vector<float> data; // [height, width, 3] in 0..255
};

#ifdef _WIN32
template <class T>
struct Com {
    T* p = nullptr;
    ~Com() { if (p) p->Release(); }
    T* operator->() const { return p; }
};

// Decodes with the Windows Imaging Component; transparent areas become white.
Rgb decode(const std::string& bytes) {
    const HRESULT init = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    struct Uninit {
        bool on;
        ~Uninit() { if (on) CoUninitialize(); }
    } uninit{ SUCCEEDED(init) };

    auto check = [](HRESULT hr) {
        if (FAILED(hr)) throw std::runtime_error("the image could not be decoded (send a PNG, JPEG, BMP or GIF)");
    };
    Com<IWICImagingFactory> factory;
    check(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&factory.p)));
    Com<IWICStream> stream;
    check(factory->CreateStream(&stream.p));
    check(stream->InitializeFromMemory(reinterpret_cast<BYTE*>(const_cast<char*>(bytes.data())),
                                       static_cast<DWORD>(bytes.size())));
    Com<IWICBitmapDecoder> decoder;
    check(factory->CreateDecoderFromStream(stream.p, nullptr, WICDecodeMetadataCacheOnDemand, &decoder.p));
    Com<IWICBitmapFrameDecode> frame;
    check(decoder->GetFrame(0, &frame.p));
    UINT w = 0, h = 0;
    check(frame->GetSize(&w, &h));
    if (w == 0 || h == 0 || static_cast<uint64_t>(w) * h > 100'000'000ull) {
        throw std::runtime_error("the image is empty or larger than 100 megapixels");
    }
    Com<IWICFormatConverter> converter;
    check(factory->CreateFormatConverter(&converter.p));
    check(converter->Initialize(frame.p, GUID_WICPixelFormat32bppRGBA, WICBitmapDitherTypeNone, nullptr, 0.0,
                                WICBitmapPaletteTypeCustom));
    std::vector<uint8_t> rgba(static_cast<size_t>(w) * h * 4);
    check(converter->CopyPixels(nullptr, w * 4, static_cast<UINT>(rgba.size()), rgba.data()));

    Rgb out;
    out.width = static_cast<int>(w);
    out.height = static_cast<int>(h);
    out.data.resize(static_cast<size_t>(w) * h * 3);
    for (size_t i = 0; i < static_cast<size_t>(w) * h; ++i) {
        const uint32_t a = rgba[i * 4 + 3];
        for (int c = 0; c < 3; ++c) {
            // Pillow's blend over white, so pixels match the reference preprocessing.
            const uint32_t t = 255u * (255u - a) + static_cast<uint32_t>(rgba[i * 4 + c]) * a + 128u;
            out.data[i * 3 + c] = static_cast<float>(((t >> 8) + t) >> 8);
        }
    }
    return out;
}
#else
Rgb decode(const std::string&) {
    throw std::runtime_error("image input is only supported on Windows");
}
#endif

struct Taps {
    int index[4];
    float weight[4];
};

// OpenCV's INTER_CUBIC sampling positions and weights (a = -0.75, edges repeated).
std::vector<Taps> cubic_taps(int src, int dst) {
    std::vector<Taps> taps(dst);
    const double scale = static_cast<double>(src) / dst;
    constexpr float A = -0.75f;
    for (int d = 0; d < dst; ++d) {
        float f = static_cast<float>((d + 0.5) * scale - 0.5);
        const int s = static_cast<int>(std::floor(f));
        f -= s;
        Taps& t = taps[d];
        t.weight[0] = ((A * (f + 1) - 5 * A) * (f + 1) + 8 * A) * (f + 1) - 4 * A;
        t.weight[1] = ((A + 2) * f - (A + 3)) * f * f + 1;
        t.weight[2] = ((A + 2) * (1 - f) - (A + 3)) * (1 - f) * (1 - f) + 1;
        t.weight[3] = 1.0f - t.weight[0] - t.weight[1] - t.weight[2];
        for (int k = 0; k < 4; ++k) t.index[k] = std::clamp(s - 1 + k, 0, src - 1);
    }
    return taps;
}

Rgb resize_cubic(const Rgb& in, int width, int height) {
    if (width == in.width && height == in.height) return in;
    const std::vector<Taps> tx = cubic_taps(in.width, width), ty = cubic_taps(in.height, height);
    std::vector<float> rows(static_cast<size_t>(in.height) * width * 3);
    for (int y = 0; y < in.height; ++y) {
        const float* src = in.data.data() + static_cast<size_t>(y) * in.width * 3;
        float* dst = rows.data() + static_cast<size_t>(y) * width * 3;
        for (int x = 0; x < width; ++x) {
            const Taps& t = tx[x];
            for (int c = 0; c < 3; ++c) {
                dst[x * 3 + c] = src[t.index[0] * 3 + c] * t.weight[0] + src[t.index[1] * 3 + c] * t.weight[1] +
                                 src[t.index[2] * 3 + c] * t.weight[2] + src[t.index[3] * 3 + c] * t.weight[3];
            }
        }
    }
    Rgb out;
    out.width = width;
    out.height = height;
    out.data.resize(static_cast<size_t>(width) * height * 3);
    const size_t stride = static_cast<size_t>(width) * 3;
    for (int y = 0; y < height; ++y) {
        const Taps& t = ty[y];
        const float* r0 = rows.data() + t.index[0] * stride;
        const float* r1 = rows.data() + t.index[1] * stride;
        const float* r2 = rows.data() + t.index[2] * stride;
        const float* r3 = rows.data() + t.index[3] * stride;
        float* dst = out.data.data() + y * stride;
        for (size_t i = 0; i < stride; ++i) {
            dst[i] = r0[i] * t.weight[0] + r1[i] * t.weight[1] + r2[i] * t.weight[2] + r3[i] * t.weight[3];
        }
    }
    return out;
}

} // namespace

PreparedImage prepare_image(const std::string& bytes) {
    const Rgb image = decode(bytes);
    int w = image.width, h = image.height;
    const double ratio = std::max(static_cast<double>(h) / MAX_IMAGE_SIZE, static_cast<double>(w) / MAX_IMAGE_SIZE);
    if (ratio > 1) {
        // nearbyint rounds halves to even, like the reference.
        w = std::max(static_cast<int>(std::nearbyint(w / ratio)), 1);
        h = std::max(static_cast<int>(std::nearbyint(h / ratio)), 1);
    }
    PreparedImage out;
    out.tokens_w = (w - 1) / TOKEN_PIXELS + 1;
    out.tokens_h = (h - 1) / TOKEN_PIXELS + 1;
    out.width = out.tokens_w * TOKEN_PIXELS;
    out.height = out.tokens_h * TOKEN_PIXELS;

    const Rgb sized = resize_cubic(image, out.width, out.height);
    const size_t n = static_cast<size_t>(out.width) * out.height;
    out.pixels.resize(n * 3);
    for (int c = 0; c < 3; ++c) {
        float* plane = out.pixels.data() + c * n;
        for (size_t i = 0; i < n; ++i) plane[i] = (sized.data[i * 3 + c] / 255.0f - MEAN[c]) / STD[c];
    }
    return out;
}

} // namespace trex::vision
