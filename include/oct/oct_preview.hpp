#pragma once

#include "oct/cuda_helpers.hpp"
#include "oct/device_image_buffer.hpp"
#include "oct/processing_error.hpp"
#include "oct/raw_frame.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

namespace oct {

// Makes a separate 8-bit copy for a GUI to draw.

constexpr float kPreviewMinDb = 35.0f;
constexpr float kPreviewMaxDb = 70.0f;

inline std::uint8_t previewPixelFromDb(float valueDb, float minDb, float maxDb) {
    const float scale = 255.0f / (maxDb - minDb);
    float normalized = (valueDb - minDb) * scale;
    if (!(normalized > 0.0f)) {
        // Also catches NaN, which must not become an arbitrary byte.
        normalized = 0.0f;
    }

    if (normalized > 255.0f) {
        normalized = 255.0f;
    }

    return static_cast<std::uint8_t>(normalized);
}

// Converts the pipeline's float dB image into an 8-bit grayscale preview (transposed),
//   input   image[aLine * depthBins + depth]     float dB
//   output  preview[depth * aLines + aLine]      uint8, 0..255
//
// For 2048 spectral samples and 1024 A-lines we get 1024 x 1024 x 1 byte
class CudaPreviewConverter {
private:
    FrameDimensions dims_;
    std::size_t depthBins_;
    std::size_t previewWidth_;
    std::size_t previewHeight_;
    std::size_t previewSampleCount_;
    float minDb_;
    float maxDb_;
    cuda_helpers::DeviceBuffer devicePreview_;

public:
    CudaPreviewConverter(FrameDimensions dims, float minDb = kPreviewMinDb, float maxDb = kPreviewMaxDb);
    ~CudaPreviewConverter();
    CudaPreviewConverter(const CudaPreviewConverter&) = delete;
    CudaPreviewConverter& operator=(const CudaPreviewConverter&) = delete;
    CudaPreviewConverter(CudaPreviewConverter&&) = delete;
    CudaPreviewConverter& operator=(CudaPreviewConverter&&) = delete;

    FrameDimensions dimensions() const noexcept { return dims_; }
    std::size_t previewWidth() const noexcept { return previewWidth_; }
    std::size_t previewHeight() const noexcept { return previewHeight_; }
    std::size_t previewSampleCount() const noexcept { return previewSampleCount_; }
    float minDb() const noexcept { return minDb_; }
    float maxDb() const noexcept { return maxDb_; }

    void convert(const DeviceImageBuffer& image);

    // Copies the converted preview to the host
    void download(std::uint8_t* output, std::size_t outputCount) const;
};

// A finished preview image that owns its pixels.
// Layout: pixels[row * bytesPerLine + column], width = A-lines (across),
// height = depth bins (down). Rows are tightly packed, so bytesPerLine
// equals width.
struct OctPreviewFrame {
    std::size_t width = 0;
    std::size_t height = 0;
    std::size_t bytesPerLine = 0;
    std::vector<std::uint8_t> pixels;
};

// Copies a freshly downloaded preview into an independently owned frame. The
// source may be reused the moment this returns.
inline std::shared_ptr<const OctPreviewFrame> makeOctPreviewFrame(const std::uint8_t* source,
    std::size_t width, std::size_t height) {
    if (source == nullptr) {
        throw ProcessingError("preview source must not be null");
    }
    
    if (width == 0 || height == 0) {
        throw ProcessingError("preview dimensions must be non-zero");
    }

    auto frame = std::make_shared<OctPreviewFrame>();
    frame->width = width;
    frame->height = height;
    frame->bytesPerLine = width;
    frame->pixels.resize(width * height);
    std::memcpy(frame->pixels.data(), source, frame->pixels.size());
    return frame;
}

} // namespace oct
