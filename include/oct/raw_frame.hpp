#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace oct {

// Thrown for invalid frame dimensions and frame I/O failures.
class FrameError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// Dimensions of a raw spectral frame. The sample buffer layout is
// raw[aLine * spectralSamples + k]
// where k is the spectral (pixel) index within one A-line.
struct FrameDimensions {
    std::size_t spectralSamples = 0;
    std::size_t aLines = 0;

    // Total number of uint16_t samples. Throws FrameError when either
    // dimension is zero or the product overflows std::size_t.
    std::size_t sampleCount() const;

    // Total number of bytes (sampleCount * sizeof(uint16_t)), overflow-checked.
    std::size_t byteCount() const;
};

// Non-owning view of a raw frame buffer. The caller must keep the
// underlying storage alive for the lifetime of the view.
class RawFrameView {
private:
    const std::uint16_t* data_ = nullptr;
    FrameDimensions dims_;
    std::size_t sampleCount_ = 0;

public:
    RawFrameView(const std::uint16_t* data, FrameDimensions dims);

    const std::uint16_t* data() const noexcept { return data_; }
    const FrameDimensions& dimensions() const noexcept { return dims_; }
    std::size_t sampleCount() const noexcept { return sampleCount_; }

    // Bounds-checked access; throws FrameError on out-of-range indices.
    std::uint16_t sample(std::size_t aLine, std::size_t k) const;
};

// Owning raw frame: dimensions plus a uint16_t sample buffer.
// RawFrame contains the frame dimensions and its own uint16_t sample buffer.
// The buffer remains valid for as long as the RawFrame exists and is automatically released when the object is destroyed.
class RawFrame {
private:
    FrameDimensions dims_;
    std::vector<std::uint16_t> samples_;
    
public:
    // Takes ownership of an existing buffer; its size must equal
    // dims.sampleCount() exactly.
    RawFrame(FrameDimensions dims, std::vector<std::uint16_t> samples);

    // Allocates a zero-initialized frame.
    static RawFrame allocate(FrameDimensions dims);

    const std::uint16_t* data() const noexcept { return samples_.data(); }
    std::uint16_t* data() noexcept { return samples_.data(); }
    const FrameDimensions& dimensions() const noexcept { return dims_; }
    std::size_t sampleCount() const noexcept { return samples_.size(); }

    std::uint16_t sample(std::size_t aLine, std::size_t k) const { return view().sample(aLine, k); }
    RawFrameView view() const { return RawFrameView(samples_.data(), dims_); }
};

struct FrameStats {
    std::uint16_t min = 0;
    std::uint16_t max = 0;
    double mean = 0.0;
};

FrameStats computeStats(const RawFrameView& frame);

} // namespace oct
