#include "oct/raw_frame.hpp"

#include <limits>

namespace oct {

namespace {
constexpr std::size_t kMaxSize = std::numeric_limits<std::size_t>::max();
}

std::size_t FrameDimensions::sampleCount() const {
    if (spectralSamples == 0 || aLines == 0) {
        throw FrameError("frame dimensions must be non-zero (spectralSamples=" +
                         std::to_string(spectralSamples) +
                         ", aLines=" + std::to_string(aLines) + ")");
    }
    if (spectralSamples > kMaxSize / aLines) {
        throw FrameError("frame sample count overflows: spectralSamples=" +
                         std::to_string(spectralSamples) +
                         " * aLines=" + std::to_string(aLines));
    }
    return spectralSamples * aLines;
}

std::size_t FrameDimensions::byteCount() const {
    const std::size_t count = this->sampleCount();
    if (count > kMaxSize / sizeof(std::uint16_t)) {
        throw FrameError("frame byte count overflows: sampleCount=" + std::to_string(count));
    }
    return count * sizeof(std::uint16_t);
}

RawFrameView::RawFrameView(const std::uint16_t* data, FrameDimensions dims)
    : data_(data),
    dims_(dims),
    sampleCount_(dims.sampleCount()) {
    if (data_ == nullptr) {
        throw FrameError("RawFrameView data must not be null");
    }
}

std::uint16_t RawFrameView::sample(std::size_t aLine, std::size_t k) const {
    if (aLine >= dims_.aLines || k >= dims_.spectralSamples) {
        throw FrameError("sample index out of range: aLine=" + std::to_string(aLine) +
                         ", k=" + std::to_string(k) + " for " +
                         std::to_string(dims_.aLines) + " a-lines x " +
                         std::to_string(dims_.spectralSamples) + " spectral samples");
    }
    return data_[aLine * dims_.spectralSamples + k];
}

RawFrame::RawFrame(FrameDimensions dims, std::vector<std::uint16_t> samples)
    : dims_(dims),
    samples_(std::move(samples)) {
    const std::size_t expected = dims_.sampleCount();
    if (samples_.size() != expected) {
        throw FrameError("sample buffer size mismatch: expected " + std::to_string(expected) +
                         " samples, got " + std::to_string(samples_.size()));
    }
}

RawFrame RawFrame::allocate(FrameDimensions dims) {
    return RawFrame(dims, std::vector<std::uint16_t>(dims.sampleCount(), 0));
}

FrameStats computeStats(const RawFrameView& frame) {
    const std::uint16_t* data = frame.data();
    const std::size_t count = frame.sampleCount();

    FrameStats stats;
    stats.min = data[0];
    stats.max = data[0];
    // Exact for any frame below ~2^48 samples; far beyond realistic sizes.
    std::uint64_t sum = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const std::uint16_t value = data[i];
        if (value < stats.min) stats.min = value;
        if (value > stats.max) stats.max = value;
        sum += value;
    }
    stats.mean = static_cast<double>(sum) / static_cast<double>(count);
    return stats;
}

} // namespace oct
