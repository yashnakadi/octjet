#pragma once

#include "oct/processing_error.hpp"
#include "oct/raw_frame.hpp"

#include <cstddef>
#include <cstdint>

namespace oct {

// Geometry validation for BitFlow Axion acquisition.

// The Cobra-S / OctoPlus 2K configuration this implementation supports.
constexpr std::size_t kBitFlowSpectralSamples = 2048;
constexpr std::uint32_t kBitFlowBitsPerPixel = 12;

// Values returned by CiBufferInterrogate that this engine cares about.
struct BitFlowGeometry {
    std::uint32_t bitsPerPix = 0;
    std::uint32_t hROIsize = 0;
    std::uint32_t vROIsize = 0;
    std::uint32_t stride = 0;
};

// Rejects frame dimensions this camera implementation cannot serve:
// spectralSamples must be exactly 2048 (fixed for this camera), aLines must
// be non-zero, and the resulting byte count must not overflow.
void validateBitFlowDimensions(const FrameDimensions& dims);

// Bytes in one packed DMA frame: spectralSamples * aLines * sizeof(uint16_t).
std::size_t bitFlowFrameBytes(const FrameDimensions& dims);

// Requires bitsPerPix == 12, hROIsize == spectralSamples,
// vROIsize == aLines, and stride == spectralSamples * sizeof(uint16_t)
// (4096 bytes at 2048 samples, i.e. no row padding).
void validateBitFlowGeometry(const FrameDimensions& dims, const BitFlowGeometry& actual);

// Distance from `previous` to `current` in BitFlow's 32-bit frame counter.
// Unsigned arithmetic wraps, so this stays correct across the 2^32 rollover:
// a gap of 1 means no frames were missed.
std::uint32_t frameIdGap(std::uint32_t previous, std::uint32_t current);

} // namespace oct
