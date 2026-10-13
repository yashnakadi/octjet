#pragma once

#include "oct/processing_error.hpp"
#include "oct/raw_frame.hpp"

#include <cstddef>
#include <cstdint>

namespace oct {

// Geometry validation for BitFlow Axion acquisition.

constexpr std::size_t kBitFlowSpectralSamples = 2048;
constexpr std::uint32_t kBitFlowBitsPerPixel = 10;

constexpr std::uint16_t kCameraRawPixelMax = 1023;
static_assert(kCameraRawPixelMax == (1u << kBitFlowBitsPerPixel) - 1u,
    "the raw pixel maximum must match the configured camera bit depth");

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

// Bytes in one packed DMA frame:
// spectralSamples * physical acquisition lines * sizeof(uint16_t).
std::size_t bitFlowFrameBytes(const FrameDimensions& dims);

// The acquisition ROI the engine asks BitFlow for, ready to pass to the
// driver's tCIU32 parameters. The offsets are always 0: the engine wants
// whole camera lines and whole frames.
struct BitFlowRoiRequest {
    std::uint32_t hROIoffset = 0;
    std::uint32_t hROIsize = 0;   // pixels in one camera line
    std::uint32_t vROIoffset = 0;
    std::uint32_t vROIsize = 0;   // physical lines in one DMA frame (lead-in + active + flyback)
};

// Builds the ROI request for an acquisition geometry, rejecting anything
// the BitFlow API cannot express or accept:
//   - the dimensions must pass validateBitFlowDimensions()
//   - each ROI field must fit tCIU32, which is `unsigned int`
//   - BFciLib requires hROIsize * vROIsize to be a multiple of 8 bytes,
//     documented on CiDrvrBuffConfigure and CiUserBuffConfigure, whose
//     restrictions CiGPUDbuffConfigure inherits
BitFlowRoiRequest makeBitFlowRoiRequest(const FrameDimensions& dims);

void validateBitFlowGeometry(const FrameDimensions& dims, const BitFlowGeometry& actual);

// Distance from `previous` to `current` in BitFlow's 32-bit frame counter.
// Unsigned arithmetic wraps, so this stays correct across the 2^32 rollover:
// a gap of 1 means no frames were missed.
std::uint32_t frameIdGap(std::uint32_t previous, std::uint32_t current);

} // namespace oct
