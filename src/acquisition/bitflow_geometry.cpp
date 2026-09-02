#include "oct/bitflow_geometry.hpp"

#include <limits>
#include <string>

namespace oct {

void validateBitFlowDimensions(const FrameDimensions& dims) {
    // Throws FrameError when either dimension is zero or the product of the
    // dimensions overflows.
    const std::size_t sampleCount = dims.sampleCount();

    // spectralSamples is fixed for this camera implementation.
    if (dims.spectralSamples != kBitFlowSpectralSamples) {
        throw ProcessingError("BitFlow acquisition supports only " + std::to_string(kBitFlowSpectralSamples) +
            " spectral samples, got " + std::to_string(dims.spectralSamples));
    }

    if (dims.aLines == 0) {
        throw ProcessingError("BitFlow acquisition needs at least one A-line");
    }

    const std::size_t maximumSampleCount =
        std::numeric_limits<std::size_t>::max() / sizeof(std::uint16_t);
    if (sampleCount > maximumSampleCount) {
        throw ProcessingError("BitFlow frame byte count overflows: sampleCount=" + std::to_string(sampleCount));
    }
}

std::size_t bitFlowFrameBytes(const FrameDimensions& dims) {
    validateBitFlowDimensions(dims);
    return dims.sampleCount() * sizeof(std::uint16_t);
}

void validateBitFlowGeometry(const FrameDimensions& dims, const BitFlowGeometry& actual) {
    validateBitFlowDimensions(dims);

    if (actual.bitsPerPix != kBitFlowBitsPerPixel) {
        throw ProcessingError("BitFlow reported unexpected bit depth");
    }

    if (actual.hROIsize != dims.spectralSamples) {
        throw ProcessingError("BitFlow reported unexpected line length: expected hROIsize " +
            std::to_string(dims.spectralSamples) + ", got " + std::to_string(actual.hROIsize));
    }

    // vROIsize is the number of camera lines BitFlow groups into one DMA
    // frame, which must equal the pipeline's A-line count.
    if (actual.vROIsize != dims.aLines) {
        throw ProcessingError("BitFlow reported unexpected frame height: expected vROIsize " +
            std::to_string(dims.aLines) + " acquisition lines (--a-lines plus --flyback-samples), got " +
            std::to_string(actual.vROIsize) +
            ". The frame height comes from the board's camera configuration file, so select or edit"
            " a BFML whose <ysize> equals the full scan cycle");
    }

    // One std::uint16_t per pixel, rows tightly packed: no padding.
    const std::size_t expectedStride = dims.spectralSamples * sizeof(std::uint16_t);
    if (static_cast<std::size_t>(actual.stride) != expectedStride) {
        const std::size_t packedStride = (dims.spectralSamples * kBitFlowBitsPerPixel + 7) / 8;
        if (static_cast<std::size_t>(actual.stride) == packedStride) {
            throw ProcessingError("BitFlow reported a bit-packed " + std::to_string(kBitFlowBitsPerPixel) +
                "-bit row stride of " + std::to_string(actual.stride) + " bytes.");
        }

        throw ProcessingError("BitFlow reported unexpected row stride: expected " +
            std::to_string(expectedStride) + " bytes (one std::uint16_t per pixel, no row padding), got " +
            std::to_string(actual.stride));
    }

    // The interrogated geometry must describe exactly the frame the pipeline
    // expects.
    const std::size_t actualFrameBytes = static_cast<std::size_t>(actual.stride) * static_cast<std::size_t>(actual.vROIsize);
    const std::size_t expectedFrameBytes = bitFlowFrameBytes(dims);
    if (actualFrameBytes != expectedFrameBytes) {
        throw ProcessingError("BitFlow frame byte count does not match the pipeline: expected " + 
            std::to_string(expectedFrameBytes) + ", got " + std::to_string(actualFrameBytes));
    }
}

std::uint32_t frameIdGap(std::uint32_t previous, std::uint32_t current) {
    // Unsigned subtraction wraps modulo 2^32, which is exactly the behavior
    // needed across the counter rollover.
    return current - previous;
}

} // namespace oct
