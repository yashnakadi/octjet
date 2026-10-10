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

BitFlowRoiRequest makeBitFlowRoiRequest(const FrameDimensions& dims) {
    validateBitFlowDimensions(dims);

    const std::size_t maximumRoiField = std::numeric_limits<std::uint32_t>::max();
    if (dims.spectralSamples > maximumRoiField) {
        throw ProcessingError("BitFlow ROI width does not fit the driver's 32-bit field: " +
            std::to_string(dims.spectralSamples));
    }
    if (dims.aLines > maximumRoiField) {
        throw ProcessingError("BitFlow ROI height does not fit the driver's 32-bit field: " +
            std::to_string(dims.aLines));
    }

    // BFciLib: "The hROIsize*vROIsize must specify a multiple of 8 bytes."
    const std::size_t frameBytes = bitFlowFrameBytes(dims);
    if (frameBytes % 8 != 0) {
        throw ProcessingError("BitFlow requires the ROI to cover a multiple of 8 bytes, but " +
            std::to_string(dims.spectralSamples) + " x " + std::to_string(dims.aLines) +
            " pixels is " + std::to_string(frameBytes) + " bytes");
    }

    BitFlowRoiRequest request;
    request.hROIoffset = 0;
    request.hROIsize = static_cast<std::uint32_t>(dims.spectralSamples);
    request.vROIoffset = 0;
    request.vROIsize = static_cast<std::uint32_t>(dims.aLines);
    return request;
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
    // frame which is the active A-lines plus the flyback lines.
    if (actual.vROIsize != dims.aLines) {
        throw ProcessingError("BitFlow reported unexpected frame height: expected vROIsize " +
            std::to_string(dims.aLines) +
            " physical acquisition lines (active A-lines plus flyback lines), got " +
            std::to_string(actual.vROIsize) +
            ". The engine requests this height at runtime, so the board refused it rather than"
            " the configuration file being wrong");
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
