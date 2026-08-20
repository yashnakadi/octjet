#pragma once

#include "oct/device_frame_buffer.hpp"
#include "oct/processing_error.hpp"
#include "oct/raw_frame.hpp"
#include "oct/cuda_helpers.hpp"

#include <cstddef>
#include <memory>
#include <vector>

namespace oct {

// Background (reference) spectrum: one float per spectral sample k,
// shared by every A-line of a frame.
class BackgroundSpectrum {
private:
    std::vector<float> values_;

public:
    // Throws ProcessingError when empty or containing non-finite values.
    explicit BackgroundSpectrum(std::vector<float> values);

    std::size_t size() const noexcept { return values_.size(); }
    const float* data() const noexcept { return values_.data(); }

    // Bounds-checked access; throws ProcessingError on out-of-range k.
    float value(std::size_t k) const;
};

// Validates one background-subtraction call: the background size must equal
// dims.spectralSamples. Throws ProcessingError (or FrameError for invalid
// dimensions).
void validateBackgroundSubtraction(const FrameDimensions& dims, const BackgroundSpectrum& background);

// CUDA background subtraction. For every sample:
// output[aLine * spectralSamples + k] = static_cast<float>(raw[aLine * spectralSamples + k]) - background[k];
// The result is written into a device-resident DeviceFrameBuffer.
// The class directly owns its preallocated CUDA device buffers (no PImpl),
// which is why this header depends on oct/cuda_helpers.hpp and, through it,
// on <cuda_runtime.h>. Buffers are preallocated at construction for frames
// of exactly `dims`; subtract() rejects any other dimensions and performs no
// per-frame allocation. The class is intentionally non-copyable and
// non-movable because it owns raw device allocations. Construction does not
// probe device availability separately: CUDA failures (including a missing
// usable device) surface as ProcessingError from the checked cudaMalloc
// calls.
class CudaBackgroundSubtractor {
private:
    FrameDimensions dims_;
    std::size_t sampleCount_;
    cuda_helpers::DeviceBuffer dBackground_;

public:
    CudaBackgroundSubtractor(FrameDimensions dims, const BackgroundSpectrum& background);
    ~CudaBackgroundSubtractor();
    CudaBackgroundSubtractor(CudaBackgroundSubtractor&&) = delete;
    CudaBackgroundSubtractor& operator=(CudaBackgroundSubtractor&&) = delete;
    CudaBackgroundSubtractor(const CudaBackgroundSubtractor&) = delete;
    CudaBackgroundSubtractor& operator=(const CudaBackgroundSubtractor&) = delete;

    // The output buffer dimensions must equal the frame dimensions.
    // Throws ProcessingError on validation failure or any CUDA error.
    // Reads `frame` directly with the subtraction kernel: there is no
    // host-to-device copy and no staging allocation. In the live engine
    // `frame` points at a BitFlow cudaHostAlloc DMA buffer.
    void subtract(CudaRawFrameView frame, DeviceFrameBuffer& output);
};

} // namespace oct
