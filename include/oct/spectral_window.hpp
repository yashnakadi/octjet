#pragma once

#include "oct/cuda_helpers.hpp"
#include "oct/device_frame_buffer.hpp"
#include "oct/processing_error.hpp"
#include "oct/raw_frame.hpp"

#include <cstddef>
#include <vector>

namespace oct {

// Spectral window: one float coefficient per spectral sample k, applied
// identically to every A-line of a frame.
class SpectralWindow {
private:
    std::vector<float> values_;

public:
    // Throws ProcessingError when empty or containing non-finite values.
    explicit SpectralWindow(std::vector<float> values);

    std::size_t size() const noexcept { return values_.size(); }
    const float* data() const noexcept { return values_.data(); }

    // Bounds-checked access; throws ProcessingError on out-of-range k.
    float value(std::size_t k) const;

    // Hann window coefficients:
    // window[k] = 0.5f * (1.0f - cos(2.0f * pi * static_cast<float>(k) / static_cast<float>(spectralSamples - 1)));
    // Requires spectralSamples >= 2; throws ProcessingError for 0 or 1.
    static SpectralWindow hann(std::size_t spectralSamples);
};

// Validates one windowing call: the window size must equal
// dims.spectralSamples. Throws ProcessingError (or FrameError for invalid
// dimensions).
void validateSpectralWindowing(const FrameDimensions& dims, const SpectralWindow& window);

// CUDA in-place spectral windowing. For every sample, one thread per sample:
// data[aLine * spectralSamples + k] *= window[k];
// The device window buffer is preallocated at construction for frames of
// exactly `dims`; apply() rejects any other dimensions and performs no
// per-frame allocation. Construction throws ProcessingError when no usable
// CUDA device is present.
class CudaSpectralWindower {
private:
    FrameDimensions dims_;
    std::size_t sampleCount_;
    cuda_helpers::DeviceBuffer dWindow_;

public:
    explicit CudaSpectralWindower(FrameDimensions dims);
    ~CudaSpectralWindower();
    CudaSpectralWindower(CudaSpectralWindower&&) = delete;
    CudaSpectralWindower& operator=(CudaSpectralWindower&&) = delete;
    CudaSpectralWindower(const CudaSpectralWindower&) = delete;
    CudaSpectralWindower& operator=(const CudaSpectralWindower&) = delete;

    // Multiplies the device-resident frame by the window, in place. Throws
    // ProcessingError on validation failure or any CUDA error.
    void apply(DeviceFrameBuffer& data, const SpectralWindow& window);
};

} // namespace oct
