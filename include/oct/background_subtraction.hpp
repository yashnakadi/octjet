#pragma once

#include "oct/processing_error.hpp"
#include "oct/raw_frame.hpp"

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
// dims.spectralSamples and output must be a non-null buffer of exactly
// dims.sampleCount() floats. Throws ProcessingError (or FrameError for
// invalid dimensions).
void validateBackgroundSubtraction(const FrameDimensions& dims,
                                   const BackgroundSpectrum& background,
                                   const float* output,
                                   std::size_t outputCount);

// True when the engine was built with CUDA and a usable device is present.
bool cudaProcessingAvailable();

// CUDA background subtraction. For every sample:
//   output[aLine * spectralSamples + k] =
//       static_cast<float>(raw[aLine * spectralSamples + k]) - background[k];
// Device buffers are preallocated at construction for frames of exactly
// `dims`; subtract() rejects any other dimensions and performs no per-frame
// allocation. There is no CPU fallback: on non-CUDA builds or when no device
// is usable, construction throws ProcessingError.
class CudaBackgroundSubtractor {
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;

public:
    explicit CudaBackgroundSubtractor(FrameDimensions dims);
    ~CudaBackgroundSubtractor();
    CudaBackgroundSubtractor(CudaBackgroundSubtractor&&) noexcept;
    CudaBackgroundSubtractor& operator=(CudaBackgroundSubtractor&&) noexcept;
    CudaBackgroundSubtractor(const CudaBackgroundSubtractor&) = delete;
    CudaBackgroundSubtractor& operator=(const CudaBackgroundSubtractor&) = delete;

    // The caller owns `output` (exactly frame sampleCount() floats). Throws
    // ProcessingError on validation failure or any CUDA error.
    void subtract(const RawFrameView& frame,
                  const BackgroundSpectrum& background,
                  float* output,
                  std::size_t outputCount);
};

} // namespace oct
