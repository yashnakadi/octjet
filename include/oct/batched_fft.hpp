#pragma once

#include "oct/device_complex_frame_buffer.hpp"
#include "oct/processing_error.hpp"
#include "oct/raw_frame.hpp"

#include <cufft.h>

#include <cstddef>

namespace oct {

// Batched in-place forward complex-to-complex FFT over a whole frame.
//
// One independent one-dimensional transform of length spectralSamples is
// performed per A-line, with aLines transforms per frame. Because the
// complex buffer is packed as complexData[aLine * spectralSamples + k], the
// batches are contiguous and a plain cufftPlan1d() describes the layout
// exactly, so no advanced-layout plan is required.
//
// Plan configuration:
//   transform length: spectralSamples
//   transform type:   CUFFT_C2C
//   batch count:      aLines
//
// The transform is single precision, executed in place, and forward. cuFFT
// forward transforms are UNNORMALIZED: a length-N transform of a constant
// signal produces N at DC. The output is deliberately not divided by
// spectralSamples here; any scaling belongs to a later stage.
//
// All spectralSamples bins are kept; no half-depth cropping, FFT shift,
// magnitude, or log compression happens in this stage.
//
// The plan is created once during construction and destroyed in the
// destructor; execute() creates no plan and allocates nothing.
class CudaBatchedComplexFft {
private:
    FrameDimensions dims_;
    std::size_t complexSampleCount_;
    cufftHandle plan_;

public:
    explicit CudaBatchedComplexFft(FrameDimensions dims);
    ~CudaBatchedComplexFft();
    CudaBatchedComplexFft(CudaBatchedComplexFft&&) = delete;
    CudaBatchedComplexFft& operator=(CudaBatchedComplexFft&&) = delete;
    CudaBatchedComplexFft(const CudaBatchedComplexFft&) = delete;
    CudaBatchedComplexFft& operator=(const CudaBatchedComplexFft&) = delete;

    // Transforms `buffer` in place. Its dimensions and complex element count
    // must match the ones given at construction. The transformed data stays
    // resident on the GPU. Throws ProcessingError on validation failure or
    // any cuFFT or CUDA error.
    void execute(DeviceComplexFrameBuffer& buffer);
};

} // namespace oct
