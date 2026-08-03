#pragma once

#include "oct/device_complex_frame_buffer.hpp"
#include "oct/device_frame_buffer.hpp"
#include "oct/processing_error.hpp"
#include "oct/raw_frame.hpp"

#include <cstddef>

namespace oct {

// CUDA real-to-complex conversion. One thread per logical sample:
//   complexOutput[i].x = realInput[i];
//   complexOutput[i].y = 0.0f;
// The packed real input is read only and left unchanged.
//
// This is deliberately a separate stage. Dispersion compensation is not
// implemented yet; when it is added, this kernel can be replaced by a
// combined conversion-and-dispersion kernel of the form
//   complexOutput[i].x = realInput[i] * cosf(phaseCorrection[k]);
//   complexOutput[i].y = realInput[i] * sinf(phaseCorrection[k]);
// without changing the complex buffer, its layout, or the FFT stage.
//
// The converter owns no device memory and performs no per-frame allocation.
// It is non-copyable and non-movable for consistency with the other CUDA
// stages. Construction throws ProcessingError when no usable CUDA device is
// present.
class CudaRealToComplexConverter {
private:
    FrameDimensions dims_;
    std::size_t sampleCount_;

public:
    explicit CudaRealToComplexConverter(FrameDimensions dims);
    ~CudaRealToComplexConverter();
    CudaRealToComplexConverter(CudaRealToComplexConverter&&) = delete;
    CudaRealToComplexConverter& operator=(CudaRealToComplexConverter&&) = delete;
    CudaRealToComplexConverter(const CudaRealToComplexConverter&) = delete;
    CudaRealToComplexConverter& operator=(const CudaRealToComplexConverter&) = delete;

    // Converts `input` into `output`. Both must match the dimensions given at
    // construction. Throws ProcessingError on validation failure or any CUDA
    // error.
    void convert(const DeviceFrameBuffer& input, DeviceComplexFrameBuffer& output);
};

} // namespace oct
