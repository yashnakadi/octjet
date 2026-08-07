#pragma once

#include "oct/cuda_helpers.hpp"
#include "oct/device_complex_frame_buffer.hpp"
#include "oct/device_frame_buffer.hpp"
#include "oct/dispersion.hpp"
#include "oct/processing_error.hpp"
#include "oct/raw_frame.hpp"

#include <cstddef>

namespace oct {

class CudaRealToComplexConverter {
private:
    FrameDimensions dims_;
    std::size_t sampleCount_;
    cuda_helpers::DeviceBuffer dCorrection_;

public:
    CudaRealToComplexConverter(FrameDimensions dims, DispersionCoefficients dispersion);
    ~CudaRealToComplexConverter();
    CudaRealToComplexConverter(CudaRealToComplexConverter&&) = delete;
    CudaRealToComplexConverter& operator=(CudaRealToComplexConverter&&) = delete;
    CudaRealToComplexConverter(const CudaRealToComplexConverter&) = delete;
    CudaRealToComplexConverter& operator=(const CudaRealToComplexConverter&) = delete;

    // Converts `input` into `output`, applying the precomputed dispersion phasor.
    void convert(const DeviceFrameBuffer& input, DeviceComplexFrameBuffer& output);
};

} // namespace oct
