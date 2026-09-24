#pragma once

#include "oct/cuda_helpers.hpp"
#include "oct/device_complex_frame_buffer.hpp"
#include "oct/device_frame_buffer.hpp"
#include "oct/dispersion.hpp"
#include "oct/k_linearization.hpp"
#include "oct/processing_error.hpp"
#include "oct/raw_frame.hpp"
#include "oct/spectral_window.hpp"

#include <cstddef>

namespace oct {

class CudaSpectralPreprocessor {
private:
    FrameDimensions dims_;
    std::size_t sampleCount_;
    cuda_helpers::DeviceBuffer dLeftIndices_;
    cuda_helpers::DeviceBuffer dWeights_;
    cuda_helpers::DeviceBuffer dCombinedCoefficients_;

public:
    CudaSpectralPreprocessor(FrameDimensions dims, const InterpolationMap& interpolationMap,
        const SpectralWindow& window, DispersionCoefficients dispersion);
    ~CudaSpectralPreprocessor();
    CudaSpectralPreprocessor(const CudaSpectralPreprocessor&) = delete;
    CudaSpectralPreprocessor& operator=(const CudaSpectralPreprocessor&) = delete;
    CudaSpectralPreprocessor(CudaSpectralPreprocessor&&) = delete;
    CudaSpectralPreprocessor& operator=(CudaSpectralPreprocessor&&) = delete;

    FrameDimensions dimensions() const noexcept { return dims_; }
    void process(const DeviceFrameBuffer& input, DeviceComplexFrameBuffer& output);
};

} // namespace oct
