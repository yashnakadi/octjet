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
#include <vector>

namespace oct {

class CudaSpectralPreprocessor {
private:
    FrameDimensions dims_;
    std::size_t sampleCount_;
    cuda_helpers::DeviceBuffer dLeftIndices_;
    cuda_helpers::DeviceBuffer dWeights_;
    cuda_helpers::DeviceBuffer dCombinedCoefficients_;
    std::vector<float> windowValues_;
    std::vector<cufftComplex> combinedHost_;

    // The last coeffs that dCombinedCoefficients_ was built from.
    DispersionCoefficients dispersion_;
    
    void uploadCombinedCoefficients();

public:
    CudaSpectralPreprocessor(FrameDimensions dims, const InterpolationMap& interpolationMap,
        const SpectralWindow& window, DispersionCoefficients dispersion);
    ~CudaSpectralPreprocessor();
    CudaSpectralPreprocessor(const CudaSpectralPreprocessor&) = delete;
    CudaSpectralPreprocessor& operator=(const CudaSpectralPreprocessor&) = delete;
    CudaSpectralPreprocessor(CudaSpectralPreprocessor&&) = delete;
    CudaSpectralPreprocessor& operator=(CudaSpectralPreprocessor&&) = delete;

    FrameDimensions dimensions() const noexcept { return dims_; }

    const DispersionCoefficients& dispersion() const noexcept { return dispersion_; }

    // Rebuilds and re-uploads only the combined window x dispersion coefficients
    // Returns false and does nothing when the requested pair is already the one in use.
    bool setDispersion(const DispersionCoefficients& dispersion);

    void process(const DeviceFrameBuffer& input, DeviceComplexFrameBuffer& output);
};

} // namespace oct
