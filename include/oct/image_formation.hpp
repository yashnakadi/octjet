#pragma once

#include "oct/device_complex_frame_buffer.hpp"
#include "oct/device_image_buffer.hpp"
#include "oct/processing_error.hpp"
#include "oct/raw_frame.hpp"

#include <cstddef>

namespace oct {

// Floor applied to the magnitude before the logarithm, so a zero-magnitude
// bin produces a finite value instead of -infinity. 1e-6 corresponds to a
// -120 dB floor.
constexpr float kDefaultMagnitudeEpsilon = 1.0e-6f;

// CUDA image formation: magnitude, half-depth selection, and logarithmic
// compression in one pass.
//
// Input  (from the FFT stage): fftData[aLine * spectralSamples + depthBin]
//                              as cufftComplex, [aLines x spectralSamples]
// Output (B-scan image):       image[aLine * depthBins + depth]
//                              as float,        [aLines x depthBins]
// with depthBins = spectralSamples / 2.
//
// One thread per output image sample computes:
//   magnitude     = sqrtf(re * re + im * im)
//   safeMagnitude = fmaxf(magnitude, epsilon)
//   output        = 20.0f * log10f(safeMagnitude)
//
// Logarithmic compression is required because OCT reflectivity spans several
// orders of magnitude: strong specular reflections and weak scattering from
// deeper tissue cannot both be represented usefully on a linear scale. The
// output is therefore a logarithmic amplitude in dB. These are float values,
// NOT display-ready pixels: normalization, dynamic-range clipping, and
// grayscale mapping are deliberately deferred to a later stage.
//
// Half-depth selection: the signal entering the FFT is real valued, so each
// transform is conjugate symmetric and the two depth halves mirror each
// other. Only bins 0 .. depthBins - 1 are retained (0 .. 1023 for 2048
// spectral samples); bins depthBins .. spectralSamples - 1 are discarded.
// Keeping the first half is the initial choice; the physical depth
// orientation must be verified against real OCT data and kept consistent
// with the forward-FFT sign convention and the future dispersion-phase
// convention. No FFT normalization is applied before the magnitude, so the
// values carry cuFFT's unnormalized scale.
class CudaImageFormer {
private:
    FrameDimensions dims_;
    std::size_t depthBins_;
    std::size_t imageSampleCount_;
    float epsilon_;

public:
    explicit CudaImageFormer(FrameDimensions dims,
                             float epsilon = kDefaultMagnitudeEpsilon);
    ~CudaImageFormer();
    CudaImageFormer(CudaImageFormer&&) = delete;
    CudaImageFormer& operator=(CudaImageFormer&&) = delete;
    CudaImageFormer(const CudaImageFormer&) = delete;
    CudaImageFormer& operator=(const CudaImageFormer&) = delete;

    FrameDimensions dimensions() const noexcept { return dims_; }
    std::size_t depthBins() const noexcept { return depthBins_; }
    std::size_t imageSampleCount() const noexcept { return imageSampleCount_; }
    float epsilon() const noexcept { return epsilon_; }

    // Forms the B-scan image from the transformed frame. Both buffers must
    // match the dimensions given at construction. Throws ProcessingError on
    // validation failure or any CUDA error.
    void formImage(const DeviceComplexFrameBuffer& fftInput, DeviceImageBuffer& output);
};

} // namespace oct
