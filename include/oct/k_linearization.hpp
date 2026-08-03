#pragma once

#include "oct/cuda_helpers.hpp"
#include "oct/device_frame_buffer.hpp"
#include "oct/processing_error.hpp"
#include "oct/raw_frame.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace oct {

// How strictly measured calibration phase must increase.
//
// The measured phase is interferometric and noisy: the calibration shipped
// in calibration/ rises strongly overall but contains a small number of local
// backward steps. The cubic least-squares fit below is insensitive to that
// noise, so RequireOverallIncreasing is the default. RequireStrictlyIncreasing
// rejects any backward step and is available for clean synthetic data.
enum class PhaseMonotonicity {
    RequireOverallIncreasing,
    RequireStrictlyIncreasing
};

// Rejects calibration phase data that cannot define an interpolation map:
// fewer than four samples (a cubic fit needs at least four points), any
// non-finite value, a non-increasing overall span (last <= first), and,
// under RequireStrictlyIncreasing, any backward step.
void validateCalibrationPhase(const std::vector<double>& measuredPhase, PhaseMonotonicity monotonicity);

// Fits pixelPosition = f(phase) as a third-order least-squares polynomial and
// returns the coefficients in ascending order (c0 + c1*p + c2*p^2 + c3*p^3).
// `phase` and `pixelPosition` must be the same non-empty length.
//
// The fit is performed on a phase axis normalized to [0, 1]; the returned
// coefficients are for that normalized axis. Normalization does not change
// the fitted cubic as a function, it only keeps the normal equations well
// conditioned (raw phase values reach ~2185 in the shipped calibration, whose
// sixth powers would otherwise overflow double precision accuracy).
std::vector<double> fitCubicPolynomial(const std::vector<double>& phase, const std::vector<double>& pixelPosition);

// Evaluates a polynomial given in ascending coefficient order.
double evaluatePolynomial(const std::vector<double>& coefficients, double x);

// Linear-interpolation map: for every output spectral sample k, the index of
// the left input sample and the weight of the right one.
class InterpolationMap {
private:
    std::vector<std::uint32_t> leftIndices_;
    std::vector<float> weights_;

public:
    // Throws ProcessingError when the arrays are empty or unequal in size,
    // when a weight is non-finite or outside [0, 1], or when leftIndex + 1
    // would read past the end of a spectrum of size().
    InterpolationMap(std::vector<std::uint32_t> leftIndices, std::vector<float> weights);

    std::size_t size() const noexcept { return leftIndices_.size(); }
    const std::uint32_t* leftIndexData() const noexcept { return leftIndices_.data(); }
    const float* weightData() const noexcept { return weights_.data(); }

    // Bounds-checked access; throws ProcessingError on out-of-range k.
    std::uint32_t leftIndex(std::size_t k) const;
    float weight(std::size_t k) const;
};

// Builds the interpolation map from measured calibration phase, reproducing
// the calibration behavior of the existing OCTSharp system:
//   1. measured phase values are associated with pixel positions 1..N
//   2. N uniformly spaced phase values span the first to the last measurement
//   3. a third-order least-squares polynomial fits pixelPosition = f(phase)
//   4. the polynomial is evaluated at every uniformly spaced phase
//   5. the resulting positions are converted from one-based to zero-based
//   6. each position becomes floor(position) plus a fractional weight
//   7. positions outside [0, N-1] are clamped so leftIndex + 1 stays in range
InterpolationMap buildInterpolationMap(
    const std::vector<double>& measuredPhase,
    PhaseMonotonicity monotonicity = PhaseMonotonicity::RequireOverallIncreasing);

// Validates that a map can be applied to frames of `dims`: the map size must
// equal dims.spectralSamples.
void validateKLinearization(const FrameDimensions& dims, const InterpolationMap& map);

// CUDA k-linearization. One thread per output sample:
// output[aLineStart + k] = input[aLineStart + leftIndex[k]] * (1.0f - weight[k]) + input[aLineStart + leftIndex[k] + 1] * weight[k];
// The map is uploaded to the device once during construction; linearize()
// performs no allocation and no calibration upload. Input and output must be
// different device buffers. The class directly owns its device buffers (no
// PImpl) and is intentionally non-copyable and non-movable. Construction
// throws ProcessingError when no usable CUDA device is present.
class CudaKLinearizer {
private:
    FrameDimensions dims_;
    std::size_t sampleCount_;
    cuda_helpers::DeviceBuffer dLeftIndices_;
    cuda_helpers::DeviceBuffer dWeights_;

public:
    CudaKLinearizer(FrameDimensions dims, const InterpolationMap& map);
    ~CudaKLinearizer();
    CudaKLinearizer(CudaKLinearizer&&) = delete;
    CudaKLinearizer& operator=(CudaKLinearizer&&) = delete;
    CudaKLinearizer(const CudaKLinearizer&) = delete;
    CudaKLinearizer& operator=(const CudaKLinearizer&) = delete;

    // Resamples `input` into `output`. Both must match the dimensions given
    // at construction and must be different buffers. Throws ProcessingError
    // on validation failure or any CUDA error.
    void linearize(const DeviceFrameBuffer& input, DeviceFrameBuffer& output);
};

} // namespace oct
