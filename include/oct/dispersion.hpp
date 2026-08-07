#pragma once

#include "oct/processing_error.hpp"

#include <cufft.h>

#include <cstddef>
#include <vector>

namespace oct {

// For N = spectralSamples and k = 0 .. N-1:
//
//   x(k)        = k / (N - 1) - 0.5          spans approximately [-0.5, +0.5]
//   phase(k)    = c2 * x(k)^2 + c3 * x(k)^3  radians
//   correction  = exp(-i * phase(k))
//
// Written out with exp(-i*phi) = cos(phi) - i*sin(phi):
//   correctionReal[k] =  cosf(phase(k))
//   correctionImag[k] = -sinf(phase(k))
//
// Applied to a real spectral sample `value`:
//   output.x = value * correctionReal[k]
//   output.y = value * correctionImag[k]
//
// c2 controls second-order, symmetric phase curvature: x^2 is even, so
// phase(+x) == phase(-x).
// c3 controls third-order, asymmetric phase curvature: x^3 is odd, so
// phase(+x) == -phase(-x).
//
// c2 = 0 and c3 = 0 gives correction (1, 0) for every k
class DispersionCoefficients {
private:
    float c2_;
    float c3_;

public:
    // Throws ProcessingError when either coefficient is NaN or infinite.
    // Zero is valid for both.
    DispersionCoefficients(float c2, float c3);

    // Convenience for "no dispersion correction".
    static DispersionCoefficients none() { return DispersionCoefficients(0.0f, 0.0f); }

    float c2() const noexcept { return c2_; }
    float c3() const noexcept { return c3_; }
};

// x(k) = k / (spectralSamples - 1) - 0.5.
// Requires spectralSamples >= 2 and k < spectralSamples.
float dispersionCoordinate(std::size_t k, std::size_t spectralSamples);

// phase = c2 * x^2 + c3 * x^3.
float dispersionPhase(const DispersionCoefficients& coefficients, float x);

// Builds the complex correction array, one cufftComplex per spectral sample,
// with .x = cosf(phase) and .y = -sinf(phase).
std::vector<cufftComplex> buildDispersionCorrection(std::size_t spectralSamples, const DispersionCoefficients& coefficients);

} // namespace oct
