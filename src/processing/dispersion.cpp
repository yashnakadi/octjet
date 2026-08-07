#include "oct/dispersion.hpp"

#include <cmath>
#include <string>

namespace oct {

DispersionCoefficients::DispersionCoefficients(float c2, float c3) {
    if (!std::isfinite(c2)) {
        throw ProcessingError("dispersion coefficient c2 must be finite, got " + std::to_string(c2));
    }
    if (!std::isfinite(c3)) {
        throw ProcessingError("dispersion coefficient c3 must be finite, got " + std::to_string(c3));
    }

    this->c2_ = c2;
    this->c3_ = c3;
}

float dispersionCoordinate(std::size_t k, std::size_t spectralSamples) {
    if (spectralSamples < 2) {
        throw ProcessingError("dispersion needs at least 2 spectral samples, got " + std::to_string(spectralSamples));
    }

    if (k >= spectralSamples) {
        throw ProcessingError("dispersion coordinate index out of range: k=" +
            std::to_string(k) + " for " + std::to_string(spectralSamples) + " spectral samples");
    }

    return static_cast<float>(k) / static_cast<float>(spectralSamples - 1) - 0.5f;
}

float dispersionPhase(const DispersionCoefficients& coefficients, float x) {
    const float x2 = x * x;
    const float x3 = x2 * x;
    return coefficients.c2() * x2 + coefficients.c3() * x3;
}

std::vector<cufftComplex> buildDispersionCorrection(std::size_t spectralSamples, const DispersionCoefficients& coefficients) {
    if (spectralSamples < 2) {
        throw ProcessingError("dispersion needs at least 2 spectral samples, got " +
            std::to_string(spectralSamples));
    }

    std::vector<cufftComplex> correction(spectralSamples);

    for (std::size_t k = 0; k < spectralSamples; k++) {
        const float x = static_cast<float>(k) / static_cast<float>(spectralSamples - 1) - 0.5f;
        const float x2 = x * x;
        const float x3 = x2 * x;
        const float phase = coefficients.c2() * x2 + coefficients.c3() * x3;

        // exp(-i * phase) = cos(phase) - i * sin(phase)
        correction[k].x = std::cos(phase);
        correction[k].y = -std::sin(phase);
    }

    return correction;
}

} // namespace oct
