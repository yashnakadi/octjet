#include "oct/spectral_window.hpp"

#include <cmath>
#include <string>

namespace oct {

SpectralWindow::SpectralWindow(std::vector<float> values) {
    this->values_ = std::move(values);

    if (this->values_.empty()) {
        throw ProcessingError("spectral window must not be empty");
    }

    for (std::size_t k = 0; k < this->values_.size(); k++) {
        const float coefficient = this->values_[k];
        if (!std::isfinite(coefficient)) {
            throw ProcessingError("spectral window contains a non-finite value at k=" + std::to_string(k));
        }
    }
}

float SpectralWindow::value(std::size_t k) const {
    const std::size_t windowSize = this->values_.size();

    if (k >= windowSize) {
        throw ProcessingError("window index out of range: k=" + std::to_string(k) + " for size " + std::to_string(windowSize));
    }

    return this->values_[k];
}

SpectralWindow SpectralWindow::hann(std::size_t spectralSamples) {
    if (spectralSamples < 2) {
        throw ProcessingError("Hann window requires at least 2 spectral samples, got " + std::to_string(spectralSamples));
    }

    const float pi = 3.14159265358979323846f;
    std::vector<float> values(spectralSamples, 0.0f);

    for (std::size_t k = 0; k < spectralSamples; k++) {
        const float angle = 2.0f * pi * static_cast<float>(k) / static_cast<float>(spectralSamples - 1);
        values[k] = 0.5f * (1.0f - std::cos(angle));
    }

    return SpectralWindow(std::move(values));
}

void validateSpectralWindowing(const FrameDimensions& dims, const SpectralWindow& window) {
    // Throws FrameError when either dimension is zero or the product overflows.
    (void)dims.sampleCount();

    const std::size_t windowSize = window.size();
    if (windowSize != dims.spectralSamples) {
        throw ProcessingError("window size does not match spectral samples: window=" +
                              std::to_string(windowSize) + ", spectralSamples=" +
                              std::to_string(dims.spectralSamples));
    }
}

} // namespace oct
