#include "oct/background_subtraction.hpp"

#include <cmath>
#include <string>

namespace oct {

BackgroundSpectrum::BackgroundSpectrum(std::vector<float> values) {
    this->values_ = std::move(values);

    if (this->values_.empty()) {
        throw ProcessingError("background spectrum must not be empty");
    }

    for (std::size_t k = 0; k < this->values_.size(); k++) {
        const float sampleValue = this->values_[k];
        if (!std::isfinite(sampleValue)) {
            throw ProcessingError("background spectrum contains a non-finite value at k=" + std::to_string(k));
        }
    }
}

float BackgroundSpectrum::value(std::size_t k) const {
    const std::size_t spectrumSize = this->values_.size();

    if (k >= spectrumSize) {
        throw ProcessingError("background index out of range: k=" + std::to_string(k) + " for size " + std::to_string(spectrumSize));
    }

    return this->values_[k];
}

void validateBackgroundSubtraction(const FrameDimensions& dims, const BackgroundSpectrum& background) {
    // Throws FrameError when either dimension is zero or the product overflows.
    (void)dims.sampleCount();

    const std::size_t backgroundSize = background.size();
    if (backgroundSize != dims.spectralSamples) {
        throw ProcessingError("background size does not match spectral samples: background=" + 
            std::to_string(backgroundSize) + ", spectralSamples=" + 
            std::to_string(dims.spectralSamples));
    }
}

} // namespace oct
