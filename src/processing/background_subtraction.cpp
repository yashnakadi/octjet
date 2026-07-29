#include "oct/background_subtraction.hpp"

#include <cmath>
#include <string>

namespace oct {

BackgroundSpectrum::BackgroundSpectrum(std::vector<float> values)
    : values_(std::move(values)) {
    if (values_.empty()) {
        throw ProcessingError("background spectrum must not be empty");
    }
    for (std::size_t k = 0; k < values_.size(); ++k) {
        if (!std::isfinite(values_[k])) {
            throw ProcessingError("background spectrum contains a non-finite value at k=" +
                                  std::to_string(k));
        }
    }
}

float BackgroundSpectrum::value(std::size_t k) const {
    if (k >= values_.size()) {
        throw ProcessingError("background index out of range: k=" + std::to_string(k) +
                              " for size " + std::to_string(values_.size()));
    }
    return values_[k];
}

void validateBackgroundSubtraction(const FrameDimensions& dims,
                                   const BackgroundSpectrum& background,
                                   const float* output,
                                   std::size_t outputCount) {
    const std::size_t samples = dims.sampleCount(); // throws on invalid dimensions
    if (background.size() != dims.spectralSamples) {
        throw ProcessingError("background size does not match spectral samples: background=" +
                              std::to_string(background.size()) + ", spectralSamples=" +
                              std::to_string(dims.spectralSamples));
    }
    if (output == nullptr) {
        throw ProcessingError("output buffer must not be null");
    }
    if (outputCount != samples) {
        throw ProcessingError("output buffer size does not match frame: expected " +
                              std::to_string(samples) + " floats, got " +
                              std::to_string(outputCount));
    }
}

} // namespace oct
