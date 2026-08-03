#include "oct/k_linearization.hpp"

#include <cmath>
#include <string>
#include <utility>

namespace oct {

void validateCalibrationPhase(const std::vector<double>& measuredPhase, PhaseMonotonicity monotonicity) {
    const std::size_t sampleCount = measuredPhase.size();

    // A third-order fit needs at least four points.
    if (sampleCount < 4) {
        throw ProcessingError("calibration phase needs at least 4 samples, got " + std::to_string(sampleCount));
    }

    for (std::size_t i = 0; i < sampleCount; i++) {
        if (!std::isfinite(measuredPhase[i])) {
            throw ProcessingError("calibration phase contains a non-finite value at pixel " + std::to_string(i + 1));
        }
    }

    const double firstPhase = measuredPhase[0];
    const double lastPhase = measuredPhase[sampleCount - 1];
    if (!(lastPhase > firstPhase)) {
        throw ProcessingError("calibration phase is not increasing overall: first=" +
                              std::to_string(firstPhase) + ", last=" + std::to_string(lastPhase));
    }

    if (monotonicity == PhaseMonotonicity::RequireStrictlyIncreasing) {
        for (std::size_t i = 0; i + 1 < sampleCount; i++) {
            if (!(measuredPhase[i + 1] > measuredPhase[i])) {
                throw ProcessingError("calibration phase is not strictly increasing at pixel " +
                                      std::to_string(i + 1) + ": " +
                                      std::to_string(measuredPhase[i]) + " then " +
                                      std::to_string(measuredPhase[i + 1]));
            }
        }
    }
}

double evaluatePolynomial(const std::vector<double>& coefficients, double x) {
    // Horner evaluation over ascending coefficients.
    double result = 0.0;
    for (std::size_t i = coefficients.size(); i-- > 0;) {
        result = result * x + coefficients[i];
    }
    return result;
}

std::vector<double> fitCubicPolynomial(const std::vector<double>& phase, const std::vector<double>& pixelPosition) {
    const std::size_t pointCount = phase.size();
    if (pointCount != pixelPosition.size()) {
        throw ProcessingError("cubic fit needs matching input sizes: phase=" +
                              std::to_string(pointCount) + ", pixelPosition=" +
                              std::to_string(pixelPosition.size()));
    }
    if (pointCount < 4) {
        throw ProcessingError("cubic fit needs at least 4 points, got " + std::to_string(pointCount));
    }

    // Normalize the phase axis to [0, 1] so the normal equations stay well
    // conditioned. This does not change the fitted cubic as a function.
    double minimumPhase = phase[0];
    double maximumPhase = phase[0];
    for (std::size_t i = 1; i < pointCount; i++) {
        if (phase[i] < minimumPhase) {
            minimumPhase = phase[i];
        }
        if (phase[i] > maximumPhase) {
            maximumPhase = phase[i];
        }
    }
    const double phaseSpan = maximumPhase - minimumPhase;
    if (!(phaseSpan > 0.0)) {
        throw ProcessingError("cubic fit needs a non-zero phase span");
    }

    // Build the 4x4 normal equations for the design matrix [1, t, t^2, t^3].
    // normalMatrix × coefficients = normalVector
    constexpr std::size_t kTermCount = 4;
    double normalMatrix[kTermCount][kTermCount] = {};
    double normalVector[kTermCount] = {};

    for (std::size_t i = 0; i < pointCount; i++) {
        const double t = (phase[i] - minimumPhase) / phaseSpan;

        double powers[kTermCount];
        powers[0] = 1.0;
        powers[1] = t;
        powers[2] = t * t;
        powers[3] = t * t * t;

        for (std::size_t row = 0; row < kTermCount; row++) {
            for (std::size_t column = 0; column < kTermCount; column++) {
                normalMatrix[row][column] += powers[row] * powers[column];
            }
            normalVector[row] += powers[row] * pixelPosition[i];
        }
    }

    // Solve by Gaussian elimination with partial pivoting.
    for (std::size_t column = 0; column < kTermCount; column++) {
        std::size_t pivotRow = column;
        double pivotMagnitude = std::fabs(normalMatrix[column][column]);
        for (std::size_t row = column + 1; row < kTermCount; row++) {
            const double magnitude = std::fabs(normalMatrix[row][column]);
            if (magnitude > pivotMagnitude) {
                pivotMagnitude = magnitude;
                pivotRow = row;
            }
        }
        if (!(pivotMagnitude > 0.0)) {
            throw ProcessingError("cubic fit is singular; calibration phase is degenerate");
        }

        if (pivotRow != column) {
            for (std::size_t c = 0; c < kTermCount; c++) {
                const double swap = normalMatrix[column][c];
                normalMatrix[column][c] = normalMatrix[pivotRow][c];
                normalMatrix[pivotRow][c] = swap;
            }
            const double swapValue = normalVector[column];
            normalVector[column] = normalVector[pivotRow];
            normalVector[pivotRow] = swapValue;
        }

        for (std::size_t row = column + 1; row < kTermCount; row++) {
            const double factor = normalMatrix[row][column] / normalMatrix[column][column];
            for (std::size_t c = column; c < kTermCount; c++) {
                normalMatrix[row][c] -= factor * normalMatrix[column][c];
            }
            normalVector[row] -= factor * normalVector[column];
        }
    }

    std::vector<double> coefficients(kTermCount, 0.0);
    for (std::size_t row = kTermCount; row-- > 0;) {
        double sum = normalVector[row];
        for (std::size_t c = row + 1; c < kTermCount; c++) {
            sum -= normalMatrix[row][c] * coefficients[c];
        }
        coefficients[row] = sum / normalMatrix[row][row];
    }

    return coefficients;
}

InterpolationMap::InterpolationMap(std::vector<std::uint32_t> leftIndices, std::vector<float> weights) {
    this->leftIndices_ = std::move(leftIndices);
    this->weights_ = std::move(weights);

    if (this->leftIndices_.empty()) {
        throw ProcessingError("interpolation map must not be empty");
    }
    if (this->leftIndices_.size() != this->weights_.size()) {
        throw ProcessingError("interpolation map arrays differ in size: indices=" +
                              std::to_string(this->leftIndices_.size()) + ", weights=" +
                              std::to_string(this->weights_.size()));
    }

    const std::size_t mapSize = this->leftIndices_.size();
    for (std::size_t k = 0; k < mapSize; k++) {
        const float weight = this->weights_[k];
        if (!std::isfinite(weight)) {
            throw ProcessingError("interpolation weight is non-finite at k=" + std::to_string(k));
        }
        if (weight < 0.0f || weight > 1.0f) {
            throw ProcessingError("interpolation weight out of range [0, 1] at k=" +
                                  std::to_string(k) + ": " + std::to_string(weight));
        }

        // Both leftIndex and leftIndex + 1 must be readable from a spectrum
        // of mapSize samples.
        const std::size_t leftIndex = this->leftIndices_[k];
        if (leftIndex + 1 >= mapSize) {
            throw ProcessingError("interpolation index out of range at k=" + std::to_string(k) +
                                  ": leftIndex=" + std::to_string(leftIndex) +
                                  " needs leftIndex + 1 < " + std::to_string(mapSize));
        }
    }
}

std::uint32_t InterpolationMap::leftIndex(std::size_t k) const {
    if (k >= this->leftIndices_.size()) {
        throw ProcessingError("interpolation map index out of range: k=" + std::to_string(k) +
                              " for size " + std::to_string(this->leftIndices_.size()));
    }
    return this->leftIndices_[k];
}

float InterpolationMap::weight(std::size_t k) const {
    if (k >= this->weights_.size()) {
        throw ProcessingError("interpolation map index out of range: k=" + std::to_string(k) +
                              " for size " + std::to_string(this->weights_.size()));
    }
    return this->weights_[k];
}

InterpolationMap buildInterpolationMap(const std::vector<double>& measuredPhase, PhaseMonotonicity monotonicity) {
    validateCalibrationPhase(measuredPhase, monotonicity);

    const std::size_t sampleCount = measuredPhase.size();

    // Step 1: OCTSharp-style one-based pixel positions 1..N.
    std::vector<double> pixelPosition(sampleCount, 0.0);
    for (std::size_t i = 0; i < sampleCount; i++) {
        pixelPosition[i] = static_cast<double>(i) + 1.0;
    }

    // Step 2: N uniformly spaced phase values from the first to the last
    // measured phase.
    const double firstPhase = measuredPhase[0];
    const double lastPhase = measuredPhase[sampleCount - 1];
    const double span = lastPhase - firstPhase;
    const double intervalCount = static_cast<double>(sampleCount - 1);

    std::vector<double> evenPhase(sampleCount, 0.0);
    for (std::size_t i = 0; i < sampleCount; i++) {
        evenPhase[i] = firstPhase + (static_cast<double>(i) * span / intervalCount);
    }

    // Step 3: fit pixelPosition = f(phase) with a third-order polynomial.
    const std::vector<double> coefficients = fitCubicPolynomial(measuredPhase, pixelPosition);

    // fitCubicPolynomial works on a phase axis normalized to [0, 1] using the
    // measured minimum and maximum, so evaluation must use the same mapping.
    double minimumPhase = measuredPhase[0];
    double maximumPhase = measuredPhase[0];
    for (std::size_t i = 1; i < sampleCount; i++) {
        if (measuredPhase[i] < minimumPhase) {
            minimumPhase = measuredPhase[i];
        }
        if (measuredPhase[i] > maximumPhase) {
            maximumPhase = measuredPhase[i];
        }
    }
    const double normalizationSpan = maximumPhase - minimumPhase;

    std::vector<std::uint32_t> leftIndices(sampleCount, 0);
    std::vector<float> weights(sampleCount, 0.0f);

    const double highestPosition = static_cast<double>(sampleCount - 1);

    for (std::size_t i = 0; i < sampleCount; i++) {
        // Step 4: evaluate the polynomial at the uniformly spaced phase.
        const double normalizedPhase = (evenPhase[i] - minimumPhase) / normalizationSpan;
        const double oneBasedPosition = evaluatePolynomial(coefficients, normalizedPhase);

        // Step 5: one-based to zero-based indexing.
        double position = oneBasedPosition - 1.0;

        // Step 7 (endpoints): clamp so leftIndex and leftIndex + 1 are always
        // inside the input spectrum. Non-finite results are clamped too.
        if (!std::isfinite(position) || position < 0.0) {
            position = 0.0;
        }
        if (position > highestPosition) {
            position = highestPosition;
        }

        // Step 6: split into an integer left index and a fractional weight.
        double leftPosition = std::floor(position);
        double weight = position - leftPosition;

        // The final sample has no right neighbour, so it is expressed as the
        // left neighbour with full weight on the right one.
        if (leftPosition > highestPosition - 1.0) {
            leftPosition = highestPosition - 1.0;
            weight = 1.0;
        }

        leftIndices[i] = static_cast<std::uint32_t>(leftPosition);
        weights[i] = static_cast<float>(weight);
    }

    return InterpolationMap(std::move(leftIndices), std::move(weights));
}

void validateKLinearization(const FrameDimensions& dims, const InterpolationMap& map) {
    // Throws FrameError when either dimension is zero or the product overflows.
    (void)dims.sampleCount();

    const std::size_t mapSize = map.size();
    if (mapSize != dims.spectralSamples) {
        throw ProcessingError("interpolation map size does not match spectral samples: map=" +
                              std::to_string(mapSize) + ", spectralSamples=" +
                              std::to_string(dims.spectralSamples));
    }
}

} // namespace oct
