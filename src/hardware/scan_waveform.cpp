#include "oct/scan_waveform.hpp"

#include <cmath>
#include <limits>
#include <string>

namespace oct {


void validateGalvoScanParameters(const GalvoScanParameters& parameters) {
    // A forward ramp needs at least two points.
    if (parameters.activeLines < 2) {
        throw ProcessingError("galvo scan needs at least 2 active A-lines, got " +
            std::to_string(parameters.activeLines));
    }

    // Without flyback samples the cycle would jump from xMax straight back to
    // xMin in a single camera line.
    if (parameters.flybackSamples == 0) {
        throw ProcessingError("galvo scan needs at least one flyback sample");
    }

    if (!std::isfinite(parameters.xMinVolts) || !std::isfinite(parameters.xMaxVolts) ||
        !std::isfinite(parameters.yAmplitudeVolts)) {
        throw ProcessingError("galvo scan voltages must be finite");
    }

    if (!(parameters.xMinVolts < parameters.xMaxVolts)) {
        throw ProcessingError("galvo X minimum must be less than X maximum: xMin=" +
            std::to_string(parameters.xMinVolts) + ", xMax=" + std::to_string(parameters.xMaxVolts));
    }

    // Restricted to the currently tested envelope, not the MCC's +/-10 V
    // capability. Smaller scans are fine; larger ones are refused.
    if (parameters.xMinVolts < kTestedXMinVolts) {
        throw ProcessingError("galvo X minimum is outside the tested range");
    }

    if (parameters.xMaxVolts > kTestedXMaxVolts) {
        throw ProcessingError("galvo X maximum is outside the tested range");
    }

    if (parameters.yAmplitudeVolts < 0.0) {
        throw ProcessingError("galvo Y amplitude must not be negative, got " +
            std::to_string(parameters.yAmplitudeVolts));
    }
    if (parameters.yAmplitudeVolts > kTestedYAmplitudeMaxVolts) {
        throw ProcessingError("galvo Y amplitude is outside the tested range");
    }

    // activeLines + flybackSamples must not overflow.
    if (parameters.activeLines > std::numeric_limits<std::size_t>::max() - parameters.flybackSamples) {
        throw ProcessingError("scan cycle length overflows: activeLines=" +
            std::to_string(parameters.activeLines) + " + flybackSamples=" +
            std::to_string(parameters.flybackSamples));
    }

    // 1 is the non-volumetric case.
    if (parameters.bScansPerVolume == 0) {
        throw ProcessingError("galvo scan needs at least 1 B-scan per volume");
    }

    // The volume waveform is allocated from this product, so it is checked before anything is sized from it.
    const std::size_t cycleSamples = parameters.activeLines + parameters.flybackSamples;
    if (parameters.bScansPerVolume > std::numeric_limits<std::size_t>::max() / cycleSamples) {
        throw ProcessingError("volume sample count overflows: bScansPerVolume=" +
            std::to_string(parameters.bScansPerVolume) + " * scanCycleSamples=" +
            std::to_string(cycleSamples));
    }
}

std::size_t scanCycleSamples(const GalvoScanParameters& parameters) {
    validateGalvoScanParameters(parameters);
    return parameters.activeLines + parameters.flybackSamples;
}

std::size_t volumeSampleCount(const GalvoScanParameters& parameters) {
    return parameters.bScansPerVolume * scanCycleSamples(parameters);
}

double galvoYPosition(const GalvoScanParameters& parameters, std::size_t bScanIndex) {
    validateGalvoScanParameters(parameters);

    if (bScanIndex >= parameters.bScansPerVolume) {
        throw ProcessingError("B-scan index " + std::to_string(bScanIndex) +
            " is outside the volume of " + std::to_string(parameters.bScansPerVolume) + " B-scans");
    }

    if (parameters.bScansPerVolume == 1) {
        return 0.0;
    }

    // Evenly spaced, both endpoints included.
    const double span = 2.0 * parameters.yAmplitudeVolts;
    return -parameters.yAmplitudeVolts +
        span * static_cast<double>(bScanIndex) / static_cast<double>(parameters.bScansPerVolume - 1);
}

std::vector<double> buildGalvoXWaveform(const GalvoScanParameters& parameters) {
    const std::size_t cycleSamples = scanCycleSamples(parameters);
    std::vector<double> waveform(volumeSampleCount(parameters), 0.0);

    const double span = parameters.xMaxVolts - parameters.xMinVolts;

    // Every B-scan repeats the same trajectory; only Y differs between them.
    for (std::size_t bScan = 0; bScan < parameters.bScansPerVolume; bScan++) {
        const std::size_t base = bScan * cycleSamples;

        // Active forward sweep
        for (std::size_t i = 0; i < parameters.activeLines; i++) {
            const double t = static_cast<double>(i) / static_cast<double>(parameters.activeLines - 1);
            waveform[base + i] = parameters.xMinVolts + span * t;
        }

        // Flyback
        for (std::size_t j = 0; j < parameters.flybackSamples; j++) {
            const double t = static_cast<double>(j + 1) / static_cast<double>(parameters.flybackSamples);
            waveform[base + parameters.activeLines + j] = parameters.xMaxVolts - span * t;
        }
    }

    return waveform;
}

std::vector<double> buildGalvoYWaveform(const GalvoScanParameters& parameters) {
    const std::size_t cycleSamples = scanCycleSamples(parameters);
    std::vector<double> waveform(volumeSampleCount(parameters), 0.0);

    if (parameters.bScansPerVolume == 1) {
        return waveform;
    }

    for (std::size_t bScan = 0; bScan < parameters.bScansPerVolume; bScan++) {
        const std::size_t base = bScan * cycleSamples;

        const double currentY = galvoYPosition(parameters, bScan);
        const std::size_t nextBScan = (bScan + 1) % parameters.bScansPerVolume;
        const double nextY = galvoYPosition(parameters, nextBScan);

        // Held exactly still for the whole active sweep: one B-scan is one Y plane.
        for (std::size_t i = 0; i < parameters.activeLines; i++) {
            waveform[base + i] = currentY;
        }

        // Moved during flyback.
        for (std::size_t j = 0; j < parameters.flybackSamples; j++) {
            const double t = static_cast<double>(j + 1) / static_cast<double>(parameters.flybackSamples);
            waveform[base + parameters.activeLines + j] = currentY + (nextY - currentY) * t;
        }
    }

    return waveform;
}

void validateRampParameters(double startVolts, double endVolts, std::size_t steps) {
    if (!std::isfinite(startVolts) || !std::isfinite(endVolts)) {
        throw ProcessingError("ramp voltages must be finite");
    }

    if (steps < 2) {
        throw ProcessingError("ramp needs at least 2 steps");
    }
}

double rampVoltageAt(double startVolts, double endVolts, std::size_t stepIndex, std::size_t steps) {
    validateRampParameters(startVolts, endVolts, steps);
    if (stepIndex >= steps) {
        throw ProcessingError("ramp step index " + std::to_string(stepIndex) +
            " is outside the ramp length " + std::to_string(steps));
    }

    constexpr double kPi = 3.14159265358979323846;

    const double t = static_cast<double>(stepIndex + 1) / static_cast<double>(steps);
    const double s = 0.5 * (1.0 - std::cos(kPi * t));

    return startVolts + (endVolts - startVolts) * s;
}

void validateGalvoXCommandVolts(double volts) {
    if (!std::isfinite(volts)) {
        throw ProcessingError("galvo X command voltage must be finite");
    }

    if (volts < kTestedXMinVolts || volts > kTestedXMaxVolts) {
        throw ProcessingError("galvo X command voltage is outside the tested range: " +
            std::to_string(volts));
    }
}

void validateGalvoYCommandVolts(double volts) {
    if (!std::isfinite(volts)) {
        throw ProcessingError("galvo Y command voltage must be finite");
    }

    if (volts < -kTestedYAmplitudeMaxVolts || volts > kTestedYAmplitudeMaxVolts) {
        throw ProcessingError("galvo Y command voltage is outside the tested range: " +
            std::to_string(volts));
    }
}

void validateScanWaveforms(std::size_t samplesPerCycle, const std::vector<double>& xWaveform,
    const std::vector<double>& yWaveform, std::size_t bufferedFrames) {
    if (samplesPerCycle == 0) {
        throw ProcessingError("A-line per frame cannot be 0");
    }

    if (xWaveform.size() != samplesPerCycle) {
        throw ProcessingError("X waveform length must match A-lines per frame");
    }

    if (yWaveform.size() != samplesPerCycle) {
        throw ProcessingError("Y waveform length must match A-lines per frame");
    }

    // Non-finite voltages must never reach the galvo drivers.
    for (std::size_t i = 0; i < samplesPerCycle; i++) {
        if (!std::isfinite(xWaveform[i])) {
            throw ProcessingError("X waveform contains a non-finite value at line " + std::to_string(i));
        }
        if (!std::isfinite(yWaveform[i])) {
            throw ProcessingError("Y waveform contains a non-finite value at line " + std::to_string(i));
        }
    }

    if (bufferedFrames == 0) {
        throw ProcessingError("scan buffer needs at least one buffered frame");
    }

    // Two channels interleaved, so guard the total element count.
    const std::size_t maximumScans = std::numeric_limits<std::size_t>::max() / 2;
    if (samplesPerCycle > maximumScans / bufferedFrames) {
        throw ProcessingError("scan buffer size overflows: samplesPerCycle=" +
            std::to_string(samplesPerCycle) + " * bufferedFrames=" + std::to_string(bufferedFrames));
    }
}

std::vector<double> buildInterleavedScanBuffer(std::size_t samplesPerCycle, const std::vector<double>& xWaveform,
    const std::vector<double>& yWaveform, std::size_t bufferedFrames) {
    validateScanWaveforms(samplesPerCycle, xWaveform, yWaveform, bufferedFrames);

    const std::size_t scanCount = samplesPerCycle * bufferedFrames;
    std::vector<double> buffer(scanCount * 2, 0.0);

    for (std::size_t i = 0; i < scanCount; i++) {
        // The modulo is what keeps the buffer exactly frame periodic: every
        // block of samplesPerCycle scans repeats the same waveform.
        const std::size_t line = i % samplesPerCycle;
        buffer[i * 2] = xWaveform[line];
        buffer[i * 2 + 1] = yWaveform[line];
    }

    return buffer;
}

} // namespace oct
