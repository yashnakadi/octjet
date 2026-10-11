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
    if (parameters.yStepsPerVolume == 0) {
        throw ProcessingError("galvo scan needs at least 1 Y step per volume");
    }

    if (parameters.bScansPerYStep == 0) {
        throw ProcessingError("galvo scan needs at least 1 B-scan per Y step");
    }

    if (parameters.yStepsPerVolume == 1 && parameters.bScansPerYStep != 1) {
        throw ProcessingError("a single Y step cannot repeat B-scans: bScansPerYStep=" +
            std::to_string(parameters.bScansPerYStep));
    }

    if (parameters.yStepsPerVolume > std::numeric_limits<std::size_t>::max() / parameters.bScansPerYStep) {
        throw ProcessingError("B-scans per volume overflows: yStepsPerVolume=" +
            std::to_string(parameters.yStepsPerVolume) + " * bScansPerYStep=" +
            std::to_string(parameters.bScansPerYStep));
    }

    const std::size_t cycleSamples = parameters.activeLines + parameters.flybackSamples;
    const std::size_t totalBScans = parameters.yStepsPerVolume * parameters.bScansPerYStep;
    if (totalBScans > std::numeric_limits<std::size_t>::max() / cycleSamples) {
        throw ProcessingError("volume sample count overflows: bScansPerVolume=" +
            std::to_string(totalBScans) + " * scanCycleSamples=" +
            std::to_string(cycleSamples));
    }
}

std::size_t flybackHoldSamples(std::size_t flybackSamples) {
    // floor(flybackSamples * kFlybackHoldPercent / 100)
    const std::size_t whole = flybackSamples / 100;
    const std::size_t remainder = flybackSamples % 100;

    return whole * kFlybackHoldPercent + (remainder * kFlybackHoldPercent) / 100;
}

std::size_t flybackReturnSamples(std::size_t flybackSamples) {
    // The hold is always a strict fraction of the flyback, so this never
    // underflows and is at least 1 whenever flybackSamples is.
    return flybackSamples - flybackHoldSamples(flybackSamples);
}

std::size_t scanCycleSamples(const GalvoScanParameters& parameters) {
    validateGalvoScanParameters(parameters);
    return parameters.activeLines + parameters.flybackSamples;
}

std::size_t totalBScansPerVolume(const GalvoScanParameters& parameters) {
    validateGalvoScanParameters(parameters);
    return parameters.yStepsPerVolume * parameters.bScansPerYStep;
}

std::size_t yStepForBScan(const GalvoScanParameters& parameters, std::size_t bScanIndex) {
    if (bScanIndex >= totalBScansPerVolume(parameters)) {
        throw ProcessingError("B-scan index " + std::to_string(bScanIndex) +
            " is outside the volume of " + std::to_string(totalBScansPerVolume(parameters)) +
            " B-scans");
    }

    return bScanIndex / parameters.bScansPerYStep;
}

std::size_t repeatForBScan(const GalvoScanParameters& parameters, std::size_t bScanIndex) {
    if (bScanIndex >= totalBScansPerVolume(parameters)) {
        throw ProcessingError("B-scan index " + std::to_string(bScanIndex) +
            " is outside the volume of " + std::to_string(totalBScansPerVolume(parameters)) +
            " B-scans");
    }

    return bScanIndex % parameters.bScansPerYStep;
}

std::size_t volumeSampleCount(const GalvoScanParameters& parameters) {
    return totalBScansPerVolume(parameters) * scanCycleSamples(parameters);
}

double galvoYPosition(const GalvoScanParameters& parameters, std::size_t yStepIndex) {
    validateGalvoScanParameters(parameters);

    if (yStepIndex >= parameters.yStepsPerVolume) {
        throw ProcessingError("Y step index " + std::to_string(yStepIndex) +
            " is outside the volume of " + std::to_string(parameters.yStepsPerVolume) + " Y steps");
    }

    if (parameters.yStepsPerVolume == 1) {
        return 0.0;
    }

    // Evenly spaced, both endpoints included.
    const double span = 2.0 * parameters.yAmplitudeVolts;
    return -parameters.yAmplitudeVolts +
        span * static_cast<double>(yStepIndex) / static_cast<double>(parameters.yStepsPerVolume - 1);
}

std::vector<double> buildGalvoXWaveform(const GalvoScanParameters& parameters) {
    const std::size_t cycleSamples = scanCycleSamples(parameters);
    std::vector<double> waveform(volumeSampleCount(parameters), 0.0);

    const double span = parameters.xMaxVolts - parameters.xMinVolts;

    // Every B-scan repeats the same trajectory; only Y differs between them.
    for (std::size_t bScan = 0; bScan < totalBScansPerVolume(parameters); bScan++) {
        const std::size_t base = bScan * cycleSamples;

        // Active forward sweep
        for (std::size_t i = 0; i < parameters.activeLines; i++) {
            const double t = static_cast<double>(i) / static_cast<double>(parameters.activeLines - 1);
            waveform[base + i] = parameters.xMinVolts + span * t;
        }

        // Flyback: return to xMin over the first part of it, then hold
        // there so the galvo settles before the next sweep starts.
        const std::size_t returnSamples = flybackReturnSamples(parameters.flybackSamples);

        for (std::size_t j = 0; j + 1 < returnSamples; j++) {
            const double t = static_cast<double>(j + 1) / static_cast<double>(returnSamples);
            waveform[base + parameters.activeLines + j] = parameters.xMaxVolts - span * t;
        }

        waveform[base + parameters.activeLines + returnSamples - 1] = parameters.xMinVolts;

        for (std::size_t j = returnSamples; j < parameters.flybackSamples; j++) {
            waveform[base + parameters.activeLines + j] = parameters.xMinVolts;
        }
    }

    return waveform;
}

std::vector<double> buildGalvoYWaveform(const GalvoScanParameters& parameters) {
    const std::size_t cycleSamples = scanCycleSamples(parameters);
    std::vector<double> waveform(volumeSampleCount(parameters), 0.0);

    // One Y step means no volumetric stepping, so Y stays parked at 0 V.
    if (parameters.yStepsPerVolume == 1) {
        return waveform;
    }

    const std::size_t totalBScans = totalBScansPerVolume(parameters);

    for (std::size_t bScan = 0; bScan < totalBScans; bScan++) {
        const std::size_t base = bScan * cycleSamples;

        const double currentY = galvoYPosition(parameters, yStepForBScan(parameters, bScan));
        const std::size_t nextBScan = (bScan + 1) % totalBScans;
        const double nextY = galvoYPosition(parameters, yStepForBScan(parameters, nextBScan));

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
