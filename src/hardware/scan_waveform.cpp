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

    if (!std::isfinite(parameters.xOffsetVolts) || !std::isfinite(parameters.yOffsetVolts)) {
        throw ProcessingError("galvo scan voltage offsets must be finite");
    }

    if (!(parameters.xMinVolts < parameters.xMaxVolts)) {
        throw ProcessingError("galvo X minimum must be less than X maximum: xMin=" +
            std::to_string(parameters.xMinVolts) + ", xMax=" + std::to_string(parameters.xMaxVolts));
    }

    const double xActiveStartVolts = parameters.xMinVolts + parameters.xOffsetVolts;
    const double xActiveEndVolts = parameters.xMaxVolts + parameters.xOffsetVolts;

    if (!std::isfinite(xActiveStartVolts) || !std::isfinite(xActiveEndVolts)) {
        throw ProcessingError("the offset galvo X scan endpoints are not finite");
    }

    if (xActiveStartVolts < kTestedXMinVolts) {
        throw ProcessingError("galvo X minimum is outside the tested range: xMin=" +
            std::to_string(parameters.xMinVolts) + " V + xOffset=" +
            std::to_string(parameters.xOffsetVolts) + " V = " +
            std::to_string(xActiveStartVolts) + " V");
    }

    if (xActiveEndVolts > kTestedXMaxVolts) {
        throw ProcessingError("galvo X maximum is outside the tested range: xMax=" +
            std::to_string(parameters.xMaxVolts) + " V + xOffset=" +
            std::to_string(parameters.xOffsetVolts) + " V = " +
            std::to_string(xActiveEndVolts) + " V");
    }

    if (parameters.yAmplitudeVolts < 0.0) {
        throw ProcessingError("galvo Y amplitude must not be negative, got " +
            std::to_string(parameters.yAmplitudeVolts));
    }
    if (parameters.yAmplitudeVolts > kTestedYAmplitudeMaxVolts) {
        throw ProcessingError("galvo Y amplitude is outside the tested range");
    }

    const double yMinVolts = parameters.yOffsetVolts - parameters.yAmplitudeVolts;
    const double yMaxVolts = parameters.yOffsetVolts + parameters.yAmplitudeVolts;

    if (!std::isfinite(yMinVolts) || !std::isfinite(yMaxVolts)) {
        throw ProcessingError("the offset galvo Y positions are not finite");
    }

    if (yMinVolts < -kTestedYAmplitudeMaxVolts || yMaxVolts > kTestedYAmplitudeMaxVolts) {
        throw ProcessingError("the galvo Y range is outside the tested range: yOffset=" +
            std::to_string(parameters.yOffsetVolts) + " V +/- yAmplitude=" +
            std::to_string(parameters.yAmplitudeVolts) + " V spans " +
            std::to_string(yMinVolts) + " V to " + std::to_string(yMaxVolts) + " V");
    }

    if (parameters.activeLines > std::numeric_limits<std::size_t>::max() - parameters.flybackSamples) {
        throw ProcessingError("scan cycle length overflows: activeLines=" +
            std::to_string(parameters.activeLines) + " + flybackSamples=" +
            std::to_string(parameters.flybackSamples));
    }

    const std::size_t forwardAndFlyback = parameters.activeLines + parameters.flybackSamples;
    if (parameters.leadInSamples > std::numeric_limits<std::size_t>::max() - forwardAndFlyback) {
        throw ProcessingError("scan cycle length overflows: leadInSamples=" +
            std::to_string(parameters.leadInSamples) + " + activeLines=" +
            std::to_string(parameters.activeLines) + " + flybackSamples=" +
            std::to_string(parameters.flybackSamples));
    }

    // The lead-in extends X below the active start, so the voltage is checked.
    if (parameters.leadInSamples > 0) {
        const double step = (parameters.xMaxVolts - parameters.xMinVolts) /
            static_cast<double>(parameters.activeLines - 1);
        const double leadInStart =
            (parameters.xMinVolts - static_cast<double>(parameters.leadInSamples) * step) +
            parameters.xOffsetVolts;

        if (!std::isfinite(leadInStart)) {
            throw ProcessingError("the galvo X lead-in start voltage is not finite");
        }

        if (leadInStart < kTestedXMinVolts || leadInStart > kTestedXMaxVolts) {
            throw ProcessingError("a lead-in of " + std::to_string(parameters.leadInSamples) +
                " samples starts X at " + std::to_string(leadInStart) +
                " V, which is outside the tested galvo X range");
        }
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

std::size_t scanCycleSamples(const GalvoScanParameters& parameters) {
    validateGalvoScanParameters(parameters);
    return parameters.leadInSamples + parameters.activeLines + parameters.flybackSamples;
}

std::size_t activeStartRow(const GalvoScanParameters& parameters) {
    validateGalvoScanParameters(parameters);
    return parameters.leadInSamples;
}

double galvoXStepVolts(const GalvoScanParameters& parameters) {
    validateGalvoScanParameters(parameters);
    return (parameters.xMaxVolts - parameters.xMinVolts) /
        static_cast<double>(parameters.activeLines - 1);
}

double galvoXLeadInStartVolts(const GalvoScanParameters& parameters) {
    return (parameters.xMinVolts -
        static_cast<double>(parameters.leadInSamples) * galvoXStepVolts(parameters)) +
        parameters.xOffsetVolts;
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
        return parameters.yOffsetVolts;
    }

    const double span = 2.0 * parameters.yAmplitudeVolts;
    const double centred = -parameters.yAmplitudeVolts +
        span * static_cast<double>(yStepIndex) / static_cast<double>(parameters.yStepsPerVolume - 1);
    return centred + parameters.yOffsetVolts;
}

std::vector<double> buildGalvoXWaveform(const GalvoScanParameters& parameters) {
    const std::size_t cycleSamples = scanCycleSamples(parameters);
    std::vector<double> waveform(volumeSampleCount(parameters), 0.0);

    const double span = parameters.xMaxVolts - parameters.xMinVolts;
    const double step = galvoXStepVolts(parameters);
    const double offset = parameters.xOffsetVolts;
    const double leadInStart =
        parameters.xMinVolts - static_cast<double>(parameters.leadInSamples) * step;
    const std::size_t activeStart = parameters.leadInSamples;
    const std::size_t flybackStart = activeStart + parameters.activeLines;

    // Every B-scan repeats the same trajectory; only Y differs between them.
    for (std::size_t bScan = 0; bScan < totalBScansPerVolume(parameters); bScan++) {
        const std::size_t base = bScan * cycleSamples;

        // Lead-in: the active ramp extended backwards at its own slope, so X
        // is already moving at the imaging velocity when it reaches xMin.
        // The last lead-in sample is one step before xMin.
        for (std::size_t i = 0; i < parameters.leadInSamples; i++) {
            const double stepsBeforeMin = static_cast<double>(parameters.leadInSamples - i);
            waveform[base + i] = (parameters.xMinVolts - stepsBeforeMin * step) + offset;
        }

        // Active forward sweep, unchanged by the lead-in.
        for (std::size_t i = 0; i < parameters.activeLines; i++) {
            const double t = static_cast<double>(i) / static_cast<double>(parameters.activeLines - 1);
            waveform[base + activeStart + i] = (parameters.xMinVolts + span * t) + offset;
        }

        // Flyback: one linear return to where the lead-in starts, which is
        // xMin when there is no lead-in.
        const double returnSpan = parameters.xMaxVolts - leadInStart;
        for (std::size_t j = 0; j < parameters.flybackSamples; j++) {
            const double t = static_cast<double>(j + 1) / static_cast<double>(parameters.flybackSamples);
            waveform[base + flybackStart + j] = (parameters.xMaxVolts - returnSpan * t) + offset;
        }
    }

    return waveform;
}

std::vector<double> buildGalvoYWaveform(const GalvoScanParameters& parameters) {
    const std::size_t cycleSamples = scanCycleSamples(parameters);
    std::vector<double> waveform(volumeSampleCount(parameters), parameters.yOffsetVolts);

    // One Y step means no volumetric stepping, so Y holds the offset for the
    // whole volume, which is 0 V when no Y offset is configured.
    if (parameters.yStepsPerVolume == 1) {
        return waveform;
    }

    const std::size_t totalBScans = totalBScansPerVolume(parameters);

    // Built from the centred positions and translated at the end, exactly as
    // the X waveform is, so the offset shifts the whole trajectory instead of
    // rounding the flyback interpolation differently.
    GalvoScanParameters centred = parameters;
    centred.yOffsetVolts = 0.0;
    const double offset = parameters.yOffsetVolts;

    for (std::size_t bScan = 0; bScan < totalBScans; bScan++) {
        const std::size_t base = bScan * cycleSamples;

        const double currentY = galvoYPosition(centred, yStepForBScan(centred, bScan));
        const std::size_t nextBScan = (bScan + 1) % totalBScans;
        const double nextY = galvoYPosition(centred, yStepForBScan(centred, nextBScan));

        // Held exactly still for the lead-in and the whole active sweep: one
        // B-scan is one Y plane, and the lead-in settles Y as well as X.
        const std::size_t heldSamples = parameters.leadInSamples + parameters.activeLines;
        for (std::size_t i = 0; i < heldSamples; i++) {
            waveform[base + i] = currentY + offset;
        }

        // Moved during flyback.
        for (std::size_t j = 0; j < parameters.flybackSamples; j++) {
            const double t = static_cast<double>(j + 1) / static_cast<double>(parameters.flybackSamples);
            waveform[base + heldSamples + j] = (currentY + (nextY - currentY) * t) + offset;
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
