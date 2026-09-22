// The hardware-free half of the session

#include "oct/oct_session.hpp"

#include "oct/bitflow_geometry.hpp"
#include "oct/scan_waveform.hpp"

#include <algorithm>
#include <cmath>
#include <string>

namespace oct {

void validateOctSessionConfig(const OctSessionConfig& config) {
    if (config.calibrationPath.empty()) {
        throw ProcessingError("a calibration file path is required");
    }

    if (!std::isfinite(config.c2) || !std::isfinite(config.c3)) {
        throw ProcessingError("dispersion coefficients must be finite");
    }

    GalvoScanParameters scan;
    scan.activeLines = config.activeLines;
    scan.flybackSamples = config.flybackSamples;
    scan.xMinVolts = config.xMinVolts;
    scan.xMaxVolts = config.xMaxVolts;
    scan.yAmplitudeVolts = config.yAmplitudeVolts;
    scan.bScansPerVolume = config.bScansPerVolume;

    // Rejects bScansPerVolume == 0
    const std::size_t cycleSamples = scanCycleSamples(scan);
    (void)volumeSampleCount(scan);

    const FrameDimensions acquisitionDims{config.spectralSamples, cycleSamples};
    validateBitFlowDimensions(acquisitionDims);

    if (config.spectralSamples % 2 != 0) {
        throw ProcessingError("spectralSamples must be even, got " +
            std::to_string(config.spectralSamples));
    }
}

double percentileMs(const std::vector<double>& sortedSamples, double fraction) {
    if (sortedSamples.empty()) {
        return 0.0;
    }

    // Nearest rank: the smallest sample at or above the requested fraction.
    std::size_t rank = static_cast<std::size_t>(std::ceil(fraction * static_cast<double>(sortedSamples.size())));
    if (rank == 0) {
        rank = 1;
    }

    if (rank > sortedSamples.size()) {
        rank = sortedSamples.size();
    }
    
    return sortedSamples[rank - 1];
}

} // namespace oct
