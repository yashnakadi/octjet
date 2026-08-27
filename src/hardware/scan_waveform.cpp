#include "oct/scan_waveform.hpp"

#include <cmath>
#include <limits>
#include <string>

namespace oct {

void validateScanWaveforms(std::size_t aLinesPerFrame, const std::vector<double>& xWaveform,
    const std::vector<double>& yWaveform, std::size_t bufferedFrames) {
    if (aLinesPerFrame == 0) {
        throw ProcessingError("A-line per frame cannot be 0");
    }

    if (xWaveform.size() != aLinesPerFrame) {
        throw ProcessingError("X waveform length must match A-lines per frame");
    }

    if (yWaveform.size() != aLinesPerFrame) {
        throw ProcessingError("Y waveform length must match A-lines per frame");
    }

    // Non-finite voltages must never reach the galvo drivers.
    for (std::size_t i = 0; i < aLinesPerFrame; i++) {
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
    if (aLinesPerFrame > maximumScans / bufferedFrames) {
        throw ProcessingError("scan buffer size overflows: aLinesPerFrame=" +
            std::to_string(aLinesPerFrame) + " * bufferedFrames=" + std::to_string(bufferedFrames));
    }
}

std::vector<double> buildInterleavedScanBuffer(std::size_t aLinesPerFrame, const std::vector<double>& xWaveform,
    const std::vector<double>& yWaveform, std::size_t bufferedFrames) {
    validateScanWaveforms(aLinesPerFrame, xWaveform, yWaveform, bufferedFrames);

    const std::size_t scanCount = aLinesPerFrame * bufferedFrames;
    std::vector<double> buffer(scanCount * 2, 0.0);

    for (std::size_t i = 0; i < scanCount; i++) {
        // The modulo is what keeps the buffer exactly frame periodic: every
        // block of aLinesPerFrame scans repeats the same waveform.
        const std::size_t line = i % aLinesPerFrame;
        buffer[i * 2] = xWaveform[line];
        buffer[i * 2 + 1] = yWaveform[line];
    }

    return buffer;
}

} // namespace oct
