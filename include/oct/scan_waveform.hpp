#pragma once

#include "oct/processing_error.hpp"

#include <cstddef>
#include <vector>

namespace oct {

// Host-side scan waveform handling for the MCC analog output.
void validateScanWaveforms(std::size_t aLinesPerFrame, const std::vector<double>& xWaveform,
    const std::vector<double>& yWaveform, std::size_t bufferedFrames);

// Builds the interleaved two-channel host buffer uldaq streams.
//
// For host-buffer index i:
//   line          = i % aLinesPerFrame
//   buffer[i*2]   = xWaveform[line]     (AO channel 0)
//   buffer[i*2+1] = yWaveform[line]     (AO channel 1)
//
// The result therefore holds `bufferedFrames` identical repetitions of the
// same aLinesPerFrame-sample waveform, never one long stretched scan. Its
// size is aLinesPerFrame * bufferedFrames * 2 doubles.
std::vector<double> buildInterleavedScanBuffer(std::size_t aLinesPerFrame, const std::vector<double>& xWaveform,
    const std::vector<double>& yWaveform, std::size_t bufferedFrames);

} // namespace oct
