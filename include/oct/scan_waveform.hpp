#pragma once

#include "oct/processing_error.hpp"

#include <chrono>
#include <cstddef>
#include <vector>

namespace oct {

struct GalvoScanParameters {
    std::size_t activeLines = 0;      // useful B-scan A-lines
    std::size_t flybackSamples = 0;   // extra lines used to return X to xMin
    double xMinVolts = 0.0;
    double xMaxVolts = 0.0;
    double yAmplitudeVolts = 0.0;     // half-range of the volume's Y sweep

    // B-scans in one volume
    std::size_t bScansPerVolume = 1;
};

// Currently tested galvo envelope. Commands outside it are refused.
constexpr double kTestedXMinVolts = -1.5;
constexpr double kTestedXMaxVolts = 1.5;
constexpr double kTestedYAmplitudeMaxVolts = 1.0;

void validateGalvoScanParameters(const GalvoScanParameters& parameters);

// activeLines + flybackSamples which is one B-scan, and therefore one camera frame.
std::size_t scanCycleSamples(const GalvoScanParameters& parameters);

// bScansPerVolume * scanCycleSamples which is the length of the AO waveform, which is
// one complete volume. This is what the MCC repeats, so the galvos run whole
// volumes rather than repeating a single B-scan.
std::size_t volumeSampleCount(const GalvoScanParameters& parameters);

// Y for one B-scan of the volume, held constant for that B-scan's active
// samples. Positions are evenly spaced and include both endpoints:
//   bScansPerVolume == 1   ->  0 V, whatever yAmplitude is
//   bScansPerVolume >= 2   ->  y[b] = -yAmplitude + 2*yAmplitude*b/(N-1)
double galvoYPosition(const GalvoScanParameters& parameters, std::size_t bScanIndex);

// X repeats single-B-scan trajectory once per B-scan.
std::vector<double> buildGalvoXWaveform(const GalvoScanParameters& parameters);

// Y holds each B-scan's position through that B-scan's active samples and moves to the next
// position across its flyback. The final B-scan's flyback returns Y to the first position.
std::vector<double> buildGalvoYWaveform(const GalvoScanParameters& parameters);

constexpr double kParkedGalvoVolts = 0.0;

constexpr std::size_t kParkingRampSteps = 200;
constexpr std::chrono::milliseconds kParkingRampDuration(1000);

void validateRampParameters(double startVolts, double endVolts, std::size_t steps);

double rampVoltageAt(double startVolts, double endVolts, std::size_t stepIndex, std::size_t steps);

void validateGalvoXCommandVolts(double volts);
void validateGalvoYCommandVolts(double volts);

// Host-side scan waveform handling for the MCC analog output.
void validateScanWaveforms(std::size_t samplesPerCycle, const std::vector<double>& xWaveform,
    const std::vector<double>& yWaveform, std::size_t bufferedFrames);

// Builds the interleaved two-channel host buffer uldaq streams.
//
// For host-buffer index i:
//   line          = i % samplesPerCycle
//   buffer[i*2]   = xWaveform[line]     (AO channel 0)
//   buffer[i*2+1] = yWaveform[line]     (AO channel 1)
//
// The result therefore holds `bufferedFrames` identical repetitions of the
// same samplesPerCycle-sample waveform, never one long stretched scan. Its
// size is samplesPerCycle * bufferedFrames * 2 doubles.
//
// samplesPerCycle is one complete volume.
std::vector<double> buildInterleavedScanBuffer(std::size_t samplesPerCycle, const std::vector<double>& xWaveform,
    const std::vector<double>& yWaveform, std::size_t bufferedFrames);

} // namespace oct
