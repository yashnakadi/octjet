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

    // Unique Y positions in one volume. 1 is the non-volumetric case.
    std::size_t yStepsPerVolume = 1;

    // Consecutive B-scans acquired at each Y position.
    // Must be 1 when yStepsPerVolume is 1.
    std::size_t bScansPerYStep = 1;
};

// Currently tested galvo envelope. Commands outside it are refused.
constexpr double kTestedXMinVolts = -1.5;
constexpr double kTestedXMaxVolts = 1.5;
constexpr double kTestedYAmplitudeMaxVolts = 1.0;

void validateGalvoScanParameters(const GalvoScanParameters& parameters);

// activeLines + flybackSamples which is one B-scan, and therefore one camera frame.
std::size_t scanCycleSamples(const GalvoScanParameters& parameters);

// yStepsPerVolume * bScansPerYStep
std::size_t totalBScansPerVolume(const GalvoScanParameters& parameters);

// Which Y step a B-scan of the volume belongs to, and which repeat it is
// within that step:
//   yStep  = bScanIndex / bScansPerYStep
//   repeat = bScanIndex % bScansPerYStep
std::size_t yStepForBScan(const GalvoScanParameters& parameters, std::size_t bScanIndex);
std::size_t repeatForBScan(const GalvoScanParameters& parameters, std::size_t bScanIndex);

// totalBScansPerVolume * scanCycleSamples which is the length of the AO waveform, which is
// one complete volume. This is what the MCC repeats, so the galvos run whole
// volumes rather than repeating a single B-scan.
std::size_t volumeSampleCount(const GalvoScanParameters& parameters);

// Y for one Y STEP of the volume, not for one B-scan: every B-scan at a step
// shares this value. Positions are evenly spaced and include both endpoints:
//   yStepsPerVolume == 1   ->  0 V, whatever yAmplitude is
//   yStepsPerVolume >= 2   ->  y[s] = -yAmplitude + 2*yAmplitude*s/(N-1)
double galvoYPosition(const GalvoScanParameters& parameters, std::size_t yStepIndex);

// The tail of each flyback holds X at xMinVolts instead of still ramping, so
// the physical galvo has time to settle before the next active sweep starts.
// This splits the existing flybackSamples; it does not add any.
constexpr std::size_t kFlybackHoldPercent = 30;

// The flyback split, by integer arithmetic only:
//   hold   = floor(flybackSamples * kFlybackHoldPercent / 100)
//   return = flybackSamples - hold
// Their sum is always flybackSamples, and return is at least 1 for every
// flybackSamples >= 1, which validation already requires.
std::size_t flybackHoldSamples(std::size_t flybackSamples);
std::size_t flybackReturnSamples(std::size_t flybackSamples);

// X repeats single-B-scan trajectory once per B-scan: the active sweep from
// xMin to xMax, the return to xMin over flybackReturnSamples, then
// flybackHoldSamples samples parked exactly at xMin.
std::vector<double> buildGalvoXWaveform(const GalvoScanParameters& parameters);

// Y holds its step's position through each B-scan's active samples. The
// flyback moves to the next B-scan's position, which is the same value while
// repeating at one step, so Y only ever moves on the last repeat of a step.
// The final B-scan's flyback returns Y to the first position.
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
