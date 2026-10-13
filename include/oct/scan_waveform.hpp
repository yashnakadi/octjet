#pragma once

#include "oct/processing_error.hpp"

#include <chrono>
#include <cstddef>
#include <vector>

namespace oct {

struct GalvoScanParameters {
    std::size_t activeLines = 0;      // useful B-scan A-lines

    // Lines acquired before the active sweep, used to bring X up to the
    // active scan's commanded velocity.
    std::size_t leadInSamples = 0;

    std::size_t flybackSamples = 0;   // extra lines used to return X home
    double xMinVolts = 0.0;
    double xMaxVolts = 0.0;
    double yAmplitudeVolts = 0.0;     // half-range of the volume's Y sweep

    // Translate the finished scan without changing its span: every X command
    // is shifted by xOffsetVolts and every Y command by yOffsetVolts. 0 V is
    // not assumed to be the optical centre, so this is how the scan is moved
    // onto it. Parking is unaffected and still goes to kParkedGalvoVolts.
    double xOffsetVolts = 0.0;
    double yOffsetVolts = 0.0;

    // Unique Y positions in one volume. 1 is the non-volumetric case.
    std::size_t yStepsPerVolume = 1;

    // Consecutive B-scans acquired at each Y position.
    // Must be 1 when yStepsPerVolume is 1.
    std::size_t bScansPerYStep = 1;
};

constexpr double kTestedXMinVolts = -2;
constexpr double kTestedXMaxVolts = 2;
constexpr double kTestedYAmplitudeMaxVolts = 2.0;

void validateGalvoScanParameters(const GalvoScanParameters& parameters);

// leadInSamples + activeLines + flybackSamples, which is one physical camera
// frame. Only the activeLines in the middle are reconstructed.
std::size_t scanCycleSamples(const GalvoScanParameters& parameters);

// Physical row the active A-lines start at, which is leadInSamples.
std::size_t activeStartRow(const GalvoScanParameters& parameters);

// The commanded X increment between consecutive active samples. This is the
// active ramp's own step, (xMax - xMin) / (activeLines - 1), and the lead-in
// is a backward extension of it at exactly this slope. The X offset shifts
// the whole ramp, so it does not change the step.
double galvoXStepVolts(const GalvoScanParameters& parameters);

// The commanded voltage the lead-in starts at: xMinVolts + xOffsetVolts - leadInSamples * galvoXStepVolts()
// Equals xMinVolts + xOffsetVolts when leadInSamples is 0.
double galvoXLeadInStartVolts(const GalvoScanParameters& parameters);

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
//   yStepsPerVolume == 1   ->  yOffsetVolts, whatever yAmplitude is
//   yStepsPerVolume >= 2   ->  y[s] = yOffsetVolts - yAmplitude + 2*yAmplitude*s/(N-1)
double galvoYPosition(const GalvoScanParameters& parameters, std::size_t yStepIndex);

// X repeats one single-B-scan trajectory per B-scan, in three parts:
//
//   lead-in   xPre -> xMin   leadInSamples, at the active scan's own slope
//   active    xMin -> xMax   activeLines, numerically unchanged by the lead-in
//   flyback   xMax -> xPre   flybackSamples, one linear return
//
// where xPre is galvoXLeadInStartVolts(). Only the active part is
// reconstructed. With leadInSamples == 0 this is the plain forward sweep plus
// linear flyback, returning to xMin. xOffsetVolts is added to every sample of
// all three parts, so the trajectory translates and never stretches.
std::vector<double> buildGalvoXWaveform(const GalvoScanParameters& parameters);

// Y holds its step's position through each B-scan's lead-in and active
// samples, so the lead-in settles both axes. yOffsetVolts is included in
// every position, so a single-Y-step volume commands yOffsetVolts rather
// than 0 V.
// The flyback moves to the next B-scan's position, which is the same value while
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
