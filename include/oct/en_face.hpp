#pragma once

// Live en face projection: the hardware-free half.
//
// An en face image is a view straight down the optical axis. Each pixel is
// the mean reconstructed linear intensity of one A-scan, over every depth
// sample except the first `excludedDepthSamples`:
//
//   I(aLine, d)   = |X(aLine, d)|^2            the reconstructed FFT bin
//                                              (the image former's input),
//                                              d in [0, depthBins)
//   row(aLine)    = mean over d in [excluded, depthBins) of I(aLine, d)
//   pixel(y, a)   = mean over the B-scans repeated at Y step y of row(a)
//   display(y, a) = 8-bit of 10 log10(max(pixel, epsilon^2)) over the same
//                   dB range as the B-scan preview
//
// 10 log10(|X|^2) is 20 log10(|X|), the B-scan's own scale, so a uniform
// sample shows the same grey in both views. Averaging happens in the linear
// domain; the logarithm is taken once per en face pixel.
//
// Image layout: pixels[yStep * bytesPerLine + aLine], width = active A-lines
// (the B-scan's columns, in the same order), height = Y steps per volume
// (Y step 0 at the top). Lead-in and flyback lines are never reconstructed,
// so they never reach the projection.
//
// This header has no CUDA dependency. The GPU stage that executes the steps
// decided here is CudaEnFaceProjector (oct/en_face_projection.hpp).

#include "oct/processing_error.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace oct {

constexpr std::size_t kDefaultEnFaceExcludedDepthSamples = 30;

// The B-scan preview's display range (kPreviewMinDb / kPreviewMaxDb), so the
// two views share one grey scale.
constexpr float kEnFaceMinDb = 25.0f;
constexpr float kEnFaceMaxDb = 80.0f;

// At least one depth sample must remain: excluded < depthBins.
void validateEnFaceExcludedDepthSamples(std::size_t excludedDepthSamples, std::size_t depthBins);

struct EnFaceGeometry {
    std::size_t width = 0;            // active A-lines per B-scan
    std::size_t yStepsPerVolume = 0;  // the image height
    std::size_t bScansPerYStep = 0;   // repeats averaged into one row
    std::size_t depthBins = 0;        // reconstructed depth (spectralSamples / 2)
};

// Every dimension non-zero, and width * height and Y steps * repeats free of
// overflow. Returns B-scans per volume.
std::size_t validateEnFaceGeometry(const EnFaceGeometry& geometry);

struct EnFaceControl {
    bool enabled = false;
    std::size_t excludedDepthSamples = kDefaultEnFaceExcludedDepthSamples;
};

std::uint64_t packEnFaceControl(const EnFaceControl& control);
EnFaceControl unpackEnFaceControl(std::uint64_t packed);

// The GPU work for one reconstructed B-scan.
struct EnFaceFrameStep {
    bool project = false;
    std::size_t yStep = 0;
    std::size_t repeat = 0;
    bool firstRepeat = false;
    bool completesVolume = false;
    std::size_t excludedDepthSamples = 0;
};

enum class EnFaceState {
    Off,                 // disabled: no GPU work
    WaitingForBoundary,  // enabled; nothing is projected until Y step 0, repeat 0
    Assembling           // projecting the volume that started at the last boundary
};

const char* enFaceStateName(EnFaceState state);

// Decides, for every delivered B-scan, where it belongs in the en face image.
//
// The position comes from the physical B-scan index (dropped frames
// included), exactly as raw capture counts it:
//   position in volume = physical index % (Y steps * repeats)
//   Y step             = position / repeats
//   repeat             = position % repeats
//
// Assembly only ever starts at position 0. A gap in the physical index, a
// change of the excluded depth, or disabling discards the incomplete image;
// assembly then resumes at the next volume boundary, so B-scans from two
// volumes, or projected with two settings, are never mixed.
//
// Owned by the acquisition thread for one run. Allocates nothing after
// construction.
class EnFaceAssembler {
private:
    EnFaceGeometry geometry_;
    std::size_t bScansPerVolume_;
    EnFaceState state_;
    std::size_t excludedDepthSamples_;

    bool havePrevious_;
    std::uint64_t previousIndex_;

    // True once a B-scan of the current volume has been projected and the
    // volume has not completed yet: only then is there something to discard.
    bool inProgress_;
    std::uint64_t volumeStartIndex_;
    std::uint64_t lastCompletedStartIndex_;

    std::uint64_t completed_;
    std::uint64_t discarded_;

    void discardIfInProgress();

public:
    explicit EnFaceAssembler(const EnFaceGeometry& geometry);

    const EnFaceGeometry& geometry() const noexcept { return geometry_; }
    std::size_t bScansPerVolume() const noexcept { return bScansPerVolume_; }
    EnFaceState state() const noexcept { return state_; }

    // Call exactly once per delivered B-scan, in order, before it is
    // processed. `physicalIndex` counts every B-scan since acquisition
    // started, dropped ones included, and must strictly increase. The
    // excluded depth must already be valid for the geometry.
    EnFaceFrameStep next(std::uint64_t physicalIndex, const EnFaceControl& control);

    // Whole-run counts.
    std::uint64_t completedProjections() const noexcept { return completed_; }
    std::uint64_t discardedProjections() const noexcept { return discarded_; }

    // Physical index of the first B-scan of the most recently completed
    // projection.
    std::uint64_t lastCompletedStartIndex() const noexcept { return lastCompletedStartIndex_; }
};

// A finished en face image that owns its pixels, published to frontends with
// the next preview frame. Immutable once made.
struct OctEnFaceFrame {
    std::size_t width = 0;
    std::size_t height = 0;
    std::size_t bytesPerLine = 0;
    std::vector<std::uint8_t> pixels;

    // 1 for the first projection of a run, then +1 per completed volume, so a
    // frontend redraws only when the image is new.
    std::uint64_t sequence = 0;
    // Physical B-scan index of the volume's first B-scan.
    std::uint64_t firstPhysicalBScan = 0;
    std::size_t excludedDepthSamples = 0;
    std::size_t bScansPerYStep = 0;
};

std::shared_ptr<const OctEnFaceFrame> makeOctEnFaceFrame(const std::uint8_t* source,
    std::size_t width, std::size_t height, std::uint64_t sequence, std::uint64_t firstPhysicalBScan,
    std::size_t excludedDepthSamples, std::size_t bScansPerYStep);

// --- Reference arithmetic ------------------------------------------------------
//
// The exact per-pixel formulas the GPU stage implements, for tests and for
// anyone checking a projection by hand.

// 10 log10(max(meanIntensity, epsilon^2)). A NaN intensity gives the floor.
float enFaceIntensityDb(float meanIntensity, float magnitudeEpsilon);

// enFaceIntensityDb mapped to 0..255 exactly as the B-scan preview maps dB:
// truncation of (dB - minDb) * 255 / (maxDb - minDb), clamped.
std::uint8_t enFacePixelFromIntensity(float meanIntensity, float magnitudeEpsilon,
    float minDb = kEnFaceMinDb, float maxDb = kEnFaceMaxDb);

} // namespace oct
