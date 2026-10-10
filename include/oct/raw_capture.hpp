#pragma once

#include "oct/processing_error.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace oct {

// Sizes of one capture, all overflow-checked at construction.
struct RawCapturePlan {
    std::size_t volumes = 0;
    // Every B-scan in one volume, repeats at a Y step included. This is the
    // volume boundary the capture aligns to, never the Y-step count.
    std::size_t bScansPerVolume = 0;
    std::size_t activeLines = 0;
    std::size_t spectralSamples = 0;

    // volumes * bScansPerVolume
    std::size_t targetFrames = 0;
    // activeLines * spectralSamples
    std::size_t samplesPerBScan = 0;
    std::size_t bytesPerBScan = 0;
    // targetFrames * bytesPerBScan
    std::size_t totalCaptureBytes = 0;
};

RawCapturePlan makeRawCapturePlan(std::size_t volumes, std::size_t bScansPerVolume,
    std::size_t activeLines, std::size_t spectralSamples);

// Where a capture is within one Free Run.
//   Inactive  -> no Save has been requested; no raw copying happens
//   Armed     -> Save requested, waiting for the next volume boundary
//   Capturing -> copying active A-lines into the reserved buffer
//   Complete  -> the requested volumes are all in memory
enum class CaptureState {
    Inactive,
    Armed,
    Capturing,
    Complete
};

const char* captureStateName(CaptureState state);

// The B-scan-in-volume counter and the capture buffer.
// Exactly one call sequence per acquired camera frame, in this order:
//   1. skipMissedFrames(n)             only when the acquisition layer reported a frame-ID gap
//   2. destinationForCurrentFrame()    nullptr when this frame is not saved
//   3. completeCurrentFrame()          advances the counters
class RawCaptureController {
private:
    RawCapturePlan plan_;

    // Sized once in the constructo.
    std::vector<std::uint16_t> storage_;

    CaptureState state_;
    // The index of the frame currently in hand.
    std::size_t bScanIndexInVolume_;
    std::size_t capturedBScans_;

    bool currentFrameCaptured_;

public:
    explicit RawCaptureController(const RawCapturePlan& plan);

    RawCaptureController(const RawCaptureController&) = delete;
    RawCaptureController& operator=(const RawCaptureController&) = delete;

    const RawCapturePlan& plan() const noexcept { return plan_; }
    CaptureState state() const noexcept { return state_; }
    std::size_t bScanIndexInVolume() const noexcept { return bScanIndexInVolume_; }

    // Capture progress in saved B-scans.
    std::size_t capturedBScans() const noexcept { return capturedBScans_; }

    bool isCapturing() const noexcept { return state_ == CaptureState::Capturing; }
    bool isComplete() const noexcept { return state_ == CaptureState::Complete; }

    bool arm();

    // Accounts for frames the camera produced but the engine never received.
    void skipMissedFrames(std::size_t missed);

    // Destination for this frame's active A-lines, or nullptr when the frame
    // is not part of the dataset. An Armed capture becomes Capturing here,
    // and only on a frame whose bScanIndexInVolume() is 0.
    std::uint16_t* destinationForCurrentFrame();

    // Advances the volume index, and the capture count when this frame was
    // saved. Transitions to Complete on the final requested B-scan.
    void completeCurrentFrame();

    const std::uint16_t* data() const noexcept { return storage_.data(); }
    std::size_t sampleCount() const noexcept { return storage_.size(); }

    // Drops the capture buffer without waiting for destruction.
    void release();
};

enum class OctControlState {
    Idle,
    // Building the pipeline, reserving capture memory, and starting hardware.
    Starting,
    FreeRun,
    Armed,
    Capturing,
    Writing
};

struct OctControlEnables {
    bool start = false;
    bool save = false;
    bool stop = false;
    // Every acquisition and capture configuration field, including geometry.
    bool configuration = false;
};

// 'captureAvailable' is false for a Free Run started with volumesToSave == 0.
OctControlEnables controlEnablesFor(OctControlState state, bool captureAvailable);

} // namespace oct
