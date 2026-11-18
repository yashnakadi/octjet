#pragma once

// The vendor-free half of the Windows Sapera LT acquisition: configuration and
// geometry checks, buffer ownership between Sapera and the engine, and the
// 10-bit sample check.

#include "oct/raw_frame.hpp"
#include "oct/scan_waveform.hpp"

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace oct {

struct SaperaSourceConfig {
    // Sapera server and acquisition resource, for example "Xtium2-CL_MX4_1"
    // and 1.
    std::string serverName;
    int resourceIndex = -1;

    // The CamExpert .ccf file describing the camera to the frame grabber.
    std::string cameraFile;

    // Acquisition buffers in the ring, not counting Sapera's trash buffer.
    std::size_t bufferCount = 0;

    // How long nextFrame() waits before reporting a timeout.
    std::uint32_t frameTimeoutMs = 0;
};

constexpr std::size_t kSaperaMinimumBufferCount = 2;
constexpr std::size_t kSaperaMaximumBufferCount = 1024;

void validateSaperaSourceConfig(const SaperaSourceConfig& config);

// One Sapera frame is the lines the NI counter gate lets through: the lead-in
// and the active A-lines. The gate holds the frame grabber off during the
// flyback, so unlike a BitFlow frame it holds no flyback lines. The active
// view therefore still starts at row leadInSamples.
FrameDimensions saperaFrameDimensions(const GalvoScanParameters& scan, std::size_t spectralSamples);

// Rejects dimensions this camera cannot deliver: 2048 spectral samples, at
// least one line, and a byte count that fits std::size_t.
void validateSaperaFrameDimensions(const FrameDimensions& dims);

// --- Internal line-trigger frequency -----------------------------------------
//
// On the workstation the session's A-line rate (OctSessionConfig::aLineRateHz,
// in Hz) is programmed as the acquisition's internal line-trigger frequency. The line
// trigger is what the strobe carries to the NI sample clock, so this, not the
// camera's own settings, sets the galvo output rate.
//
// The parameter is written through SapAcquisition::SetParameter's int
// overload, as a whole number of hertz, and the .ccf files store "Internal Line Trigger Freq"
// as an integer (for example 114155).

// Whole hertz in a 32-bit int.
constexpr std::int32_t kSaperaMinimumLineTriggerHz = 1;
constexpr std::int32_t kSaperaMaximumLineTriggerHz = INT32_MAX;

// How far a rate may be from a whole number of hertz and still count as that
// whole number: floating-point noise from a kHz entry (114.155 kHz becomes
// 114155.00000000001 Hz), never a real fraction of a hertz.
constexpr double kSaperaLineTriggerWholeHzTolerance = 1e-6;

// The requested rate as Sapera's whole-hertz int. Throws ProcessingError for
// a rate that is not finite, not positive, materially fractional, or larger
// than an int, naming the requested value and the accepted representation.
// Touches no hardware.
std::int32_t saperaLineTriggerFrequencyHz(double requestedHz);

// A read-back frequency this far from the requested one, relative, is only
// warned about; further away, the run is refused, because the NI sample
// clock, the B-scan rate, and the deadline would all assume the request.
constexpr double kSaperaLineTriggerReadbackTolerance = 0.001;

enum class SaperaLineTriggerReadback {
    Exact,      // read back exactly as requested
    Close,      // differs, within kSaperaLineTriggerReadbackTolerance: warn
    Mismatch    // differs by more: refuse
};

SaperaLineTriggerReadback classifySaperaLineTriggerReadback(std::int32_t requestedHz, std::int32_t readBackHz);

// One line for the session log: the requested and read-back frequencies, and
// that a read-back confirms the board's setting, not the signal on the NI
// input.
std::string describeSaperaLineTrigger(std::int32_t requestedHz, bool readBackAvailable, std::int32_t readBackHz);

// What the adapter reads back from Sapera after creating the acquisition and
// its buffers.
struct SaperaBufferGeometry {
    std::size_t width = 0;            // pixels in one camera line
    std::size_t height = 0;           // lines in one frame
    std::size_t pitchBytes = 0;       // bytes from the start of one line to the next
    std::size_t bytesPerPixel = 0;
    bool mono16 = false;              // the buffer format is Mono16
    std::uint32_t acquisitionPixelDepth = 0;  // bits per pixel the acquisition delivers
    std::uint32_t bufferPixelDepth = 0;       // significant bits the buffer declares
};

// The buffer must hold raw[aLine * spectralSamples + k] exactly: Mono16, two
// bytes per pixel, no line padding, and a 10-bit pixel depth on both the
// acquisition and the buffer, so Sapera has no reason to shift the data.
void validateSaperaBufferGeometry(const FrameDimensions& expected, const SaperaBufferGeometry& actual);

// Checks raw camera samples against the camera's bit depth. Throws
// ProcessingError when any sample is above (1 << bitsPerPixel) - 1, saying so
// when the data look left-shifted (MSB-aligned). The samples are never
// shifted or rewritten to make them fit.
void validateCameraSamples(const std::uint16_t* samples, std::size_t count, std::uint32_t bitsPerPixel);

// Applies validateCameraSamples to live frames: every sample of the first
// kFullCheckFrames frames, then one A-line per frame, moving through the frame
// so every line is visited. The alignment is a property of the camera and the
// .ccf, so the full check settles it and the running check catches a change.
class CameraSampleMonitor {
private:
    std::uint32_t bitsPerPixel_;
    std::uint64_t framesChecked_;
    std::size_t nextLine_;

public:
    static constexpr std::uint64_t kFullCheckFrames = 8;

    explicit CameraSampleMonitor(std::uint32_t bitsPerPixel);

    void check(const std::uint16_t* frame, const FrameDimensions& dims);

    std::uint64_t framesChecked() const noexcept { return framesChecked_; }
};

// Ownership of each Sapera acquisition buffer.
//   Empty   Sapera may fill it.
//   Filled  Sapera finished it; waiting for the engine. Sapera must not touch it.
//   Held    the engine is reading it. Sapera must not touch it.
enum class SaperaBufferState { Empty, Filled, Held };

const char* saperaBufferStateName(SaperaBufferState state);

// One completed frame handed to the engine.
struct SaperaFrameEvent {
    // Counts every end-of-frame event since start, trash frames included, so
    // a frame Sapera had to discard shows up as a gap in the IDs exactly as
    // a missed BitFlow frame does. The first event is kSaperaFirstFrameId.
    std::uint32_t frameId = 0;
    std::size_t bufferIndex = 0;

    // Timestamped on Sapera's callback thread when the completed frame is
    // first reported, before it waits in the engine's filled-buffer queue.
    std::chrono::steady_clock::time_point frameReadyAt;
};

constexpr std::uint32_t kSaperaFirstFrameId = 0;

// The buffer ownership state machine between Sapera's transfer callback
// thread and the engine's acquisition thread. Thread-safe.
//
// The engine holds at most one buffer at a time and gives it back before
// asking for the next one. A callback that reports a buffer the engine has
// not given back, or an index outside the ring, is an ownership violation:
// it is recorded, and the next waitForFrame() throws, because that frame's
// data can no longer be trusted. Callbacks never throw into Sapera.
class SaperaBufferRing {
private:
    mutable std::mutex mutex_;
    std::condition_variable frameReady_;

    std::vector<SaperaBufferState> states_;

    // Filled buffers in arrival order. A fixed-capacity circular queue sized
    // to the ring, because every Filled buffer is in it exactly once, so the
    // callback never allocates.
    std::vector<SaperaFrameEvent> queue_;
    std::size_t queueHead_;
    std::size_t queueSize_;

    std::uint32_t nextFrameId_;
    std::uint64_t trashFrames_;
    std::uint64_t filledFrames_;
    std::size_t held_;
    bool holding_;
    std::string failure_;

    void failLocked(const std::string& reason);

public:
    explicit SaperaBufferRing(std::size_t bufferCount);

    std::size_t bufferCount() const noexcept { return states_.size(); }

    // Transfer callback: Sapera finished filling bufferIndex.
    void onFrameFilled(std::size_t bufferIndex) noexcept;

    // Transfer callback: Sapera put a frame into its trash buffer because no
    // ring buffer was Empty. That frame is lost and counted as an overrun.
    void onTrashFrame() noexcept;

    // Records a failure seen outside the ring, for example in the callback.
    void fail(const std::string& reason) noexcept;

    // Waits for the oldest Filled buffer and marks it Held. Returns false on
    // timeout. Throws ProcessingError after an ownership violation or a
    // recorded failure, or when a buffer is still held.
    bool waitForFrame(std::chrono::milliseconds timeout, SaperaFrameEvent& event);

    // Marks the held buffer Empty again. Call this BEFORE telling Sapera the
    // buffer is empty, so a refill can never be mistaken for a violation.
    void releaseHeld(std::size_t bufferIndex);

    bool holding() const;
    SaperaBufferState state(std::size_t bufferIndex) const;
    std::uint64_t trashFrames() const;
    std::uint64_t filledFrames() const;
};

} // namespace oct
