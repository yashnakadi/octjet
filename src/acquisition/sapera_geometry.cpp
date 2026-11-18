#include "oct/sapera_geometry.hpp"

#include "oct/bitflow_geometry.hpp"

#include <cmath>
#include <cstdio>
#include <string>

namespace oct {

namespace {

// A rate as typed, without the six trailing zeros std::to_string adds:
// "125000", "125000.5", "nan", "inf".
std::string formatRateHz(double hz) {
    char text[64];
    std::snprintf(text, sizeof(text), "%.10g", hz);
    return std::string(text);
}

} // namespace

void validateSaperaSourceConfig(const SaperaSourceConfig& config) {
    if (config.serverName.empty()) {
        throw ProcessingError("Sapera server name must not be empty");
    }

    if (config.resourceIndex < 0) {
        throw ProcessingError("Sapera resource index must not be negative, got " +
            std::to_string(config.resourceIndex));
    }

    if (config.cameraFile.empty()) {
        throw ProcessingError("Sapera camera file (.ccf) must not be empty");
    }

    if (config.bufferCount < kSaperaMinimumBufferCount || config.bufferCount > kSaperaMaximumBufferCount) {
        throw ProcessingError("Sapera buffer count must be between " +
            std::to_string(kSaperaMinimumBufferCount) + " and " +
            std::to_string(kSaperaMaximumBufferCount) + ", got " + std::to_string(config.bufferCount));
    }

    if (config.frameTimeoutMs == 0) {
        throw ProcessingError("Sapera frame timeout must be greater than zero");
    }
}

FrameDimensions saperaFrameDimensions(const GalvoScanParameters& scan, std::size_t spectralSamples) {
    validateGalvoScanParameters(scan);

    // validateGalvoScanParameters() has already bounded the cycle sum, so
    // this smaller sum cannot wrap.
    return FrameDimensions{spectralSamples, scan.leadInSamples + scan.activeLines};
}

void validateSaperaFrameDimensions(const FrameDimensions& dims) {
    if (dims.spectralSamples != kBitFlowSpectralSamples) {
        throw ProcessingError("Sapera acquisition requires " + std::to_string(kBitFlowSpectralSamples) +
            " spectral samples per A-line for this camera, got " + std::to_string(dims.spectralSamples));
    }

    if (dims.aLines == 0) {
        throw ProcessingError("Sapera acquisition needs at least one line per frame");
    }

    try {
        (void)dims.byteCount();
    } catch (const FrameError& e) {
        throw ProcessingError(std::string("Sapera frame size is unusable: ") + e.what());
    }
}

std::int32_t saperaLineTriggerFrequencyHz(double requestedHz) {
    const std::string requested = formatRateHz(requestedHz);

    if (!std::isfinite(requestedHz)) {
        throw ProcessingError("the A-line rate programmed as the Sapera internal line-trigger frequency must be "
            "finite, got " + requested);
    }

    if (!(requestedHz > 0.0)) {
        throw ProcessingError("the A-line rate programmed as the Sapera internal line-trigger frequency must be "
            "greater than zero, got " + requested + " Hz");
    }

    if (requestedHz > static_cast<double>(kSaperaMaximumLineTriggerHz) + 0.5) {
        throw ProcessingError("the A-line rate " + requested + " Hz does not fit the Sapera internal line-trigger "
            "frequency, a whole number of hertz from " + std::to_string(kSaperaMinimumLineTriggerHz) + " to " +
            std::to_string(kSaperaMaximumLineTriggerHz));
    }

    const double wholeHz = std::round(requestedHz);
    if (std::fabs(requestedHz - wholeHz) > kSaperaLineTriggerWholeHzTolerance) {
        throw ProcessingError("the A-line rate " + requested + " Hz is not a whole number of hertz; the Sapera "
            "internal line-trigger frequency is set in whole hertz (for example 125 kHz = 125000 Hz). Enter a "
            "rate that is a whole number of hertz");
    }

    if (wholeHz < static_cast<double>(kSaperaMinimumLineTriggerHz) ||
        wholeHz > static_cast<double>(kSaperaMaximumLineTriggerHz)) {
        throw ProcessingError("the A-line rate " + requested + " Hz does not fit the Sapera internal line-trigger "
            "frequency, a whole number of hertz from " + std::to_string(kSaperaMinimumLineTriggerHz) + " to " +
            std::to_string(kSaperaMaximumLineTriggerHz));
    }

    return static_cast<std::int32_t>(wholeHz);
}

SaperaLineTriggerReadback classifySaperaLineTriggerReadback(std::int32_t requestedHz, std::int32_t readBackHz) {
    if (readBackHz == requestedHz) {
        return SaperaLineTriggerReadback::Exact;
    }

    const double requested = static_cast<double>(requestedHz);
    const double difference = std::fabs(static_cast<double>(readBackHz) - requested);
    if (requested > 0.0 && difference <= kSaperaLineTriggerReadbackTolerance * requested) {
        return SaperaLineTriggerReadback::Close;
    }
    return SaperaLineTriggerReadback::Mismatch;
}

std::string describeSaperaLineTrigger(std::int32_t requestedHz, bool readBackAvailable, std::int32_t readBackHz) {
    std::string text = "Sapera internal line-trigger frequency: requested " + std::to_string(requestedHz) + " Hz";
    if (!readBackAvailable) {
        return text + ", could not be read back. Verify the frequency on the NI sample-clock input";
    }

    text += ", read back " + std::to_string(readBackHz) + " Hz";
    switch (classifySaperaLineTriggerReadback(requestedHz, readBackHz)) {
    case SaperaLineTriggerReadback::Exact:
        break;
    case SaperaLineTriggerReadback::Close:
        text += " (differs from the request; the B-scan rate, deadline, and NI expected clock rate use the "
            "requested value)";
        break;
    case SaperaLineTriggerReadback::Mismatch:
        text += " (does not match the request)";
        break;
    }
    return text + ". The read-back confirms the board setting, not the measured signal on the NI input";
}

void validateSaperaBufferGeometry(const FrameDimensions& expected, const SaperaBufferGeometry& actual) {
    validateSaperaFrameDimensions(expected);

    if (actual.width != expected.spectralSamples) {
        throw ProcessingError("Sapera buffer width " + std::to_string(actual.width) +
            " does not match " + std::to_string(expected.spectralSamples) + " spectral samples");
    }

    if (actual.height != expected.aLines) {
        throw ProcessingError("Sapera buffer height " + std::to_string(actual.height) +
            " does not match " + std::to_string(expected.aLines) + " lines per frame (lead-in + active)");
    }

    if (!actual.mono16 || actual.bytesPerPixel != sizeof(std::uint16_t)) {
        throw ProcessingError("Sapera buffer must be Mono16 with 2 bytes per pixel, got " +
            std::to_string(actual.bytesPerPixel) + " byte(s) per pixel" +
            (actual.mono16 ? std::string() : std::string(" and a different format")));
    }

    const std::size_t lineBytes = expected.spectralSamples * sizeof(std::uint16_t);
    if (actual.pitchBytes != lineBytes) {
        throw ProcessingError("Sapera buffer pitch " + std::to_string(actual.pitchBytes) +
            " bytes is not " + std::to_string(lineBytes) +
            " bytes, so the frame is not the contiguous raw[aLine * spectralSamples + k] layout");
    }

    if (actual.acquisitionPixelDepth != kBitFlowBitsPerPixel) {
        throw ProcessingError("the camera acquisition delivers " +
            std::to_string(actual.acquisitionPixelDepth) + "-bit pixels; the engine requires " +
            std::to_string(kBitFlowBitsPerPixel) + "-bit pixels. Fix the camera and the .ccf; "
            "the engine does not rescale pixels");
    }

    if (actual.bufferPixelDepth != kBitFlowBitsPerPixel) {
        throw ProcessingError("the Sapera buffer declares a " + std::to_string(actual.bufferPixelDepth) +
            "-bit pixel depth; it must match the camera's " + std::to_string(kBitFlowBitsPerPixel) +
            " bits so Sapera stores the samples unshifted");
    }
}

void validateCameraSamples(const std::uint16_t* samples, std::size_t count, std::uint32_t bitsPerPixel) {
    if (bitsPerPixel == 0 || bitsPerPixel > 16) {
        throw ProcessingError("camera bit depth must be between 1 and 16, got " + std::to_string(bitsPerPixel));
    }
    if (count == 0) {
        return;
    }
    if (samples == nullptr) {
        throw ProcessingError("camera sample check was given a null buffer");
    }

    const std::uint32_t maximumAllowed = (1u << bitsPerPixel) - 1u;
    const std::uint32_t shift = 16u - bitsPerPixel;
    const std::uint32_t lowBitsMask = (1u << shift) - 1u;

    std::uint32_t maximum = 0;
    std::uint32_t lowBitsSeen = 0;
    std::size_t firstOver = count;

    for (std::size_t i = 0; i < count; i++) {
        const std::uint32_t value = samples[i];
        if (value > maximum) {
            maximum = value;
        }
        lowBitsSeen |= value;
        if (value > maximumAllowed && firstOver == count) {
            firstOver = i;
        }
    }

    if (maximum <= maximumAllowed) {
        return;
    }

    std::string message = "camera sample " + std::to_string(samples[firstOver]) + " at index " +
        std::to_string(firstOver) + " exceeds the " + std::to_string(bitsPerPixel) +
        "-bit maximum " + std::to_string(maximumAllowed) + " (frame maximum " + std::to_string(maximum) + ")";

    // Left-shifted data have every one of the low (16 - bits) bits clear.
    if (shift != 0 && (lowBitsSeen & lowBitsMask) == 0) {
        message += "; the data look MSB-aligned (shifted left by " + std::to_string(shift) + " bits)";
    }

    message += ". The engine requires LSB-aligned samples and does not shift them; check the camera "
        "bit depth and the .ccf";
    throw ProcessingError(message);
}

CameraSampleMonitor::CameraSampleMonitor(std::uint32_t bitsPerPixel)
    : bitsPerPixel_(bitsPerPixel), framesChecked_(0), nextLine_(0) {
    if (bitsPerPixel_ == 0 || bitsPerPixel_ > 16) {
        throw ProcessingError("camera bit depth must be between 1 and 16, got " + std::to_string(bitsPerPixel_));
    }
}

void CameraSampleMonitor::check(const std::uint16_t* frame, const FrameDimensions& dims) {
    const std::size_t samples = dims.sampleCount();

    if (framesChecked_ < kFullCheckFrames) {
        validateCameraSamples(frame, samples, bitsPerPixel_);
    } else {
        const std::size_t line = nextLine_ % dims.aLines;
        validateCameraSamples(frame + line * dims.spectralSamples, dims.spectralSamples, bitsPerPixel_);
        nextLine_ = line + 1;
    }

    framesChecked_++;
}

const char* saperaBufferStateName(SaperaBufferState state) {
    switch (state) {
    case SaperaBufferState::Empty:
        return "Empty";
    case SaperaBufferState::Filled:
        return "Filled";
    case SaperaBufferState::Held:
        return "Held";
    }
    return "unknown";
}

SaperaBufferRing::SaperaBufferRing(std::size_t bufferCount)
    : states_(bufferCount, SaperaBufferState::Empty),
    queue_(bufferCount),
    queueHead_(0),
    queueSize_(0),
    nextFrameId_(kSaperaFirstFrameId),
    trashFrames_(0),
    filledFrames_(0),
    held_(0),
    holding_(false) {
    if (bufferCount < kSaperaMinimumBufferCount || bufferCount > kSaperaMaximumBufferCount) {
        throw ProcessingError("Sapera buffer ring needs between " + std::to_string(kSaperaMinimumBufferCount) +
            " and " + std::to_string(kSaperaMaximumBufferCount) + " buffers, got " + std::to_string(bufferCount));
    }
}

void SaperaBufferRing::failLocked(const std::string& reason) {
    // The first failure is the one worth reporting.
    if (failure_.empty()) {
        failure_ = reason;
    }
}

void SaperaBufferRing::onFrameFilled(std::size_t bufferIndex) noexcept {
    // Capture the notification time before taking the queue lock. This is the
    // frame-ready timestamp for the Windows service latency, so that latency
    // includes any time the frame then spends waiting for the worker thread.
    const std::chrono::steady_clock::time_point frameReadyAt =
        std::chrono::steady_clock::now();

    {
        std::lock_guard<std::mutex> lock(mutex_);

        // Every end-of-frame event takes an ID, so the IDs stay continuous.
        const std::uint32_t frameId = nextFrameId_++;

        try {
            if (bufferIndex >= states_.size()) {
                failLocked("ownership violation: Sapera reported buffer " + std::to_string(bufferIndex) +
                    " of a " + std::to_string(states_.size()) + "-buffer ring (frame " +
                    std::to_string(frameId) + ")");
            } else if (states_[bufferIndex] != SaperaBufferState::Empty) {
                failLocked("ownership violation: Sapera filled buffer " + std::to_string(bufferIndex) +
                    " while the engine still owned it (" + saperaBufferStateName(states_[bufferIndex]) +
                    ", frame " + std::to_string(frameId) + ")");
            } else {
                // Cannot overflow: only Empty buffers enter the queue, and
                // the queue is as long as the ring.
                states_[bufferIndex] = SaperaBufferState::Filled;
                queue_[(queueHead_ + queueSize_) % queue_.size()] =
                    SaperaFrameEvent{frameId, bufferIndex, frameReadyAt};
                queueSize_++;
                filledFrames_++;
            }
        } catch (...) {
            // std::string allocation is the only thing that can throw here.
            if (failure_.empty()) {
                failure_ = "ownership violation";
            }
        }
    }

    frameReady_.notify_one();
}

void SaperaBufferRing::onTrashFrame() noexcept {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        // No buffer to deliver, so no waiter needs waking; the skipped ID is
        // what reports the loss.
        nextFrameId_++;
        trashFrames_++;
    }
}

void SaperaBufferRing::fail(const std::string& reason) noexcept {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        try {
            failLocked(reason);
        } catch (...) {
            if (failure_.empty()) {
                failure_ = "acquisition failure";
            }
        }
    }

    frameReady_.notify_all();
}

bool SaperaBufferRing::waitForFrame(std::chrono::milliseconds timeout, SaperaFrameEvent& event) {
    std::unique_lock<std::mutex> lock(mutex_);

    if (holding_) {
        throw ProcessingError("buffer " + std::to_string(held_) +
            " is still held; release it before waiting for the next frame");
    }

    const bool ready = frameReady_.wait_for(lock, timeout, [this]() {
        return queueSize_ != 0 || !failure_.empty();
    });

    // A violation outranks any frame already queued: the ring's contents can
    // no longer be trusted.
    if (!failure_.empty()) {
        throw ProcessingError("Sapera acquisition: " + failure_);
    }

    if (!ready) {
        return false;
    }

    event = queue_[queueHead_];
    queueHead_ = (queueHead_ + 1) % queue_.size();
    queueSize_--;

    states_[event.bufferIndex] = SaperaBufferState::Held;
    held_ = event.bufferIndex;
    holding_ = true;
    return true;
}

void SaperaBufferRing::releaseHeld(std::size_t bufferIndex) {
    std::lock_guard<std::mutex> lock(mutex_);

    if (!holding_ || bufferIndex != held_ || bufferIndex >= states_.size() ||
        states_[bufferIndex] != SaperaBufferState::Held) {
        throw ProcessingError("buffer " + std::to_string(bufferIndex) +
            " is not the buffer the engine holds; refusing to release it");
    }

    states_[bufferIndex] = SaperaBufferState::Empty;
    holding_ = false;
}

bool SaperaBufferRing::holding() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return holding_;
}

SaperaBufferState SaperaBufferRing::state(std::size_t bufferIndex) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (bufferIndex >= states_.size()) {
        throw ProcessingError("buffer index " + std::to_string(bufferIndex) + " is outside the ring");
    }
    return states_[bufferIndex];
}

std::uint64_t SaperaBufferRing::trashFrames() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return trashFrames_;
}

std::uint64_t SaperaBufferRing::filledFrames() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return filledFrames_;
}

} // namespace oct
