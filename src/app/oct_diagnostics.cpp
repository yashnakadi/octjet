// One diagnostics interval.

#include "oct/oct_session.hpp"

#include <algorithm>

namespace oct {

DiagnosticsAccumulator::DiagnosticsAccumulator()
    : backgroundSumMs_(0.0),
    spectralPreprocessingSumMs_(0.0),
    fftSumMs_(0.0),
    imageFormationSumMs_(0.0),
    previewConversionSumMs_(0.0),
    convertedPreviews_(0),
    previews_(0),
    previewDownloadSumMs_(0.0),
    previewDownloadMaxMs_(0.0),
    hostFrames_(0),
    previewHostFrameSumMs_(0.0),
    previewHostFrameMaxMs_(0.0) {
    // One whole interval, reserved once, so push_back in the live loop never
    // allocates.
    processingSamplesMs_.reserve(static_cast<std::size_t>(kDiagnosticsEveryNthFrame));
}

void DiagnosticsAccumulator::addFrame(double processingMs, double backgroundMs,
    double spectralPreprocessingMs, double fftMs, double imageFormationMs) {
    processingSamplesMs_.push_back(processingMs);
    backgroundSumMs_ += backgroundMs;
    spectralPreprocessingSumMs_ += spectralPreprocessingMs;
    fftSumMs_ += fftMs;
    imageFormationSumMs_ += imageFormationMs;
}

void DiagnosticsAccumulator::addPreviewConversion(double conversionMs) {
    previewConversionSumMs_ += conversionMs;
    convertedPreviews_++;
}

void DiagnosticsAccumulator::addPreview(double downloadMs) {
    previews_++;
    previewDownloadSumMs_ += downloadMs;
    if (downloadMs > previewDownloadMaxMs_) {
        previewDownloadMaxMs_ = downloadMs;
    }
}

void DiagnosticsAccumulator::addPreviewHostFrame(double hostFrameMs) {
    hostFrames_++;
    previewHostFrameSumMs_ += hostFrameMs;
    if (hostFrameMs > previewHostFrameMaxMs_) {
        previewHostFrameMaxMs_ = hostFrameMs;
    }
}

void DiagnosticsAccumulator::summarize(OctSessionStats& stats, double elapsedSeconds) {
    const std::uint64_t frames = frameCount();

    stats.intervalFrames = frames;
    // Exactly a full interval, never "about" one.
    stats.intervalComplete = (frames == kDiagnosticsEveryNthFrame);

    if (frames > 0) {
        // Sorted in place for the percentiles; the sum is order independent.
        std::sort(processingSamplesMs_.begin(), processingSamplesMs_.end());

        double sumMs = 0.0;
        for (std::size_t i = 0; i < processingSamplesMs_.size(); i++) {
            sumMs += processingSamplesMs_[i];
        }

        const double frameCountAsDouble = static_cast<double>(frames);

        stats.processingMeanMs = sumMs / frameCountAsDouble;
        stats.processingMaxMs = processingSamplesMs_.back();
        stats.processingP95Ms = percentileMs(processingSamplesMs_, 0.95);
        stats.processingP99Ms = percentileMs(processingSamplesMs_, 0.99);

        // The same divisor as the CPU mean above.
        stats.backgroundMeanMs = backgroundSumMs_ / frameCountAsDouble;
        stats.spectralPreprocessingMeanMs = spectralPreprocessingSumMs_ / frameCountAsDouble;
        stats.fftMeanMs = fftSumMs_ / frameCountAsDouble;
        stats.imageFormationMeanMs = imageFormationSumMs_ / frameCountAsDouble;
        stats.gpuPipelineMeanMs = stats.backgroundMeanMs + stats.spectralPreprocessingMeanMs +
            stats.fftMeanMs + stats.imageFormationMeanMs;
    }

    // Preview-only, so divided by the previews actually converted rather than
    // by the frame count.
    if (convertedPreviews_ > 0) {
        stats.previewConversionMeanMs =
            previewConversionSumMs_ / static_cast<double>(convertedPreviews_);
    }

    // Amortized over every processed B-scan of the interval, which is what
    // makes it addable to the per-frame stage means.
    stats.previewConversionAmortizedMeanMs =
        amortizedPreviewConversionMeanMs(previewConversionSumMs_, frames);

    stats.intervalPreviews = previews_;
    stats.previewRateHz = previewRateHzOver(previews_, elapsedSeconds);

    if (previews_ > 0) {
        stats.previewDownloadMeanMs = previewDownloadSumMs_ / static_cast<double>(previews_);
        stats.previewDownloadMaxMs = previewDownloadMaxMs_;
    }

    if (hostFrames_ > 0) {
        stats.previewHostFrameMeanMs = previewHostFrameSumMs_ / static_cast<double>(hostFrames_);
        stats.previewHostFrameMaxMs = previewHostFrameMaxMs_;
    }
}

void DiagnosticsAccumulator::reset() noexcept {
    // clear() keeps the reserved capacity, so the next interval allocates
    // nothing either.
    processingSamplesMs_.clear();

    backgroundSumMs_ = 0.0;
    spectralPreprocessingSumMs_ = 0.0;
    fftSumMs_ = 0.0;
    imageFormationSumMs_ = 0.0;

    previewConversionSumMs_ = 0.0;
    convertedPreviews_ = 0;

    previews_ = 0;
    previewDownloadSumMs_ = 0.0;
    previewDownloadMaxMs_ = 0.0;

    hostFrames_ = 0;
    previewHostFrameSumMs_ = 0.0;
    previewHostFrameMaxMs_ = 0.0;
}

} // namespace oct
