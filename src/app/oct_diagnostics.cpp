// One diagnostics interval.

#include "oct/oct_session.hpp"

#include <algorithm>

namespace oct {

namespace {

void summarizeLatency(std::vector<double>& samples, double& meanMs, double& maxMs,
    double& p95Ms, double& p99Ms) {
    std::sort(samples.begin(), samples.end());

    double sumMs = 0.0;
    for (const double sampleMs : samples) {
        sumMs += sampleMs;
    }

    meanMs = sumMs / static_cast<double>(samples.size());
    maxMs = samples.back();
    p95Ms = percentileMs(samples, 0.95);
    p99Ms = percentileMs(samples, 0.99);
}

} // namespace

DiagnosticsAccumulator::DiagnosticsAccumulator()
    : deadlineExceedances_(0),
    backgroundSumMs_(0.0),
    spectralPreprocessingSumMs_(0.0),
    fftSumMs_(0.0),
    imageFormationSumMs_(0.0),
    previewConversionSumMs_(0.0),
    convertedPreviews_(0),
    previews_(0),
    previewDownloadSumMs_(0.0),
    previewDownloadMaxMs_(0.0),
    enFaceSumMs_(0.0),
    enFaceBScans_(0),
    hostFrames_(0),
    previewHostFrameSumMs_(0.0),
    previewHostFrameMaxMs_(0.0) {
    // One whole interval, reserved once, so push_back in the live loop never
    // allocates.
    processingSamplesMs_.reserve(static_cast<std::size_t>(kDiagnosticsEveryNthFrame));
    stagingSamplesMs_.reserve(static_cast<std::size_t>(kDiagnosticsEveryNthFrame));
    uploadSamplesMs_.reserve(static_cast<std::size_t>(kDiagnosticsEveryNthFrame));
    serviceLatencySamplesMs_.reserve(static_cast<std::size_t>(kDiagnosticsEveryNthFrame));
}

void DiagnosticsAccumulator::addFrame(double processingMs, double stagingMs, double uploadMs,
    double serviceLatencyMs, bool deadlineExceeded, double backgroundMs,
    double spectralPreprocessingMs, double fftMs, double imageFormationMs) {
    processingSamplesMs_.push_back(processingMs);
    stagingSamplesMs_.push_back(stagingMs);
    uploadSamplesMs_.push_back(uploadMs);
    serviceLatencySamplesMs_.push_back(serviceLatencyMs);
    if (deadlineExceeded) {
        deadlineExceedances_++;
    }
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

void DiagnosticsAccumulator::addEnFace(double enFaceMs) {
    enFaceSumMs_ += enFaceMs;
    enFaceBScans_++;
}

void DiagnosticsAccumulator::summarize(OctSessionStats& stats, double elapsedSeconds) {
    const std::uint64_t frames = frameCount();

    stats.intervalFrames = frames;
    // Exactly a full interval, never "about" one.
    stats.intervalComplete = (frames == kDiagnosticsEveryNthFrame);
    stats.intervalDeadlineExceedances = deadlineExceedances_;
    stats.achievedBScanRateHz = (frames > 0 && elapsedSeconds > 0.0)
        ? static_cast<double>(frames) / elapsedSeconds
        : 0.0;

    if (frames > 0) {
        const double frameCountAsDouble = static_cast<double>(frames);

        // Sorted in place for the percentiles; all four vectors contain the
        // same frames and are reset together after this report.
        summarizeLatency(processingSamplesMs_, stats.processingMeanMs,
            stats.processingMaxMs, stats.processingP95Ms, stats.processingP99Ms);
        summarizeLatency(stagingSamplesMs_, stats.stagingMeanMs,
            stats.stagingMaxMs, stats.stagingP95Ms, stats.stagingP99Ms);
        summarizeLatency(uploadSamplesMs_, stats.uploadMeanMs,
            stats.uploadMaxMs, stats.uploadP95Ms, stats.uploadP99Ms);
        summarizeLatency(serviceLatencySamplesMs_, stats.serviceLatencyMeanMs,
            stats.serviceLatencyMaxMs, stats.serviceLatencyP95Ms, stats.serviceLatencyP99Ms);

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

    // Per projected B-scan, and amortized like the preview conversion so it
    // adds to the per-frame stage means.
    stats.intervalEnFaceBScans = enFaceBScans_;
    if (enFaceBScans_ > 0) {
        stats.enFaceMeanMs = enFaceSumMs_ / static_cast<double>(enFaceBScans_);
    }
    stats.enFaceAmortizedMeanMs = amortizedPreviewConversionMeanMs(enFaceSumMs_, frames);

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
    stagingSamplesMs_.clear();
    uploadSamplesMs_.clear();
    serviceLatencySamplesMs_.clear();
    deadlineExceedances_ = 0;

    backgroundSumMs_ = 0.0;
    spectralPreprocessingSumMs_ = 0.0;
    fftSumMs_ = 0.0;
    imageFormationSumMs_ = 0.0;

    previewConversionSumMs_ = 0.0;
    convertedPreviews_ = 0;

    previews_ = 0;
    previewDownloadSumMs_ = 0.0;
    previewDownloadMaxMs_ = 0.0;

    enFaceSumMs_ = 0.0;
    enFaceBScans_ = 0;

    hostFrames_ = 0;
    previewHostFrameSumMs_ = 0.0;
    previewHostFrameMaxMs_ = 0.0;
}

} // namespace oct
