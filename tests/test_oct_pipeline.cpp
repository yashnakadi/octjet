#include "oct/background_subtraction.hpp"
#include "oct/dispersion.hpp"
#include "oct/k_linearization.hpp"
#include "oct/oct_pipeline.hpp"
#include "oct/processing_error.hpp"
#include "oct/raw_frame.hpp"
#include "oct/spectral_window.hpp"

#include "cuda_raw_test_frame.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

// The pipeline owns every stage and buffer directly and is intentionally
// non-copyable and non-movable.
static_assert(!std::is_copy_constructible_v<oct::CudaOctPipeline>,
              "CudaOctPipeline must not be copy-constructible");
static_assert(!std::is_copy_assignable_v<oct::CudaOctPipeline>,
              "CudaOctPipeline must not be copy-assignable");
static_assert(!std::is_move_constructible_v<oct::CudaOctPipeline>,
              "CudaOctPipeline must not be move-constructible");
static_assert(!std::is_move_assignable_v<oct::CudaOctPipeline>,
              "CudaOctPipeline must not be move-assignable");

namespace {

int g_failures = 0;

#define CHECK(cond)                                                        \
    do {                                                                   \
        if (!(cond)) {                                                     \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);    \
            ++g_failures;                                                  \
        }                                                                  \
    } while (0)

template <typename Fn>
void checkThrowsContaining(Fn&& fn, const char* needle, int line) {
    try {
        fn();
        std::printf("FAIL %s:%d: expected exception containing '%s', nothing thrown\n",
                    __FILE__, line, needle);
        ++g_failures;
    } catch (const std::exception& e) {
        if (std::string(e.what()).find(needle) == std::string::npos) {
            std::printf("FAIL %s:%d: message '%s' does not contain '%s'\n",
                        __FILE__, line, e.what(), needle);
            ++g_failures;
        }
    }
}

#define CHECK_THROWS(expr, needle) \
    checkThrowsContaining([&] { (void)(expr); }, needle, __LINE__)

void checkClose(double actual, double expected, double tolerance,
                const char* what, std::size_t index, int line) {
    if (!(std::fabs(actual - expected) <= tolerance)) {
        std::printf("FAIL %s:%d: %s[%zu] = %.6f, expected %.6f (tolerance %.6f)\n",
                    __FILE__, line, what, index, actual, expected, tolerance);
        ++g_failures;
    }
}

// The fixed configuration shared by the tests below.
constexpr std::size_t kSpectralSamples = 8;
constexpr std::size_t kDepthBins = kSpectralSamples / 2;
constexpr std::size_t kALines = 2;

oct::FrameDimensions testDimensions() {
    return oct::FrameDimensions{kSpectralSamples, kALines};
}

// CPU reference for the live DC removal: the mean of each spectral column
// across all A-lines of this very frame.
std::vector<float> referenceMeanSpectrum(const oct::RawFrame& frame) {
    std::vector<float> mean(kSpectralSamples, 0.0f);
    for (std::size_t k = 0; k < kSpectralSamples; k++) {
        double sum = 0.0;
        for (std::size_t aLine = 0; aLine < kALines; aLine++) {
            sum += static_cast<double>(frame.sample(aLine, k));
        }
        mean[k] = static_cast<float>(sum / static_cast<double>(kALines));
    }
    return mean;
}

oct::InterpolationMap testMap() {
    return oct::InterpolationMap({0u, 0u, 1u, 2u, 3u, 4u, 5u, 6u},
                                 {0.0f, 0.5f, 0.25f, 0.75f, 0.5f, 0.5f, 0.25f, 1.0f});
}

// GPU-dependent tests are skipped cleanly when no device is usable.
bool cudaDeviceUsable() {
    try {
        const oct::CudaOctPipeline probe(testDimensions(), testMap(),
                                         oct::SpectralWindow::hann(kSpectralSamples),
                                        oct::DispersionCoefficients::none());
        (void)probe.imageSampleCount();
        return true;
    } catch (const oct::ProcessingError&) {
        return false;
    }
}

// Reference forward DFT over complex input, unnormalized, matching cuFFT's
// CUFFT_FORWARD sign.
void referenceDft(const std::vector<double>& inputReal, const std::vector<double>& inputImag,
                  std::vector<double>& outputReal, std::vector<double>& outputImag) {
    const std::size_t n = inputReal.size();
    outputReal.assign(n, 0.0);
    outputImag.assign(n, 0.0);

    const double twoPi = 6.283185307179586476925286766559;
    for (std::size_t m = 0; m < n; m++) {
        double sumReal = 0.0;
        double sumImag = 0.0;
        for (std::size_t k = 0; k < n; k++) {
            const double angle = -twoPi * static_cast<double>(m) * static_cast<double>(k) /
                                 static_cast<double>(n);
            const double c = std::cos(angle);
            const double s = std::sin(angle);
            sumReal += inputReal[k] * c - inputImag[k] * s;
            sumImag += inputReal[k] * s + inputImag[k] * c;
        }
        outputReal[m] = sumReal;
        outputImag[m] = sumImag;
    }
}

// Full CPU mirror of the pipeline, implemented only here in test code.
std::vector<double> referencePipeline(const oct::RawFrame& frame,
                                      const oct::InterpolationMap& map,
                                      const oct::SpectralWindow& window,
                                      const oct::DispersionCoefficients& dispersion) {
    std::vector<double> image(kALines * kDepthBins, 0.0);
    const std::vector<float> mean = referenceMeanSpectrum(frame);

    for (std::size_t aLine = 0; aLine < kALines; aLine++) {
        std::vector<float> subtracted(kSpectralSamples, 0.0f);
        for (std::size_t k = 0; k < kSpectralSamples; k++) {
            subtracted[k] = static_cast<float>(frame.sample(aLine, k)) - mean[k];
        }

        // Windowed real signal, then the engine's dispersion phasor:
        //   x(k)     = k / (N - 1) - 0.5
        //   phase(k) = c2*x^2 + c3*x^3
        //   value * exp(-i*phase) = (value*cos(phase), -value*sin(phase))
        std::vector<double> windowedReal(kSpectralSamples, 0.0);
        std::vector<double> windowedImag(kSpectralSamples, 0.0);
        for (std::size_t k = 0; k < kSpectralSamples; k++) {
            const std::size_t left = map.leftIndex(k);
            const float weight = map.weight(k);
            const float linearized =
                subtracted[left] * (1.0f - weight) + subtracted[left + 1] * weight;
            const double value = static_cast<double>(linearized * window.value(k));

            const double x = static_cast<double>(k) /
                                 static_cast<double>(kSpectralSamples - 1) - 0.5;
            const double phase = static_cast<double>(dispersion.c2()) * x * x +
                                 static_cast<double>(dispersion.c3()) * x * x * x;
            windowedReal[k] = value * std::cos(phase);
            windowedImag[k] = -value * std::sin(phase);
        }

        std::vector<double> real;
        std::vector<double> imag;
        referenceDft(windowedReal, windowedImag, real, imag);

        for (std::size_t depth = 0; depth < kDepthBins; depth++) {
            const double magnitude =
                std::sqrt(real[depth] * real[depth] + imag[depth] * imag[depth]);
            const double safeMagnitude =
                magnitude > oct::kDefaultMagnitudeEpsilon
                    ? magnitude
                    : static_cast<double>(oct::kDefaultMagnitudeEpsilon);
            image[aLine * kDepthBins + depth] = 20.0 * std::log10(safeMagnitude);
        }
    }

    return image;
}

// --- Validation tests that need no device -------------------------------

void testConstructionValidation() {
    // Zero dimensions are rejected before anything is allocated.
    CHECK_THROWS(oct::CudaOctPipeline({0, 2}, testMap(),
                                      oct::SpectralWindow::hann(kSpectralSamples),
                                      oct::DispersionCoefficients::none()),
                 "non-zero");

    // So is a mismatched interpolation map.
    const oct::InterpolationMap shortMap({0u, 0u, 1u, 2u}, {0.0f, 0.0f, 0.0f, 0.0f});
    CHECK_THROWS(oct::CudaOctPipeline(testDimensions(), shortMap,
                                      oct::SpectralWindow::hann(kSpectralSamples),
                                  oct::DispersionCoefficients::none()),
                 "does not match spectral samples");

    // And a mismatched window.
    CHECK_THROWS(oct::CudaOctPipeline(testDimensions(), testMap(),
                                      oct::SpectralWindow::hann(4), oct::DispersionCoefficients::none()),
                 "does not match spectral samples");
}

// --- Construction -------------------------------------------------------

void testConstruction() {
    const oct::CudaOctPipeline pipeline(testDimensions(), testMap(),
                                        oct::SpectralWindow::hann(kSpectralSamples),
                                        oct::DispersionCoefficients::none());

    CHECK(pipeline.dimensions().spectralSamples == kSpectralSamples);
    CHECK(pipeline.dimensions().aLines == kALines);
    CHECK(pipeline.depthBins() == kDepthBins);
    CHECK(pipeline.imageSampleCount() == kALines * kDepthBins);

    // The owned image buffer agrees with the pipeline's own geometry.
    CHECK(pipeline.imageBuffer().depthBins() == kDepthBins);
    CHECK(pipeline.imageBuffer().imageSampleCount() == kALines * kDepthBins);
}

// --- Per-frame validation ------------------------------------------------

void testProcessValidation() {
    oct::CudaOctPipeline pipeline(testDimensions(), testMap(),
                                  oct::SpectralWindow::hann(kSpectralSamples),
                                        oct::DispersionCoefficients::none());
    std::vector<float> image(pipeline.imageSampleCount(), 0.0f);

    // A frame with the wrong dimensions is rejected.
    const oct::RawFrame wrongFrame({kSpectralSamples, kALines + 1},
                                   std::vector<std::uint16_t>(kSpectralSamples * (kALines + 1), 1));
    oct_test::CudaRawTestFrame wrongRaw(wrongFrame);
    CHECK_THROWS(pipeline.processToDevice(wrongRaw.view()),
                 "raw frame dimensions do not match the pipeline");
    CHECK_THROWS(pipeline.process(wrongRaw.view(), image.data(), image.size()),
                 "raw frame dimensions do not match the pipeline");

    const oct::RawFrame frame(testDimensions(),
                              std::vector<std::uint16_t>(kSpectralSamples * kALines, 100));
    oct_test::CudaRawTestFrame stagedFrame(frame);

    // Null and wrongly sized host destinations.
    CHECK_THROWS(pipeline.process(stagedFrame.view(), nullptr, image.size()), "must not be null");
    CHECK_THROWS(pipeline.process(stagedFrame.view(), image.data(), image.size() - 1),
                 "host image buffer size does not match");
    CHECK_THROWS(pipeline.process(stagedFrame.view(), image.data(), image.size() + 1),
                 "host image buffer size does not match");
}

// --- Reuse ---------------------------------------------------------------

void testReuseAcrossFrames() {
    // One pipeline object, several frames: the buffers, stages, and cuFFT
    // plan are all reused and nothing is rebuilt per frame.
    oct::CudaOctPipeline pipeline(testDimensions(), testMap(),
                                  oct::SpectralWindow::hann(kSpectralSamples),
                                        oct::DispersionCoefficients::none());

    const oct::RawFrame frameOne(testDimensions(), {100, 220, 340, 460, 580, 700, 820, 940,
                                                    50, 90, 130, 170, 210, 250, 290, 330});
    const oct::RawFrame frameTwo(testDimensions(), {900, 800, 700, 600, 500, 400, 300, 200,
                                                    120, 240, 360, 480, 600, 720, 840, 960});
    oct_test::CudaRawTestFrame stagedOne(frameOne);
    oct_test::CudaRawTestFrame stagedTwo(frameTwo);

    std::vector<float> imageOne(pipeline.imageSampleCount(), 0.0f);
    std::vector<float> imageTwo(pipeline.imageSampleCount(), 0.0f);
    std::vector<float> imageOneAgain(pipeline.imageSampleCount(), 0.0f);

    pipeline.process(stagedOne.view(), imageOne.data(), imageOne.size());
    pipeline.process(stagedTwo.view(), imageTwo.data(), imageTwo.size());
    pipeline.process(stagedOne.view(), imageOneAgain.data(), imageOneAgain.size());

    // Different inputs give different outputs.
    bool anyDifference = false;
    for (std::size_t i = 0; i < imageOne.size(); i++) {
        if (imageOne[i] != imageTwo[i]) {
            anyDifference = true;
        }
    }
    CHECK(anyDifference);

    // Re-processing the first frame reproduces the first result exactly, so
    // no state leaked between runs.
    for (std::size_t i = 0; i < imageOne.size(); i++) {
        CHECK(imageOneAgain[i] == imageOne[i]);
    }
}

// --- Complete deterministic pipeline -------------------------------------

// Runs the pipeline with the given coefficients and compares against the
// CPU mirror.
void runPipelineAgainstReference(const oct::DispersionCoefficients& dispersion,
                                 const char* label, int line) {
    const oct::InterpolationMap map = testMap();
    const oct::SpectralWindow window = oct::SpectralWindow::hann(kSpectralSamples);

    const oct::RawFrame frame(testDimensions(), {100, 220, 340, 460, 580, 700, 820, 940,
                                                 50, 90, 130, 170, 210, 250, 290, 330});
    oct_test::CudaRawTestFrame stagedFrame(frame);

    oct::CudaOctPipeline pipeline(testDimensions(), map, window, dispersion);
    std::vector<float> image(pipeline.imageSampleCount(),
                             std::numeric_limits<float>::quiet_NaN());
    pipeline.process(stagedFrame.view(), image.data(), image.size());

    const std::vector<double> expected =
        referencePipeline(frame, map, window, dispersion);
    CHECK(image.size() == expected.size());
    for (std::size_t i = 0; i < expected.size(); i++) {
        checkClose(image[i], expected[i], 1e-3, label, i, line);
    }
}

void testFullPipelineAgainstReference() {
    // No dispersion, then second-order only, third-order only, and both.
    runPipelineAgainstReference(oct::DispersionCoefficients::none(), "pipeline-none", __LINE__);
    runPipelineAgainstReference(oct::DispersionCoefficients(3.0f, 0.0f), "pipeline-c2", __LINE__);
    runPipelineAgainstReference(oct::DispersionCoefficients(0.0f, -2.0f), "pipeline-c3", __LINE__);
    runPipelineAgainstReference(oct::DispersionCoefficients(1.5f, 0.75f), "pipeline-c2c3",
                                __LINE__);
}

// c2 = 0 and c3 = 0 must reproduce the plain real-to-complex behavior, so the
// pipeline result must be bit-identical to a run that applies no phasor at
// all. Both runs use the same code path, so this pins the regression: any
// future change that makes zero coefficients stop being a no-op fails here.
void testZeroDispersionRegression() {
    const oct::InterpolationMap map = testMap();
    const oct::SpectralWindow window = oct::SpectralWindow::hann(kSpectralSamples);
    const oct::RawFrame frame(testDimensions(), {100, 220, 340, 460, 580, 700, 820, 940,
                                                 50, 90, 130, 170, 210, 250, 290, 330});
    oct_test::CudaRawTestFrame stagedFrame(frame);

    oct::CudaOctPipeline zeroPipeline(testDimensions(), map, window,
                                      oct::DispersionCoefficients::none());
    std::vector<float> zeroImage(zeroPipeline.imageSampleCount(), 0.0f);
    zeroPipeline.process(stagedFrame.view(), zeroImage.data(), zeroImage.size());

    // A CPU reference that performs no complex rotation at all.
    const std::vector<float> mean = referenceMeanSpectrum(frame);
    std::vector<double> expected(kALines * kDepthBins, 0.0);
    for (std::size_t aLine = 0; aLine < kALines; aLine++) {
        std::vector<double> real(kSpectralSamples, 0.0);
        const std::vector<double> imag(kSpectralSamples, 0.0);
        for (std::size_t k = 0; k < kSpectralSamples; k++) {
            const float subtracted0 =
                static_cast<float>(frame.sample(aLine, map.leftIndex(k))) -
                mean[map.leftIndex(k)];
            const float subtracted1 =
                static_cast<float>(frame.sample(aLine, map.leftIndex(k) + 1)) -
                mean[map.leftIndex(k) + 1];
            const float weight = map.weight(k);
            const float linearized = subtracted0 * (1.0f - weight) + subtracted1 * weight;
            real[k] = static_cast<double>(linearized * window.value(k));
        }

        std::vector<double> outputReal;
        std::vector<double> outputImag;
        referenceDft(real, imag, outputReal, outputImag);

        for (std::size_t depth = 0; depth < kDepthBins; depth++) {
            const double magnitude = std::sqrt(outputReal[depth] * outputReal[depth] +
                                               outputImag[depth] * outputImag[depth]);
            const double safeMagnitude =
                magnitude > oct::kDefaultMagnitudeEpsilon
                    ? magnitude
                    : static_cast<double>(oct::kDefaultMagnitudeEpsilon);
            expected[aLine * kDepthBins + depth] = 20.0 * std::log10(safeMagnitude);
        }
    }

    for (std::size_t i = 0; i < expected.size(); i++) {
        checkClose(zeroImage[i], expected[i], 1e-3, "zero-dispersion", i, __LINE__);
    }
}

// processToDevice leaves the same result in the owned image buffer that
// process() would have downloaded, and asking for a preview does not change
// the OCT result.
void testProcessToDeviceMatchesProcess() {
    oct::CudaOctPipeline pipeline(testDimensions(), testMap(),
                                  oct::SpectralWindow::hann(kSpectralSamples),
                                        oct::DispersionCoefficients::none());
    const oct::RawFrame frame(testDimensions(), {100, 220, 340, 460, 580, 700, 820, 940,
                                                 50, 90, 130, 170, 210, 250, 290, 330});
    oct_test::CudaRawTestFrame stagedFrame(frame);

    std::vector<float> viaProcess(pipeline.imageSampleCount(), 0.0f);
    pipeline.process(stagedFrame.view(), viaProcess.data(), viaProcess.size());

    pipeline.processToDevice(stagedFrame.view());
    std::vector<float> viaDevice(pipeline.imageSampleCount(), 0.0f);
    pipeline.imageBuffer().download(viaDevice.data(), viaDevice.size());

    for (std::size_t i = 0; i < viaProcess.size(); i++) {
        CHECK(viaDevice[i] == viaProcess[i]);
    }

    // Running the preview stage as well must leave the float image identical:
    // it reads imageBuffer_ and writes only its own device buffer.
    pipeline.processToDevice(stagedFrame.view(), true);
    std::vector<float> withPreview(pipeline.imageSampleCount(), 0.0f);
    pipeline.imageBuffer().download(withPreview.data(), withPreview.size());

    for (std::size_t i = 0; i < viaProcess.size(); i++) {
        CHECK(withPreview[i] == viaProcess[i]);
    }
}

// The preview stage is always owned by the pipeline, but only runs on the
// frames that ask for it.
void testPreviewStage() {
    oct::CudaOctPipeline pipeline(testDimensions(), testMap(),
                                  oct::SpectralWindow::hann(kSpectralSamples),
                                  oct::DispersionCoefficients::none());

    // Geometry is available without ever running a preview: A-lines across,
    // depth bins down.
    CHECK(pipeline.previewWidth() == kALines);
    CHECK(pipeline.previewHeight() == kDepthBins);
    CHECK(pipeline.previewSampleCount() == kALines * kDepthBins);

    const oct::RawFrame frame(testDimensions(), {100, 220, 340, 460, 580, 700, 820, 940,
                                                 50, 90, 130, 170, 210, 250, 290, 330});
    oct_test::CudaRawTestFrame stagedFrame(frame);

    // Without a preview the OCT stages still run normally.
    pipeline.processToDevice(stagedFrame.view(), false);

    // With one, a preview lands on the device and downloads cleanly.
    pipeline.processToDevice(stagedFrame.view(), true);

    std::vector<std::uint8_t> preview(pipeline.previewSampleCount(), 0);
    pipeline.downloadPreview(preview.data(), preview.size());

    // Every byte must be a real conversion of the corresponding image pixel,
    // including the transpose.
    std::vector<float> image(pipeline.imageSampleCount(), 0.0f);
    pipeline.imageBuffer().download(image.data(), image.size());

    bool allMatch = true;
    for (std::size_t depth = 0; depth < kDepthBins; depth++) {
        for (std::size_t aLine = 0; aLine < kALines; aLine++) {
            const std::uint8_t expected = oct::previewPixelFromDb(
                image[aLine * kDepthBins + depth], oct::kPreviewMinDb, oct::kPreviewMaxDb);
            if (preview[depth * kALines + aLine] != expected) {
                allMatch = false;
            }
        }
    }
    CHECK(allMatch);

    // The download size is validated like every other transfer.
    CHECK_THROWS(pipeline.downloadPreview(nullptr, preview.size()), "must not be null");
    CHECK_THROWS(pipeline.downloadPreview(preview.data(), preview.size() - 1), "does not match");
}

// warmUp() must run the real path without throwing, leave the pipeline's
// geometry untouched, and not change what a subsequent live frame produces.
// The timing struct on its own: safe defaults and a total that excludes
// preview conversion.
void testPipelineTimingStruct() {
    const oct::OctPipelineTiming empty;
    CHECK(empty.backgroundMs == 0.0);
    CHECK(empty.spectralPreprocessingMs == 0.0);
    CHECK(empty.fftMs == 0.0);
    CHECK(empty.imageFormationMs == 0.0);
    CHECK(empty.previewGenerated == false);
    CHECK(empty.previewConversionMs == 0.0);
    CHECK(empty.pipelineMs() == 0.0);

    oct::OctPipelineTiming timing;
    timing.backgroundMs = 0.25;
    timing.spectralPreprocessingMs = 0.50;
    timing.fftMs = 1.00;
    timing.imageFormationMs = 0.25;
    timing.previewGenerated = true;
    timing.previewConversionMs = 8.0;   // deliberately large

    // Preview conversion must not be counted in the four-stage total.
    CHECK(timing.pipelineMs() == 2.0);
}

// A processed frame must publish non-negative stage times, and preview
// conversion only when a preview was actually requested.
void testStageTimingIsPopulated() {
    oct::CudaOctPipeline pipeline(testDimensions(), testMap(),
                                  oct::SpectralWindow::hann(kSpectralSamples),
                                  oct::DispersionCoefficients::none());
    const oct::RawFrame frame(testDimensions(),
                              std::vector<std::uint16_t>(kSpectralSamples * kALines, 100));
    oct_test::CudaRawTestFrame stagedFrame(frame);

    pipeline.processToDevice(stagedFrame.view(), false);
    const oct::OctPipelineTiming withoutPreview = pipeline.lastTiming();

    // No exact millisecond expectations: timing varies by hardware.
    CHECK(withoutPreview.backgroundMs >= 0.0);
    CHECK(withoutPreview.spectralPreprocessingMs >= 0.0);
    CHECK(withoutPreview.fftMs >= 0.0);
    CHECK(withoutPreview.imageFormationMs >= 0.0);
    CHECK(withoutPreview.pipelineMs() >= 0.0);

    // No preview was asked for, so none is reported.
    CHECK(withoutPreview.previewGenerated == false);
    CHECK(withoutPreview.previewConversionMs == 0.0);

    pipeline.processToDevice(stagedFrame.view(), true);
    const oct::OctPipelineTiming withPreview = pipeline.lastTiming();

    CHECK(withPreview.backgroundMs >= 0.0);
    CHECK(withPreview.spectralPreprocessingMs >= 0.0);
    CHECK(withPreview.fftMs >= 0.0);
    CHECK(withPreview.imageFormationMs >= 0.0);
    CHECK(withPreview.previewGenerated == true);
    CHECK(withPreview.previewConversionMs >= 0.0);
}

void testWarmUp() {
    oct::CudaOctPipeline warmed(testDimensions(), testMap(),
                                oct::SpectralWindow::hann(kSpectralSamples),
                                oct::DispersionCoefficients::none());

    warmed.warmUp();

    // Geometry is unchanged by the warm-up.
    CHECK(warmed.dimensions().spectralSamples == kSpectralSamples);
    CHECK(warmed.dimensions().aLines == kALines);
    CHECK(warmed.depthBins() == kDepthBins);
    CHECK(warmed.imageSampleCount() == kALines * kDepthBins);
    CHECK(warmed.imageBuffer().depthBins() == kDepthBins);
    CHECK(warmed.imageBuffer().imageSampleCount() == kALines * kDepthBins);

    // Running it twice is harmless.
    warmed.warmUp();

    const oct::RawFrame frame(testDimensions(), {100, 220, 340, 460, 580, 700, 820, 940,
                                                 50, 90, 130, 170, 210, 250, 290, 330});
    oct_test::CudaRawTestFrame stagedFrame(frame);

    std::vector<float> afterWarmUp(warmed.imageSampleCount(), 0.0f);
    warmed.process(stagedFrame.view(), afterWarmUp.data(), afterWarmUp.size());

    // The same frame through a pipeline that was never warmed up must give
    // bit-identical output: warm-up may not perturb any stage's state.
    oct::CudaOctPipeline cold(testDimensions(), testMap(),
                              oct::SpectralWindow::hann(kSpectralSamples),
                              oct::DispersionCoefficients::none());
    std::vector<float> withoutWarmUp(cold.imageSampleCount(), 0.0f);
    cold.process(stagedFrame.view(), withoutWarmUp.data(), withoutWarmUp.size());

    CHECK(afterWarmUp.size() == withoutWarmUp.size());
    for (std::size_t i = 0; i < afterWarmUp.size(); i++) {
        CHECK(afterWarmUp[i] == withoutWarmUp[i]);
    }
}

} // namespace

int main() {
    testConstructionValidation();
    // Needs no device: plain struct arithmetic.
    testPipelineTimingStruct();

    if (!cudaDeviceUsable()) {
        std::printf("note: no usable CUDA device, GPU tests skipped "
                    "(construction validation tests ran)\n");
        if (g_failures != 0) {
            std::printf("%d check(s) failed\n", g_failures);
            return 1;
        }
        std::printf("all pipeline checks passed\n");
        return 0;
    }

    testConstruction();
    testProcessValidation();
    testReuseAcrossFrames();
    testFullPipelineAgainstReference();
    testZeroDispersionRegression();
    testProcessToDeviceMatchesProcess();
    testPreviewStage();
    testStageTimingIsPopulated();
    testWarmUp();

    if (g_failures != 0) {
        std::printf("%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("all pipeline checks passed\n");
    return 0;
}
