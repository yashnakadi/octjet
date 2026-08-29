#include "oct/background_subtraction.hpp"
#include "oct/batched_fft.hpp"
#include "oct/device_complex_frame_buffer.hpp"
#include "oct/device_frame_buffer.hpp"
#include "oct/dispersion.hpp"
#include "oct/device_image_buffer.hpp"
#include "oct/image_formation.hpp"
#include "oct/k_linearization.hpp"
#include "oct/processing_error.hpp"
#include "oct/raw_frame.hpp"
#include "oct/real_to_complex.hpp"
#include "oct/spectral_window.hpp"

#include "cuda_raw_test_frame.hpp"

#include <cufft.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

// Both classes directly own their resources and are intentionally
// non-copyable and non-movable.
static_assert(!std::is_copy_constructible_v<oct::DeviceImageBuffer>,
              "DeviceImageBuffer must not be copy-constructible");
static_assert(!std::is_copy_assignable_v<oct::DeviceImageBuffer>,
              "DeviceImageBuffer must not be copy-assignable");
static_assert(!std::is_move_constructible_v<oct::DeviceImageBuffer>,
              "DeviceImageBuffer must not be move-constructible");
static_assert(!std::is_move_assignable_v<oct::DeviceImageBuffer>,
              "DeviceImageBuffer must not be move-assignable");

static_assert(!std::is_copy_constructible_v<oct::CudaImageFormer>,
              "CudaImageFormer must not be copy-constructible");
static_assert(!std::is_copy_assignable_v<oct::CudaImageFormer>,
              "CudaImageFormer must not be copy-assignable");
static_assert(!std::is_move_constructible_v<oct::CudaImageFormer>,
              "CudaImageFormer must not be move-constructible");
static_assert(!std::is_move_assignable_v<oct::CudaImageFormer>,
              "CudaImageFormer must not be move-assignable");

namespace {

int g_failures = 0;
// CPU reference for live DC removal: the mean of each spectral column across
// all A-lines of this same frame.
std::vector<float> referenceMeanSpectrum(const oct::RawFrame& frame) {
    const std::size_t n = frame.dimensions().spectralSamples;
    const std::size_t a = frame.dimensions().aLines;
    std::vector<float> mean(n, 0.0f);
    for (std::size_t k = 0; k < n; k++) {
        double sum = 0.0;
        for (std::size_t line = 0; line < a; line++) {
            sum += static_cast<double>(frame.sample(line, k));
        }
        mean[k] = static_cast<float>(sum / static_cast<double>(a));
    }
    return mean;
}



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

// GPU-dependent tests are skipped cleanly when no device is usable.
bool cudaDeviceUsable() {
    try {
        const oct::DeviceImageBuffer probe({4, 1});
        (void)probe.imageSampleCount();
        return true;
    } catch (const oct::ProcessingError&) {
        return false;
    }
}

cufftComplex makeComplex(float re, float im) {
    cufftComplex value;
    value.x = re;
    value.y = im;
    return value;
}

// Uploads known complex data and forms the image from it.
std::vector<float> runImageFormer(oct::FrameDimensions dims,
                                  const std::vector<cufftComplex>& fftData,
                                  float epsilon = oct::kDefaultMagnitudeEpsilon) {
    oct::DeviceComplexFrameBuffer complexBuffer(dims);
    oct::DeviceImageBuffer imageBuffer(dims);
    complexBuffer.upload(fftData.data(), fftData.size());

    oct::CudaImageFormer former(dims, epsilon);
    former.formImage(complexBuffer, imageBuffer);

    std::vector<float> image(imageBuffer.imageSampleCount(),
                             std::numeric_limits<float>::quiet_NaN());
    imageBuffer.download(image.data(), image.size());
    return image;
}

// --- Validation tests that need no device -------------------------------

void testInvalidDimensionsAndEpsilon() {
    // Zero dimensions.
    CHECK_THROWS(oct::DeviceImageBuffer({0, 4}), "non-zero");
    CHECK_THROWS(oct::DeviceImageBuffer({8, 0}), "non-zero");
    CHECK_THROWS(oct::CudaImageFormer({0, 4}), "non-zero");

    // Odd spectralSamples cannot split into two equal halves.
    CHECK_THROWS(oct::DeviceImageBuffer({7, 2}), "must be even");
    CHECK_THROWS(oct::CudaImageFormer({9, 2}), "must be even");

    // Epsilon must be finite and positive.
    CHECK_THROWS(oct::CudaImageFormer({8, 2}, 0.0f), "must be positive");
    CHECK_THROWS(oct::CudaImageFormer({8, 2}, -1.0f), "must be positive");
    CHECK_THROWS(oct::CudaImageFormer({8, 2}, std::numeric_limits<float>::quiet_NaN()),
                 "must be finite");
    CHECK_THROWS(oct::CudaImageFormer({8, 2}, std::numeric_limits<float>::infinity()),
                 "must be finite");
}

// --- Image buffer -------------------------------------------------------

void testImageBufferShape() {
    // spectralSamples = 8 gives depthBins = 4.
    const oct::FrameDimensions dims{8, 3};
    oct::DeviceImageBuffer buffer(dims);

    CHECK(buffer.dimensions().spectralSamples == 8);
    CHECK(buffer.dimensions().aLines == 3);
    CHECK(buffer.depthBins() == 4);
    CHECK(buffer.imageSampleCount() == 12); // 3 A-lines x 4 depth bins
    CHECK(buffer.deviceData() != nullptr);

    // A larger frame keeps the same relationship.
    oct::DeviceImageBuffer wide({16, 5});
    CHECK(wide.depthBins() == 8);
    CHECK(wide.imageSampleCount() == 40);
}

void testImageBufferDownloadValidation() {
    oct::DeviceImageBuffer buffer({8, 2});
    std::vector<float> host(buffer.imageSampleCount(), 0.0f);

    CHECK_THROWS(buffer.download(nullptr, host.size()), "null");
    CHECK_THROWS(buffer.download(host.data(), host.size() - 1), "does not match image");
    CHECK_THROWS(buffer.download(host.data(), host.size() + 1), "does not match image");
}

// --- Magnitude ----------------------------------------------------------

void testMagnitude() {
    // spectralSamples = 8 -> depthBins = 4; only bins 0..3 are read.
    const oct::FrameDimensions dims{8, 1};
    std::vector<cufftComplex> fft(8, makeComplex(0.0f, 0.0f));
    fft[0] = makeComplex(3.0f, 4.0f);  // magnitude 5
    fft[1] = makeComplex(5.0f, 0.0f);  // purely real, magnitude 5
    fft[2] = makeComplex(0.0f, -5.0f); // purely imaginary, magnitude 5
    fft[3] = makeComplex(0.0f, 0.0f);  // zero, clamped to epsilon

    const std::vector<float> image = runImageFormer(dims, fft);
    CHECK(image.size() == 4);

    const double expectedFive = 20.0 * std::log10(5.0); // ~13.9794
    checkClose(image[0], expectedFive, 1e-3, "magnitude", 0, __LINE__);
    checkClose(image[1], expectedFive, 1e-3, "magnitude", 1, __LINE__);
    checkClose(image[2], expectedFive, 1e-3, "magnitude", 2, __LINE__);

    // Zero magnitude is clamped by epsilon and must stay finite.
    const double expectedFloor = 20.0 * std::log10(oct::kDefaultMagnitudeEpsilon);
    checkClose(image[3], expectedFloor, 1e-3, "magnitude", 3, __LINE__);
    CHECK(std::isfinite(image[3]));
}

// --- Logarithmic compression --------------------------------------------

void testLogCompression() {
    const oct::FrameDimensions dims{8, 1};
    std::vector<cufftComplex> fft(8, makeComplex(0.0f, 0.0f));
    fft[0] = makeComplex(1.0f, 0.0f);   // 0 dB
    fft[1] = makeComplex(10.0f, 0.0f);  // 20 dB
    fft[2] = makeComplex(100.0f, 0.0f); // 40 dB
    fft[3] = makeComplex(0.0f, 0.0f);   // clamped

    const std::vector<float> image = runImageFormer(dims, fft);
    checkClose(image[0], 0.0, 1e-4, "log", 0, __LINE__);
    checkClose(image[1], 20.0, 1e-3, "log", 1, __LINE__);
    checkClose(image[2], 40.0, 1e-3, "log", 2, __LINE__);
    CHECK(std::isfinite(image[3]));

    // A different epsilon moves the floor but nothing else.
    const std::vector<float> louder = runImageFormer(dims, fft, 1.0e-3f);
    checkClose(louder[3], -60.0, 1e-3, "log-floor", 3, __LINE__);
    checkClose(louder[0], 0.0, 1e-4, "log", 0, __LINE__);
}

// --- Half-depth selection -----------------------------------------------

void testHalfDepthSelection() {
    // Only bins 0..3 must be read. The discarded half carries values that
    // would be unmistakable if they leaked into the output.
    const oct::FrameDimensions dims{8, 1};
    std::vector<cufftComplex> fft(8, makeComplex(0.0f, 0.0f));
    fft[0] = makeComplex(1.0f, 0.0f);    // 0 dB
    fft[1] = makeComplex(10.0f, 0.0f);   // 20 dB
    fft[2] = makeComplex(100.0f, 0.0f);  // 40 dB
    fft[3] = makeComplex(1000.0f, 0.0f); // 60 dB
    // Discarded half: distinctive magnitudes that must never appear.
    fft[4] = makeComplex(123456.0f, 0.0f);
    fft[5] = makeComplex(234567.0f, 0.0f);
    fft[6] = makeComplex(345678.0f, 0.0f);
    fft[7] = makeComplex(456789.0f, 0.0f);

    const std::vector<float> image = runImageFormer(dims, fft);
    CHECK(image.size() == 4);
    checkClose(image[0], 0.0, 1e-4, "half", 0, __LINE__);
    checkClose(image[1], 20.0, 1e-3, "half", 1, __LINE__);
    checkClose(image[2], 40.0, 1e-3, "half", 2, __LINE__);
    checkClose(image[3], 60.0, 1e-3, "half", 3, __LINE__);

    // Nothing from the discarded half (all above 100 dB) may appear.
    for (std::size_t i = 0; i < image.size(); i++) {
        CHECK(image[i] < 100.0f);
    }
}

// --- Multiple A-lines ---------------------------------------------------

void testMultipleALines() {
    // Three A-lines, each with its own magnitudes. Output layout must be
    // image[aLine * depthBins + depth] and no index may cross an A-line.
    constexpr std::size_t spectralSamples = 8;
    constexpr std::size_t depthBins = 4;
    constexpr std::size_t aLines = 3;
    const oct::FrameDimensions dims{spectralSamples, aLines};

    std::vector<cufftComplex> fft(spectralSamples * aLines, makeComplex(0.0f, 0.0f));
    // A-line a, depth d gets magnitude 10^(a + d) so every value is unique
    // and its dB value is 20*(a + d).
    for (std::size_t a = 0; a < aLines; a++) {
        for (std::size_t d = 0; d < depthBins; d++) {
            const float magnitude = std::pow(10.0f, static_cast<float>(a + d));
            fft[a * spectralSamples + d] = makeComplex(magnitude, 0.0f);
        }
        // Discarded half filled with a value that would be obvious if used.
        for (std::size_t d = depthBins; d < spectralSamples; d++) {
            fft[a * spectralSamples + d] = makeComplex(1.0e9f, 0.0f);
        }
    }

    const std::vector<float> image = runImageFormer(dims, fft);
    CHECK(image.size() == aLines * depthBins);

    for (std::size_t a = 0; a < aLines; a++) {
        for (std::size_t d = 0; d < depthBins; d++) {
            const std::size_t i = a * depthBins + d;
            const double expected = 20.0 * static_cast<double>(a + d);
            checkClose(image[i], expected, 1e-2, "multi", i, __LINE__);
        }
    }
}

// --- Validation through the real call path ------------------------------

void testFormImageValidation() {
    const oct::FrameDimensions dims{8, 2};
    oct::CudaImageFormer former(dims);

    oct::DeviceComplexFrameBuffer input(dims);
    oct::DeviceImageBuffer output(dims);

    oct::DeviceComplexFrameBuffer wrongInput({8, 3});
    oct::DeviceImageBuffer wrongOutput({8, 3});
    oct::DeviceComplexFrameBuffer wrongSpectralInput({16, 2});
    oct::DeviceImageBuffer wrongSpectralOutput({16, 2});

    CHECK_THROWS(former.formImage(wrongInput, output),
                 "FFT input dimensions do not match");
    CHECK_THROWS(former.formImage(wrongSpectralInput, output),
                 "FFT input dimensions do not match");
    CHECK_THROWS(former.formImage(input, wrongOutput),
                 "output image source dimensions do not match");
    CHECK_THROWS(former.formImage(input, wrongSpectralOutput),
                 "output image source dimensions do not match");

    // A matching pair works.
    former.formImage(input, output);
}

// --- Reuse --------------------------------------------------------------

void testReuseAcrossFrames() {
    const oct::FrameDimensions dims{8, 1};
    oct::CudaImageFormer former(dims);
    oct::DeviceComplexFrameBuffer complexBuffer(dims);
    oct::DeviceImageBuffer imageBuffer(dims);

    for (int frame = 0; frame < 3; frame++) {
        std::vector<cufftComplex> fft(8, makeComplex(0.0f, 0.0f));
        // Magnitude 10^frame at depth 0 -> 20*frame dB.
        fft[0] = makeComplex(std::pow(10.0f, static_cast<float>(frame)), 0.0f);
        complexBuffer.upload(fft.data(), fft.size());
        former.formImage(complexBuffer, imageBuffer);

        std::vector<float> image(imageBuffer.imageSampleCount(), 0.0f);
        imageBuffer.download(image.data(), image.size());
        checkClose(image[0], 20.0 * frame, 1e-2, "reuse", 0, __LINE__);
    }
}

// --- Complete pipeline --------------------------------------------------

// Reference forward DFT, unnormalized, matching cuFFT's CUFFT_FORWARD sign:
//   X[m] = sum_n x[n] * exp(-2*pi*i*m*n/N)
void referenceDft(const std::vector<double>& input,
                  std::vector<double>& outputReal, std::vector<double>& outputImag) {
    const std::size_t n = input.size();
    outputReal.assign(n, 0.0);
    outputImag.assign(n, 0.0);

    const double twoPi = 6.283185307179586476925286766559;
    for (std::size_t m = 0; m < n; m++) {
        double sumReal = 0.0;
        double sumImag = 0.0;
        for (std::size_t k = 0; k < n; k++) {
            const double angle = -twoPi * static_cast<double>(m) * static_cast<double>(k) /
                                 static_cast<double>(n);
            sumReal += input[k] * std::cos(angle);
            sumImag += input[k] * std::sin(angle);
        }
        outputReal[m] = sumReal;
        outputImag[m] = sumImag;
    }
}

void testFullPipeline() {
    // background subtraction -> k-linearization -> spectral windowing
    //   -> real-to-complex -> batched in-place C2C FFT
    //   -> magnitude + half-depth selection + log compression
    constexpr std::size_t n = 8;
    constexpr std::size_t depthBins = n / 2;
    constexpr std::size_t aLines = 2;
    const oct::FrameDimensions dims{n, aLines};

    const oct::RawFrame frame(dims, {100, 220, 340, 460, 580, 700, 820, 940,
                                     50, 90, 130, 170, 210, 250, 290, 330});
    const oct::InterpolationMap map({0u, 0u, 1u, 2u, 3u, 4u, 5u, 6u},
                                    {0.0f, 0.5f, 0.25f, 0.75f, 0.5f, 0.5f, 0.25f, 1.0f});
    const oct::SpectralWindow window = oct::SpectralWindow::hann(n);

    oct::DeviceFrameBuffer bufferA(dims);
    oct::DeviceFrameBuffer bufferB(dims);
    oct::DeviceComplexFrameBuffer bufferC(dims);
    oct::DeviceImageBuffer image(dims);

    oct::CudaMeanSpectrumSubtractor subtractor(dims);
    oct::CudaKLinearizer linearizer(dims, map);
    oct::CudaSpectralWindower windower(dims, window);
    oct::CudaRealToComplexConverter converter(dims, oct::DispersionCoefficients::none());
    oct::CudaBatchedComplexFft fft(dims);
    oct::CudaImageFormer former(dims);

    oct_test::CudaRawTestFrame rawFrame(frame);
    subtractor.subtract(rawFrame.view(), bufferA);
    linearizer.linearize(bufferA, bufferB);
    windower.apply(bufferB);
    converter.convert(bufferB, bufferC);
    fft.execute(bufferC);
    former.formImage(bufferC, image);

    std::vector<float> output(image.imageSampleCount(),
                              std::numeric_limits<float>::quiet_NaN());
    image.download(output.data(), output.size());
    CHECK(output.size() == aLines * depthBins);

    // CPU reference: the same stages, then magnitude and log over the first
    // half of each transform only.
    const std::vector<float> meanSpectrum = referenceMeanSpectrum(frame);
    for (std::size_t aLine = 0; aLine < aLines; aLine++) {
        std::vector<float> subtracted(n, 0.0f);
        for (std::size_t k = 0; k < n; k++) {
            subtracted[k] = static_cast<float>(frame.sample(aLine, k)) - meanSpectrum[k];
        }

        std::vector<double> windowed(n, 0.0);
        for (std::size_t k = 0; k < n; k++) {
            const std::size_t left = map.leftIndex(k);
            const float weight = map.weight(k);
            const float linearized =
                subtracted[left] * (1.0f - weight) + subtracted[left + 1] * weight;
            windowed[k] = static_cast<double>(linearized * window.value(k));
        }

        std::vector<double> real;
        std::vector<double> imag;
        referenceDft(windowed, real, imag);

        for (std::size_t depth = 0; depth < depthBins; depth++) {
            const double magnitude =
                std::sqrt(real[depth] * real[depth] + imag[depth] * imag[depth]);
            const double safeMagnitude =
                magnitude > oct::kDefaultMagnitudeEpsilon
                    ? magnitude
                    : static_cast<double>(oct::kDefaultMagnitudeEpsilon);
            const double expected = 20.0 * std::log10(safeMagnitude);

            const std::size_t i = aLine * depthBins + depth;
            // dB values change slowly with magnitude, so a 1e-3 dB tolerance
            // comfortably covers single-precision FFT error here.
            checkClose(output[i], expected, 1e-3, "pipeline", i, __LINE__);
        }
    }
}

} // namespace

int main() {
    testInvalidDimensionsAndEpsilon();

    if (!cudaDeviceUsable()) {
        std::printf("note: no usable CUDA device, GPU tests skipped "
                    "(dimension and epsilon validation tests ran)\n");
        if (g_failures != 0) {
            std::printf("%d check(s) failed\n", g_failures);
            return 1;
        }
        std::printf("all image formation checks passed\n");
        return 0;
    }

    testImageBufferShape();
    testImageBufferDownloadValidation();
    testMagnitude();
    testLogCompression();
    testHalfDepthSelection();
    testMultipleALines();
    testFormImageValidation();
    testReuseAcrossFrames();
    testFullPipeline();

    if (g_failures != 0) {
        std::printf("%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("all image formation checks passed\n");
    return 0;
}
