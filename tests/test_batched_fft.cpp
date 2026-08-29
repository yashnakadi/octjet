#include "oct/background_subtraction.hpp"
#include "oct/batched_fft.hpp"
#include "oct/device_complex_frame_buffer.hpp"
#include "oct/device_frame_buffer.hpp"
#include "oct/dispersion.hpp"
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
#include <string>
#include <type_traits>
#include <vector>

// The FFT owns a cufftHandle directly and is intentionally non-copyable and
// non-movable.
static_assert(!std::is_copy_constructible_v<oct::CudaBatchedComplexFft>,
              "CudaBatchedComplexFft must not be copy-constructible");
static_assert(!std::is_copy_assignable_v<oct::CudaBatchedComplexFft>,
              "CudaBatchedComplexFft must not be copy-assignable");
static_assert(!std::is_move_constructible_v<oct::CudaBatchedComplexFft>,
              "CudaBatchedComplexFft must not be move-constructible");
static_assert(!std::is_move_assignable_v<oct::CudaBatchedComplexFft>,
              "CudaBatchedComplexFft must not be move-assignable");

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
        const oct::DeviceComplexFrameBuffer probe({4, 1});
        (void)probe.complexSampleCount();
        return true;
    } catch (const oct::ProcessingError&) {
        return false;
    }
}

// Uploads a packed real frame, converts it to full-length complex, and runs
// the batched in-place forward FFT. Test signals are real, so the converter
// is the natural way to fill the complex buffer.
std::vector<cufftComplex> runFft(oct::FrameDimensions dims,
                                 const std::vector<float>& realInput) {
    oct::DeviceFrameBuffer realBuffer(dims);
    oct::DeviceComplexFrameBuffer complexBuffer(dims);
    realBuffer.upload(realInput.data(), realInput.size());

    oct::CudaRealToComplexConverter converter(dims, oct::DispersionCoefficients::none());
    converter.convert(realBuffer, complexBuffer);

    oct::CudaBatchedComplexFft fft(dims);
    fft.execute(complexBuffer);

    std::vector<cufftComplex> output(complexBuffer.complexSampleCount());
    complexBuffer.download(output.data(), output.size());
    return output;
}

// Reference forward DFT, unnormalized, matching cuFFT's CUFFT_FORWARD sign:
//   X[m] = sum_n x[n] * exp(-2*pi*i*m*n/N)
// Implemented only here, in test code.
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

// --- Validation tests that need no device -------------------------------

void testInvalidDimensions() {
    CHECK_THROWS(oct::CudaBatchedComplexFft({0, 4}), "non-zero");
    CHECK_THROWS(oct::CudaBatchedComplexFft({4, 0}), "non-zero");
}

// --- FFT behavior -------------------------------------------------------

void testImpulse() {
    // An impulse at n = 0 transforms to (1, 0) in every bin.
    constexpr std::size_t n = 16;
    const oct::FrameDimensions dims{n, 1};
    std::vector<float> input(n, 0.0f);
    input[0] = 1.0f;

    const std::vector<cufftComplex> output = runFft(dims, input);
    for (std::size_t m = 0; m < n; m++) {
        checkClose(output[m].x, 1.0, 1e-4, "impulse.re", m, __LINE__);
        checkClose(output[m].y, 0.0, 1e-4, "impulse.im", m, __LINE__);
    }
}

void testConstant() {
    // A constant signal of 1 transforms to (N, 0) at DC and zero elsewhere.
    // cuFFT's forward transform is unnormalized, so DC is N and not 1.
    constexpr std::size_t n = 16;
    const oct::FrameDimensions dims{n, 1};
    const std::vector<float> input(n, 1.0f);

    const std::vector<cufftComplex> output = runFft(dims, input);
    checkClose(output[0].x, static_cast<double>(n), 1e-3, "constant.re", 0, __LINE__);
    checkClose(output[0].y, 0.0, 1e-3, "constant.im", 0, __LINE__);
    for (std::size_t m = 1; m < n; m++) {
        checkClose(output[m].x, 0.0, 1e-3, "constant.re", m, __LINE__);
        checkClose(output[m].y, 0.0, 1e-3, "constant.im", m, __LINE__);
    }
}

void testCosine() {
    // A real cosine at integer frequency m0 gives symmetric peaks of N/2 at
    // bins m0 and N - m0.
    constexpr std::size_t n = 16;
    constexpr std::size_t m0 = 3;
    const oct::FrameDimensions dims{n, 1};

    const double twoPi = 6.283185307179586476925286766559;
    std::vector<float> input(n, 0.0f);
    for (std::size_t k = 0; k < n; k++) {
        input[k] = static_cast<float>(
            std::cos(twoPi * static_cast<double>(m0) * static_cast<double>(k) /
                     static_cast<double>(n)));
    }

    const std::vector<cufftComplex> output = runFft(dims, input);
    const double half = static_cast<double>(n) / 2.0;

    for (std::size_t m = 0; m < n; m++) {
        const double expected = (m == m0 || m == n - m0) ? half : 0.0;
        checkClose(output[m].x, expected, 1e-3, "cosine.re", m, __LINE__);
        checkClose(output[m].y, 0.0, 1e-3, "cosine.im", m, __LINE__);
    }
}

void testMultipleALinesIndependent() {
    // Three A-lines, each carrying a different frequency. Every A-line must
    // produce only its own peaks: no transform may cross an A-line boundary.
    constexpr std::size_t n = 16;
    constexpr std::size_t aLines = 3;
    const std::size_t frequencies[aLines] = {1, 3, 5};
    const oct::FrameDimensions dims{n, aLines};

    const double twoPi = 6.283185307179586476925286766559;
    std::vector<float> input(n * aLines, 0.0f);
    for (std::size_t aLine = 0; aLine < aLines; aLine++) {
        for (std::size_t k = 0; k < n; k++) {
            input[aLine * n + k] = static_cast<float>(
                std::cos(twoPi * static_cast<double>(frequencies[aLine]) *
                         static_cast<double>(k) / static_cast<double>(n)));
        }
    }

    const std::vector<cufftComplex> output = runFft(dims, input);
    const double half = static_cast<double>(n) / 2.0;

    for (std::size_t aLine = 0; aLine < aLines; aLine++) {
        const std::size_t m0 = frequencies[aLine];
        for (std::size_t m = 0; m < n; m++) {
            const double expected = (m == m0 || m == n - m0) ? half : 0.0;
            const std::size_t i = aLine * n + m;
            checkClose(output[i].x, expected, 1e-3, "multi.re", i, __LINE__);
            checkClose(output[i].y, 0.0, 1e-3, "multi.im", i, __LINE__);
        }
    }
}

void testPlanReuse() {
    // One FFT object, several different data sets: the plan is created once
    // and reused, and each run must produce its own correct result.
    constexpr std::size_t n = 8;
    const oct::FrameDimensions dims{n, 1};

    oct::DeviceFrameBuffer realBuffer(dims);
    oct::DeviceComplexFrameBuffer complexBuffer(dims);
    oct::CudaRealToComplexConverter converter(dims, oct::DispersionCoefficients::none());
    oct::CudaBatchedComplexFft fft(dims);

    // Run 1: impulse -> every bin (1, 0).
    std::vector<float> impulse(n, 0.0f);
    impulse[0] = 1.0f;
    realBuffer.upload(impulse.data(), impulse.size());
    converter.convert(realBuffer, complexBuffer);
    fft.execute(complexBuffer);

    std::vector<cufftComplex> output(complexBuffer.complexSampleCount());
    complexBuffer.download(output.data(), output.size());
    for (std::size_t m = 0; m < n; m++) {
        checkClose(output[m].x, 1.0, 1e-4, "reuse1.re", m, __LINE__);
        checkClose(output[m].y, 0.0, 1e-4, "reuse1.im", m, __LINE__);
    }

    // Run 2: constant -> DC = N, rest zero. Same plan, same buffers.
    const std::vector<float> constant(n, 1.0f);
    realBuffer.upload(constant.data(), constant.size());
    converter.convert(realBuffer, complexBuffer);
    fft.execute(complexBuffer);

    complexBuffer.download(output.data(), output.size());
    checkClose(output[0].x, static_cast<double>(n), 1e-3, "reuse2.re", 0, __LINE__);
    for (std::size_t m = 1; m < n; m++) {
        checkClose(output[m].x, 0.0, 1e-3, "reuse2.re", m, __LINE__);
        checkClose(output[m].y, 0.0, 1e-3, "reuse2.im", m, __LINE__);
    }

    // Run 3: impulse again -> the plan still behaves identically.
    realBuffer.upload(impulse.data(), impulse.size());
    converter.convert(realBuffer, complexBuffer);
    fft.execute(complexBuffer);
    complexBuffer.download(output.data(), output.size());
    for (std::size_t m = 0; m < n; m++) {
        checkClose(output[m].x, 1.0, 1e-4, "reuse3.re", m, __LINE__);
    }
}

void testBufferValidation() {
    const oct::FrameDimensions dims{8, 2};
    oct::CudaBatchedComplexFft fft(dims);

    oct::DeviceComplexFrameBuffer wrongSpectral({4, 2});
    oct::DeviceComplexFrameBuffer wrongALines({8, 3});
    CHECK_THROWS(fft.execute(wrongSpectral), "buffer dimensions do not match the FFT plan");
    CHECK_THROWS(fft.execute(wrongALines), "buffer dimensions do not match the FFT plan");

    // A matching buffer works.
    oct::DeviceComplexFrameBuffer good(dims);
    fft.execute(good);
}

// --- Complete pipeline --------------------------------------------------

void testFullPipeline() {
    // raw frame
    //   -> background subtraction into packed real buffer A
    //   -> k-linearization from A into packed real buffer B
    //   -> spectral windowing in place on B
    //   -> real-to-complex conversion into full-length complex buffer C
    //   -> batched in-place forward C2C FFT on C
    constexpr std::size_t n = 8;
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

    oct::CudaMeanSpectrumSubtractor subtractor(dims);
    oct::CudaKLinearizer linearizer(dims, map);
    oct::CudaSpectralWindower windower(dims, window);
    oct::CudaRealToComplexConverter converter(dims, oct::DispersionCoefficients::none());
    oct::CudaBatchedComplexFft fft(dims);

    oct_test::CudaRawTestFrame rawFrame(frame);
    subtractor.subtract(rawFrame.view(), bufferA);
    linearizer.linearize(bufferA, bufferB);
    windower.apply(bufferB);
    converter.convert(bufferB, bufferC);
    fft.execute(bufferC);

    std::vector<cufftComplex> output(bufferC.complexSampleCount());
    bufferC.download(output.data(), output.size());

    // CPU reference: the same four real stages, then a plain DFT per A-line.
    const std::vector<float> meanSpectrum = referenceMeanSpectrum(frame);
    for (std::size_t aLine = 0; aLine < aLines; aLine++) {
        std::vector<float> subtracted(n, 0.0f);
        for (std::size_t k = 0; k < n; k++) {
            subtracted[k] = static_cast<float>(frame.sample(aLine, k)) - meanSpectrum[k];
        }

        std::vector<float> linearized(n, 0.0f);
        for (std::size_t k = 0; k < n; k++) {
            const std::size_t left = map.leftIndex(k);
            const float weight = map.weight(k);
            linearized[k] = subtracted[left] * (1.0f - weight) + subtracted[left + 1] * weight;
        }

        std::vector<double> windowedReal(n, 0.0);
        const std::vector<double> windowedImag(n, 0.0);
        for (std::size_t k = 0; k < n; k++) {
            windowedReal[k] = static_cast<double>(linearized[k] * window.value(k));
        }

        std::vector<double> expectedReal;
        std::vector<double> expectedImag;
        referenceDft(windowedReal, windowedImag, expectedReal, expectedImag);

        // Values reach the low thousands here, so an absolute tolerance of
        // 1e-2 comfortably covers single-precision FFT error.
        for (std::size_t m = 0; m < n; m++) {
            const std::size_t i = aLine * n + m;
            checkClose(output[i].x, expectedReal[m], 1e-2, "pipeline.re", i, __LINE__);
            checkClose(output[i].y, expectedImag[m], 1e-2, "pipeline.im", i, __LINE__);
        }
    }
}

} // namespace

int main() {
    testInvalidDimensions();

    if (!cudaDeviceUsable()) {
        std::printf("note: no usable CUDA device, GPU tests skipped "
                    "(dimension validation tests ran)\n");
        if (g_failures != 0) {
            std::printf("%d check(s) failed\n", g_failures);
            return 1;
        }
        std::printf("all batched FFT checks passed\n");
        return 0;
    }

    testImpulse();
    testConstant();
    testCosine();
    testMultipleALinesIndependent();
    testPlanReuse();
    testBufferValidation();
    testFullPipeline();

    if (g_failures != 0) {
        std::printf("%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("all batched FFT checks passed\n");
    return 0;
}
