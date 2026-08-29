#include "oct/background_subtraction.hpp"
#include "oct/device_frame_buffer.hpp"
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

// CudaSpectralWindower and DeviceFrameBuffer directly own their preallocated
// CUDA device buffers and are intentionally non-copyable and non-movable.
static_assert(!std::is_copy_constructible_v<oct::CudaSpectralWindower>,
              "CudaSpectralWindower must not be copy-constructible");
static_assert(!std::is_copy_assignable_v<oct::CudaSpectralWindower>,
              "CudaSpectralWindower must not be copy-assignable");
static_assert(!std::is_move_constructible_v<oct::CudaSpectralWindower>,
              "CudaSpectralWindower must not be move-constructible");
static_assert(!std::is_move_assignable_v<oct::CudaSpectralWindower>,
              "CudaSpectralWindower must not be move-assignable");

static_assert(!std::is_copy_constructible_v<oct::DeviceFrameBuffer>,
              "DeviceFrameBuffer must not be copy-constructible");
static_assert(!std::is_copy_assignable_v<oct::DeviceFrameBuffer>,
              "DeviceFrameBuffer must not be copy-assignable");
static_assert(!std::is_move_constructible_v<oct::DeviceFrameBuffer>,
              "DeviceFrameBuffer must not be move-constructible");
static_assert(!std::is_move_assignable_v<oct::DeviceFrameBuffer>,
              "DeviceFrameBuffer must not be move-assignable");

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

// Expects fn() to throw a std::exception whose message contains `needle`.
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

bool nearlyEqual(float a, float b, float tolerance) {
    return std::fabs(a - b) <= tolerance;
}

// --- Host-side tests: run on every build, no device needed. ---

void testHannCoefficients() {
    const float tolerance = 1.0e-6f;

    // N = 4: expected 0.5 * (1 - cos(2*pi*k/3)) = {0, 0.75, 0.75, 0}.
    const oct::SpectralWindow hann4 = oct::SpectralWindow::hann(4);
    CHECK(hann4.size() == 4);
    CHECK(nearlyEqual(hann4.value(0), 0.0f, tolerance));
    CHECK(nearlyEqual(hann4.value(1), 0.75f, tolerance));
    CHECK(nearlyEqual(hann4.value(2), 0.75f, tolerance));
    CHECK(nearlyEqual(hann4.value(3), 0.0f, tolerance));

    // N = 5: expected {0, 0.5, 1.0, 0.5, 0}.
    const oct::SpectralWindow hann5 = oct::SpectralWindow::hann(5);
    CHECK(nearlyEqual(hann5.value(0), 0.0f, tolerance));
    CHECK(nearlyEqual(hann5.value(1), 0.5f, tolerance));
    CHECK(nearlyEqual(hann5.value(2), 1.0f, tolerance));
    CHECK(nearlyEqual(hann5.value(3), 0.5f, tolerance));
    CHECK(nearlyEqual(hann5.value(4), 0.0f, tolerance));

    // Smallest allowed size N = 2: both edge samples.
    const oct::SpectralWindow hann2 = oct::SpectralWindow::hann(2);
    CHECK(nearlyEqual(hann2.value(0), 0.0f, tolerance));
    CHECK(nearlyEqual(hann2.value(1), 0.0f, tolerance));
}

void testHannZeroEdges() {
    const float tolerance = 1.0e-6f;
    const std::size_t sizes[] = {2, 3, 16, 2048};
    for (const std::size_t n : sizes) {
        const oct::SpectralWindow window = oct::SpectralWindow::hann(n);
        CHECK(nearlyEqual(window.value(0), 0.0f, tolerance));
        CHECK(nearlyEqual(window.value(n - 1), 0.0f, tolerance));
    }
}

void testWindowValidation() {
    // Hann requires at least 2 spectral samples.
    CHECK_THROWS(oct::SpectralWindow::hann(0), "at least 2");
    CHECK_THROWS(oct::SpectralWindow::hann(1), "at least 2");

    CHECK_THROWS(oct::SpectralWindow(std::vector<float>{}), "empty");
    CHECK_THROWS(oct::SpectralWindow(std::vector<float>{
                     1.0f, std::numeric_limits<float>::quiet_NaN()}),
                 "non-finite");
    CHECK_THROWS(oct::SpectralWindow(std::vector<float>{
                     std::numeric_limits<float>::infinity()}),
                 "non-finite");

    const oct::SpectralWindow window(std::vector<float>{0.5f, 1.0f});
    CHECK(window.size() == 2);
    CHECK(window.value(1) == 1.0f);
    CHECK_THROWS(window.value(2), "out of range");

    // Zero or invalid dimensions, and window/dimension mismatch.
    CHECK_THROWS(oct::validateSpectralWindowing({0, 2}, window), "non-zero");
    CHECK_THROWS(oct::validateSpectralWindowing({3, 2}, window),
                 "does not match spectral samples");

    // Invalid dimensions and a mismatched window are both rejected at
    // construction, because the window is uploaded there.
    const oct::SpectralWindow oneSample(std::vector<float>{1.0f});
    CHECK_THROWS(oct::CudaSpectralWindower({0, 1}, oneSample), "non-zero");
    CHECK_THROWS(oct::CudaSpectralWindower({4, 2}, window),
                 "does not match spectral samples");
}

// --- CUDA behavior tests (require the Jetson/CUDA environment). ---

void testDeviceBufferTransfers() {
    const oct::FrameDimensions dims{4, 2};
    oct::DeviceFrameBuffer buffer(dims);
    CHECK(buffer.sampleCount() == 8);
    CHECK(buffer.dimensions().spectralSamples == 4);

    const std::vector<float> input = {1.0f, -2.0f, 3.5f, 0.0f,
                                      -4.0f, 5.0f, -6.5f, 7.0f};
    std::vector<float> output(input.size(), 0.0f);
    buffer.upload(input.data(), input.size());
    buffer.download(output.data(), output.size());
    for (std::size_t i = 0; i < input.size(); ++i) {
        CHECK(output[i] == input[i]);
    }

    // Null and incorrectly sized host buffers.
    CHECK_THROWS(buffer.upload(nullptr, input.size()), "null");
    CHECK_THROWS(buffer.upload(input.data(), input.size() - 1),
                 "does not match frame");
    CHECK_THROWS(buffer.download(nullptr, output.size()), "null");
    CHECK_THROWS(buffer.download(output.data(), output.size() + 1),
                 "does not match frame");
}

void testCudaCorrectWindowing() {
    // Two A-lines with positive and negative values; the same window must be
    // applied to every A-line: data[aLine * spectralSamples + k] *= window[k].
    const oct::FrameDimensions dims{4, 2};
    const std::vector<float> input = {0.0f, 100.0f, 200.0f, 5.0f,
                                      -10.0f, -40.0f, 80.0f, -20.0f};
    const oct::SpectralWindow window = oct::SpectralWindow::hann(4);

    oct::DeviceFrameBuffer buffer(dims);
    buffer.upload(input.data(), input.size());

    oct::CudaSpectralWindower windower(dims, window);
    windower.apply(buffer);

    std::vector<float> output(input.size(),
                              std::numeric_limits<float>::quiet_NaN());
    buffer.download(output.data(), output.size());

    // Expected values computed on the host with the same single-precision
    // multiply, so the comparison is exact.
    for (std::size_t aLine = 0; aLine < dims.aLines; ++aLine) {
        for (std::size_t k = 0; k < dims.spectralSamples; ++k) {
            const std::size_t i = aLine * dims.spectralSamples + k;
            const float expected = input[i] * window.value(k);
            if (output[i] != expected) {
                std::printf("FAIL %s:%d: output[%zu] = %f, expected %f\n",
                            __FILE__, __LINE__, i, static_cast<double>(output[i]),
                            static_cast<double>(expected));
                ++g_failures;
            }
        }
    }

    // Edge spectral samples (k = 0 and k = N-1) must be zeroed by Hann,
    // including the negative input at k = 0 of the second A-line.
    CHECK(output[0] == 0.0f);
    CHECK(output[3] == 0.0f);
    CHECK(output[4] == 0.0f);
    CHECK(output[7] == 0.0f);
    // Interior negative value stays negative after windowing.
    CHECK(output[5] < 0.0f);
}

void testCudaPipelineSubtractThenWindow() {
    // Background subtraction writes to the device buffer and windowing runs
    // in place on it, with no host copy in between.
    const oct::FrameDimensions dims{4, 2};
    const oct::RawFrame frame(dims, {10, 100, 200, 40,
                                     0, 60, 80, 20});
    const oct::SpectralWindow window = oct::SpectralWindow::hann(4);

    oct::DeviceFrameBuffer buffer(dims);
    oct::CudaMeanSpectrumSubtractor subtractor(dims);
    oct::CudaSpectralWindower windower(dims, window);

    oct_test::CudaRawTestFrame rawFrame(frame);
    subtractor.subtract(rawFrame.view(), buffer);
    windower.apply(buffer);

    std::vector<float> output(buffer.sampleCount(),
                              std::numeric_limits<float>::quiet_NaN());
    buffer.download(output.data(), output.size());

    // Host mimic of both stages with identical single-precision operations.
    const std::vector<float> meanSpectrum = referenceMeanSpectrum(frame);
    for (std::size_t aLine = 0; aLine < dims.aLines; ++aLine) {
        for (std::size_t k = 0; k < dims.spectralSamples; ++k) {
            const std::size_t i = aLine * dims.spectralSamples + k;
            const float subtracted =
                static_cast<float>(frame.sample(aLine, k)) - meanSpectrum[k];
            const float expected = subtracted * window.value(k);
            if (output[i] != expected) {
                std::printf("FAIL %s:%d: output[%zu] = %f, expected %f\n",
                            __FILE__, __LINE__, i, static_cast<double>(output[i]),
                            static_cast<double>(expected));
                ++g_failures;
            }
        }
    }
}

void testCudaErrorPaths() {
    const oct::FrameDimensions dims{4, 2};
    const oct::SpectralWindow window = oct::SpectralWindow::hann(4);
    oct::CudaSpectralWindower windower(dims, window);
    oct::DeviceFrameBuffer buffer(dims);

    // A window that does not match the frame is rejected at construction.
    const oct::SpectralWindow shortWindow(std::vector<float>{1.0f, 1.0f, 1.0f});
    CHECK_THROWS(oct::CudaSpectralWindower(dims, shortWindow),
                 "does not match spectral samples");

    // Buffer dimensions not matching the preallocated CUDA buffers.
    oct::DeviceFrameBuffer wrongBuffer({4, 3});
    CHECK_THROWS(windower.apply(wrongBuffer), "do not match preallocated");

    // The windower still works after the rejected calls above.
    const std::vector<float> input(buffer.sampleCount(), 1.0f);
    buffer.upload(input.data(), input.size());
    windower.apply(buffer);
}

} // namespace

int main() {
    testHannCoefficients();
    testHannZeroEdges();
    testWindowValidation();
    testDeviceBufferTransfers();
    testCudaCorrectWindowing();
    testCudaPipelineSubtractThenWindow();
    testCudaErrorPaths();

    if (g_failures != 0) {
        std::printf("%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("all spectral window checks passed\n");
    return 0;
}
