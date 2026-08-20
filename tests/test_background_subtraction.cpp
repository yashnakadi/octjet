#include "oct/background_subtraction.hpp"
#include "oct/device_frame_buffer.hpp"
#include "oct/raw_frame.hpp"

#include "cuda_raw_test_frame.hpp"

#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

// CudaBackgroundSubtractor and DeviceFrameBuffer directly own their
// preallocated CUDA device buffers and are intentionally non-copyable and
// non-movable.
static_assert(!std::is_copy_constructible_v<oct::CudaBackgroundSubtractor>,
              "CudaBackgroundSubtractor must not be copy-constructible");
static_assert(!std::is_copy_assignable_v<oct::CudaBackgroundSubtractor>,
              "CudaBackgroundSubtractor must not be copy-assignable");
static_assert(!std::is_move_constructible_v<oct::CudaBackgroundSubtractor>,
              "CudaBackgroundSubtractor must not be move-constructible");
static_assert(!std::is_move_assignable_v<oct::CudaBackgroundSubtractor>,
              "CudaBackgroundSubtractor must not be move-assignable");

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

// Runs one CUDA subtraction into a device buffer, downloads the result, and
// compares against fixed expected values.
void checkCudaSubtraction(oct::FrameDimensions dims,
                          const std::vector<std::uint16_t>& raw,
                          const std::vector<float>& backgroundValues,
                          const std::vector<float>& expected,
                          int line) {
    const oct::RawFrame frame(dims, raw);
    const oct::BackgroundSpectrum background(backgroundValues);
    oct::DeviceFrameBuffer deviceOutput(dims);
    std::vector<float> output(frame.sampleCount(),
                              std::numeric_limits<float>::quiet_NaN());

    oct_test::CudaRawTestFrame rawFrame(frame);

    oct::CudaBackgroundSubtractor subtractor(dims, background);
    subtractor.subtract(rawFrame.view(), deviceOutput);
    deviceOutput.download(output.data(), output.size());

    for (std::size_t i = 0; i < expected.size(); ++i) {
        if (output[i] != expected[i]) {
            std::printf("FAIL %s:%d: output[%zu] = %f, expected %f\n",
                        __FILE__, line, i, static_cast<double>(output[i]),
                        static_cast<double>(expected[i]));
            ++g_failures;
        }
    }
}

// --- Validation tests: run on every build, no device needed. ---

void testBackgroundSpectrumValidation() {
    CHECK_THROWS(oct::BackgroundSpectrum(std::vector<float>{}), "empty");
    CHECK_THROWS(oct::BackgroundSpectrum(std::vector<float>{
                     1.0f, std::numeric_limits<float>::quiet_NaN()}),
                 "non-finite");
    CHECK_THROWS(oct::BackgroundSpectrum(std::vector<float>{
                     std::numeric_limits<float>::infinity()}),
                 "non-finite");

    const oct::BackgroundSpectrum background(std::vector<float>{1.0f, 2.0f});
    CHECK(background.size() == 2);
    CHECK(background.value(1) == 2.0f);
    CHECK_THROWS(background.value(2), "out of range");
}

// CudaRawFrameView is the promise that a pointer may be read by a kernel;
// it must reject a null pointer and unusable dimensions.
void testCudaRawFrameViewValidation() {
    const std::uint16_t samples[8] = {0, 1, 2, 3, 4, 5, 6, 7};

    // Null data is rejected.
    CHECK_THROWS(oct::CudaRawFrameView(nullptr, {4, 2}), "must not be null");

    // Unusable dimensions are rejected.
    CHECK_THROWS(oct::CudaRawFrameView(samples, {0, 2}), "non-zero");
    CHECK_THROWS(oct::CudaRawFrameView(samples, {4, 0}), "non-zero");

    // A valid view reports what it was given.
    const oct::CudaRawFrameView view(samples, {4, 2});
    CHECK(view.data() == samples);
    CHECK(view.dimensions().spectralSamples == 4);
    CHECK(view.dimensions().aLines == 2);
    CHECK(view.sampleCount() == 8);
}

void testSubtractionValidation() {
    const oct::BackgroundSpectrum background(std::vector<float>{1.0f, 2.0f});

    // Zero or invalid dimensions.
    CHECK_THROWS(oct::validateBackgroundSubtraction({0, 2}, background), "non-zero");
    // Background size mismatch.
    CHECK_THROWS(oct::validateBackgroundSubtraction({3, 2}, background),
                 "does not match spectral samples");

    // Invalid dimensions and a mismatched background are both rejected at
    // construction, because the background is uploaded there.
    const oct::BackgroundSpectrum oneSample(std::vector<float>{1.0f});
    CHECK_THROWS(oct::CudaBackgroundSubtractor({0, 1}, oneSample), "non-zero");
    CHECK_THROWS(oct::CudaBackgroundSubtractor({4, 2}, background),
                 "does not match spectral samples");
    CHECK_THROWS(oct::DeviceFrameBuffer({0, 1}), "non-zero");
}

// --- CUDA behavior tests (require the Jetson/CUDA environment). ---

void testCudaCorrectSubtraction() {
    checkCudaSubtraction({4, 1},
                         {100, 200, 300, 400},
                         {10.5f, 20.0f, 30.0f, 400.0f},
                         {89.5f, 180.0f, 270.0f, 0.0f},
                         __LINE__);
}

void testCudaSharedBackgroundAcrossALines() {
    // Three A-lines, layout raw[aLine * spectralSamples + k]; every A-line
    // is corrected by the same background[k].
    checkCudaSubtraction({3, 3},
                         {10, 20, 30,
                          40, 50, 60,
                          70, 80, 90},
                         {1.0f, 2.0f, 4.0f},
                         {9.0f, 18.0f, 26.0f,
                          39.0f, 48.0f, 56.0f,
                          69.0f, 78.0f, 86.0f},
                         __LINE__);
}

void testCudaNegativeOutput() {
    checkCudaSubtraction({2, 1},
                         {0, 3},
                         {5.5f, 100.0f},
                         {-5.5f, -97.0f},
                         __LINE__);
}

void testCudaErrorPaths() {
    const oct::FrameDimensions dims{4, 2};
    const oct::BackgroundSpectrum background(std::vector<float>(4, 0.0f));
    oct::CudaBackgroundSubtractor subtractor(dims, background);
    const oct::RawFrame frame(dims, std::vector<std::uint16_t>(8, 1));
    oct::DeviceFrameBuffer deviceOutput(dims);

    oct_test::CudaRawTestFrame rawFrame(frame);

    // Frame dimensions not matching the preallocated device buffers.
    const oct::RawFrame otherFrame({4, 3}, std::vector<std::uint16_t>(12, 0));
    oct_test::CudaRawTestFrame otherRaw(otherFrame);
    CHECK_THROWS(subtractor.subtract(otherRaw.view(), deviceOutput),
                 "do not match preallocated");

    // Output device buffer dimensions not matching the subtractor.
    oct::DeviceFrameBuffer wrongOutput({4, 3});
    CHECK_THROWS(subtractor.subtract(rawFrame.view(), wrongOutput),
                 "output device buffer dimensions do not match");

    // A matching output buffer still works after the rejected calls above.
    subtractor.subtract(rawFrame.view(), deviceOutput);
}

} // namespace

int main() {
    testBackgroundSpectrumValidation();
    testCudaRawFrameViewValidation();
    testSubtractionValidation();
    testCudaCorrectSubtraction();
    testCudaSharedBackgroundAcrossALines();
    testCudaNegativeOutput();
    testCudaErrorPaths();

    if (g_failures != 0) {
        std::printf("%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("all background subtraction checks passed\n");
    return 0;
}
