#include "oct/background_subtraction.hpp"
#include "oct/raw_frame.hpp"

#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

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

// Runs one CUDA subtraction and compares against fixed expected values.
void checkCudaSubtraction(oct::FrameDimensions dims,
                          const std::vector<std::uint16_t>& raw,
                          const std::vector<float>& backgroundValues,
                          const std::vector<float>& expected,
                          int line) {
    const oct::RawFrame frame(dims, raw);
    const oct::BackgroundSpectrum background(backgroundValues);
    std::vector<float> output(frame.sampleCount(),
                              std::numeric_limits<float>::quiet_NaN());

    oct::CudaBackgroundSubtractor subtractor(dims);
    subtractor.subtract(frame.view(), background, output.data(), output.size());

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

void testSubtractionValidation() {
    const oct::BackgroundSpectrum background(std::vector<float>{1.0f, 2.0f});
    float dummy = 0.0f;

    // Zero or invalid dimensions.
    CHECK_THROWS(oct::validateBackgroundSubtraction({0, 2}, background, &dummy, 0),
                 "non-zero");
    // Background size mismatch.
    CHECK_THROWS(oct::validateBackgroundSubtraction({3, 2}, background, &dummy, 6),
                 "does not match spectral samples");
    // Null and incorrectly sized output buffers.
    const oct::FrameDimensions dims{2, 2};
    CHECK_THROWS(oct::validateBackgroundSubtraction(dims, background, nullptr, 4),
                 "null");
    CHECK_THROWS(oct::validateBackgroundSubtraction(dims, background, &dummy, 3),
                 "does not match frame");

    // Invalid dimensions are rejected at construction on every build.
    CHECK_THROWS(oct::CudaBackgroundSubtractor({0, 1}), "non-zero");
}

// --- CUDA behavior tests. ---

void testCudaUnavailable() {
    if (oct::cudaProcessingAvailable()) {
        return; // availability is exercised by the device tests below
    }
    // No silent CPU fallback: construction must fail clearly.
    CHECK_THROWS(oct::CudaBackgroundSubtractor({4, 2}), "unavailable");
}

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
    oct::CudaBackgroundSubtractor subtractor({4, 2});
    const oct::RawFrame frame({4, 2}, std::vector<std::uint16_t>(8, 1));
    std::vector<float> output(frame.sampleCount(), 0.0f);

    // Background size mismatch through the real subtract path.
    const oct::BackgroundSpectrum shortBackground(std::vector<float>{1.0f, 2.0f, 3.0f});
    CHECK_THROWS(subtractor.subtract(frame.view(), shortBackground,
                                     output.data(), output.size()),
                 "does not match spectral samples");

    const oct::BackgroundSpectrum background(std::vector<float>(4, 0.0f));
    // Null and incorrectly sized output buffers.
    CHECK_THROWS(subtractor.subtract(frame.view(), background, nullptr, output.size()),
                 "null");
    CHECK_THROWS(subtractor.subtract(frame.view(), background, output.data(),
                                     output.size() - 1),
                 "does not match frame");

    // Frame dimensions not matching the preallocated device buffers.
    const oct::RawFrame otherFrame({4, 3}, std::vector<std::uint16_t>(12, 0));
    std::vector<float> otherOutput(otherFrame.sampleCount(), 0.0f);
    CHECK_THROWS(subtractor.subtract(otherFrame.view(), background,
                                     otherOutput.data(), otherOutput.size()),
                 "do not match preallocated");
}

} // namespace

int main() {
    testBackgroundSpectrumValidation();
    testSubtractionValidation();
    testCudaUnavailable();

    if (oct::cudaProcessingAvailable()) {
        testCudaCorrectSubtraction();
        testCudaSharedBackgroundAcrossALines();
        testCudaNegativeOutput();
        testCudaErrorPaths();
        std::printf("CUDA device tests ran\n");
    } else {
        std::printf("note: CUDA unavailable, device tests skipped "
                    "(validation and unavailable-behavior tests ran)\n");
    }

    if (g_failures != 0) {
        std::printf("%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("all background subtraction checks passed\n");
    return 0;
}
