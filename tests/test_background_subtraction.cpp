// Live background / DC removal: each B-scan's own mean spectrum is computed
// and subtracted from that same B-scan.
//
// The pure-math parts run anywhere; the CUDA comparisons need a device and
// skip cleanly without one.
#include "oct/background_subtraction.hpp"
#include "oct/device_frame_buffer.hpp"
#include "oct/processing_error.hpp"
#include "oct/raw_frame.hpp"

#include "cuda_raw_test_frame.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

// CudaMeanSpectrumSubtractor and DeviceFrameBuffer directly own their
// preallocated CUDA device buffers and are intentionally non-copyable and
// non-movable.
static_assert(!std::is_copy_constructible_v<oct::CudaMeanSpectrumSubtractor>,
              "CudaMeanSpectrumSubtractor must not be copy-constructible");
static_assert(!std::is_copy_assignable_v<oct::CudaMeanSpectrumSubtractor>,
              "CudaMeanSpectrumSubtractor must not be copy-assignable");
static_assert(!std::is_move_constructible_v<oct::CudaMeanSpectrumSubtractor>,
              "CudaMeanSpectrumSubtractor must not be move-constructible");
static_assert(!std::is_move_assignable_v<oct::CudaMeanSpectrumSubtractor>,
              "CudaMeanSpectrumSubtractor must not be move-assignable");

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

bool cudaDeviceUsable() {
    try {
        const oct::DeviceFrameBuffer probe({4, 1});
        (void)probe.sampleCount();
        return true;
    } catch (const oct::ProcessingError&) {
        return false;
    }
}

// --- CPU reference ------------------------------------------------------

// mean[k] = (1/A) * sum over a of raw[a * N + k]
std::vector<float> referenceMeanSpectrum(const std::vector<std::uint16_t>& raw,
                                         std::size_t spectralSamples, std::size_t aLines) {
    std::vector<float> mean(spectralSamples, 0.0f);
    for (std::size_t k = 0; k < spectralSamples; k++) {
        double sum = 0.0;
        for (std::size_t aLine = 0; aLine < aLines; aLine++) {
            sum += static_cast<double>(raw[aLine * spectralSamples + k]);
        }
        mean[k] = static_cast<float>(sum / static_cast<double>(aLines));
    }
    return mean;
}

// output[a * N + k] = raw[a * N + k] - mean[k]
std::vector<float> referenceSubtract(const std::vector<std::uint16_t>& raw,
                                     std::size_t spectralSamples, std::size_t aLines) {
    const std::vector<float> mean = referenceMeanSpectrum(raw, spectralSamples, aLines);
    std::vector<float> output(raw.size(), 0.0f);
    for (std::size_t aLine = 0; aLine < aLines; aLine++) {
        for (std::size_t k = 0; k < spectralSamples; k++) {
            const std::size_t i = aLine * spectralSamples + k;
            output[i] = static_cast<float>(raw[i]) - mean[k];
        }
    }
    return output;
}

// --- Pure-math tests: no device needed ----------------------------------

void testReferenceMeanIsCorrect() {
    // 4 spectral samples, 2 A-lines.
    const std::vector<std::uint16_t> raw = {10, 20, 30, 40,
                                            30, 60, 50, 100};
    const std::vector<float> mean = referenceMeanSpectrum(raw, 4, 2);

    CHECK(mean.size() == 4);
    CHECK(mean[0] == 20.0f);  // (10 + 30) / 2
    CHECK(mean[1] == 40.0f);  // (20 + 60) / 2
    CHECK(mean[2] == 40.0f);  // (30 + 50) / 2
    CHECK(mean[3] == 70.0f);  // (40 + 100) / 2
}

void testReferenceSubtractionAndZeroColumnMean() {
    const std::vector<std::uint16_t> raw = {10, 20, 30, 40,
                                            30, 60, 50, 100};
    const std::vector<float> out = referenceSubtract(raw, 4, 2);

    // A-line 0 sits below the mean, A-line 1 above, by the same amount.
    CHECK(out[0] == -10.0f);
    CHECK(out[1] == -20.0f);
    CHECK(out[2] == -10.0f);
    CHECK(out[3] == -30.0f);
    CHECK(out[4] == 10.0f);
    CHECK(out[5] == 20.0f);
    CHECK(out[6] == 10.0f);
    CHECK(out[7] == 30.0f);

    // Every spectral column must average to (approximately) zero afterwards.
    for (std::size_t k = 0; k < 4; k++) {
        double sum = 0.0;
        for (std::size_t aLine = 0; aLine < 2; aLine++) {
            sum += static_cast<double>(out[aLine * 4 + k]);
        }
        checkClose(sum / 2.0, 0.0, 1e-5, "columnMean", k, __LINE__);
    }
}

void testReferenceSingleALine() {
    // With one A-line the mean IS that A-line, so everything cancels to zero.
    const std::vector<std::uint16_t> raw = {7, 9, 11, 13};
    const std::vector<float> mean = referenceMeanSpectrum(raw, 4, 1);
    const std::vector<float> out = referenceSubtract(raw, 4, 1);

    for (std::size_t k = 0; k < 4; k++) {
        CHECK(mean[k] == static_cast<float>(raw[k]));
        CHECK(out[k] == 0.0f);
    }
}

void testInvalidDimensions() {
    CHECK_THROWS(oct::CudaMeanSpectrumSubtractor({0, 4}), "non-zero");
    CHECK_THROWS(oct::CudaMeanSpectrumSubtractor({4, 0}), "non-zero");
}

// --- CUDA vs CPU --------------------------------------------------------

// Runs the CUDA stage on `raw` and returns the downloaded floats.
std::vector<float> runCuda(oct::FrameDimensions dims, const std::vector<std::uint16_t>& raw,
                           std::vector<float>* meanOut = nullptr) {
    oct_test::CudaRawTestFrame frame(dims, raw);
    oct::DeviceFrameBuffer output(dims);

    oct::CudaMeanSpectrumSubtractor subtractor(dims);
    subtractor.subtract(frame.view(), output);

    if (meanOut != nullptr) {
        meanOut->assign(dims.spectralSamples, 0.0f);
        subtractor.downloadMeanSpectrum(meanOut->data(), meanOut->size());
    }

    std::vector<float> result(output.sampleCount(), std::numeric_limits<float>::quiet_NaN());
    output.download(result.data(), result.size());
    return result;
}

void testCudaMatchesReferenceSmall() {
    const oct::FrameDimensions dims{4, 2};
    const std::vector<std::uint16_t> raw = {10, 20, 30, 40,
                                            30, 60, 50, 100};

    std::vector<float> mean;
    const std::vector<float> cuda = runCuda(dims, raw, &mean);
    const std::vector<float> expected = referenceSubtract(raw, 4, 2);
    const std::vector<float> expectedMean = referenceMeanSpectrum(raw, 4, 2);

    for (std::size_t k = 0; k < 4; k++) {
        checkClose(mean[k], expectedMean[k], 1e-3, "mean", k, __LINE__);
    }
    for (std::size_t i = 0; i < expected.size(); i++) {
        checkClose(cuda[i], expected[i], 1e-3, "subtracted", i, __LINE__);
    }
}

void testCudaMultipleALines() {
    // Several A-lines with clearly different content.
    constexpr std::size_t spectralSamples = 8;
    constexpr std::size_t aLines = 5;
    const oct::FrameDimensions dims{spectralSamples, aLines};

    std::vector<std::uint16_t> raw(spectralSamples * aLines, 0);
    for (std::size_t a = 0; a < aLines; a++) {
        for (std::size_t k = 0; k < spectralSamples; k++) {
            raw[a * spectralSamples + k] =
                static_cast<std::uint16_t>(100 + a * 37 + k * 11);
        }
    }

    const std::vector<float> cuda = runCuda(dims, raw);
    const std::vector<float> expected = referenceSubtract(raw, spectralSamples, aLines);
    for (std::size_t i = 0; i < expected.size(); i++) {
        checkClose(cuda[i], expected[i], 1e-3, "multi", i, __LINE__);
    }

    // Each spectral column must now average to zero.
    for (std::size_t k = 0; k < spectralSamples; k++) {
        double sum = 0.0;
        for (std::size_t a = 0; a < aLines; a++) {
            sum += static_cast<double>(cuda[a * spectralSamples + k]);
        }
        checkClose(sum / static_cast<double>(aLines), 0.0, 1e-3, "columnMean", k, __LINE__);
    }
}

void testCudaSingleALine() {
    const oct::FrameDimensions dims{4, 1};
    const std::vector<std::uint16_t> raw = {7, 9, 11, 13};
    const std::vector<float> cuda = runCuda(dims, raw);
    for (std::size_t i = 0; i < raw.size(); i++) {
        checkClose(cuda[i], 0.0, 1e-3, "single", i, __LINE__);
    }
}

// The reduction strides over A-lines, so counts that are not a multiple of
// the block size must still work.
void testCudaAwkwardALineCount() {
    constexpr std::size_t spectralSamples = 3;
    constexpr std::size_t aLines = 257; // deliberately not a power of two
    const oct::FrameDimensions dims{spectralSamples, aLines};

    std::vector<std::uint16_t> raw(spectralSamples * aLines, 0);
    for (std::size_t a = 0; a < aLines; a++) {
        for (std::size_t k = 0; k < spectralSamples; k++) {
            raw[a * spectralSamples + k] = static_cast<std::uint16_t>((a * 7 + k * 3) % 4096);
        }
    }

    const std::vector<float> cuda = runCuda(dims, raw);
    const std::vector<float> expected = referenceSubtract(raw, spectralSamples, aLines);
    for (std::size_t i = 0; i < expected.size(); i++) {
        checkClose(cuda[i], expected[i], 1e-2, "awkward", i, __LINE__);
    }
}

// The mean must come only from the frame handed in. Passing an active prefix
// of a taller frame must ignore the trailing (flyback) rows entirely.
void testCudaIgnoresFlybackTail() {
    constexpr std::size_t spectralSamples = 4;
    constexpr std::size_t activeLines = 3;
    constexpr std::size_t flybackLines = 2;
    const oct::FrameDimensions acquisitionDims{spectralSamples, activeLines + flybackLines};
    const oct::FrameDimensions processingDims{spectralSamples, activeLines};

    std::vector<std::uint16_t> raw(spectralSamples * (activeLines + flybackLines), 0);
    for (std::size_t a = 0; a < activeLines; a++) {
        for (std::size_t k = 0; k < spectralSamples; k++) {
            raw[a * spectralSamples + k] = static_cast<std::uint16_t>(100 + a * 10 + k);
        }
    }
    // Flyback rows carry values that would badly skew the mean if included.
    for (std::size_t a = activeLines; a < activeLines + flybackLines; a++) {
        for (std::size_t k = 0; k < spectralSamples; k++) {
            raw[a * spectralSamples + k] = 4000;
        }
    }

    oct_test::CudaRawTestFrame acquired(acquisitionDims, raw);
    const oct::CudaRawFrameView active =
        oct::activePrefixView(acquired.view(), processingDims);

    oct::DeviceFrameBuffer output(processingDims);
    oct::CudaMeanSpectrumSubtractor subtractor(processingDims);
    subtractor.subtract(active, output);

    std::vector<float> mean(spectralSamples, 0.0f);
    subtractor.downloadMeanSpectrum(mean.data(), mean.size());

    // Expected mean uses only the first activeLines rows.
    const std::vector<std::uint16_t> activeOnly(raw.begin(),
                                                raw.begin() + spectralSamples * activeLines);
    const std::vector<float> expectedMean =
        referenceMeanSpectrum(activeOnly, spectralSamples, activeLines);

    for (std::size_t k = 0; k < spectralSamples; k++) {
        checkClose(mean[k], expectedMean[k], 1e-3, "activeMean", k, __LINE__);
        // If the flyback rows had leaked in, the mean would be far higher.
        CHECK(mean[k] < 1000.0f);
    }
}

// --- Two-pass mean-spectrum geometry ------------------------------------
//
// The first pass tiles spectral positions across threads and splits A-lines
// into 128-line chunks, so these cover every way those two divisions can come
// out uneven. All compare against the same CPU reference.

// Also checks the mean itself, not just the subtracted frame, because the
// summation order changed.
void checkGeometry(std::size_t spectralSamples, std::size_t aLines, const char* what) {
    const oct::FrameDimensions dims{spectralSamples, aLines};

    std::vector<std::uint16_t> raw(spectralSamples * aLines, 0);
    for (std::size_t a = 0; a < aLines; a++) {
        for (std::size_t k = 0; k < spectralSamples; k++) {
            // Varies along both axes so a transposed or truncated read shows up.
            raw[a * spectralSamples + k] =
                static_cast<std::uint16_t>((a * 7 + k * 13 + 11) % 1024);
        }
    }

    oct_test::CudaRawTestFrame frame(dims, raw);
    oct::DeviceFrameBuffer output(dims);
    oct::CudaMeanSpectrumSubtractor subtractor(dims);
    subtractor.subtract(frame.view(), output);

    std::vector<float> mean(spectralSamples, 0.0f);
    subtractor.downloadMeanSpectrum(mean.data(), mean.size());
    const std::vector<float> expectedMean = referenceMeanSpectrum(raw, spectralSamples, aLines);
    for (std::size_t k = 0; k < spectralSamples; k++) {
        checkClose(mean[k], expectedMean[k], 1e-3, what, k, __LINE__);
    }

    std::vector<float> subtracted(raw.size(), 0.0f);
    output.download(subtracted.data(), subtracted.size());
    const std::vector<float> expected = referenceSubtract(raw, spectralSamples, aLines);
    for (std::size_t i = 0; i < expected.size(); i++) {
        checkClose(subtracted[i], expected[i], 1e-3, what, i, __LINE__);
    }
}

void testCudaSpectralNotDivisibleByBlock() {
    // 300 is not a multiple of the 256-thread block, so the last spectral
    // tile is partly out of range and must be guarded.
    checkGeometry(300, 64, "spectral300");
    checkGeometry(1, 8, "spectral1");
    checkGeometry(257, 8, "spectral257");
}

void testCudaChunkBoundaries() {
    // A-lines against the 128-line chunk size.
    checkGeometry(64, 1, "aLines1");        // far smaller than one chunk
    checkGeometry(64, 127, "aLines127");    // just under one chunk
    checkGeometry(64, 128, "aLines128");    // exactly one chunk
    checkGeometry(64, 129, "aLines129");    // one chunk plus a remainder of 1
    checkGeometry(64, 256, "aLines256");    // exactly two chunks
    checkGeometry(64, 300, "aLines300");    // multiple chunks, uneven last one
}

// The real geometry: 8 spectral tiles x 8 A-line chunks.
void testCudaProductionGeometry() {
    checkGeometry(2048, 1024, "production");
}

void testCudaDimensionMismatch() {
    const oct::FrameDimensions dims{4, 2};
    oct::CudaMeanSpectrumSubtractor subtractor(dims);

    oct_test::CudaRawTestFrame wrongFrame({4, 3}, std::vector<std::uint16_t>(12, 1));
    oct::DeviceFrameBuffer output(dims);
    CHECK_THROWS(subtractor.subtract(wrongFrame.view(), output), "do not match preallocated");

    oct_test::CudaRawTestFrame frame(dims, std::vector<std::uint16_t>(8, 1));
    oct::DeviceFrameBuffer wrongOutput({4, 3});
    CHECK_THROWS(subtractor.subtract(frame.view(), wrongOutput),
                 "output device buffer dimensions do not match");

    // Mean download validation.
    std::vector<float> mean(dims.spectralSamples, 0.0f);
    CHECK_THROWS(subtractor.downloadMeanSpectrum(nullptr, mean.size()), "must not be null");
    CHECK_THROWS(subtractor.downloadMeanSpectrum(mean.data(), mean.size() + 1),
                 "does not match");
}

} // namespace

int main() {
    testReferenceMeanIsCorrect();
    testReferenceSubtractionAndZeroColumnMean();
    testReferenceSingleALine();
    testInvalidDimensions();

    if (!cudaDeviceUsable()) {
        std::printf("note: no usable CUDA device, GPU tests skipped "
                    "(CPU reference and validation tests ran)\n");
        if (g_failures != 0) {
            std::printf("%d check(s) failed\n", g_failures);
            return 1;
        }
        std::printf("all mean-spectrum subtraction checks passed\n");
        return 0;
    }

    testCudaMatchesReferenceSmall();
    testCudaMultipleALines();
    testCudaSingleALine();
    testCudaAwkwardALineCount();
    testCudaIgnoresFlybackTail();
    testCudaSpectralNotDivisibleByBlock();
    testCudaChunkBoundaries();
    testCudaProductionGeometry();
    testCudaDimensionMismatch();

    if (g_failures != 0) {
        std::printf("%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("all mean-spectrum subtraction checks passed\n");
    return 0;
}
