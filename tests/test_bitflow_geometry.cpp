// Host-testable BitFlow geometry rules. Deliberately free of any BitFlow,
// CUDA, Jetson, or camera dependency so it runs anywhere.
#include "oct/bitflow_geometry.hpp"
#include "oct/processing_error.hpp"
#include "oct/raw_frame.hpp"

#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>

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

// The geometry BitFlow would report for a correct 8-tap / 10-bit / 1X8
// configuration.
oct::BitFlowGeometry goodGeometry(std::uint32_t aLines) {
    oct::BitFlowGeometry geometry;
    geometry.bitsPerPix = 10;
    geometry.hROIsize = 2048;
    geometry.vROIsize = aLines;
    geometry.stride = 4096; // 2048 pixels * one uint16_t each, no padding
    return geometry;
}

void testDimensionValidation() {
    // Zero A-lines.
    CHECK_THROWS(oct::validateBitFlowDimensions({2048, 0}), "non-zero");

    // spectralSamples is fixed at 2048 for this camera.
    CHECK_THROWS(oct::validateBitFlowDimensions({1024, 1024}), "only 2048 spectral samples");
    CHECK_THROWS(oct::validateBitFlowDimensions({4096, 1024}), "only 2048 spectral samples");
    CHECK_THROWS(oct::validateBitFlowDimensions({2047, 1024}), "only 2048 spectral samples");

    // Both supported A-line counts are accepted.
    oct::validateBitFlowDimensions({2048, 1024});
    oct::validateBitFlowDimensions({2048, 2048});
}

void testByteCountOverflow() {
    // aLines large enough that spectralSamples * aLines overflows.
    constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();
    CHECK_THROWS(oct::bitFlowFrameBytes({2048, kMax}), "overflow");
    CHECK_THROWS(oct::bitFlowFrameBytes({2048, kMax / 2048 + 1}), "overflow");
}

void testFrameBytes() {
    // 2048 x 1024 x 2 bytes.
    CHECK(oct::bitFlowFrameBytes({2048, 1024}) == 4194304u);
    // 2048 x 2048 x 2 bytes.
    CHECK(oct::bitFlowFrameBytes({2048, 2048}) == 8388608u);
}

void testGeometryAccepted() {
    // Both supported heights validate against matching reported geometry.
    oct::validateBitFlowGeometry({2048, 1024}, goodGeometry(1024));
    oct::validateBitFlowGeometry({2048, 2048}, goodGeometry(2048));

    // The configuration actually in use: 1024 active A-lines plus 150 flyback
    // lines acquired as one 1174-line frame.
    oct::validateBitFlowGeometry({2048, 1174}, goodGeometry(1174));
    CHECK(oct::bitFlowFrameBytes({2048, 1174}) == 2048u * 1174u * 2u);
}

void testTenBitConfiguration() {
    // The engine now expects the 8-tap / 10-bit camera configuration.
    CHECK(oct::kBitFlowBitsPerPixel == 10);
    CHECK(oct::kCameraRawPixelMax == 1023);

    // The raw maximum has to stay consistent with the declared bit depth, so
    // a future depth change cannot leave a stale range behind.
    CHECK(oct::kCameraRawPixelMax == (1u << oct::kBitFlowBitsPerPixel) - 1u);

    // Storage is unaffected by the depth change: still one uint16_t per pixel.
    CHECK(sizeof(std::uint16_t) == 2);
    CHECK(oct::kCameraRawPixelMax <= std::numeric_limits<std::uint16_t>::max());
    CHECK(oct::bitFlowFrameBytes({2048, 1174}) == 2048u * 1174u * sizeof(std::uint16_t));

    // The previous 12-bit configuration is no longer accepted.
    oct::BitFlowGeometry twelveBit = goodGeometry(1174);
    twelveBit.bitsPerPix = 12;
    CHECK_THROWS(oct::validateBitFlowGeometry({2048, 1174}, twelveBit), "unexpected bit depth");
}

void testPackedTenBitStrideRejected() {
    // A BFML delivering bit-packed 10-bit pixels reports 2048 * 10 / 8 = 2560
    // bytes per row. The engine has no unpacking stage, so this must fail
    // loudly and say why, never be reinterpreted as uint16 data.
    oct::BitFlowGeometry packed = goodGeometry(1174);
    packed.stride = 2560;

    CHECK_THROWS(oct::validateBitFlowGeometry({2048, 1174}, packed), "bit-packed");
    CHECK_THROWS(oct::validateBitFlowGeometry({2048, 1174}, packed), "does not unpack");

    // The accepted stride is still the uint16-expanded one.
    oct::validateBitFlowGeometry({2048, 1174}, goodGeometry(1174));
}

void testGeometryMismatches() {
    const oct::FrameDimensions dims{2048, 1024};

    // Wrong bit depth: 8-bit synthetic camera instead of the 10-bit OCT one.
    oct::BitFlowGeometry eightBit = goodGeometry(1024);
    eightBit.bitsPerPix = 8;
    CHECK_THROWS(oct::validateBitFlowGeometry(dims, eightBit), "unexpected bit depth");

    // Wrong line length.
    oct::BitFlowGeometry shortLine = goodGeometry(1024);
    shortLine.hROIsize = 1024;
    CHECK_THROWS(oct::validateBitFlowGeometry(dims, shortLine), "unexpected line length");

    // Reported frame height does not match --a-lines. This is the case that
    // happens when the board's camera configuration has a different <ysize>.
    oct::BitFlowGeometry tallFrame = goodGeometry(2048);
    CHECK_THROWS(oct::validateBitFlowGeometry(dims, tallFrame), "unexpected frame height");
    CHECK_THROWS(oct::validateBitFlowGeometry({2048, 2048}, goodGeometry(1024)),
                 "unexpected frame height");

    // Padded rows are rejected: this implementation requires packed lines.
    oct::BitFlowGeometry padded = goodGeometry(1024);
    padded.stride = 4160;
    CHECK_THROWS(oct::validateBitFlowGeometry(dims, padded), "unexpected row stride");

    // A stride that is too small is equally rejected.
    oct::BitFlowGeometry narrow = goodGeometry(1024);
    narrow.stride = 2048;
    CHECK_THROWS(oct::validateBitFlowGeometry(dims, narrow), "unexpected row stride");

    // Invalid dimensions are rejected before the geometry is even compared.
    CHECK_THROWS(oct::validateBitFlowGeometry({2048, 0}, goodGeometry(0)), "non-zero");
}

void testFrameIdContinuity() {
    // Consecutive frames.
    CHECK(oct::frameIdGap(100, 101) == 1);
    CHECK(oct::frameIdGap(0, 1) == 1);

    // Two frames missed: 102 and 103 never arrived.
    CHECK(oct::frameIdGap(101, 104) == 3);

    // Repeated frame id.
    CHECK(oct::frameIdGap(7, 7) == 0);

    // Wraparound of the 32-bit counter must still report a gap of 1.
    constexpr std::uint32_t kMaxId = std::numeric_limits<std::uint32_t>::max();
    CHECK(oct::frameIdGap(kMaxId, 0) == 1);
    CHECK(oct::frameIdGap(kMaxId - 1, kMaxId) == 1);

    // A gap that straddles the wrap is still counted correctly.
    CHECK(oct::frameIdGap(kMaxId, 2) == 3);
    CHECK(oct::frameIdGap(kMaxId - 2, 1) == 4);
}

} // namespace

int main() {
    testDimensionValidation();
    testByteCountOverflow();
    testFrameBytes();
    testGeometryAccepted();
    testTenBitConfiguration();
    testPackedTenBitStrideRejected();
    testGeometryMismatches();
    testFrameIdContinuity();

    if (g_failures != 0) {
        std::printf("%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("all BitFlow geometry checks passed\n");
    return 0;
}
