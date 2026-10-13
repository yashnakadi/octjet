// Host-testable BitFlow geometry rules. Deliberately free of any BitFlow,
// CUDA, Jetson, or camera dependency so it runs anywhere.
#include "oct/bitflow_geometry.hpp"
#include "oct/scan_waveform.hpp"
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

// --- Runtime-configurable acquisition frame height ----------------------
//
// The acquisition frame height is always
//   physical lines = lead-in + active A-lines + flyback lines
// and OctSession derives it once, through scanCycleSamples(). These check
// the geometry contract BitFlow must satisfy for each configuration; whether
// the board can actually be asked for it at runtime is a separate question,
// open at the time of writing.

// One acquisition FrameDimensions, built the way OctSession builds it.
oct::FrameDimensions acquisitionDims(std::size_t activeLines, std::size_t flybackLines,
    std::size_t leadInSamples = 0) {
    oct::GalvoScanParameters scan;
    scan.activeLines = activeLines;
    scan.leadInSamples = leadInSamples;
    scan.flybackSamples = flybackLines;
    // Narrower than the full tested envelope so a lead-in has room below xMin.
    scan.xMinVolts = -1.3;
    scan.xMaxVolts = 1.3;
    scan.yAmplitudeVolts = 1.0;
    return oct::FrameDimensions{2048, oct::scanCycleSamples(scan)};
}

// A, B and C. The requested frame height follows both GUI fields.
void testAcquisitionHeightFollowsConfiguration() {
    // A. 512 active + 150 flyback.
    const oct::FrameDimensions small = acquisitionDims(512, 150);
    CHECK(small.aLines == 662);
    CHECK(small.spectralSamples == 2048);
    oct::validateBitFlowGeometry(small, goodGeometry(662));

    // Processing sees only the active prefix: a different FrameDimensions.
    const oct::FrameDimensions smallProcessing{2048, 512};
    CHECK(smallProcessing.aLines == 512);
    CHECK(smallProcessing.aLines < small.aLines);

    // B. 1024 active + 150 flyback, the configuration in use today.
    const oct::FrameDimensions large = acquisitionDims(1024, 150);
    CHECK(large.aLines == 1174);
    oct::validateBitFlowGeometry(large, goodGeometry(1174));

    // The lead-in adds to the DMA frame height as well: this is the height
    // the runtime ROI asks the board for, and 1214 is more than the deployed
    // BFML's 1174-line frame.
    const oct::FrameDimensions withLeadIn = acquisitionDims(1024, 150, 40);
    CHECK(withLeadIn.aLines == 1214);
    oct::validateBitFlowGeometry(withLeadIn, goodGeometry(1214));
    CHECK(oct::makeBitFlowRoiRequest(withLeadIn).vROIsize == 1214);
    CHECK(oct::bitFlowFrameBytes(withLeadIn) == 2048u * 1214u * 2u);

    // A board that answered with the no-lead-in height is a mismatch, not a
    // silently accepted clamp.
    CHECK_THROWS(oct::validateBitFlowGeometry(withLeadIn, goodGeometry(1174)),
                 "unexpected frame height");

    // C. Flyback alone changes the height too.
    CHECK(acquisitionDims(512, 100).aLines == 612);
    CHECK(acquisitionDims(512, 1).aLines == 513);
    oct::validateBitFlowGeometry(acquisitionDims(512, 100), goodGeometry(612));

    // One BFML cannot serve both heights today: each requires its own
    // reported vROIsize, and asking for the other is a hard failure.
    CHECK_THROWS(oct::validateBitFlowGeometry(small, goodGeometry(1174)),
                 "expected vROIsize 662");
    CHECK_THROWS(oct::validateBitFlowGeometry(large, goodGeometry(662)),
                 "expected vROIsize 1174");
}

// G. Frame bytes follow the physical height, not the active count.
void testFrameBytesForConfiguredHeights() {
    // 2048 * 662 * 2 = 2 711 552
    CHECK(oct::bitFlowFrameBytes(acquisitionDims(512, 150)) == 2711552u);
    // 2048 * 1174 * 2 = 4 808 704
    CHECK(oct::bitFlowFrameBytes(acquisitionDims(1024, 150)) == 4808704u);
    // 2048 * 612 * 2
    CHECK(oct::bitFlowFrameBytes(acquisitionDims(512, 100)) == 2048u * 612u * 2u);

    // Sizing from the active count alone would under-allocate every frame.
    CHECK(oct::bitFlowFrameBytes({2048, 512}) < oct::bitFlowFrameBytes(acquisitionDims(512, 150)));
}

// E and F. Every reported field must match exactly; none is tolerated.
void testReportedGeometryMustMatchExactly() {
    const oct::FrameDimensions dims = acquisitionDims(512, 150);

    // E. Height from a different configuration.
    CHECK_THROWS(oct::validateBitFlowGeometry(dims, goodGeometry(1174)), "frame height");

    // F. Wrong width, bit depth, and stride.
    oct::BitFlowGeometry wrongWidth = goodGeometry(662);
    wrongWidth.hROIsize = 1024;
    CHECK_THROWS(oct::validateBitFlowGeometry(dims, wrongWidth), "unexpected line length");

    oct::BitFlowGeometry wrongDepth = goodGeometry(662);
    wrongDepth.bitsPerPix = 12;
    CHECK_THROWS(oct::validateBitFlowGeometry(dims, wrongDepth), "unexpected bit depth");

    oct::BitFlowGeometry wrongStride = goodGeometry(662);
    wrongStride.stride = 2048;
    CHECK_THROWS(oct::validateBitFlowGeometry(dims, wrongStride), "unexpected row stride");

    // Off by a single line is still a failure: nothing is clamped.
    CHECK_THROWS(oct::validateBitFlowGeometry(dims, goodGeometry(661)), "expected vROIsize 662");
    CHECK_THROWS(oct::validateBitFlowGeometry(dims, goodGeometry(663)), "expected vROIsize 662");
}

// I. Volume geometry belongs to the MCC, not to the DMA frame height.
void testVolumeDoesNotChangeFrameHeight() {
    oct::GalvoScanParameters scan;
    scan.activeLines = 512;
    scan.flybackSamples = 150;
    scan.xMinVolts = -1.5;
    scan.xMaxVolts = 1.5;
    scan.yAmplitudeVolts = 1.0;
    scan.yStepsPerVolume = 20;
    scan.bScansPerYStep = 5;

    // 100 B-scans per volume, but one BitFlow frame is still one B-scan.
    CHECK(oct::totalBScansPerVolume(scan) == 100);
    CHECK(oct::scanCycleSamples(scan) == 662);

    const oct::FrameDimensions dims{2048, oct::scanCycleSamples(scan)};
    CHECK(dims.aLines == 662);
    oct::validateBitFlowGeometry(dims, goodGeometry(662));

    // The whole volume's worth of lines is the MCC waveform length, and must
    // never become the frame height.
    CHECK(oct::volumeSampleCount(scan) == 662u * 100u);
    CHECK_THROWS(oct::validateBitFlowGeometry(dims, goodGeometry(66200)), "frame height");
}

// D. The ROI the engine asks BitFlow for, for each configuration.
void testRoiRequest() {
    // A. 512 active + 150 flyback.
    const oct::BitFlowRoiRequest small = oct::makeBitFlowRoiRequest(acquisitionDims(512, 150));
    CHECK(small.hROIoffset == 0);
    CHECK(small.hROIsize == 2048);
    CHECK(small.vROIoffset == 0);
    CHECK(small.vROIsize == 662);

    // B. 1024 active + 150 flyback, through the same code path.
    const oct::BitFlowRoiRequest large = oct::makeBitFlowRoiRequest(acquisitionDims(1024, 150));
    CHECK(large.hROIsize == 2048);
    CHECK(large.vROIsize == 1174);

    // C. Flyback alone moves the requested height.
    CHECK(oct::makeBitFlowRoiRequest(acquisitionDims(512, 100)).vROIsize == 612);

    // The request always describes one B-scan, never a volume.
    CHECK(small.vROIsize != 662u * 100u);

    // Width still goes through the camera-specific check.
    CHECK_THROWS(oct::makeBitFlowRoiRequest({1024, 662}), "only 2048 spectral samples");
    CHECK_THROWS(oct::makeBitFlowRoiRequest({2048, 0}), "non-zero");
}

// The ROI fields must fit the driver's tCIU32, which is `unsigned int`.
void testRoiRequestFieldLimits() {
    const std::size_t justOverU32 = static_cast<std::size_t>(
        std::numeric_limits<std::uint32_t>::max()) + 1;

    // A height past 2^32-1 cannot be expressed, and is refused rather than
    // silently truncated to a small number of rows.
    CHECK_THROWS(oct::makeBitFlowRoiRequest({2048, justOverU32}),
                 "does not fit the driver's 32-bit field");

    // The byte count itself does not overflow at that height on a 64-bit
    // size_t, so the field check is the only thing standing between a
    // 2^32-row request and a silently truncated vROIsize.
    CHECK(oct::bitFlowFrameBytes({2048, justOverU32}) == 2048u * justOverU32 * 2u);

    // A height that fits the field is accepted.
    const oct::BitFlowRoiRequest large = oct::makeBitFlowRoiRequest({2048, 100000});
    CHECK(large.vROIsize == 100000);
}

// H. Overflow is refused before anything is sized from it.
void testAcquisitionOverflowGuards() {
    const std::size_t maximum = std::numeric_limits<std::size_t>::max();

    // active + flyback overflowing is caught by the scan parameters.
    oct::GalvoScanParameters scan;
    scan.activeLines = maximum;
    scan.flybackSamples = 150;
    scan.xMinVolts = -1.5;
    scan.xMaxVolts = 1.5;
    scan.yAmplitudeVolts = 1.0;
    CHECK_THROWS(oct::scanCycleSamples(scan), "scan cycle length overflows");

    // A line count whose byte product overflows is refused here.
    CHECK_THROWS(oct::bitFlowFrameBytes({2048, maximum}), "overflow");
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
    testAcquisitionHeightFollowsConfiguration();
    testFrameBytesForConfiguredHeights();
    testReportedGeometryMustMatchExactly();
    testVolumeDoesNotChangeFrameHeight();
    testRoiRequest();
    testRoiRequestFieldLimits();
    testAcquisitionOverflowGuards();
    testFrameIdContinuity();

    if (g_failures != 0) {
        std::printf("%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("all BitFlow geometry checks passed\n");
    return 0;
}
