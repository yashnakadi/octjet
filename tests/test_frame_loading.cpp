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

// Expects fn() to throw FrameError whose message contains `needle`.
template <typename Fn>
void checkThrowsContaining(Fn&& fn, const char* needle, int line) {
    try {
        fn();
        std::printf("FAIL %s:%d: expected FrameError containing '%s', nothing thrown\n",
                    __FILE__, line, needle);
        ++g_failures;
    } catch (const oct::FrameError& e) {
        if (std::string(e.what()).find(needle) == std::string::npos) {
            std::printf("FAIL %s:%d: message '%s' does not contain '%s'\n",
                        __FILE__, line, e.what(), needle);
            ++g_failures;
        }
    }
}

#define CHECK_THROWS(expr, needle) \
    checkThrowsContaining([&] { (void)(expr); }, needle, __LINE__)



void testValidFrame() {
    const oct::FrameDimensions dims{4, 2};
    const std::vector<std::uint16_t> samples = {10, 20, 30, 40, 5, 50, 15, 25};
    const oct::RawFrame frame(dims, samples);

    CHECK(frame.dimensions().spectralSamples == 4);
    CHECK(frame.dimensions().aLines == 2);
    CHECK(frame.sampleCount() == 8);

    // Layout raw[aLine * spectralSamples + k].
    CHECK(frame.sample(0, 0) == 10);
    CHECK(frame.sample(0, 3) == 40);
    CHECK(frame.sample(1, 0) == 5);
    CHECK(frame.sample(1, 2) == 15);
    CHECK_THROWS(frame.sample(2, 0), "out of range");
    CHECK_THROWS(frame.sample(0, 4), "out of range");

    const oct::FrameStats stats = oct::computeStats(frame);
    CHECK(stats.min == 5);
    CHECK(stats.max == 50);
    CHECK(stats.mean == 195.0 / 8.0);
}





void testInvalidDimensions() {
    CHECK_THROWS((oct::FrameDimensions{0, 4}.sampleCount()), "non-zero");
    CHECK_THROWS((oct::FrameDimensions{2048, 0}.sampleCount()), "non-zero");
    CHECK_THROWS((oct::FrameDimensions{0, 0}.byteCount()), "non-zero");
    CHECK_THROWS((oct::RawFrame::allocate({0, 1})), "non-zero");

    // Buffer size must match the dimensions exactly.
    CHECK_THROWS((oct::RawFrame({4, 2}, std::vector<std::uint16_t>(7))), "mismatch");
}

void testDimensionOverflow() {
    constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();

    // spectralSamples * aLines overflows std::size_t.
    CHECK_THROWS((oct::FrameDimensions{kMax, 2}.sampleCount()), "overflow");
    CHECK_THROWS((oct::FrameDimensions{kMax / 2 + 1, 3}.sampleCount()), "overflow");

    // Sample count fits but the byte count (x2) overflows.
    CHECK_THROWS((oct::FrameDimensions{kMax / 2 + 1, 1}.byteCount()), "overflow");

    // Largest byte count that does not overflow must not throw.
    CHECK((oct::FrameDimensions{kMax / 2, 1}.byteCount() == (kMax / 2) * 2));
}


// The OCT pipeline sees only the active rows in the middle of a taller
// physical frame. The view must share the acquisition pointer with no copy.
void testActiveView() {
    // 2048 x 1214 acquired (40 lead-in + 1024 active + 150 flyback),
    // 2048 x 1024 processed.
    const oct::FrameDimensions acquisitionDims{2048, 1214};
    const oct::FrameDimensions processingDims{2048, 1024};
    const std::size_t leadIn = 40;

    // A stand-in pointer: activeView must not dereference it.
    const std::uint16_t* base = reinterpret_cast<const std::uint16_t*>(0x1000);
    const oct::CudaRawFrameView acquired(base, acquisitionDims);
    const oct::CudaRawFrameView active = oct::activeView(acquired, leadIn, processingDims);

    // One pointer offset into the same buffer: no copy, no allocation.
    CHECK(active.data() == base + leadIn * 2048);
    CHECK(active.data() == acquired.data() + 40u * 2048u);
    CHECK(static_cast<std::size_t>(active.data() - acquired.data()) == 81920u);

    CHECK(active.dimensions().spectralSamples == 2048);
    CHECK(active.dimensions().aLines == 1024);
    CHECK(active.sampleCount() == 2048u * 1024u);

    // The lead-in before it and the flyback after it are both outside the view.
    CHECK(active.data() > acquired.data());
    CHECK(active.data() + active.sampleCount() < acquired.data() + acquired.sampleCount());
    CHECK(static_cast<std::size_t>((acquired.data() + acquired.sampleCount()) -
        (active.data() + active.sampleCount())) == 150u * 2048u);

    // The acquisition frame itself is unchanged and still the taller one.
    CHECK(acquired.dimensions().aLines == 1214);
    CHECK(acquired.sampleCount() == 2048u * 1214u);

    // Zero offset is the old prefix behavior.
    const oct::CudaRawFrameView prefix = oct::activeView(acquired, 0, processingDims);
    CHECK(prefix.data() == acquired.data());

    // The whole frame is allowed; one row more is not, at any offset.
    const oct::CudaRawFrameView whole = oct::activeView(acquired, 0, acquisitionDims);
    CHECK(whole.sampleCount() == acquired.sampleCount());
    CHECK_THROWS(oct::activeView(acquired, 0, {2048, 1215}),
                 "more A-lines than the frame holds");
    CHECK_THROWS(oct::activeView(acquired, 1, acquisitionDims),
                 "more A-lines than the frame holds");
    CHECK_THROWS(oct::activeView(acquired, leadIn, {2048, 1175}),
                 "more A-lines than the frame holds");

    // A start row past the end is rejected, and the bounds check cannot wrap.
    CHECK_THROWS(oct::activeView(acquired, 1215, {2048, 1}),
                 "starts past the end of the frame");
    CHECK_THROWS(oct::activeView(acquired, std::numeric_limits<std::size_t>::max(), {2048, 1}),
                 "starts past the end of the frame");

    // Mismatched spectral samples are rejected.
    CHECK_THROWS(oct::activeView(acquired, leadIn, {1024, 1024}),
                 "spectral samples do not match");
}

} // namespace

int main() {
    testValidFrame();
    testInvalidDimensions();
    testDimensionOverflow();
    testActiveView();

    if (g_failures != 0) {
        std::printf("%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("all raw frame checks passed\n");
    return 0;
}
