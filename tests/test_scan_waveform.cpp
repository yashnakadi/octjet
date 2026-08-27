// Host-testable scan waveform rules. Deliberately free of any MCC, uldaq,
// USB, BitFlow, or CUDA dependency so it runs anywhere.
#include "oct/processing_error.hpp"
#include "oct/scan_waveform.hpp"

#include <cmath>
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

// A simple ramp / constant pair of the requested length.
std::vector<double> ramp(std::size_t count) {
    std::vector<double> values(count, 0.0);
    for (std::size_t i = 0; i < count; i++) {
        values[i] = static_cast<double>(i) * 0.01;
    }
    return values;
}

void testZeroALinesRejected() {
    CHECK_THROWS(oct::validateScanWaveforms(0, {}, {}, 10), "cannot be 0");
    CHECK_THROWS(oct::buildInterleavedScanBuffer(0, {}, {}, 10), "cannot be 0");
}

void testWaveformLengthMismatch() {
    const std::vector<double> four = ramp(4);
    const std::vector<double> five = ramp(5);

    CHECK_THROWS(oct::validateScanWaveforms(4, five, four, 1), "X waveform length");
    CHECK_THROWS(oct::validateScanWaveforms(4, four, five, 1), "Y waveform length");
    CHECK_THROWS(oct::validateScanWaveforms(4, {}, four, 1), "X waveform length");
    CHECK_THROWS(oct::validateScanWaveforms(4, four, {}, 1), "Y waveform length");

    // Matching lengths are accepted.
    oct::validateScanWaveforms(4, four, four, 1);
}

void testNonFiniteRejected() {
    std::vector<double> bad = ramp(4);
    bad[2] = std::numeric_limits<double>::quiet_NaN();
    const std::vector<double> good = ramp(4);

    CHECK_THROWS(oct::validateScanWaveforms(4, bad, good, 1), "X waveform contains a non-finite");
    CHECK_THROWS(oct::validateScanWaveforms(4, good, bad, 1), "Y waveform contains a non-finite");

    std::vector<double> infinite = ramp(4);
    infinite[0] = std::numeric_limits<double>::infinity();
    CHECK_THROWS(oct::validateScanWaveforms(4, infinite, good, 1), "non-finite");
}

void testBufferedFramesValidation() {
    const std::vector<double> four = ramp(4);
    CHECK_THROWS(oct::validateScanWaveforms(4, four, four, 0), "at least one buffered frame");

    // A buffer size that would overflow is rejected.
    constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();
    CHECK_THROWS(oct::validateScanWaveforms(4, four, four, kMax), "overflows");
}

void testInterleavedLayout() {
    // Four A-lines, three buffered frames.
    const std::vector<double> x = {1.0, 2.0, 3.0, 4.0};
    const std::vector<double> y = {-1.0, -2.0, -3.0, -4.0};

    const std::vector<double> buffer = oct::buildInterleavedScanBuffer(4, x, y, 3);

    // 4 lines * 3 frames * 2 channels.
    CHECK(buffer.size() == 24);

    for (std::size_t i = 0; i < 12; i++) {
        const std::size_t line = i % 4;
        CHECK(buffer[i * 2] == x[line]);
        CHECK(buffer[i * 2 + 1] == y[line]);
    }
}

void testBufferIsFramePeriodic() {
    // The buffer must be repetitions of one frame waveform, never one long
    // stretched scan. Every frame block must be byte-identical to the first.
    constexpr std::size_t aLines = 1024;
    constexpr std::size_t frames = 10;

    std::vector<double> x(aLines, 0.0);
    std::vector<double> y(aLines, 0.0);
    for (std::size_t i = 0; i < aLines; i++) {
        // A sawtooth in X and a constant in Y, the usual B-scan shape.
        x[i] = -5.0 + 10.0 * (static_cast<double>(i) / static_cast<double>(aLines - 1));
        y[i] = 1.25;
    }

    const std::vector<double> buffer = oct::buildInterleavedScanBuffer(aLines, x, y, frames);
    CHECK(buffer.size() == aLines * frames * 2);

    // Every repetition matches frame 0 exactly.
    bool allFramesIdentical = true;
    for (std::size_t frame = 1; frame < frames; frame++) {
        for (std::size_t line = 0; line < aLines; line++) {
            const std::size_t base = (frame * aLines + line) * 2;
            if (buffer[base] != buffer[line * 2] ||
                buffer[base + 1] != buffer[line * 2 + 1]) {
                allFramesIdentical = false;
            }
        }
    }
    CHECK(allFramesIdentical);

    // The waveform must actually restart, not continue rising: the first
    // sample of frame 1 equals the first sample of frame 0, and is lower than
    // the last sample of frame 0.
    CHECK(buffer[aLines * 2] == buffer[0]);
    CHECK(buffer[(aLines - 1) * 2] > buffer[aLines * 2]);

    // The period is exactly aLines: sample i and sample i + aLines match for
    // every line.
    bool periodHolds = true;
    for (std::size_t i = 0; i + aLines < aLines * frames; i++) {
        if (buffer[i * 2] != buffer[(i + aLines) * 2] ||
            buffer[i * 2 + 1] != buffer[(i + aLines) * 2 + 1]) {
            periodHolds = false;
        }
    }
    CHECK(periodHolds);
}

void testSingleBufferedFrame() {
    const std::vector<double> x = {0.5, 1.5};
    const std::vector<double> y = {2.5, 3.5};
    const std::vector<double> buffer = oct::buildInterleavedScanBuffer(2, x, y, 1);

    CHECK(buffer.size() == 4);
    CHECK(buffer[0] == 0.5);
    CHECK(buffer[1] == 2.5);
    CHECK(buffer[2] == 1.5);
    CHECK(buffer[3] == 3.5);
}

} // namespace

int main() {
    testZeroALinesRejected();
    testWaveformLengthMismatch();
    testNonFiniteRejected();
    testBufferedFramesValidation();
    testInterleavedLayout();
    testBufferIsFramePeriodic();
    testSingleBufferedFrame();

    if (g_failures != 0) {
        std::printf("%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("all scan waveform checks passed\n");
    return 0;
}
