// Display-preview conversion. The pixel policy is checked on the host; the
// CUDA converter is compared against that same reference when a device is
// available.
#include "oct/device_complex_frame_buffer.hpp"
#include "oct/device_image_buffer.hpp"
#include "oct/image_formation.hpp"
#include "oct/oct_preview.hpp"
#include "oct/processing_error.hpp"

#include <cufft.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

static_assert(!std::is_copy_constructible_v<oct::CudaPreviewConverter>,
              "CudaPreviewConverter must not be copy-constructible");
static_assert(!std::is_move_constructible_v<oct::CudaPreviewConverter>,
              "CudaPreviewConverter must not be move-constructible");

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

bool cudaDeviceUsable() {
    try {
        const oct::DeviceImageBuffer probe({4, 1});
        (void)probe.imageSampleCount();
        return true;
    } catch (const oct::ProcessingError&) {
        return false;
    }
}

// --- Host pixel policy, needs no device ---------------------------------

void testPixelPolicy() {
    const float minDb = oct::kPreviewMinDb;
    const float maxDb = oct::kPreviewMaxDb;

    // Endpoints.
    CHECK(oct::previewPixelFromDb(minDb, minDb, maxDb) == 0);
    CHECK(oct::previewPixelFromDb(maxDb, minDb, maxDb) == 255);

    // Below and above the range clamp rather than wrapping.
    CHECK(oct::previewPixelFromDb(0.0f, minDb, maxDb) == 0);
    CHECK(oct::previewPixelFromDb(-1000.0f, minDb, maxDb) == 0);
    CHECK(oct::previewPixelFromDb(1000.0f, minDb, maxDb) == 255);
    CHECK(oct::previewPixelFromDb(-std::numeric_limits<float>::infinity(), minDb, maxDb) == 0);
    CHECK(oct::previewPixelFromDb(std::numeric_limits<float>::infinity(), minDb, maxDb) == 255);

    // NaN must land on 0, not an arbitrary byte.
    CHECK(oct::previewPixelFromDb(std::numeric_limits<float>::quiet_NaN(), minDb, maxDb) == 0);

    // Midpoint of the configured range, so 127 after truncation.
    const float midDb = minDb + (maxDb - minDb) * 0.5f;
    CHECK(oct::previewPixelFromDb(midDb, minDb, maxDb) == 127);

    // Monotonic across the range. The step is derived from the configured
    // range rather than assumed, so changing kPreviewMinDb/kPreviewMaxDb
    // cannot silently leave this loop stopping short of full scale.
    constexpr int kSteps = 550;
    bool nonDecreasing = true;
    int previous = -1;
    for (int i = 0; i <= kSteps; i++) {
        const float valueDb =
            minDb + (maxDb - minDb) * static_cast<float>(i) / static_cast<float>(kSteps);
        const int pixel = oct::previewPixelFromDb(valueDb, minDb, maxDb);
        if (pixel < previous) {
            nonDecreasing = false;
        }
        previous = pixel;
    }
    CHECK(nonDecreasing);
    // The loop ends exactly at maxDb, which is full scale.
    CHECK(previous == 255);
}

// --- Owned preview frame, needs no device -------------------------------

void testOwnedFrameGeometry() {
    // 4 wide, 3 tall, tightly packed.
    std::vector<std::uint8_t> source{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    const auto frame = oct::makeOctPreviewFrame(source.data(), 4, 3);

    CHECK(frame != nullptr);
    CHECK(frame->width == 4);
    CHECK(frame->height == 3);
    CHECK(frame->bytesPerLine == 4);
    CHECK(frame->pixels.size() == 12);

    bool contentsMatch = true;
    for (std::size_t i = 0; i < source.size(); i++) {
        if (frame->pixels[i] != source[i]) {
            contentsMatch = false;
        }
    }
    CHECK(contentsMatch);
}

// The whole point of the owned frame: once made, it shares nothing with the
// buffer it came from, so the worker may immediately reuse that buffer.
void testOwnedFrameIsIndependent() {
    std::vector<std::uint8_t> source{10, 20, 30, 40, 50, 60};
    const auto frame = oct::makeOctPreviewFrame(source.data(), 3, 2);

    // Overwrite the source exactly as the next device-to-host transfer would.
    for (std::size_t i = 0; i < source.size(); i++) {
        source[i] = 200;
    }

    const std::uint8_t expected[] = {10, 20, 30, 40, 50, 60};
    bool unchanged = true;
    for (std::size_t i = 0; i < frame->pixels.size(); i++) {
        if (frame->pixels[i] != expected[i]) {
            unchanged = false;
        }
    }
    CHECK(unchanged);

    // Different storage, not an alias.
    CHECK(static_cast<const void*>(frame->pixels.data()) != static_cast<const void*>(source.data()));
}

// --- Raw spectrum carried with the preview ----------------------------------

// The acquisition frame the session copies from: activeLines imaging rows
// followed by flyback rows, laid out raw[aLine * spectralSamples + k].
constexpr std::size_t kSpectrumSpectralSamples = 8;
constexpr std::size_t kSpectrumActiveLines = 6;
constexpr std::size_t kSpectrumFlybackLines = 3;

std::vector<std::uint16_t> makeAcquisitionFrame() {
    const std::size_t physicalLines = kSpectrumActiveLines + kSpectrumFlybackLines;
    std::vector<std::uint16_t> frame(physicalLines * kSpectrumSpectralSamples, 0);

    for (std::size_t line = 0; line < physicalLines; line++) {
        for (std::size_t k = 0; k < kSpectrumSpectralSamples; k++) {
            // Active rows are 100*line + k. Flyback rows get a value no
            // active row can take, so contamination is obvious.
            frame[line * kSpectrumSpectralSamples + k] = (line >= kSpectrumActiveLines)
                ? static_cast<std::uint16_t>(60000 + line)
                : static_cast<std::uint16_t>(100 * line + k);
        }
    }

    return frame;
}

void testSpectrumSelectionAndOffset() {
    std::vector<std::uint16_t> acquisition = makeAcquisitionFrame();

    // Exactly what OctSession computes.
    const std::size_t spectrumALine = kSpectrumActiveLines / 2;
    CHECK(spectrumALine == 3);
    // Never a flyback row, for any valid non-zero activeLines.
    CHECK(spectrumALine < kSpectrumActiveLines);

    const std::uint16_t* const spectrumSource =
        acquisition.data() + spectrumALine * kSpectrumSpectralSamples;

    std::vector<std::uint8_t> pixels(4, 0);
    const auto frame = oct::makeOctPreviewFrame(pixels.data(), 2, 2,
        spectrumSource, kSpectrumSpectralSamples, spectrumALine);

    CHECK(frame->spectrumALine == spectrumALine);
    CHECK(frame->rawSpectrum.size() == kSpectrumSpectralSamples);

    // The offset really is spectrumALine * spectralSamples.
    bool matchesRow = true;
    bool flybackFree = true;
    for (std::size_t k = 0; k < kSpectrumSpectralSamples; k++) {
        if (frame->rawSpectrum[k] != static_cast<std::uint16_t>(100 * spectrumALine + k)) {
            matchesRow = false;
        }
        if (frame->rawSpectrum[k] >= 60000) {
            flybackFree = false;
        }
    }
    CHECK(matchesRow);
    CHECK(flybackFree);

    // The centre rule never selects flyback, whatever the geometry.
    const std::size_t activeLineCounts[] = {1, 2, 3, 1024, 1025};
    for (const std::size_t activeLines : activeLineCounts) {
        CHECK(activeLines / 2 < activeLines);
    }
}

void testSpectrumIsOwned() {
    // The DMA ring slot may be reused the moment the frame is built, so the
    // frame must not alias it.
    std::vector<std::uint16_t> acquisition = makeAcquisitionFrame();
    const std::size_t spectrumALine = kSpectrumActiveLines / 2;
    const std::uint16_t* const spectrumSource =
        acquisition.data() + spectrumALine * kSpectrumSpectralSamples;

    std::vector<std::uint8_t> pixels(4, 0);
    const auto frame = oct::makeOctPreviewFrame(pixels.data(), 2, 2,
        spectrumSource, kSpectrumSpectralSamples, spectrumALine);

    // Overwrite exactly as the next DMA frame into this slot would.
    for (std::size_t i = 0; i < acquisition.size(); i++) {
        acquisition[i] = 4242;
    }

    bool unchanged = true;
    for (std::size_t k = 0; k < kSpectrumSpectralSamples; k++) {
        if (frame->rawSpectrum[k] != static_cast<std::uint16_t>(100 * spectrumALine + k)) {
            unchanged = false;
        }
    }
    CHECK(unchanged);

    // Separate storage, not a view into the ring.
    CHECK(static_cast<const void*>(frame->rawSpectrum.data()) !=
          static_cast<const void*>(acquisition.data()));
}

void testFrameWithoutSpectrum() {
    // A frame built without a spectrum is valid and simply carries none,
    // which is what the widget shows as the waiting state.
    std::vector<std::uint8_t> pixels(4, 0);
    const auto frame = oct::makeOctPreviewFrame(pixels.data(), 2, 2);

    CHECK(frame->rawSpectrum.empty());
    CHECK(frame->spectrumALine == 0);

    // A non-zero count with no source is a mistake, not an empty spectrum.
    CHECK_THROWS(oct::makeOctPreviewFrame(pixels.data(), 2, 2, nullptr, 8, 3),
                 "spectrum source must not be null");
}

void testOwnedFrameValidation() {
    std::vector<std::uint8_t> source(4, 0);
    CHECK_THROWS(oct::makeOctPreviewFrame(nullptr, 2, 2), "must not be null");
    CHECK_THROWS(oct::makeOctPreviewFrame(source.data(), 0, 2), "must be non-zero");
    CHECK_THROWS(oct::makeOctPreviewFrame(source.data(), 2, 0), "must be non-zero");
}

void testConstructionValidation() {
    // Zero dimensions and an odd spectrum have no depth axis.
    CHECK_THROWS(oct::CudaPreviewConverter({0, 4}), "non-zero");
    CHECK_THROWS(oct::CudaPreviewConverter({8, 0}), "non-zero");
    CHECK_THROWS(oct::CudaPreviewConverter({7, 2}), "must be even");

    // The display range must be finite and increasing.
    CHECK_THROWS(oct::CudaPreviewConverter({8, 2}, 70.0f, 35.0f), "greater than the minimum");
    CHECK_THROWS(oct::CudaPreviewConverter({8, 2}, 35.0f, 35.0f), "greater than the minimum");
    CHECK_THROWS(oct::CudaPreviewConverter({8, 2}, std::numeric_limits<float>::quiet_NaN(), 70.0f),
                 "must be finite");
    CHECK_THROWS(oct::CudaPreviewConverter({8, 2}, 35.0f, std::numeric_limits<float>::infinity()),
                 "must be finite");
}

// --- GPU conversion ------------------------------------------------------

void testPreviewShape() {
    // spectralSamples 8 -> depthBins 4; 3 A-lines.
    const oct::CudaPreviewConverter converter({8, 3});
    CHECK(converter.previewWidth() == 3);    // A-lines run across
    CHECK(converter.previewHeight() == 4);   // depth runs down
    CHECK(converter.previewSampleCount() == 12);
    CHECK(converter.minDb() == oct::kPreviewMinDb);
    CHECK(converter.maxDb() == oct::kPreviewMaxDb);
}

cufftComplex makeComplex(float re, float im) {
    cufftComplex value;
    value.x = re;
    value.y = im;
    return value;
}

// Forms a real image on the device, then converts it, and compares the
// preview against the host reference applied to the same float image.
void testPreviewMatchesHostReference() {
    const oct::FrameDimensions dims{16, 5};
    const std::size_t depthBins = dims.spectralSamples / 2;

    // Spread magnitudes widely so the result covers below-range, in-range,
    // and above-range dB values.
    std::vector<cufftComplex> fftData(dims.sampleCount(), makeComplex(0.0f, 0.0f));
    for (std::size_t i = 0; i < fftData.size(); i++) {
        fftData[i] = makeComplex(static_cast<float>(i) * 3.0f, 0.0f);
    }

    oct::DeviceComplexFrameBuffer complexBuffer(dims);
    complexBuffer.upload(fftData.data(), fftData.size());

    oct::DeviceImageBuffer image(dims);
    oct::CudaImageFormer former(dims);
    former.formImage(complexBuffer, image);

    std::vector<float> hostImage(image.imageSampleCount(), 0.0f);
    image.download(hostImage.data(), hostImage.size());

    oct::CudaPreviewConverter converter(dims);
    converter.convert(image);

    std::vector<std::uint8_t> preview(converter.previewSampleCount(), 0);
    converter.download(preview.data(), preview.size());

    CHECK(preview.size() == hostImage.size());

    // preview[depth * aLines + aLine] must be the policy applied to
    // image[aLine * depthBins + depth]: the transpose is part of the contract.
    bool allMatch = true;
    for (std::size_t depth = 0; depth < depthBins; depth++) {
        for (std::size_t aLine = 0; aLine < dims.aLines; aLine++) {
            const float valueDb = hostImage[aLine * depthBins + depth];
            const std::uint8_t expected =
                oct::previewPixelFromDb(valueDb, oct::kPreviewMinDb, oct::kPreviewMaxDb);
            if (preview[depth * dims.aLines + aLine] != expected) {
                allMatch = false;
            }
        }
    }
    CHECK(allMatch);
}

// A hand-built image with known dB values, so the clamping and the transpose
// are checked against literal expectations rather than only a reference.
void testPreviewClampingAndTranspose() {
    const oct::FrameDimensions dims{4, 2};   // depthBins 2, aLines 2
    oct::DeviceImageBuffer image(dims);

    // image[aLine * depthBins + depth]
    //   aLine 0: depth 0 = 20 dB (below), depth 1 = 52.5 dB (mid)
    //   aLine 1: depth 0 = 70 dB (max),   depth 1 = 90 dB (above)
    const std::vector<float> hostImage{20.0f, 52.5f, 70.0f, 90.0f};

    // DeviceImageBuffer has no upload(), so the values are staged through a
    // complex buffer and the image former, whose dB mapping is exact for
    // these magnitudes: 20*log10(magnitude).
    std::vector<cufftComplex> fftData(dims.sampleCount(), makeComplex(0.0f, 0.0f));
    for (std::size_t aLine = 0; aLine < dims.aLines; aLine++) {
        for (std::size_t depth = 0; depth < dims.spectralSamples / 2; depth++) {
            const float valueDb = hostImage[aLine * (dims.spectralSamples / 2) + depth];
            const float magnitude = std::pow(10.0f, valueDb / 20.0f);
            fftData[aLine * dims.spectralSamples + depth] = makeComplex(magnitude, 0.0f);
        }
    }

    oct::DeviceComplexFrameBuffer complexBuffer(dims);
    complexBuffer.upload(fftData.data(), fftData.size());
    oct::CudaImageFormer former(dims);
    former.formImage(complexBuffer, image);

    oct::CudaPreviewConverter converter(dims);
    converter.convert(image);

    std::vector<std::uint8_t> preview(converter.previewSampleCount(), 0);
    converter.download(preview.data(), preview.size());

    CHECK(converter.previewWidth() == 2);
    CHECK(converter.previewHeight() == 2);

    // preview[depth * aLines + aLine]
    CHECK(preview[0 * 2 + 0] == 0);     // 20 dB clamps to black
    CHECK(preview[0 * 2 + 1] == 255);   // 70 dB is the top of the range
    CHECK(preview[1 * 2 + 1] == 255);   // 90 dB clamps to white

    // 52.5 dB is the midpoint; allow one count for the dB round trip.
    CHECK(preview[1 * 2 + 0] >= 126 && preview[1 * 2 + 0] <= 128);
}

void testConvertValidation() {
    const oct::FrameDimensions dims{8, 2};
    oct::CudaPreviewConverter converter(dims);
    oct::DeviceImageBuffer good(dims);

    oct::DeviceImageBuffer wrongALines({8, 3});
    CHECK_THROWS(converter.convert(wrongALines), "do not match the preview converter");
    oct::DeviceImageBuffer wrongSpectral({16, 2});
    CHECK_THROWS(converter.convert(wrongSpectral), "do not match the preview converter");

    converter.convert(good);

    std::vector<std::uint8_t> preview(converter.previewSampleCount(), 0);
    CHECK_THROWS(converter.download(nullptr, preview.size()), "must not be null");
    CHECK_THROWS(converter.download(preview.data(), preview.size() - 1), "does not match");
    CHECK_THROWS(converter.download(preview.data(), preview.size() + 1), "does not match");
}

} // namespace

int main() {
    testPixelPolicy();
    testOwnedFrameGeometry();
    testOwnedFrameIsIndependent();
    testOwnedFrameValidation();
    testSpectrumSelectionAndOffset();
    testSpectrumIsOwned();
    testFrameWithoutSpectrum();

    if (!cudaDeviceUsable()) {
        std::printf("note: no usable CUDA device, GPU preview tests skipped "
                    "(pixel policy and owned-frame tests ran)\n");
        if (g_failures != 0) {
            std::printf("%d check(s) failed\n", g_failures);
            return 1;
        }
        std::printf("all preview checks passed\n");
        return 0;
    }

    testConstructionValidation();
    testPreviewShape();
    testPreviewMatchesHostReference();
    testPreviewClampingAndTranspose();
    testConvertValidation();

    if (g_failures != 0) {
        std::printf("%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("all preview checks passed\n");
    return 0;
}
