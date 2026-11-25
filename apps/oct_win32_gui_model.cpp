#include "oct_win32_gui_model.hpp"

#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cwchar>
#include <cwctype>
#include <utility>

namespace oct_win32 {

namespace {

// swprintf into a std::wstring. Every caller's text is far shorter than the
// buffer; a format failure yields an empty string rather than garbage.
template <typename... Arguments>
std::wstring format(const wchar_t* pattern, Arguments... arguments) {
    wchar_t buffer[1024];
    const int written = std::swprintf(buffer, sizeof(buffer) / sizeof(buffer[0]), pattern, arguments...);
    if (written < 0) {
        return std::wstring();
    }
    return std::wstring(buffer, static_cast<std::size_t>(written));
}

unsigned long long asUnsigned(std::uint64_t value) {
    return static_cast<unsigned long long>(value);
}

} // namespace

// --- Field parsing -----------------------------------------------------------

std::wstring trimmed(const std::wstring& text) {
    std::size_t first = 0;
    std::size_t last = text.size();
    while (first < last && std::iswspace(static_cast<std::wint_t>(text[first]))) {
        first++;
    }
    while (last > first && std::iswspace(static_cast<std::wint_t>(text[last - 1]))) {
        last--;
    }
    return text.substr(first, last - first);
}

bool parseWholeNumber(const std::wstring& text, std::uint64_t& value) {
    const std::wstring digits = trimmed(text);
    if (digits.empty() || digits[0] == L'-') {
        return false;
    }

    // wcstoull would accept these after the sign; QString::toULongLong does
    // not take a second sign or interior white space.
    const std::size_t start = (digits[0] == L'+') ? 1 : 0;
    if (start == digits.size() || !std::iswdigit(static_cast<std::wint_t>(digits[start]))) {
        return false;
    }

    errno = 0;
    wchar_t* end = nullptr;
    const unsigned long long parsed = std::wcstoull(digits.c_str(), &end, 10);
    if (errno == ERANGE || end != digits.c_str() + digits.size()) {
        return false;
    }

    value = static_cast<std::uint64_t>(parsed);
    return true;
}

bool parseNumber(const std::wstring& text, double& value) {
    const std::wstring number = trimmed(text);
    if (number.empty()) {
        return false;
    }

    // wcstod also reads hexadecimal floating point, which Qt does not.
    for (const wchar_t character : number) {
        if (character == L'x' || character == L'X') {
            return false;
        }
    }

    errno = 0;
    wchar_t* end = nullptr;
    const double parsed = std::wcstod(number.c_str(), &end);
    if (end != number.c_str() + number.size()) {
        return false;
    }

    // Overflow fails; gradual underflow toward zero is still a number.
    if (errno == ERANGE && std::isinf(parsed)) {
        return false;
    }

    value = parsed;
    return true;
}

bool readSessionConfig(const ConfigFieldText& fields, const PathConverter& convertPath,
    oct::OctSessionConfig& config, std::wstring& error) {
    const std::wstring calibration = trimmed(fields.calibration);
    if (calibration.empty()) {
        error = L"A calibration file is required.";
        return false;
    }

    if (!convertPath(calibration, config.calibrationPath, error)) {
        return false;
    }

    struct SizeField {
        const std::wstring* text;
        const wchar_t* name;
        std::size_t* target;
    };

    const SizeField sizeFields[] = {
        {&fields.spectralSamples, L"Spectral samples", &config.spectralSamples},
        {&fields.activeLines, L"Active A-lines", &config.activeLines},
        {&fields.yStepsPerVolume, L"Y steps per volume", &config.yStepsPerVolume},
        {&fields.bScansPerYStep, L"B-scans per Y step", &config.bScansPerYStep},
        {&fields.leadInSamples, L"Lead-in samples", &config.leadInSamples},
        {&fields.flybackSamples, L"Flyback samples", &config.flybackSamples},
        {&fields.volumesToSave, L"Volumes to save", &config.volumesToSave},
    };

    for (const SizeField& field : sizeFields) {
        std::uint64_t value = 0;
        if (!parseWholeNumber(*field.text, value)) {
            error = std::wstring(field.name) + L" must be a whole number.";
            return false;
        }
        *field.target = static_cast<std::size_t>(value);
    }

    struct DoubleField {
        const std::wstring* text;
        const wchar_t* name;
        double* target;
    };

    const DoubleField doubleFields[] = {
        {&fields.xMin, L"X min", &config.xMinVolts},
        {&fields.xMax, L"X max", &config.xMaxVolts},
        {&fields.yAmplitude, L"Y amplitude", &config.yAmplitudeVolts},
        {&fields.xOffset, L"X offset", &config.xOffsetVolts},
        {&fields.yOffset, L"Y offset", &config.yOffsetVolts},
    };

    for (const DoubleField& field : doubleFields) {
        double value = 0.0;
        if (!parseNumber(*field.text, value)) {
            error = std::wstring(field.name) + L" must be a number.";
            return false;
        }
        *field.target = value;
    }

    double aLineRateKHz = 0.0;
    if (!parseNumber(fields.aLineRateKHz, aLineRateKHz)) {
        error = L"A-line rate must be a number, in kHz.";
        return false;
    }
    config.aLineRateHz = aLineRateKHz * 1000.0;

    double c2 = 0.0;
    double c3 = 0.0;
    const bool c2Ok = parseNumber(fields.c2, c2);
    const bool c3Ok = parseNumber(fields.c3, c3);
    if (!c2Ok || !c3Ok) {
        error = L"C2 and C3 must be numbers.";
        return false;
    }
    config.c2 = static_cast<float>(c2);
    config.c3 = static_cast<float>(c3);

    double volumeInterval = 0.0;
    if (!parseNumber(fields.volumeInterval, volumeInterval)) {
        error = L"Volume interval must be a number, in seconds.";
        return false;
    }
    config.volumeIntervalSeconds = volumeInterval;

    return convertPath(trimmed(fields.outputDirectory), config.outputDirectory, error);
}

CaptureEstimateText captureEstimateText(const ConfigFieldText& fields) {
    CaptureEstimateText text;
    text.volumeDuration = text.actualInterval = text.totalDuration = L"\u2014";

    // Only the geometry, rate, volumes, and interval matter
    ConfigFieldText estimateFields = fields;
    estimateFields.calibration = L"-";
    const PathConverter anyPath = [](const std::wstring&, std::string& narrow, std::wstring&) {
        narrow = "-";
        return true;
    };

    oct::OctSessionConfig config;
    if (!readSessionConfig(estimateFields, anyPath, config, text.error)) {
        return text;
    }

    oct::VolumeIntervalSchedule schedule;
    try {
        schedule = oct::volumeIntervalScheduleFor(config);
    } catch (const std::exception& e) {
        const std::string what = e.what();
        text.error.assign(what.begin(), what.end());
        return text;
    }

    text.ok = true;
    text.volumeDuration = format(L"%.6f", schedule.volumeDurationSeconds);
    text.actualInterval = format(L"%.6f (%llu skipped volume(s))", schedule.actualIntervalSeconds,
        asUnsigned(schedule.skippedVolumesPerInterval));
    text.totalDuration = format(L"%.6f", schedule.estimatedTotalSeconds);
    return text;
}

bool parseExcludedDepthSamples(const std::wstring& text, std::size_t depthBins, std::size_t& value,
    std::wstring& error) {
    std::uint64_t parsed = 0;
    if (!parseWholeNumber(text, parsed)) {
        error = L"Excluded Depth Samples must be a whole number.";
        return false;
    }

    if (depthBins == 0 || parsed >= static_cast<std::uint64_t>(depthBins)) {
        error = format(L"Excluded Depth Samples must be smaller than the reconstructed depth (%llu samples).",
            asUnsigned(static_cast<std::uint64_t>(depthBins)));
        return false;
    }

    value = static_cast<std::size_t>(parsed);
    return true;
}

bool parseDispersion(const std::wstring& c2Text, const std::wstring& c3Text, float& c2, float& c3) {
    double parsedC2 = 0.0;
    double parsedC3 = 0.0;
    const bool c2Ok = parseNumber(c2Text, parsedC2);
    const bool c3Ok = parseNumber(c3Text, parsedC3);
    if (!c2Ok || !c3Ok) {
        return false;
    }

    c2 = static_cast<float>(parsedC2);
    c3 = static_cast<float>(parsedC3);
    return true;
}

bool isVolumetric(const std::wstring& yStepsPerVolumeText) {
    std::uint64_t ySteps = 0;
    return parseWholeNumber(yStepsPerVolumeText, ySteps) && ySteps > 1;
}

// --- Status text -------------------------------------------------------------

std::wstring sessionStateName(oct::OctSessionState state) {
    switch (state) {
    case oct::OctSessionState::Starting:
        return L"Starting";
    case oct::OctSessionState::Running:
        return L"Running";
    case oct::OctSessionState::Stopping:
        return L"Stopping";
    case oct::OctSessionState::Writing:
        return L"Writing dataset";
    case oct::OctSessionState::Stopped:
        return L"Stopped";
    }
    return L"Unknown";
}

std::wstring statusText(const std::wstring& state) {
    return L"Status: " + state;
}

std::wstring processingText(const oct::OctSessionStats& stats) {
    return format(
        L"Processing:\n"
        L"  interval: %llu frames (%ls)\n"
        L"  frames: %llu\n"
        L"  missed: %llu\n"
        L"  processing mean: %.3f ms\n"
        L"  CPU capacity: %lld B-scans/s\n"
        L"  GPU processing: %.3f ms\n"
        L"  GPU capacity: %lld B-scans/s\n"
        L"    background: %.3f ms\n"
        L"    preprocessing: %.3f ms\n"
        L"    FFT: %.3f ms\n"
        L"    image formation: %.3f ms\n"
        L"    conversion amortized: %.3f ms / B-scan\n"
        L"  max:  %.3f ms\n"
        L"  p95:  %.3f ms\n"
        L"  p99:  %.3f ms",
        asUnsigned(stats.intervalFrames),
        stats.intervalComplete ? L"complete" : L"partial",
        asUnsigned(stats.processedFrames),
        asUnsigned(stats.droppedFrames),
        stats.processingMeanMs,
        static_cast<long long>(std::llround(stats.cpuProcessingRateBScansPerSecond())),
        stats.gpuProcessingMeanMs(),
        static_cast<long long>(std::llround(stats.gpuProcessingRateBScansPerSecond())),
        stats.backgroundMeanMs,
        stats.spectralPreprocessingMeanMs,
        stats.fftMeanMs,
        stats.imageFormationMeanMs,
        stats.previewConversionAmortizedMeanMs,
        stats.processingMaxMs,
        stats.processingP95Ms,
        stats.processingP99Ms);
}

std::wstring previewText(const oct::OctSessionStats& stats, std::uint64_t previewsDisplayed,
    std::uint64_t previewsReplaced) {
    return format(
        L"Preview:\n"
        L"  B-scan rate: %.1f Hz\n"
        L"  target rate: %.1f Hz\n"
        L"  actual rate: %.1f Hz\n"
        L"  generated: %llu (%llu this interval)\n"
        L"  displayed: %llu\n"
        L"  replaced: %llu\n"
        L"  conversion mean: %.3f ms / preview\n"
        L"  D2H mean: %.3f ms / preview\n"
        L"  host prep mean: %.3f ms",
        stats.nominalBScanRateHz,
        stats.previewTargetRateHz,
        stats.previewRateHz,
        asUnsigned(stats.previewsGenerated),
        asUnsigned(stats.intervalPreviews),
        asUnsigned(previewsDisplayed),
        asUnsigned(previewsReplaced),
        stats.previewConversionMeanMs,
        stats.previewDownloadMeanMs,
        stats.previewHostFrameMeanMs);
}

std::wstring enFaceText(const oct::OctSessionStats& stats) {
    return format(
        L"En face:\n"
        L"  state: %ls\n"
        L"  projections: %llu\n"
        L"  discarded: %llu\n"
        L"  projection mean: %.3f ms / B-scan (%llu this interval)\n"
        L"  amortized: %.3f ms / B-scan",
        stats.enFaceEnabled ? L"on" : L"off",
        asUnsigned(stats.enFaceProjections),
        asUnsigned(stats.enFaceDiscarded),
        stats.enFaceMeanMs,
        asUnsigned(stats.intervalEnFaceBScans),
        stats.enFaceAmortizedMeanMs);
}

std::wstring toWindowsNewlines(const std::wstring& text) {
    std::wstring converted;
    converted.reserve(text.size() + text.size() / 16);
    for (std::size_t i = 0; i < text.size(); i++) {
        if (text[i] == L'\n' && (i == 0 || text[i - 1] != L'\r')) {
            converted.push_back(L'\r');
        }
        converted.push_back(text[i]);
    }
    return converted;
}

// --- Drawing geometry -------------------------------------------------------

Rect fitPreservingAspect(int sourceWidth, int sourceHeight, int destinationWidth, int destinationHeight) {
    Rect fitted;
    if (sourceWidth <= 0 || sourceHeight <= 0 || destinationWidth <= 0 || destinationHeight <= 0) {
        return fitted;
    }

    // Compare the aspect ratios in 64-bit integers, so the choice is exact.
    const long long widthLimited = static_cast<long long>(destinationWidth) * sourceHeight;
    const long long heightLimited = static_cast<long long>(destinationHeight) * sourceWidth;

    if (widthLimited <= heightLimited) {
        fitted.width = destinationWidth;
        fitted.height = static_cast<int>(widthLimited / sourceWidth);
    } else {
        fitted.height = destinationHeight;
        fitted.width = static_cast<int>(heightLimited / sourceHeight);
    }

    if (fitted.width < 1) {
        fitted.width = 1;
    }
    if (fitted.height < 1) {
        fitted.height = 1;
    }

    fitted.left = (destinationWidth - fitted.width) / 2;
    fitted.top = (destinationHeight - fitted.height) / 2;
    return fitted;
}

EnFaceSplitLayout enFaceSplitLayout(int bScanWidth, int bScanHeight, int enFaceWidth, int enFaceHeight,
    int viewWidth, int viewHeight) {
    EnFaceSplitLayout layout;
    if (viewWidth <= 0 || viewHeight <= 0) {
        return layout;
    }

    // The en face-off placement, unchanged.
    layout.bScanImage = fitPreservingAspect(bScanWidth, bScanHeight, viewWidth, viewHeight);

    const int upperHeight = viewHeight / 2;
    layout.bScanSection.left = 0;
    layout.bScanSection.top = 0;
    layout.bScanSection.width = viewWidth;
    layout.bScanSection.height = upperHeight;

    layout.enFaceSection.left = 0;
    layout.enFaceSection.top = upperHeight;
    layout.enFaceSection.width = viewWidth;
    layout.enFaceSection.height = viewHeight - upperHeight;

    layout.enFaceImage = fitPreservingAspect(enFaceWidth, enFaceHeight,
        layout.enFaceSection.width, layout.enFaceSection.height);
    if (layout.enFaceImage.width > 0 && layout.enFaceImage.height > 0) {
        layout.enFaceImage.top += layout.enFaceSection.top;
    }

    return layout;
}

std::wstring bScanSectionLabel() {
    return L"B-scan (upper half)";
}

std::wstring enFaceSectionLabel() {
    return L"En face";
}

std::wstring enFaceWaitingText() {
    return L"En face: waiting for a complete volume";
}

double rawSpectrumPlotY(std::uint16_t sample, double plotTop, double plotBottom) {
    const double range = static_cast<double>(kRawSpectrumMax - kRawSpectrumMin);

    double drawValue = static_cast<double>(sample);
    if (drawValue > static_cast<double>(kRawSpectrumMax)) {
        drawValue = static_cast<double>(kRawSpectrumMax);
    }

    const double fraction = (drawValue - static_cast<double>(kRawSpectrumMin)) / range;
    return plotBottom - fraction * (plotBottom - plotTop);
}

std::uint16_t rawSpectrumPeak(const std::vector<std::uint16_t>& samples) {
    std::uint16_t maximum = 0;
    for (const std::uint16_t sample : samples) {
        if (sample > maximum) {
            maximum = sample;
        }
    }
    return maximum;
}

// The dashes are kept out of swprintf formats: a non-ASCII character in a
// wide format string fails in the C locale on some C libraries.
std::wstring spectrumTitleText(std::size_t aLine) {
    return L"Raw spectrum — A-line " + std::to_wstring(static_cast<unsigned long long>(aLine));
}

std::wstring spectrumAxisText() {
    return L"Raw camera value (10-bit)";
}

std::wstring spectrumPeakText(std::uint16_t peak) {
    return format(L"Peak %u / %u", static_cast<unsigned>(peak), static_cast<unsigned>(kRawSpectrumMax));
}

std::wstring spectrumRangeText(std::size_t samples) {
    // Qt prints samples_.size() - 1; only called with at least one sample.
    const unsigned long long last = (samples == 0) ? 0ull : static_cast<unsigned long long>(samples - 1);
    return L"Spectral pixel  0 – " + std::to_wstring(last);
}

std::wstring spectrumWaitingText() {
    return L"Waiting for preview...";
}

// --- Worker-to-UI handoff ----------------------------------------------------

SessionMailbox::SessionMailbox(Notifier notifyEvents, Notifier notifyPreview)
    : notifyEvents_(std::move(notifyEvents)), notifyPreview_(std::move(notifyPreview)) {
    events_.states.reserve(16);
}

void SessionMailbox::notifyEvents() {
    if (notifyEvents_ && notifyEvents_()) {
        return;
    }

    // The notification was not queued. Allow the next event to try again;
    // the UI also drains on a timer while a run is active, so a lost
    // notification only delays an event.
    std::lock_guard<std::mutex> lock(mutex_);
    eventsNotified_ = false;
}

void SessionMailbox::postState(oct::OctSessionState state) {
    bool notify = false;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        events_.states.push_back(state);
        notify = !eventsNotified_;
        eventsNotified_ = true;
    }
    if (notify) {
        notifyEvents();
    }
}

void SessionMailbox::postStats(const oct::OctSessionStats& stats) {
    bool notify = false;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        events_.hasStats = true;
        events_.stats = stats;
        notify = !eventsNotified_;
        eventsNotified_ = true;
    }
    if (notify) {
        notifyEvents();
    }
}

void SessionMailbox::postLog(oct::OctLogLevel level, const std::string& message) {
    bool notify = false;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        events_.hasLog = true;
        events_.log = message;
        events_.logWarning = (level == oct::OctLogLevel::Warning);
        notify = !eventsNotified_;
        eventsNotified_ = true;
    }
    if (notify) {
        notifyEvents();
    }
}

void SessionMailbox::postFinished(const std::string& error) {
    bool notify = false;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        events_.finished = true;
        events_.error = error;
        notify = !eventsNotified_;
        eventsNotified_ = true;
    }
    if (notify) {
        notifyEvents();
    }
}

void SessionMailbox::postPreview(oct::OctSession::PreviewFramePtr frame) {
    bool notify = false;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (preview_) {
            previewsReplaced_++;
        }
        preview_ = std::move(frame);
        notify = !previewNotified_;
        previewNotified_ = true;
    }

    if (notify && !(notifyPreview_ && notifyPreview_())) {
        std::lock_guard<std::mutex> lock(mutex_);
        previewNotified_ = false;
    }
}

SessionMailbox::Events SessionMailbox::takeEvents() {
    Events taken;
    taken.states.reserve(16);

    std::lock_guard<std::mutex> lock(mutex_);
    std::swap(taken, events_);
    eventsNotified_ = false;
    return taken;
}

oct::OctSession::PreviewFramePtr SessionMailbox::takePreview() {
    std::lock_guard<std::mutex> lock(mutex_);
    oct::OctSession::PreviewFramePtr frame = std::move(preview_);
    preview_.reset();
    previewNotified_ = false;
    return frame;
}

void SessionMailbox::resetPreview(bool resetCount) {
    oct::OctSession::PreviewFramePtr released;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        released = std::move(preview_);
        preview_.reset();
        previewNotified_ = false;
        if (resetCount) {
            previewsReplaced_ = 0;
        }
    }
    // `released` frees plain heap memory here, outside the lock.
}

std::uint64_t SessionMailbox::previewsReplaced() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return previewsReplaced_;
}

} // namespace oct_win32
