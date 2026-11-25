#pragma once

// The platform-neutral half of oct_gui_win32: everything the native Windows
// GUI decides that does not need a window.

#include "oct/oct_session.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace oct_win32 {

// --- Field parsing -----------------------------------------------------------

// Leading and trailing white space removed, like QString::trimmed().
std::wstring trimmed(const std::wstring& text);

// A whole number in base 10 after trimming, like QString::toULongLong(&ok):
// empty text, a sign other than '+', trailing characters, and overflow fail.
bool parseWholeNumber(const std::wstring& text, std::uint64_t& value);

// A number after trimming, like QString::toDouble(&ok): empty text, trailing
// characters, hexadecimal, and overflow to infinity fail. Always uses '.' as
// the decimal separator.
bool parseNumber(const std::wstring& text, double& value);

// The text of every configuration field, as typed.
struct ConfigFieldText {
    std::wstring calibration;
    std::wstring spectralSamples;
    std::wstring activeLines;
    std::wstring aLineRateKHz;
    std::wstring c2;
    std::wstring c3;
    std::wstring xMin;
    std::wstring xMax;
    std::wstring xOffset;
    std::wstring yAmplitude;
    std::wstring yOffset;
    std::wstring yStepsPerVolume;
    std::wstring bScansPerYStep;
    std::wstring leadInSamples;
    std::wstring flybackSamples;
    std::wstring volumesToSave;
    std::wstring outputDirectory;
    std::wstring volumeInterval;   // seconds
};

// Converts a path typed in the GUI to the narrow string OctSession opens.
// Returns false with `error` set when it cannot be represented.
using PathConverter = std::function<bool(const std::wstring& path, std::string& narrow, std::wstring& error)>;

// OctMainWindow::readConfig: the same fields, order of checks, and messages.
// The engine's own validation still runs when OctSession is constructed.
bool readSessionConfig(const ConfigFieldText& fields, const PathConverter& convertPath,
    oct::OctSessionConfig& config, std::wstring& error);

// The capture-estimate outputs
struct CaptureEstimateText {
    bool ok = false;
    std::wstring volumeDuration;
    std::wstring actualInterval;
    std::wstring totalDuration;
    std::wstring error;
};

CaptureEstimateText captureEstimateText(const ConfigFieldText& fields);

bool parseExcludedDepthSamples(const std::wstring& text, std::size_t depthBins, std::size_t& value,
    std::wstring& error);

// OctMainWindow::onDispersionEdited: both values must parse.
bool parseDispersion(const std::wstring& c2Text, const std::wstring& c3Text, float& c2, float& c3);

// OctMainWindow::applyYStepRule: B-scans per Y step is editable only with
// more than one Y step; otherwise it is forced to 1.
bool isVolumetric(const std::wstring& yStepsPerVolumeText);

// --- Status text -------------------------------------------------------------

std::wstring sessionStateName(oct::OctSessionState state);

// "Status: <text>"
std::wstring statusText(const std::wstring& state);

// The Qt "Processing:" and "Preview:" labels, line for line ('\n' newlines).
std::wstring processingText(const oct::OctSessionStats& stats);
std::wstring previewText(const oct::OctSessionStats& stats, std::uint64_t previewsDisplayed,
    std::uint64_t previewsReplaced);
// The Qt "En face:" label.
std::wstring enFaceText(const oct::OctSessionStats& stats);

// '\n' to "\r\n", which a multi-line EDIT control needs.
std::wstring toWindowsNewlines(const std::wstring& text);

// --- Drawing geometry -------------------------------------------------------

struct Rect {
    int left = 0;
    int top = 0;
    int width = 0;
    int height = 0;
};

// The largest rectangle with the source's aspect ratio that fits in the
// destination, centered: Qt::KeepAspectRatio in a center-aligned QLabel.
// Empty when either size is not positive.
Rect fitPreservingAspect(int sourceWidth, int sourceHeight, int destinationWidth, int destinationHeight);

// The live image area with en face on: two equal halves, top and bottom.
//   bScanImage    where the whole B-scan is drawn: exactly the en face-off
//                 placement (fitPreservingAspect over the whole view), so the
//                 B-scan is neither moved nor rescaled
//   bScanSection  the upper half, the only part the B-scan may paint: its
//                 lower half is cropped, not compressed
//   enFaceSection the lower half, where the en face replaces the B-scan
//   enFaceImage   the en face, fitted inside enFaceSection with its own
//                 aspect ratio (empty without an image)
// The view keeps its overall size. Coordinates are relative to the view.
struct EnFaceSplitLayout {
    Rect bScanImage;
    Rect bScanSection;
    Rect enFaceSection;
    Rect enFaceImage;
};

EnFaceSplitLayout enFaceSplitLayout(int bScanWidth, int bScanHeight, int enFaceWidth, int enFaceHeight,
    int viewWidth, int viewHeight);

// The labels drawn on the two halves.
std::wstring bScanSectionLabel();     // "B-scan (upper half)"
std::wstring enFaceSectionLabel();    // "En face"
std::wstring enFaceWaitingText();     // "En face: waiting for a complete volume"

// The camera runs in 10-bit mode: the plot has a fixed 0..1023 vertical
// range, as in spectrum_plot_widget.hpp.
constexpr std::uint16_t kRawSpectrumMin = 0;
constexpr std::uint16_t kRawSpectrumMax = 1023;

// Vertical drawing position of one raw sample. Samples above 1023 clamp to
// plotTop for drawing only; the reported peak stays the real value.
double rawSpectrumPlotY(std::uint16_t sample, double plotTop, double plotBottom);

// The largest raw sample, unclamped.
std::uint16_t rawSpectrumPeak(const std::vector<std::uint16_t>& samples);

std::wstring spectrumTitleText(std::size_t aLine);    // "Raw spectrum — A-line N"
std::wstring spectrumAxisText();                       // "Raw camera value (10-bit)"
std::wstring spectrumPeakText(std::uint16_t peak);     // "Peak P / 1023"
std::wstring spectrumRangeText(std::size_t samples);   // "Spectral pixel  0 – N-1"
std::wstring spectrumWaitingText();                    // "Waiting for preview..."

// --- Worker-to-UI handoff ----------------------------------------------------

// Everything OctSession reports from its worker thread, held until the UI
// thread collects it. Every worker-side method only stores under a mutex and,
// when no notification is outstanding, calls a notifier (PostMessageW on
// Windows) outside the lock, so callbacks return quickly and never touch a
// window.
//
// Bounded like the Qt GUI's handoff:
//   - at most one unconsumed preview; a newer one replaces it and counts as
//     replaced (the Qt latestPreview_ rule), with at most one outstanding
//     preview notification;
//   - at most one outstanding event notification; the UI drains every
//     pending event at once;
//   - session states are kept in order, because the control-state
//     transitions depend on the sequence;
//   - only the latest statistics and the latest log message are kept: the Qt
//     labels display only the most recent of each, so the result on screen
//     is the same;
//   - completion is kept until collected and is always the last event of a
//     run.
class SessionMailbox {
public:
    // Returns false if the notification could not be queued.
    using Notifier = std::function<bool()>;

    struct Events {
        std::vector<oct::OctSessionState> states;
        bool hasStats = false;
        oct::OctSessionStats stats;
        bool hasLog = false;
        std::string log;
        bool logWarning = false;
        bool finished = false;
        // Empty when run() returned normally.
        std::string error;
    };

    SessionMailbox(Notifier notifyEvents, Notifier notifyPreview);
    SessionMailbox(const SessionMailbox&) = delete;
    SessionMailbox& operator=(const SessionMailbox&) = delete;

    // Worker thread.
    void postState(oct::OctSessionState state);
    void postStats(const oct::OctSessionStats& stats);
    void postLog(oct::OctLogLevel level, const std::string& message);
    void postFinished(const std::string& error);
    void postPreview(oct::OctSession::PreviewFramePtr frame);

    // UI thread. Taking clears what was taken and allows the next
    // notification.
    Events takeEvents();
    oct::OctSession::PreviewFramePtr takePreview();

    // UI thread, before a run starts or after it has finished: drops any
    // held preview and resets the replaced count.
    void resetPreview(bool resetCount);

    std::uint64_t previewsReplaced() const;

private:
    Notifier notifyEvents_;
    Notifier notifyPreview_;

    mutable std::mutex mutex_;
    Events events_;
    bool eventsNotified_ = false;

    oct::OctSession::PreviewFramePtr preview_;
    bool previewNotified_ = false;
    std::uint64_t previewsReplaced_ = 0;

    // Called with the lock released.
    void notifyEvents();
};

} // namespace oct_win32
