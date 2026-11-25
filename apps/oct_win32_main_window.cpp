#include "oct_win32_main_window.hpp"

#include <commctrl.h>
#include <commdlg.h>
#include <shobjidl.h>
#include <wrl/client.h>

#include <algorithm>
#include <exception>
#include <initializer_list>
#include <limits>
#include <system_error>
#include <utility>
#include <vector>

namespace {

constexpr const wchar_t* kWindowClassName = L"OctWin32MainWindow";
constexpr const wchar_t* kWindowTitle = L"OCT Control";

// Private messages from the worker side. Each is posted at most once until
// the UI thread collects from the mailbox, so neither can accumulate.
constexpr UINT kSessionEventsMessage = WM_APP + 1;
constexpr UINT kPreviewMessage = WM_APP + 2;

// While a run is active the UI also collects session events on this timer,
// so a notification that PostMessageW could not queue only delays an event,
// including the completion that joins the worker.
constexpr UINT_PTR kEventDrainTimer = 1;
constexpr UINT kEventDrainIntervalMs = 200;

// Control identifiers. 1 and 2 are IDOK and IDCANCEL, which IsDialogMessage
// sends for Enter and Escape.
enum ControlId : int {
    kCalibrationEdit = 1001,
    kBrowseButton,
    kSpectralSamplesEdit,
    kActiveLinesEdit,
    kALineRateEdit,
    kC2Edit,
    kC3Edit,
    kXMinEdit,
    kXMaxEdit,
    kXOffsetEdit,
    kYAmplitudeEdit,
    kYOffsetEdit,
    kYStepsEdit,
    kBScansPerYStepEdit,
    kLeadInEdit,
    kFlybackEdit,
    kVolumesToSaveEdit,
    kOutputDirectoryEdit,
    kVolumeIntervalEdit,
    kBrowseOutputButton,
    kStartButton,
    kSaveButton,
    kStopButton,
    kStatsEdit,
    kMessageEdit,
    kImageView,
    kSpectrumPlot,
    kEnFaceToggle,
    kExcludedDepthEdit
};

// Layout at 96 DPI. The Qt window opens at 1280 x 800 with a left panel at
// most 420 wide, a 512 x 512 minimum image, and a 220 x 200 minimum plot,
// the image and plot sharing the remaining width 7:3.
constexpr int kInitialWidth = 1280;
constexpr int kInitialHeight = 800;
constexpr int kOuterMargin = 9;
constexpr int kSpacing = 6;
constexpr int kLeftPanelWidth = 420;
constexpr int kLabelWidth = 140;
constexpr int kBrowseWidth = 80;
constexpr int kRowGap = 4;
constexpr int kGroupInset = 10;
constexpr int kMinimumImageWidth = 512;
constexpr int kMinimumImageHeight = 512;
constexpr int kMinimumPlotWidth = 220;
constexpr int kMinimumStatsHeight = 120;
constexpr int kMinimumStatsFloor = 40;
constexpr int kMessageLines = 4;
constexpr int kTooltipWidth = 400;

constexpr int kConfigRows = 15;
// Volumes, output location, interval, and the three calculated values.
constexpr int kCaptureRows = 6;
// The excluded depth and the En Face toggle share one row.
constexpr int kDisplayRows = 1;

// Tooltips. Static storage: the tooltip control keeps the pointers.
//
// The A-line rate on the workstation, the value is programmed as the Sapera internal line-trigger
// frequency, which the strobe carries to the NI sample clock. (The Qt oct_gui text describes the
// Jetson, where the rate is only declared.)
const wchar_t kALineRateTooltip[] =
    L"On this workstation the value programs the Sapera internal line-trigger frequency "
    L"(125 kHz = 125000 Hz, whole hertz). The frame grabber's strobe carries that line trigger "
    L"to /Dev1/PFI8, the NI-DAQmx sample clock and start trigger, so it sets the galvo output "
    L"rate. The same value is used for the B-scan rate, the preview schedule, the deadline, and "
    L"the clock rate NI-DAQmx is told to expect, so it must match the clock measured on PFI8. "
    L"CommCam may still be needed for compatible camera exposure or integration settings, but "
    L"oct-engine does not use it to set the NI clock frequency.";
const wchar_t kXOffsetTooltip[] =
    L"Added to every commanded X voltage, including the lead-in and the flyback. It translates "
    L"the scan centre and leaves its span unchanged, so the active sweep runs from X min + offset "
    L"to X max + offset. The galvos still park at 0 V.";
const wchar_t kYOffsetTooltip[] =
    L"Added to every commanded Y voltage. It translates the scan centre and leaves its span "
    L"unchanged, so a volume covers offset +/- Y amplitude and a single Y step sits at the offset. "
    L"The galvos still park at 0 V.";
const wchar_t kBScansPerYStepTooltip[] =
    L"Repeated B-scans at each Y position. Only meaningful with more than one Y step.";
const wchar_t kLeadInTooltip[] =
    L"Camera lines acquired before the active sweep, so X is already moving at the imaging "
    L"velocity at X min. Acquired but never reconstructed or saved. 0 starts the sweep at X min.";
const wchar_t kVolumesToSaveTooltip[] = L"0 disables raw capture for the run.";
const wchar_t kVolumeIntervalTooltip[] =
    L"Minimum time from the end of one saved volume to the start of the next; 0 saves consecutive "
    L"volumes. Rounded up to whole volumes: scanning and the preview continue between saved "
    L"volumes, which always start at the first Y step.";
const wchar_t kTotalDurationTooltip[] =
    L"Estimated total acquisition duration: from the start of the first saved volume to the end of the last. Excludes the wait for the "
    L"first volume boundary and file writing.";
const wchar_t kEnFaceTooltip[] =
    L"Splits the live image: the upper half of the B-scan view stays as it is (the lower half is "
    L"cropped, not compressed) and the en face projection of the latest complete volume replaces "
    L"the lower half. Each en face pixel is the mean linear intensity of one active A-line; each "
    L"row is one Y step, with repeated B-scans averaged. Can be switched during a run; the first "
    L"projection starts at the next volume boundary. Independent of raw capture.";
const wchar_t kExcludedDepthTooltip[] =
    L"Initial depth samples left out of the en face average only; the B-scan and saved data keep "
    L"them. Must be smaller than the reconstructed depth (spectral samples / 2). Enter or leaving "
    L"the field applies a change during a run.";
const wchar_t kSaveTooltip[] =
    L"Records the configured volumes, starting at the next complete volume, then stops Free Run "
    L"and writes the dataset.";

// Session messages are UTF-8 (the sources are compiled with /utf-8) or, for
// text that came from a narrow Windows API such as a path, the ANSI code
// page. Strict UTF-8 first, then the code page.
std::wstring widen(const std::string& text) {
    if (text.empty()) {
        return std::wstring();
    }
    if (text.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        return L"(message too long to display)";
    }
    const int length = static_cast<int>(text.size());

    UINT codePage = CP_UTF8;
    int wideLength = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, text.data(), length, nullptr, 0);
    DWORD flags = MB_ERR_INVALID_CHARS;
    if (wideLength <= 0) {
        codePage = CP_ACP;
        flags = 0;
        wideLength = MultiByteToWideChar(CP_ACP, 0, text.data(), length, nullptr, 0);
        if (wideLength <= 0) {
            return L"(message could not be decoded)";
        }
    }

    std::wstring wide(static_cast<std::size_t>(wideLength), L'\0');
    MultiByteToWideChar(codePage, flags, text.data(), length, &wide[0], wideLength);
    return wide;
}

// OctSession opens its calibration file and output directory through narrow
// paths, which Windows reads in the ANSI code page. A path that code page
// cannot represent is refused here instead of opening the wrong file.
bool narrowPath(const std::wstring& path, std::string& narrow, std::wstring& error) {
    narrow.clear();
    if (path.empty()) {
        return true;
    }
    if (path.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        error = L"The path is too long.";
        return false;
    }
    const int length = static_cast<int>(path.size());

    const UINT codePage = GetACP();
    // WC_NO_BEST_FIT_CHARS and the default-character report are not allowed
    // for UTF-8, which represents every path anyway.
    const bool utf8 = (codePage == CP_UTF8);
    const DWORD flags = utf8 ? 0 : WC_NO_BEST_FIT_CHARS;
    BOOL usedDefault = FALSE;

    const int narrowLength = WideCharToMultiByte(codePage, flags, path.data(), length, nullptr, 0,
        nullptr, utf8 ? nullptr : &usedDefault);
    if (narrowLength <= 0 || usedDefault) {
        error = L"The path \"" + path + L"\" contains characters that this system's code page cannot "
            L"represent. Use a path with characters from the system code page.";
        return false;
    }

    narrow.assign(static_cast<std::size_t>(narrowLength), '\0');
    WideCharToMultiByte(codePage, flags, path.data(), length, &narrow[0], narrowLength, nullptr, nullptr);
    return true;
}

} // namespace

OctWin32MainWindow::OctWin32MainWindow()
    : mailbox_(
        // Both run on the worker thread. hwnd_ was set on the UI thread
        // before the worker started, and the window is destroyed only after
        // the worker has been joined.
        [this]() { return hwnd_ != nullptr && PostMessageW(hwnd_, kSessionEventsMessage, 0, 0) != 0; },
        [this]() { return hwnd_ != nullptr && PostMessageW(hwnd_, kPreviewMessage, 0, 0) != 0; }) {}

OctWin32MainWindow::~OctWin32MainWindow() {
    // Last resort only: closing the window is the ordinary path, and it has
    // already stopped and joined. A joinable std::thread must never be
    // destroyed (std::terminate).
    if (session_) {
        session_->requestStop();
    }
    joinWorker();

    if (font_ != nullptr) {
        DeleteObject(font_);
    }
}

int OctWin32MainWindow::scaled(int pixelsAt96Dpi) const noexcept {
    return MulDiv(pixelsAt96Dpi, dpi_, 96);
}

bool OctWin32MainWindow::create(HINSTANCE instance, int showCommand) {
    instance_ = instance;

    // The process is DPI aware (wWinMain), so layout scales with the system
    // DPI and uses the system message font.
    HDC screen = GetDC(nullptr);
    if (screen != nullptr) {
        dpi_ = GetDeviceCaps(screen, LOGPIXELSY);
        ReleaseDC(nullptr, screen);
    }
    if (dpi_ <= 0) {
        dpi_ = 96;
    }

    NONCLIENTMETRICSW metrics{};
    metrics.cbSize = sizeof(metrics);
    if (SystemParametersInfoW(SPI_GETNONCLIENTMETRICS, sizeof(metrics), &metrics, 0)) {
        font_ = CreateFontIndirectW(&metrics.lfMessageFont);
    }
    if (font_ == nullptr) {
        font_ = static_cast<HFONT>(GetStockObject(DEFAULT_GUI_FONT));
    }

    // Rows fit the font: at least 23 pixels at 96 DPI, taller for a larger
    // system font.
    rowHeight_ = scaled(23);
    HDC measure = GetDC(nullptr);
    if (measure != nullptr) {
        HGDIOBJ previous = SelectObject(measure, font_);
        TEXTMETRICW textMetrics{};
        if (GetTextMetricsW(measure, &textMetrics)) {
            rowHeight_ = std::max(rowHeight_, static_cast<int>(textMetrics.tmHeight) + scaled(8));
        }
        SelectObject(measure, previous);
        ReleaseDC(nullptr, measure);
    }

    WNDCLASSEXW windowClass{};
    windowClass.cbSize = sizeof(windowClass);
    windowClass.lpfnWndProc = &OctWin32MainWindow::windowProc;
    windowClass.hInstance = instance;
    windowClass.hCursor = LoadCursorW(nullptr, IDC_ARROW);
    windowClass.hIcon = LoadIconW(nullptr, IDI_APPLICATION);
    windowClass.hbrBackground = reinterpret_cast<HBRUSH>(static_cast<INT_PTR>(COLOR_BTNFACE + 1));
    windowClass.lpszClassName = kWindowClassName;
    if (RegisterClassExW(&windowClass) == 0 && GetLastError() != ERROR_CLASS_ALREADY_EXISTS) {
        return false;
    }
    if (!OctWin32BScanView::registerClass(instance) || !OctWin32SpectrumPlot::registerClass(instance)) {
        return false;
    }

    int minimumWidth = 0;
    int minimumHeight = 0;
    minimumWindowSize(minimumWidth, minimumHeight);

    const int width = std::max(scaled(kInitialWidth), minimumWidth);
    const int height = std::max(scaled(kInitialHeight), minimumHeight);

    // WS_EX_CONTROLPARENT lets IsDialogMessageW move focus with Tab.
    const HWND created = CreateWindowExW(WS_EX_CONTROLPARENT, kWindowClassName, kWindowTitle,
        WS_OVERLAPPEDWINDOW | WS_CLIPCHILDREN, CW_USEDEFAULT, CW_USEDEFAULT, width, height,
        nullptr, nullptr, instance, this);
    if (created == nullptr) {
        return false;
    }

    ShowWindow(created, showCommand);
    UpdateWindow(created);
    // The first field has the keyboard, as in the Qt window.
    SetFocus(calibrationEdit_);
    return true;
}

HWND OctWin32MainWindow::createLabel(const wchar_t* label) {
    HWND control = CreateWindowExW(0, L"STATIC", label,
        WS_CHILD | WS_VISIBLE | WS_CLIPSIBLINGS | SS_LEFT | SS_CENTERIMAGE | SS_NOPREFIX,
        0, 0, 0, 0, hwnd_, nullptr, instance_, nullptr);
    SendMessageW(control, WM_SETFONT, reinterpret_cast<WPARAM>(font_), FALSE);
    return control;
}

HWND OctWin32MainWindow::createEdit(int controlId, const wchar_t* initial) {
    HWND control = CreateWindowExW(WS_EX_CLIENTEDGE, L"EDIT", initial,
        WS_CHILD | WS_VISIBLE | WS_TABSTOP | WS_CLIPSIBLINGS | ES_AUTOHSCROLL,
        0, 0, 0, 0, hwnd_, reinterpret_cast<HMENU>(static_cast<INT_PTR>(controlId)), instance_, nullptr);
    SendMessageW(control, WM_SETFONT, reinterpret_cast<WPARAM>(font_), FALSE);
    return control;
}

HWND OctWin32MainWindow::createButton(int controlId, const wchar_t* label) {
    HWND control = CreateWindowExW(0, L"BUTTON", label,
        WS_CHILD | WS_VISIBLE | WS_TABSTOP | WS_CLIPSIBLINGS | BS_PUSHBUTTON,
        0, 0, 0, 0, hwnd_, reinterpret_cast<HMENU>(static_cast<INT_PTR>(controlId)), instance_, nullptr);
    SendMessageW(control, WM_SETFONT, reinterpret_cast<WPARAM>(font_), FALSE);
    return control;
}

void OctWin32MainWindow::addTooltip(HWND control, const wchar_t* tip) {
    if (tooltip_ == nullptr || control == nullptr) {
        return;
    }

    TTTOOLINFOW info{};
    // The version-2 size works with every common-controls version.
    info.cbSize = TTTOOLINFOW_V2_SIZE;
    info.uFlags = TTF_IDISHWND | TTF_SUBCLASS;
    info.hwnd = hwnd_;
    info.uId = reinterpret_cast<UINT_PTR>(control);
    info.lpszText = const_cast<wchar_t*>(tip);
    SendMessageW(tooltip_, TTM_ADDTOOLW, 0, reinterpret_cast<LPARAM>(&info));
}

void OctWin32MainWindow::createControls() {
    // Creation order is the Tab order. The group boxes are created last so
    // they sit below the controls they frame and never paint over them.

    // --- Configuration (labels and defaults as in the Qt window) ----------
    const wchar_t* const configLabelText[kConfigRows] = {
        L"Calibration:", L"Spectral samples:", L"Active A-lines:", L"A-line rate (kHz):",
        L"C2:", L"C3:", L"X min (V):", L"X max (V):", L"X offset (V):", L"Y amplitude (V):",
        L"Y offset (V):", L"Y steps per volume:", L"B-scans per Y step:", L"Lead-in samples:",
        L"Flyback samples:"};
    for (int i = 0; i < kConfigRows; i++) {
        configLabels_[i] = createLabel(configLabelText[i]);
    }

    calibrationEdit_ = createEdit(kCalibrationEdit, L"");
    browseButton_ = createButton(kBrowseButton, L"Browse");
    // Defaults match the tested 250 kHz repeated B-scan configuration.
    spectralSamplesEdit_ = createEdit(kSpectralSamplesEdit, L"2048");
    activeLinesEdit_ = createEdit(kActiveLinesEdit, L"1024");
    aLineRateKHzEdit_ = createEdit(kALineRateEdit, L"250");
    c2Edit_ = createEdit(kC2Edit, L"0");
    c3Edit_ = createEdit(kC3Edit, L"0");
    xMinEdit_ = createEdit(kXMinEdit, L"-1.5");
    xMaxEdit_ = createEdit(kXMaxEdit, L"1.5");
    xOffsetEdit_ = createEdit(kXOffsetEdit, L"0.0");
    yAmplitudeEdit_ = createEdit(kYAmplitudeEdit, L"1.0");
    yOffsetEdit_ = createEdit(kYOffsetEdit, L"0.0");
    yStepsPerVolumeEdit_ = createEdit(kYStepsEdit, L"1");
    bScansPerYStepEdit_ = createEdit(kBScansPerYStepEdit, L"1");
    leadInSamplesEdit_ = createEdit(kLeadInEdit, L"0");
    flybackSamplesEdit_ = createEdit(kFlybackEdit, L"150");

    // --- Capture ----------------------------------------------------------
    captureLabels_[0] = createLabel(L"Volumes to save:");
    captureLabels_[1] = createLabel(L"Output location:");
    volumesToSaveEdit_ = createEdit(kVolumesToSaveEdit, L"0");
    outputDirectoryEdit_ = createEdit(kOutputDirectoryEdit, L"");
    browseOutputButton_ = createButton(kBrowseOutputButton, L"Browse...");
    captureLabels_[2] = createLabel(L"Volume interval (s):");
    volumeIntervalEdit_ = createEdit(kVolumeIntervalEdit, L"0");
    captureLabels_[3] = createLabel(L"Volume duration (s):");
    captureLabels_[4] = createLabel(L"Actual interval (s):");
    captureLabels_[5] = createLabel(L"Est. total duration (s):");
    volumeDurationValue_ = createLabel(L"\u2014");
    actualIntervalValue_ = createLabel(L"\u2014");
    totalDurationValue_ = createLabel(L"\u2014");

    // --- Display ----------------------------------------------------------
    // One row, like the calibration field and its Browse button: the depth,
    // then the toggle. Creation order is the Tab order.
    displayLabels_[0] = createLabel(L"Excluded Depth Samples:");
    excludedDepthEdit_ = createEdit(kExcludedDepthEdit, L"30");
    // A push-like check box: a toggle button that stays down while on.
    enFaceToggle_ = CreateWindowExW(0, L"BUTTON", L"En Face",
        WS_CHILD | WS_VISIBLE | WS_TABSTOP | WS_CLIPSIBLINGS | BS_AUTOCHECKBOX | BS_PUSHLIKE,
        0, 0, 0, 0, hwnd_, reinterpret_cast<HMENU>(static_cast<INT_PTR>(kEnFaceToggle)), instance_, nullptr);
    SendMessageW(enFaceToggle_, WM_SETFONT, reinterpret_cast<WPARAM>(font_), FALSE);

    // --- Session buttons --------------------------------------------------
    startButton_ = createButton(kStartButton, L"Start");
    saveButton_ = createButton(kSaveButton, L"Save");
    stopButton_ = createButton(kStopButton, L"Stop");

    // --- Status -----------------------------------------------------------
    statusLabel_ = createLabel(L"Idle");

    // Read-only and selectable, like the Qt processing label. Not a Tab
    // stop: a multi-line edit would keep Tab and Enter for itself.
    statsEdit_ = CreateWindowExW(WS_EX_CLIENTEDGE, L"EDIT", L"",
        WS_CHILD | WS_VISIBLE | WS_CLIPSIBLINGS | WS_VSCROLL | WS_HSCROLL | ES_MULTILINE | ES_READONLY |
            ES_AUTOVSCROLL | ES_AUTOHSCROLL,
        0, 0, 0, 0, hwnd_, reinterpret_cast<HMENU>(static_cast<INT_PTR>(kStatsEdit)), instance_, nullptr);
    SendMessageW(statsEdit_, WM_SETFONT, reinterpret_cast<WPARAM>(font_), FALSE);

    // Word-wrapped, red for warnings and errors (WM_CTLCOLORSTATIC).
    messageEdit_ = CreateWindowExW(WS_EX_CLIENTEDGE, L"EDIT", L"",
        WS_CHILD | WS_VISIBLE | WS_CLIPSIBLINGS | WS_VSCROLL | ES_MULTILINE | ES_READONLY | ES_AUTOVSCROLL,
        0, 0, 0, 0, hwnd_, reinterpret_cast<HMENU>(static_cast<INT_PTR>(kMessageEdit)), instance_, nullptr);
    SendMessageW(messageEdit_, WM_SETFONT, reinterpret_cast<WPARAM>(font_), FALSE);

    // --- Display ----------------------------------------------------------
    imageView_.setFont(font_);
    imageView_.create(hwnd_, kImageView, instance_);
    spectrumPlot_.setFont(font_);
    spectrumPlot_.setDpi(dpi_);
    spectrumPlot_.create(hwnd_, kSpectrumPlot, instance_);

    // --- Group boxes, below everything they frame -------------------------
    const DWORD groupStyle = WS_CHILD | WS_VISIBLE | WS_CLIPSIBLINGS | BS_GROUPBOX;
    configGroup_ = CreateWindowExW(0, L"BUTTON", L"Configuration", groupStyle, 0, 0, 0, 0, hwnd_,
        nullptr, instance_, nullptr);
    captureGroup_ = CreateWindowExW(0, L"BUTTON", L"Capture", groupStyle, 0, 0, 0, 0, hwnd_,
        nullptr, instance_, nullptr);
    statusGroup_ = CreateWindowExW(0, L"BUTTON", L"Status", groupStyle, 0, 0, 0, 0, hwnd_,
        nullptr, instance_, nullptr);
    displayGroup_ = CreateWindowExW(0, L"BUTTON", L"Display", groupStyle, 0, 0, 0, 0, hwnd_,
        nullptr, instance_, nullptr);
    for (HWND group : {configGroup_, captureGroup_, statusGroup_, displayGroup_}) {
        SendMessageW(group, WM_SETFONT, reinterpret_cast<WPARAM>(font_), FALSE);
        SetWindowPos(group, HWND_BOTTOM, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE);
    }

    // --- Tooltips (the Qt window's) ---------------------------------------
    tooltip_ = CreateWindowExW(WS_EX_TOPMOST, TOOLTIPS_CLASSW, nullptr,
        WS_POPUP | TTS_ALWAYSTIP | TTS_NOPREFIX, CW_USEDEFAULT, CW_USEDEFAULT, CW_USEDEFAULT,
        CW_USEDEFAULT, hwnd_, nullptr, instance_, nullptr);
    if (tooltip_ != nullptr) {
        // A width limit makes the long tips wrap; long tips stay up longer.
        SendMessageW(tooltip_, TTM_SETMAXTIPWIDTH, 0, scaled(kTooltipWidth));
        SendMessageW(tooltip_, TTM_SETDELAYTIME, TTDT_AUTOPOP, MAKELPARAM(30000, 0));
        addTooltip(aLineRateKHzEdit_, kALineRateTooltip);
        addTooltip(xOffsetEdit_, kXOffsetTooltip);
        addTooltip(yOffsetEdit_, kYOffsetTooltip);
        addTooltip(bScansPerYStepEdit_, kBScansPerYStepTooltip);
        addTooltip(leadInSamplesEdit_, kLeadInTooltip);
        addTooltip(volumesToSaveEdit_, kVolumesToSaveTooltip);
        addTooltip(volumeIntervalEdit_, kVolumeIntervalTooltip);
        SetWindowLongPtrW(captureLabels_[5], GWL_STYLE,
            GetWindowLongPtrW(captureLabels_[5], GWL_STYLE) | static_cast<LONG_PTR>(SS_NOTIFY));
        addTooltip(captureLabels_[5], kTotalDurationTooltip);
        addTooltip(saveButton_, kSaveTooltip);
        addTooltip(enFaceToggle_, kEnFaceTooltip);
        addTooltip(excludedDepthEdit_, kExcludedDepthTooltip);
    }

    refreshStatsText();
    setControlState(oct::OctControlState::Idle);
    updateCaptureEstimate();
}

void OctWin32MainWindow::minimumWindowSize(int& width, int& height) const {
    const int margin = scaled(kOuterMargin);
    const int spacing = scaled(kSpacing);
    const int gap = scaled(kRowGap);
    const int groupTop = rowHeight_;
    const int groupBottom = scaled(kGroupInset);

    // The right side must give the image at least its minimum at 7/10 and
    // the plot at least its minimum at 3/10 of the shared width.
    const int imageShare = (scaled(kMinimumImageWidth) * 10 + 6) / 7;
    const int plotShare = (scaled(kMinimumPlotWidth) * 10 + 2) / 3;
    const int rightWidth = std::max(imageShare, plotShare) + spacing;

    const int clientWidth = margin + scaled(kLeftPanelWidth) + spacing + rightWidth + margin;

    const int configHeight = groupTop + kConfigRows * rowHeight_ + (kConfigRows - 1) * gap + groupBottom;
    const int captureHeight = groupTop + kCaptureRows * rowHeight_ + (kCaptureRows - 1) * gap + groupBottom;
    const int displayHeight = groupTop + kDisplayRows * rowHeight_ + (kDisplayRows - 1) * gap + groupBottom;
    const int buttonHeight = rowHeight_ + scaled(4);
    const int lineHeight = rowHeight_ - scaled(8);
    const int messageHeight = kMessageLines * lineHeight + scaled(8);
    const int statsHeight = std::max(scaled(kMinimumStatsHeight) - displayHeight - spacing,
        scaled(kMinimumStatsFloor));
    const int statusHeight = groupTop + rowHeight_ + gap + statsHeight + gap +
        messageHeight + groupBottom;

    const int leftHeight = margin + configHeight + spacing + captureHeight + spacing + displayHeight +
        spacing + buttonHeight + spacing + statusHeight + margin;
    const int clientHeight = std::max(leftHeight, margin + scaled(kMinimumImageHeight) + margin);

    RECT frame{0, 0, clientWidth, clientHeight};
    AdjustWindowRectEx(&frame, WS_OVERLAPPEDWINDOW, FALSE, WS_EX_CONTROLPARENT);
    width = static_cast<int>(frame.right - frame.left);
    height = static_cast<int>(frame.bottom - frame.top);
}

void OctWin32MainWindow::layout() {
    if (hwnd_ == nullptr || statsEdit_ == nullptr) {
        return;
    }

    RECT client;
    GetClientRect(hwnd_, &client);
    const int clientWidth = static_cast<int>(client.right - client.left);
    const int clientHeight = static_cast<int>(client.bottom - client.top);
    if (clientWidth <= 0 || clientHeight <= 0) {
        return;
    }

    const int margin = scaled(kOuterMargin);
    const int spacing = scaled(kSpacing);
    const int gap = scaled(kRowGap);
    const int inset = scaled(kGroupInset);
    const int groupTop = rowHeight_;
    const int row = rowHeight_;
    const int leftWidth = scaled(kLeftPanelWidth);
    const int labelWidth = scaled(kLabelWidth);
    const int browseWidth = scaled(kBrowseWidth);

    HDWP batch = BeginDeferWindowPos(64);
    auto place = [&batch](HWND control, int x, int y, int w, int h) {
        if (control == nullptr) {
            return;
        }
        w = std::max(w, 0);
        h = std::max(h, 0);
        if (batch != nullptr) {
            batch = DeferWindowPos(batch, control, nullptr, x, y, w, h, SWP_NOZORDER | SWP_NOACTIVATE);
        }
        if (batch == nullptr) {
            MoveWindow(control, x, y, w, h, TRUE);
        }
    };

    const int innerLeft = margin + inset;
    const int innerWidth = leftWidth - 2 * inset;
    const int fieldLeft = innerLeft + labelWidth;
    const int fieldWidth = innerWidth - labelWidth;
    int y = margin;

    // --- Configuration ----------------------------------------------------
    const int configHeight = groupTop + kConfigRows * row + (kConfigRows - 1) * gap + inset;
    place(configGroup_, margin, y, leftWidth, configHeight);

    const HWND configFields[kConfigRows] = {calibrationEdit_, spectralSamplesEdit_, activeLinesEdit_,
        aLineRateKHzEdit_, c2Edit_, c3Edit_, xMinEdit_, xMaxEdit_, xOffsetEdit_, yAmplitudeEdit_,
        yOffsetEdit_, yStepsPerVolumeEdit_, bScansPerYStepEdit_, leadInSamplesEdit_, flybackSamplesEdit_};
    for (int i = 0; i < kConfigRows; i++) {
        const int rowTop = y + groupTop + i * (row + gap);
        place(configLabels_[i], innerLeft, rowTop, labelWidth, row);
        if (i == 0) {
            place(calibrationEdit_, fieldLeft, rowTop, fieldWidth - browseWidth - gap, row);
            place(browseButton_, fieldLeft + fieldWidth - browseWidth, rowTop, browseWidth, row);
        } else {
            place(configFields[i], fieldLeft, rowTop, fieldWidth, row);
        }
    }
    y += configHeight + spacing;

    // --- Capture ----------------------------------------------------------
    const int captureHeight = groupTop + kCaptureRows * row + (kCaptureRows - 1) * gap + inset;
    place(captureGroup_, margin, y, leftWidth, captureHeight);
    {
        const int firstRow = y + groupTop;
        const int secondRow = firstRow + row + gap;
        place(captureLabels_[0], innerLeft, firstRow, labelWidth, row);
        place(volumesToSaveEdit_, fieldLeft, firstRow, fieldWidth, row);
        place(captureLabels_[1], innerLeft, secondRow, labelWidth, row);
        place(outputDirectoryEdit_, fieldLeft, secondRow, fieldWidth - browseWidth - gap, row);
        place(browseOutputButton_, fieldLeft + fieldWidth - browseWidth, secondRow, browseWidth, row);

        const HWND values[] = {volumeIntervalEdit_, volumeDurationValue_, actualIntervalValue_,
            totalDurationValue_};
        for (int i = 0; i < 4; i++) {
            const int rowTop = firstRow + (i + 2) * (row + gap);
            place(captureLabels_[i + 2], innerLeft, rowTop, labelWidth, row);
            place(values[i], fieldLeft, rowTop, fieldWidth, row);
        }
    }
    y += captureHeight + spacing;

    // --- Display ----------------------------------------------------------
    const int displayHeight = groupTop + kDisplayRows * row + (kDisplayRows - 1) * gap + inset;
    place(displayGroup_, margin, y, leftWidth, displayHeight);
    {
        const int rowTop = y + groupTop;
        place(displayLabels_[0], innerLeft, rowTop, labelWidth, row);
        place(excludedDepthEdit_, fieldLeft, rowTop, fieldWidth - browseWidth - gap, row);
        place(enFaceToggle_, fieldLeft + fieldWidth - browseWidth, rowTop, browseWidth, row);
    }
    y += displayHeight + spacing;

    // --- Start / Save / Stop ----------------------------------------------
    const int buttonHeight = row + scaled(4);
    const int buttonWidth = (leftWidth - 2 * gap) / 3;
    place(startButton_, margin, y, buttonWidth, buttonHeight);
    place(saveButton_, margin + buttonWidth + gap, y, buttonWidth, buttonHeight);
    place(stopButton_, margin + 2 * (buttonWidth + gap), y, leftWidth - 2 * (buttonWidth + gap), buttonHeight);
    y += buttonHeight + spacing;

    // --- Status: fills the rest of the left column ------------------------
    const int statusHeight = std::max(clientHeight - margin - y, groupTop + row + inset);
    place(statusGroup_, margin, y, leftWidth, statusHeight);
    {
        const int lineHeight = row - scaled(8);
        const int messageHeight = kMessageLines * lineHeight + scaled(8);
        const int top = y + groupTop;
        const int bottom = y + statusHeight - inset;
        place(statusLabel_, innerLeft, top, innerWidth, row);
        const int statsTop = top + row + gap;
        const int messageTop = std::max(statsTop, bottom - messageHeight);
        place(statsEdit_, innerLeft, statsTop, innerWidth, messageTop - gap - statsTop);
        place(messageEdit_, innerLeft, messageTop, innerWidth, bottom - messageTop);
    }

    // --- Image and spectrum share the right side 7:3 ----------------------
    const int rightLeft = margin + leftWidth + spacing;
    const int rightWidth = std::max(clientWidth - rightLeft - margin, 0);
    const int rightHeight = std::max(clientHeight - 2 * margin, 0);
    const int imageWidth = std::max((rightWidth - spacing) * 7 / 10, 0);
    place(imageView_.hwnd(), rightLeft, margin, imageWidth, rightHeight);
    place(spectrumPlot_.hwnd(), rightLeft + imageWidth + spacing, margin,
        rightWidth - imageWidth - spacing, rightHeight);

    if (batch != nullptr) {
        EndDeferWindowPos(batch);
    }
}

std::wstring OctWin32MainWindow::text(HWND control) const {
    const int length = GetWindowTextLengthW(control);
    if (length <= 0) {
        return std::wstring();
    }
    std::wstring value(static_cast<std::size_t>(length) + 1, L'\0');
    const int copied = GetWindowTextW(control, &value[0], length + 1);
    value.resize(static_cast<std::size_t>(std::max(copied, 0)));
    return value;
}

void OctWin32MainWindow::setText(HWND control, const std::wstring& value) {
    SetWindowTextW(control, value.c_str());
}

oct_win32::ConfigFieldText OctWin32MainWindow::readFields() const {
    oct_win32::ConfigFieldText fields;
    fields.calibration = text(calibrationEdit_);
    fields.spectralSamples = text(spectralSamplesEdit_);
    fields.activeLines = text(activeLinesEdit_);
    fields.aLineRateKHz = text(aLineRateKHzEdit_);
    fields.c2 = text(c2Edit_);
    fields.c3 = text(c3Edit_);
    fields.xMin = text(xMinEdit_);
    fields.xMax = text(xMaxEdit_);
    fields.xOffset = text(xOffsetEdit_);
    fields.yAmplitude = text(yAmplitudeEdit_);
    fields.yOffset = text(yOffsetEdit_);
    fields.yStepsPerVolume = text(yStepsPerVolumeEdit_);
    fields.bScansPerYStep = text(bScansPerYStepEdit_);
    fields.leadInSamples = text(leadInSamplesEdit_);
    fields.flybackSamples = text(flybackSamplesEdit_);
    fields.volumesToSave = text(volumesToSaveEdit_);
    fields.outputDirectory = text(outputDirectoryEdit_);
    fields.volumeInterval = text(volumeIntervalEdit_);
    return fields;
}

void OctWin32MainWindow::setConfigEnabled(bool enabled) {
    // C2 and C3 stay editable: they are the live dispersion controls.
    const HWND controls[] = {calibrationEdit_, browseButton_, spectralSamplesEdit_, activeLinesEdit_,
        aLineRateKHzEdit_, xMinEdit_, xMaxEdit_, yAmplitudeEdit_, xOffsetEdit_, yOffsetEdit_,
        yStepsPerVolumeEdit_, leadInSamplesEdit_, flybackSamplesEdit_, volumesToSaveEdit_,
        volumeIntervalEdit_, outputDirectoryEdit_, browseOutputButton_};
    for (HWND control : controls) {
        EnableWindow(control, enabled ? TRUE : FALSE);
    }

    applyYStepRule(enabled);
}

void OctWin32MainWindow::applyYStepRule(bool configurationEnabled) {
    const bool volumetric = oct_win32::isVolumetric(text(yStepsPerVolumeEdit_));
    if (!volumetric && text(bScansPerYStepEdit_) != L"1") {
        setText(bScansPerYStepEdit_, L"1");
    }
    EnableWindow(bScansPerYStepEdit_, (configurationEnabled && volumetric) ? TRUE : FALSE);
}

void OctWin32MainWindow::setControlState(oct::OctControlState state) {
    controlState_ = state;
    const oct::OctControlEnables enables = oct::controlEnablesFor(state, captureEnabledForRun_);
    EnableWindow(startButton_, enables.start ? TRUE : FALSE);
    EnableWindow(saveButton_, enables.save ? TRUE : FALSE);
    EnableWindow(stopButton_, enables.stop ? TRUE : FALSE);
    setConfigEnabled(enables.configuration);

    // Keyboard focus must not stay on a control that was just disabled
    // (Qt moves it automatically; Win32 does not). GetFocus() is null while
    // the window is inactive, and then nothing is moved, so a state change
    // never activates the window.
    const HWND focused = GetFocus();
    if (hwnd_ != nullptr && focused != nullptr && !IsWindowEnabled(focused)) {
        const HWND next = GetNextDlgTabItem(hwnd_, nullptr, FALSE);
        SetFocus((next != nullptr && IsWindowEnabled(next)) ? next : hwnd_);
    }
}

void OctWin32MainWindow::setStatus(const std::wstring& value) {
    setText(statusLabel_, oct_win32::statusText(value));
}

void OctWin32MainWindow::showMessage(const std::wstring& value, bool warning) {
    messageIsWarning_ = warning;
    setText(messageEdit_, oct_win32::toWindowsNewlines(value));
    InvalidateRect(messageEdit_, nullptr, TRUE);
}

void OctWin32MainWindow::refreshStatsText() {
    // Keep the reader's scroll position across the periodic refresh.
    const LRESULT firstLine = SendMessageW(statsEdit_, EM_GETFIRSTVISIBLELINE, 0, 0);
    setText(statsEdit_, oct_win32::toWindowsNewlines(processingText_ + L"\n\n" + previewText_ + L"\n\n" +
        enFaceText_));
    if (firstLine > 0) {
        SendMessageW(statsEdit_, EM_LINESCROLL, 0, firstLine);
    }
}

void OctWin32MainWindow::joinWorker() {
    if (worker_.joinable()) {
        worker_.join();
    }
}

void OctWin32MainWindow::onBrowse() {
    std::vector<wchar_t> path(32768, L'\0');
    const std::wstring current = text(calibrationEdit_);
    if (current.size() < path.size()) {
        std::copy(current.begin(), current.end(), path.begin());
    }

    OPENFILENAMEW dialog{};
    dialog.lStructSize = sizeof(dialog);
    dialog.hwndOwner = hwnd_;
    dialog.lpstrFilter = L"CSV files (*.csv)\0*.csv\0All files (*.*)\0*.*\0";
    dialog.nFilterIndex = 1;
    dialog.lpstrFile = path.data();
    dialog.nMaxFile = static_cast<DWORD>(path.size());
    dialog.lpstrTitle = L"Select calibration CSV";
    dialog.Flags = OFN_EXPLORER | OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR | OFN_HIDEREADONLY;

    if (GetOpenFileNameW(&dialog)) {
        setText(calibrationEdit_, path.data());
    }
}

void OctWin32MainWindow::onBrowseOutput() {
    Microsoft::WRL::ComPtr<IFileOpenDialog> dialog;
    if (FAILED(CoCreateInstance(CLSID_FileOpenDialog, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&dialog)))) {
        showMessage(L"The folder selection dialog is not available.", true);
        return;
    }

    FILEOPENDIALOGOPTIONS options = 0;
    if (SUCCEEDED(dialog->GetOptions(&options))) {
        dialog->SetOptions(options | FOS_PICKFOLDERS | FOS_FORCEFILESYSTEM | FOS_PATHMUSTEXIST);
    }
    dialog->SetTitle(L"Select the capture output directory");

    const std::wstring current = oct_win32::trimmed(text(outputDirectoryEdit_));
    if (!current.empty()) {
        Microsoft::WRL::ComPtr<IShellItem> folder;
        if (SUCCEEDED(SHCreateItemFromParsingName(current.c_str(), nullptr, IID_PPV_ARGS(&folder)))) {
            dialog->SetFolder(folder.Get());
        }
    }

    if (FAILED(dialog->Show(hwnd_))) {
        // Includes the user cancelling.
        return;
    }

    Microsoft::WRL::ComPtr<IShellItem> result;
    if (FAILED(dialog->GetResult(&result))) {
        return;
    }

    PWSTR selected = nullptr;
    if (SUCCEEDED(result->GetDisplayName(SIGDN_FILESYSPATH, &selected)) && selected != nullptr) {
        setText(outputDirectoryEdit_, selected);
    }
    CoTaskMemFree(selected);
}

void OctWin32MainWindow::onStart() {
    if (running_) {
        return;
    }

    oct::OctSessionConfig config;
    std::wstring error;
    if (!oct_win32::readSessionConfig(readFields(), &narrowPath, config, error)) {
        showMessage(error, true);
        return;
    }

    // The en face view the run starts with; the toggle and the depth stay
    // live during the run.
    std::size_t excludedDepth = 0;
    if (!oct_win32::parseExcludedDepthSamples(text(excludedDepthEdit_), config.spectralSamples / 2,
            excludedDepth, error)) {
        showMessage(error, true);
        return;
    }
    config.enFaceEnabled = enFaceOn_;
    config.enFaceExcludedDepthSamples = excludedDepth;

    try {
        session_.reset(new oct::OctSession(config));
    } catch (const std::exception& e) {
        showMessage(widen(e.what()), true);
        setStatus(L"Error");
        session_.reset();
        return;
    }

    // Any previous run's worker has already been joined in onSessionFinished.
    joinWorker();

    previewsDisplayed_ = 0;
    mailbox_.resetPreview(true);
    // No projection from an earlier run, or an earlier geometry, is shown.
    imageView_.clearEnFace();
    sessionExcludedDepth_ = excludedDepth;
    enFaceText_ = L"En face: no data yet";
    // Completion is always the last event of a run and has been collected,
    // so nothing is pending; discarding is only defensive.
    (void)mailbox_.takeEvents();

    spectrumPlot_.clear();

    // Every callback below runs on the worker thread. Each only stores into
    // the mailbox, which posts at most one message per kind, and returns.
    oct_win32::SessionMailbox* const mailbox = &mailbox_;
    session_->setStateCallback([mailbox](oct::OctSessionState state) { mailbox->postState(state); });
    session_->setStatsCallback([mailbox](const oct::OctSessionStats& stats) { mailbox->postStats(stats); });
    session_->setLogCallback([mailbox](oct::OctLogLevel level, const std::string& message) {
        mailbox->postLog(level, message);
    });
    session_->setPreviewCallback([mailbox](oct::OctSession::PreviewFramePtr frame) {
        mailbox->postPreview(std::move(frame));
    });

    captureEnabledForRun_ = oct::rawCaptureEnabled(config);

    setControlState(oct::OctControlState::Starting);
    showMessage(std::wstring(), false);
    setStatus(L"Starting");
    running_ = true;
    SetTimer(hwnd_, kEventDrainTimer, kEventDrainIntervalMs, nullptr);

    // The worker touches no window: it runs the session and reports the
    // outcome through the mailbox.
    oct::OctSession* const session = session_.get();
    try {
        worker_ = std::thread([session, mailbox]() {
            std::string failure;
            try {
                session->run();
            } catch (const std::exception& e) {
                failure = e.what();
                if (failure.empty()) {
                    failure = "unknown session failure";
                }
            } catch (...) {
                failure = "unknown session failure";
            }

            mailbox->postFinished(failure);
        });
    } catch (const std::system_error& e) {
        // No worker exists, so nothing touched the hardware.
        KillTimer(hwnd_, kEventDrainTimer);
        running_ = false;
        session_.reset();
        captureEnabledForRun_ = false;
        setControlState(oct::OctControlState::Idle);
        setStatus(L"Error");
        showMessage(L"Could not start the session thread: " + widen(e.what()), true);
    }
}

void OctWin32MainWindow::onSave() {
    if (!running_ || controlState_ != oct::OctControlState::FreeRun) {
        return;
    }

    if (session_) {
        session_->requestSave();
    }

    setControlState(oct::OctControlState::Armed);
}

void OctWin32MainWindow::onStop() {
    if (!running_) {
        return;
    }

    EnableWindow(stopButton_, FALSE);
    setStatus(L"Stopping");
    if (session_) {
        session_->requestStop();
    }
}

void OctWin32MainWindow::onDispersionEdited() {
    if (!running_ || !session_) {
        return;
    }

    // Both must parse.
    float c2 = 0.0f;
    float c3 = 0.0f;
    if (!oct_win32::parseDispersion(text(c2Edit_), text(c3Edit_), c2, c3)) {
        return;
    }

    try {
        // Only queues the pair. The worker thread owns every CUDA call.
        session_->requestDispersion(c2, c3);
    } catch (const std::exception& e) {
        showMessage(widen(e.what()), true);
    }
}

void OctWin32MainWindow::onYStepsChanged() {
    applyYStepRule(true);
}

void OctWin32MainWindow::onEnFaceToggled() {
    const bool on = SendMessageW(enFaceToggle_, BM_GETCHECK, 0, 0) == BST_CHECKED;

    if (running_ && session_) {
        std::size_t excludedDepth = 0;
        std::wstring error;
        if (!oct_win32::parseExcludedDepthSamples(text(excludedDepthEdit_), session_->depthBins(),
                excludedDepth, error)) {
            // Nothing is changed: the toggle goes back to the running state.
            SendMessageW(enFaceToggle_, BM_SETCHECK, static_cast<WPARAM>(enFaceOn_ ? BST_CHECKED : BST_UNCHECKED), 0);
            showMessage(error, true);
            return;
        }
        try {
            // Only stores the request; the worker thread owns every CUDA call.
            session_->requestEnFace(on, excludedDepth);
        } catch (const std::exception& e) {
            SendMessageW(enFaceToggle_, BM_SETCHECK, static_cast<WPARAM>(enFaceOn_ ? BST_CHECKED : BST_UNCHECKED), 0);
            showMessage(widen(e.what()), true);
            return;
        }
        sessionExcludedDepth_ = excludedDepth;
    }

    enFaceOn_ = on;
    if (on) {
        // A projection is shown only once one completes with this setting.
        imageView_.clearEnFace();
    }
    // Immediate, with the B-scan already held: off restores the full view.
    imageView_.setEnFaceMode(on);
}

void OctWin32MainWindow::onExcludedDepthEdited() {
    if (!running_ || !session_) {
        // Checked at Start.
        return;
    }

    std::size_t excludedDepth = 0;
    std::wstring error;
    if (!oct_win32::parseExcludedDepthSamples(text(excludedDepthEdit_), session_->depthBins(),
            excludedDepth, error)) {
        showMessage(error, true);
        return;
    }
    if (excludedDepth == sessionExcludedDepth_) {
        return;
    }

    try {
        session_->requestEnFace(enFaceOn_, excludedDepth);
    } catch (const std::exception& e) {
        showMessage(widen(e.what()), true);
        return;
    }
    sessionExcludedDepth_ = excludedDepth;
    imageView_.clearEnFace();
}

void OctWin32MainWindow::updateCaptureEstimate() {
    if (totalDurationValue_ == nullptr) {
        return;
    }

    // The engine's calculation (via the model), the one the capture uses.
    const oct_win32::CaptureEstimateText estimate = oct_win32::captureEstimateText(readFields());
    setText(volumeDurationValue_, estimate.volumeDuration);
    setText(actualIntervalValue_, estimate.actualInterval);
    setText(totalDurationValue_, estimate.ok ? estimate.totalDuration : estimate.totalDuration +
        L"  (" + estimate.error + L")");
}

void OctWin32MainWindow::onPreviewReady() {
    // The frame owns its pixels; this thread holds the last reference while
    // the image is copied into the view, then releases it.
    const oct::OctSession::PreviewFramePtr frame = mailbox_.takePreview();
    if (!frame || frame->pixels.empty()) {
        return;
    }

    previewsDisplayed_++;
    imageView_.setFrame(*frame);
    // The preview carries the latest projection made with the current
    // settings, or none; the view copies an image only when it is new.
    if (frame->enFace) {
        imageView_.setEnFace(*frame->enFace);
    } else {
        imageView_.clearEnFace();
    }
    spectrumPlot_.setSpectrum(frame->rawSpectrum, frame->spectrumALine);
}

void OctWin32MainWindow::onSessionEvents() {
    oct_win32::SessionMailbox::Events events = mailbox_.takeEvents();

    for (const oct::OctSessionState state : events.states) {
        onSessionStateChanged(state);
    }
    if (events.hasStats) {
        onStatsReady(events.stats);
    }
    if (events.hasLog) {
        showMessage(widen(events.log), events.logWarning);
    }
    if (events.finished) {
        // May destroy the window; nothing may follow it.
        onSessionFinished(events.error);
    }
}

void OctWin32MainWindow::onStatsReady(const oct::OctSessionStats& stats) {
    processingText_ = oct_win32::processingText(stats);
    previewText_ = oct_win32::previewText(stats, previewsDisplayed_, mailbox_.previewsReplaced());
    enFaceText_ = oct_win32::enFaceText(stats);
    refreshStatsText();
}

void OctWin32MainWindow::onSessionStateChanged(oct::OctSessionState state) {
    setStatus(oct_win32::sessionStateName(state));

    if (state == oct::OctSessionState::Running && controlState_ == oct::OctControlState::Starting) {
        setControlState(oct::OctControlState::FreeRun);
    } else if (state == oct::OctSessionState::Writing) {
        setControlState(oct::OctControlState::Writing);
    }
}

void OctWin32MainWindow::onSessionFinished(const std::string& error) {
    KillTimer(hwnd_, kEventDrainTimer);

    // run() has returned and completion was its last act, so this join only
    // waits for the thread to exit.
    joinWorker();
    running_ = false;
    session_.reset();

    // Any frame still held owns its pixels; releasing it frees plain heap
    // memory and touches nothing CUDA-related.
    mailbox_.resetPreview(false);
    spectrumPlot_.clear();

    captureEnabledForRun_ = false;
    setControlState(oct::OctControlState::Idle);

    if (error.empty()) {
        setStatus(L"Idle");
    } else {
        // run() already stopped acquisition, stopped the scan, and parked the
        // galvos before throwing.
        setStatus(L"Error");
        showMessage(widen(error), true);
    }

    if (closeAfterStop_) {
        closeAfterStop_ = false;
        DestroyWindow(hwnd_);
    }
}

void OctWin32MainWindow::onClose() {
    if (!running_) {
        joinWorker();
        DestroyWindow(hwnd_);
        return;
    }

    // The window, and the mailbox the callbacks post to, stay alive until
    // the session reports completion; onSessionFinished then destroys it.
    closeAfterStop_ = true;
    EnableWindow(stopButton_, FALSE);
    setStatus(L"Stopping");
    if (session_) {
        session_->requestStop();
    }
}

LRESULT OctWin32MainWindow::handleMessage(UINT message, WPARAM wParam, LPARAM lParam) {
    switch (message) {
    case WM_CREATE:
        createControls();
        layout();
        return 0;

    case WM_SIZE:
        layout();
        return 0;

    case WM_GETMINMAXINFO: {
        MINMAXINFO* const limits = reinterpret_cast<MINMAXINFO*>(lParam);
        int minimumWidth = 0;
        int minimumHeight = 0;
        minimumWindowSize(minimumWidth, minimumHeight);
        limits->ptMinTrackSize.x = minimumWidth;
        limits->ptMinTrackSize.y = minimumHeight;
        return 0;
    }

    case WM_COMMAND: {
        const int controlId = LOWORD(wParam);
        const int notification = HIWORD(wParam);

        // Any configuration field can change the geometry, rate, volumes, or
        // interval the capture estimate depends on.
        if (notification == EN_CHANGE &&
            ((controlId >= kCalibrationEdit && controlId <= kOutputDirectoryEdit) ||
                controlId == kVolumeIntervalEdit)) {
            updateCaptureEstimate();
        }

        switch (controlId) {
        case IDOK:
            // Enter, via IsDialogMessageW. In C2 or C3 it commits the pair,
            // like QLineEdit::editingFinished; in the excluded depth it
            // commits that; elsewhere it does nothing.
            if (GetFocus() == c2Edit_ || GetFocus() == c3Edit_) {
                onDispersionEdited();
            } else if (GetFocus() == excludedDepthEdit_) {
                onExcludedDepthEdited();
            }
            return 0;
        case IDCANCEL:
            // Escape must not close the window.
            return 0;
        case kBrowseButton:
            if (notification == BN_CLICKED) {
                onBrowse();
            }
            return 0;
        case kBrowseOutputButton:
            if (notification == BN_CLICKED) {
                onBrowseOutput();
            }
            return 0;
        case kStartButton:
            if (notification == BN_CLICKED) {
                onStart();
            }
            return 0;
        case kSaveButton:
            if (notification == BN_CLICKED) {
                onSave();
            }
            return 0;
        case kStopButton:
            if (notification == BN_CLICKED) {
                onStop();
            }
            return 0;
        case kC2Edit:
        case kC3Edit:
            // Focus loss: the other half of QLineEdit::editingFinished.
            if (notification == EN_KILLFOCUS) {
                onDispersionEdited();
            }
            return 0;
        case kYStepsEdit:
            if (notification == EN_CHANGE) {
                onYStepsChanged();
            }
            return 0;
        case kEnFaceToggle:
            if (notification == BN_CLICKED) {
                onEnFaceToggled();
            }
            return 0;
        case kExcludedDepthEdit:
            if (notification == EN_KILLFOCUS) {
                onExcludedDepthEdited();
            }
            return 0;
        default:
            break;
        }
        break;
    }

    case WM_CTLCOLORSTATIC:
        // Read-only edits draw through WM_CTLCOLORSTATIC. Warnings and errors
        // are red, like the Qt message label.
        if (reinterpret_cast<HWND>(lParam) == messageEdit_ && messageIsWarning_) {
            HDC dc = reinterpret_cast<HDC>(wParam);
            SetTextColor(dc, RGB(0xB0, 0x00, 0x00));
            SetBkColor(dc, GetSysColor(COLOR_BTNFACE));
            return reinterpret_cast<LRESULT>(GetSysColorBrush(COLOR_BTNFACE));
        }
        break;

    case kSessionEventsMessage:
        onSessionEvents();
        return 0;

    case kPreviewMessage:
        onPreviewReady();
        return 0;

    case WM_TIMER:
        if (wParam == kEventDrainTimer) {
            onSessionEvents();
            return 0;
        }
        break;

    case WM_ACTIVATE:
        // A plain window does not remember which control had the keyboard
        // when it is deactivated (Qt does); restore it on reactivation.
        if (LOWORD(wParam) == WA_INACTIVE) {
            lastFocus_ = GetFocus();
        } else if (lastFocus_ != nullptr && IsWindow(lastFocus_) && IsWindowEnabled(lastFocus_)) {
            SetFocus(lastFocus_);
            return 0;
        }
        break;

    case WM_CLOSE:
        onClose();
        return 0;

    case WM_DESTROY:
        KillTimer(hwnd_, kEventDrainTimer);
        // Last resort, reached only if the window is destroyed while a run is
        // still active (the ordinary close path waits for completion). The
        // session still stops acquisition and parks before run() returns.
        if (worker_.joinable()) {
            if (session_) {
                session_->requestStop();
            }
            joinWorker();
        }
        PostQuitMessage(0);
        return 0;

    default:
        break;
    }

    return DefWindowProcW(hwnd_, message, wParam, lParam);
}

LRESULT CALLBACK OctWin32MainWindow::windowProc(HWND hwnd, UINT message, WPARAM wParam, LPARAM lParam) {
    if (message == WM_NCCREATE) {
        const CREATESTRUCTW* const create = reinterpret_cast<const CREATESTRUCTW*>(lParam);
        OctWin32MainWindow* const window = static_cast<OctWin32MainWindow*>(create->lpCreateParams);
        window->hwnd_ = hwnd;
        SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(window));
    }

    OctWin32MainWindow* const window =
        reinterpret_cast<OctWin32MainWindow*>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
    if (window == nullptr) {
        return DefWindowProcW(hwnd, message, wParam, lParam);
    }

    if (message == WM_NCDESTROY) {
        SetWindowLongPtrW(hwnd, GWLP_USERDATA, 0);
        window->hwnd_ = nullptr;
        return DefWindowProcW(hwnd, message, wParam, lParam);
    }

    return window->handleMessage(message, wParam, lParam);
}
