#pragma once

// The oct_gui_win32 control window: a Win32 reproduction of the Qt
// OctMainWindow (apps/oct_main_window.*), which is its behavioral
// specification.
//
// Two threads only:
//   the UI thread       - every HWND, control, bitmap, and paint
//   the worker thread   - OctSession::run(): acquisition, CUDA, scan output,
//                         preview, capture, and shutdown
//
// Session callbacks run on the worker. They only store into the
// SessionMailbox and post a private WM_APP message; nothing on the worker
// touches a window. The UI thread collects from the mailbox when the message
// (or, as a backstop, a timer) arrives.

#include "oct_win32_bscan_view.hpp"
#include "oct_win32_gui_model.hpp"
#include "oct_win32_spectrum_plot.hpp"

#include "oct/oct_session.hpp"
#include "oct/raw_capture.hpp"

#include <windows.h>

#include <cstdint>
#include <memory>
#include <string>
#include <thread>

class OctWin32MainWindow {
public:
    OctWin32MainWindow();
    ~OctWin32MainWindow();
    OctWin32MainWindow(const OctWin32MainWindow&) = delete;
    OctWin32MainWindow& operator=(const OctWin32MainWindow&) = delete;

    // Registers the window classes and creates the window and its controls.
    bool create(HINSTANCE instance, int showCommand);

    HWND hwnd() const noexcept { return hwnd_; }

private:
    HINSTANCE instance_ = nullptr;
    HWND hwnd_ = nullptr;
    HFONT font_ = nullptr;
    int dpi_ = 96;
    int rowHeight_ = 23;

    // Configuration inputs.
    HWND calibrationEdit_ = nullptr;
    HWND spectralSamplesEdit_ = nullptr;
    HWND activeLinesEdit_ = nullptr;
    HWND aLineRateKHzEdit_ = nullptr;
    HWND c2Edit_ = nullptr;
    HWND c3Edit_ = nullptr;
    HWND xMinEdit_ = nullptr;
    HWND xMaxEdit_ = nullptr;
    HWND xOffsetEdit_ = nullptr;
    HWND yAmplitudeEdit_ = nullptr;
    HWND yOffsetEdit_ = nullptr;
    HWND yStepsPerVolumeEdit_ = nullptr;
    HWND bScansPerYStepEdit_ = nullptr;
    HWND leadInSamplesEdit_ = nullptr;
    HWND flybackSamplesEdit_ = nullptr;
    HWND volumesToSaveEdit_ = nullptr;
    HWND outputDirectoryEdit_ = nullptr;
    HWND volumeIntervalEdit_ = nullptr;

    HWND volumeDurationValue_ = nullptr;
    HWND actualIntervalValue_ = nullptr;
    HWND totalDurationValue_ = nullptr;

    // Display: the live en face view. Usable during a run.
    HWND enFaceToggle_ = nullptr;
    HWND excludedDepthEdit_ = nullptr;

    HWND browseButton_ = nullptr;
    HWND browseOutputButton_ = nullptr;
    HWND startButton_ = nullptr;
    HWND saveButton_ = nullptr;
    HWND stopButton_ = nullptr;

    // Layout-only controls: group boxes and the row labels, in row order.
    HWND configGroup_ = nullptr;
    HWND captureGroup_ = nullptr;
    HWND statusGroup_ = nullptr;
    HWND displayGroup_ = nullptr;
    HWND configLabels_[15] = {};
    HWND captureLabels_[6] = {};
    HWND displayLabels_[1] = {};

    // Display and status.
    HWND statusLabel_ = nullptr;
    HWND statsEdit_ = nullptr;
    HWND messageEdit_ = nullptr;
    HWND tooltip_ = nullptr;
    OctWin32BScanView imageView_;
    OctWin32SpectrumPlot spectrumPlot_;

    // The control that had the keyboard when the window was deactivated.
    HWND lastFocus_ = nullptr;

    bool messageIsWarning_ = false;
    std::wstring processingText_ = L"Processing: no data yet";
    std::wstring previewText_ = L"Preview: no data yet";
    std::wstring enFaceText_ = L"En face: no data yet";

    bool enFaceOn_ = false;
    std::size_t sessionExcludedDepth_ = 0;

    // Declared before session_ so that it outlives the session, whose
    // callbacks point at it.
    oct_win32::SessionMailbox mailbox_;

    // The session and the thread running it.
    std::unique_ptr<oct::OctSession> session_;
    std::thread worker_;
    bool running_ = false;
    bool closeAfterStop_ = false;

    oct::OctControlState controlState_ = oct::OctControlState::Idle;
    bool captureEnabledForRun_ = false;

    std::uint64_t previewsDisplayed_ = 0;

    void createControls();
    HWND createLabel(const wchar_t* text);
    HWND createEdit(int controlId, const wchar_t* text);
    HWND createButton(int controlId, const wchar_t* text);
    void addTooltip(HWND control, const wchar_t* text);
    void layout();
    int scaled(int pixelsAt96Dpi) const noexcept;
    void minimumWindowSize(int& width, int& height) const;

    std::wstring text(HWND control) const;
    void setText(HWND control, const std::wstring& value);

    oct_win32::ConfigFieldText readFields() const;
    void setControlState(oct::OctControlState state);
    void setConfigEnabled(bool enabled);
    void applyYStepRule(bool configurationEnabled);
    void setStatus(const std::wstring& value);
    void showMessage(const std::wstring& value, bool warning);
    void refreshStatsText();
    void joinWorker();

    void onBrowse();
    void onBrowseOutput();
    void onStart();
    void onSave();
    void onStop();
    void onDispersionEdited();
    void onYStepsChanged();
    void onEnFaceToggled();
    void onExcludedDepthEdited();
    void updateCaptureEstimate();
    void onPreviewReady();
    void onSessionEvents();
    void onStatsReady(const oct::OctSessionStats& stats);
    void onSessionStateChanged(oct::OctSessionState state);
    // Destroys the window when a close was waiting for the run to end, so
    // nothing may touch the window after it.
    void onSessionFinished(const std::string& error);
    void onClose();

    LRESULT handleMessage(UINT message, WPARAM wParam, LPARAM lParam);
    static LRESULT CALLBACK windowProc(HWND hwnd, UINT message, WPARAM wParam, LPARAM lParam);
};
