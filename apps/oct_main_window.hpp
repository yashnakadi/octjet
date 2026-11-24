#pragma once

#include "oct/oct_session.hpp"

#include <QImage>
#include <QMainWindow>
#include <QString>

#include <cstdint>
#include <memory>
#include <mutex>
#include <thread>

class QCloseEvent;
class QLabel;
class SpectrumPlotWidget;
class QLineEdit;
class QPushButton;

Q_DECLARE_METATYPE(oct::OctSessionStats)

// The OCT control window.
//
// Two threads only:
//   the Qt GUI thread       - widgets, image display, status
//   the OCT worker thread   - OctSession::run(): BitFlow, CUDA, MCC, preview
class OctMainWindow : public QMainWindow {
    Q_OBJECT

public:
    explicit OctMainWindow(QWidget* parent = nullptr);
    ~OctMainWindow() override;

protected:
    void closeEvent(QCloseEvent* event) override;

signals:
    void previewReady();
    void statsReady(oct::OctSessionStats stats);
    void sessionLog(QString message, bool warning);
    void sessionStateChanged(int state);
    void sessionFinished(QString error);

private slots:
    void onDispersionEdited();
    void onYStepsChanged();
    void updateCaptureEstimate();
    void onBrowse();
    void onBrowseOutput();
    void onStart();
    void onSave();
    void onStop();
    void onPreviewReady();
    void onStatsReady(oct::OctSessionStats stats);
    void onSessionLog(QString message, bool warning);
    void onSessionStateChanged(int state);
    void onSessionFinished(QString error);

private:
    // Configuration inputs.
    QLineEdit* calibrationEdit_ = nullptr;
    QLineEdit* spectralSamplesEdit_ = nullptr;
    QLineEdit* activeLinesEdit_ = nullptr;
    QLineEdit* aLineRateKHzEdit_ = nullptr;
    QLineEdit* leadInSamplesEdit_ = nullptr;
    QLineEdit* c2Edit_ = nullptr;
    QLineEdit* c3Edit_ = nullptr;
    QLineEdit* xMinEdit_ = nullptr;
    QLineEdit* xMaxEdit_ = nullptr;
    QLineEdit* yAmplitudeEdit_ = nullptr;
    QLineEdit* xOffsetEdit_ = nullptr;
    QLineEdit* yOffsetEdit_ = nullptr;
    QLineEdit* yStepsPerVolumeEdit_ = nullptr;
    QLineEdit* bScansPerYStepEdit_ = nullptr;
    QLineEdit* flybackSamplesEdit_ = nullptr;
    QLineEdit* volumesToSaveEdit_ = nullptr;
    QLineEdit* outputDirectoryEdit_ = nullptr;
    QLineEdit* volumeIntervalEdit_ = nullptr;

    // The engine's volume-interval schedule for the current fields.
    QLabel* volumeDurationLabel_ = nullptr;
    QLabel* actualIntervalLabel_ = nullptr;
    QLabel* totalDurationLabel_ = nullptr;

    QPushButton* browseButton_ = nullptr;
    QPushButton* browseOutputButton_ = nullptr;
    QPushButton* startButton_ = nullptr;
    QPushButton* saveButton_ = nullptr;
    QPushButton* stopButton_ = nullptr;

    // Display and status.
    QLabel* imageLabel_ = nullptr;
    SpectrumPlotWidget* spectrumPlot_ = nullptr;
    QLabel* statusLabel_ = nullptr;
    QLabel* processingLabel_ = nullptr;
    QLabel* previewLabel_ = nullptr;
    QLabel* messageLabel_ = nullptr;

    // The session and the thread running it.
    std::unique_ptr<oct::OctSession> session_;
    std::thread worker_;
    bool running_ = false;
    bool closeAfterStop_ = false;

    // Which controls are usable.
    oct::OctControlState controlState_ = oct::OctControlState::Idle;

    // Taken from the parsed configuration when the run starts.
    bool captureEnabledForRun_ = false;

    // Latest-frame handoff. Each preview owns its pixels and shares nothing
    // with CUDA, pinned memory, or the session, so the only shared state is
    // one shared_ptr and one flag.
    //
    // Replacing latestPreview_ drops the older unshown frame, which keeps the
    // Qt event queue from accumulating 1 MiB images.
    std::mutex previewMutex_;
    std::shared_ptr<const oct::OctPreviewFrame> latestPreview_;
    bool previewNotificationPending_ = false;
    std::uint64_t previewsDisplayed_ = 0;
    std::uint64_t previewsReplaced_ = 0;

    void buildUi();
    // `requireCalibration` is false only for the capture estimate, which
    // needs the geometry but not a calibration file.
    bool readConfig(oct::OctSessionConfig& config, QString& error, bool requireCalibration = true) const;
    void setControlState(oct::OctControlState state);
    void setConfigEnabled(bool enabled);
    void applyYStepRule(bool configurationEnabled);
    void setStatus(const QString& text);
    void showMessage(const QString& text, bool warning);
    void joinWorker();
};
