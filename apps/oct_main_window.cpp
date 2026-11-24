#include "oct_main_window.hpp"

#include "spectrum_plot_widget.hpp"

#include <QCloseEvent>
#include <QFileDialog>
#include <QFormLayout>
#include <QFrame>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QLineEdit>
#include <QPixmap>
#include <QPushButton>
#include <QScrollArea>
#include <QVBoxLayout>
#include <QWidget>

#include <cmath>
#include <cstring>
#include <exception>
#include <initializer_list>
#include <utility>

namespace {

// The image label never shrinks the window below this.
constexpr int kMinimumImageWidth = 512;
constexpr int kMinimumImageHeight = 512;

constexpr int kMinimumStatusHeight = 180;

QString stateName(oct::OctSessionState state) {
    switch (state) {
    case oct::OctSessionState::Starting:
        return QStringLiteral("Starting");
    case oct::OctSessionState::Running:
        return QStringLiteral("Running");
    case oct::OctSessionState::Stopping:
        return QStringLiteral("Stopping");
    case oct::OctSessionState::Writing:
        return QStringLiteral("Writing dataset");
    case oct::OctSessionState::Stopped:
        return QStringLiteral("Stopped");
    }
    return QStringLiteral("Unknown");
}

} // namespace

OctMainWindow::OctMainWindow(QWidget* parent) : QMainWindow(parent) {
    buildUi();

    // Auto connections: the emitting thread is the worker, the receiver lives
    // here, so Qt queues these onto the GUI thread.
    connect(this, &OctMainWindow::previewReady, this, &OctMainWindow::onPreviewReady);
    connect(this, &OctMainWindow::statsReady, this, &OctMainWindow::onStatsReady);
    connect(this, &OctMainWindow::sessionLog, this, &OctMainWindow::onSessionLog);
    connect(this, &OctMainWindow::sessionStateChanged, this, &OctMainWindow::onSessionStateChanged);
    connect(this, &OctMainWindow::sessionFinished, this, &OctMainWindow::onSessionFinished);
}

OctMainWindow::~OctMainWindow() {
    // Last resort only: closeEvent() is the ordinary path and has already
    // stopped and joined.
    // if a std::thread object is destroyed while it is still joinable, the program calls: std::terminate()
    // which abrupty ends the program which we want to avoid.
    if (session_) {
        session_->requestStop();
    }

    joinWorker();
}

void OctMainWindow::buildUi() {
    setWindowTitle(QStringLiteral("OCT Control"));

    QWidget* const central = new QWidget(this);
    QHBoxLayout* const rootLayout = new QHBoxLayout(central);

    // --- Left: configuration, controls, status ---------------------------
    QWidget* const leftPanel = new QWidget(central);
    QVBoxLayout* const leftLayout = new QVBoxLayout(leftPanel);

    QGroupBox* const configBox = new QGroupBox(QStringLiteral("Configuration"), leftPanel);
    QFormLayout* const configLayout = new QFormLayout(configBox);

    calibrationEdit_ = new QLineEdit(configBox);
    browseButton_ = new QPushButton(QStringLiteral("Browse"), configBox);
    QWidget* const calibrationRow = new QWidget(configBox);
    QHBoxLayout* const calibrationLayout = new QHBoxLayout(calibrationRow);
    calibrationLayout->setContentsMargins(0, 0, 0, 0);
    calibrationLayout->addWidget(calibrationEdit_);
    calibrationLayout->addWidget(browseButton_);
    configLayout->addRow(QStringLiteral("Calibration:"), calibrationRow);

    // Defaults match the tested 250 kHz repeated B-scan configuration.
    spectralSamplesEdit_ = new QLineEdit(QStringLiteral("2048"), configBox);
    activeLinesEdit_ = new QLineEdit(QStringLiteral("1024"), configBox);
    aLineRateKHzEdit_ = new QLineEdit(QStringLiteral("250"), configBox);
    c2Edit_ = new QLineEdit(QStringLiteral("0"), configBox);
    c3Edit_ = new QLineEdit(QStringLiteral("0"), configBox);
    xMinEdit_ = new QLineEdit(QStringLiteral("-1.5"), configBox);
    xMaxEdit_ = new QLineEdit(QStringLiteral("1.5"), configBox);
    yAmplitudeEdit_ = new QLineEdit(QStringLiteral("1.0"), configBox);
    xOffsetEdit_ = new QLineEdit(QStringLiteral("0.0"), configBox);
    yOffsetEdit_ = new QLineEdit(QStringLiteral("0.0"), configBox);
    yStepsPerVolumeEdit_ = new QLineEdit(QStringLiteral("1"), configBox);
    bScansPerYStepEdit_ = new QLineEdit(QStringLiteral("1"), configBox);
    leadInSamplesEdit_ = new QLineEdit(QStringLiteral("0"), configBox);
    flybackSamplesEdit_ = new QLineEdit(QStringLiteral("150"), configBox);

    configLayout->addRow(QStringLiteral("Spectral samples:"), spectralSamplesEdit_);
    configLayout->addRow(QStringLiteral("Active A-lines:"), activeLinesEdit_);
#if defined(_WIN32)
    // A Qt build on the Windows workstation drives Sapera, where the rate is
    // programmed rather than declared.
    aLineRateKHzEdit_->setToolTip(QStringLiteral(
        "On the Windows workstation the value programs the Sapera internal line-trigger "
        "frequency (whole hertz), which the strobe carries to /Dev1/PFI8, the NI-DAQmx sample "
        "clock. The same value is used for the B-scan rate and preview schedule, so it must "
        "match the clock measured on PFI8."));
#else
    aLineRateKHzEdit_->setToolTip(QStringLiteral(
        "The camera A-line rate you have already configured externally with BitFlow "
        "SimpleCom (w tper / w tint). This field does not program the camera. The engine "
        "uses it only to work out the physical B-scan rate and which B-scans to preview, "
        "so a value that disagrees with the camera makes those figures wrong."));
#endif
    configLayout->addRow(QStringLiteral("A-line rate (kHz):"), aLineRateKHzEdit_);
    configLayout->addRow(QStringLiteral("C2:"), c2Edit_);
    configLayout->addRow(QStringLiteral("C3:"), c3Edit_);
    configLayout->addRow(QStringLiteral("X min (V):"), xMinEdit_);
    configLayout->addRow(QStringLiteral("X max (V):"), xMaxEdit_);
    xOffsetEdit_->setToolTip(QStringLiteral(
        "Added to every commanded X voltage, including the lead-in and the flyback. "
        "It translates the scan centre and leaves its span unchanged, so the active "
        "sweep runs from X min + offset to X max + offset. The galvos still park at 0 V."));
    configLayout->addRow(QStringLiteral("X offset (V):"), xOffsetEdit_);
    configLayout->addRow(QStringLiteral("Y amplitude (V):"), yAmplitudeEdit_);
    yOffsetEdit_->setToolTip(QStringLiteral(
        "Added to every commanded Y voltage. It translates the scan centre and leaves "
        "its span unchanged, so a volume covers offset +/- Y amplitude and a single Y "
        "step sits at the offset. The galvos still park at 0 V."));
    configLayout->addRow(QStringLiteral("Y offset (V):"), yOffsetEdit_);
    configLayout->addRow(QStringLiteral("Y steps per volume:"), yStepsPerVolumeEdit_);
    bScansPerYStepEdit_->setToolTip(QStringLiteral(
        "Repeated B-scans at each Y position. Only meaningful with more than one Y step."));
    configLayout->addRow(QStringLiteral("B-scans per Y step:"), bScansPerYStepEdit_);
    leadInSamplesEdit_->setToolTip(QStringLiteral(
        "Camera lines acquired before the active sweep, so X is already moving at the "
        "imaging velocity at X min. Acquired but never reconstructed or saved. "
        "0 starts the sweep at X min."));
    configLayout->addRow(QStringLiteral("Lead-in samples:"), leadInSamplesEdit_);
    configLayout->addRow(QStringLiteral("Flyback samples:"), flybackSamplesEdit_);
    leftLayout->addWidget(configBox);

    // --- Capture ----------------------------------------------------------
    QGroupBox* const captureBox = new QGroupBox(QStringLiteral("Capture"), leftPanel);
    QFormLayout* const captureLayout = new QFormLayout(captureBox);

    volumesToSaveEdit_ = new QLineEdit(QStringLiteral("0"), captureBox);
    outputDirectoryEdit_ = new QLineEdit(captureBox);
    browseOutputButton_ = new QPushButton(QStringLiteral("Browse..."), captureBox);

    QWidget* const outputRow = new QWidget(captureBox);
    QHBoxLayout* const outputLayout = new QHBoxLayout(outputRow);
    outputLayout->setContentsMargins(0, 0, 0, 0);
    outputLayout->addWidget(outputDirectoryEdit_);
    outputLayout->addWidget(browseOutputButton_);

    volumesToSaveEdit_->setToolTip(QStringLiteral("0 disables raw capture for the run."));
    captureLayout->addRow(QStringLiteral("Volumes to save:"), volumesToSaveEdit_);
    captureLayout->addRow(QStringLiteral("Output location:"), outputRow);

    volumeIntervalEdit_ = new QLineEdit(QStringLiteral("0"), captureBox);
    volumeIntervalEdit_->setToolTip(QStringLiteral(
        "Minimum time from the end of one saved volume to the start of the next; 0 saves "
        "consecutive volumes. Rounded up to whole volumes: scanning and the preview continue "
        "between saved volumes, which always start at the first Y step."));
    captureLayout->addRow(QStringLiteral("Volume interval (s):"), volumeIntervalEdit_);

    volumeDurationLabel_ = new QLabel(QStringLiteral("—"), captureBox);
    actualIntervalLabel_ = new QLabel(QStringLiteral("—"), captureBox);
    totalDurationLabel_ = new QLabel(QStringLiteral("—"), captureBox);
    totalDurationLabel_->setToolTip(QStringLiteral(
        "From the start of the first saved volume to the end of the last. Excludes the wait "
        "for the first volume boundary and file writing."));
    captureLayout->addRow(QStringLiteral("Volume duration (s):"), volumeDurationLabel_);
    captureLayout->addRow(QStringLiteral("Actual volume interval (s):"), actualIntervalLabel_);
    captureLayout->addRow(QStringLiteral("Estimated total duration (s):"), totalDurationLabel_);
    leftLayout->addWidget(captureBox);

    QWidget* const buttonRow = new QWidget(leftPanel);
    QHBoxLayout* const buttonLayout = new QHBoxLayout(buttonRow);
    buttonLayout->setContentsMargins(0, 0, 0, 0);
    startButton_ = new QPushButton(QStringLiteral("Start"), buttonRow);
    saveButton_ = new QPushButton(QStringLiteral("Save"), buttonRow);
    stopButton_ = new QPushButton(QStringLiteral("Stop"), buttonRow);
    saveButton_->setToolTip(QStringLiteral(
        "Records the configured volumes, starting at the next complete volume, "
        "then stops Free Run and writes the dataset."));
    buttonLayout->addWidget(startButton_);
    buttonLayout->addWidget(saveButton_);
    buttonLayout->addWidget(stopButton_);
    leftLayout->addWidget(buttonRow);

    QGroupBox* const statusBox = new QGroupBox(QStringLiteral("Status"), leftPanel);
    QVBoxLayout* const statusBoxLayout = new QVBoxLayout(statusBox);

    QScrollArea* const statusScroll = new QScrollArea(statusBox);
    statusScroll->setWidgetResizable(true);
    statusScroll->setVerticalScrollBarPolicy(Qt::ScrollBarAsNeeded);
    statusScroll->setHorizontalScrollBarPolicy(Qt::ScrollBarAsNeeded);
    statusScroll->setFrameShape(QFrame::NoFrame);
    statusScroll->setMinimumHeight(kMinimumStatusHeight);

    QWidget* const statusContent = new QWidget(statusScroll);
    QVBoxLayout* const statusLayout = new QVBoxLayout(statusContent);
    statusLayout->setContentsMargins(0, 0, 0, 0);
    statusLabel_ = new QLabel(QStringLiteral("Idle"), statusContent);
    processingLabel_ = new QLabel(QStringLiteral("Processing: no data yet"), statusContent);
    previewLabel_ = new QLabel(QStringLiteral("Preview: no data yet"), statusContent);
    messageLabel_ = new QLabel(QString(), statusContent);
    processingLabel_->setTextInteractionFlags(Qt::TextSelectableByMouse);
    messageLabel_->setWordWrap(true);
    statusLayout->addWidget(statusLabel_);
    statusLayout->addWidget(processingLabel_);
    statusLayout->addWidget(previewLabel_);
    statusLayout->addWidget(messageLabel_);
    statusLayout->addStretch(1);

    statusScroll->setWidget(statusContent);
    statusBoxLayout->addWidget(statusScroll);

    leftLayout->addWidget(statusBox, 1);
    leftPanel->setMaximumWidth(420);
    rootLayout->addWidget(leftPanel);

    imageLabel_ = new QLabel(central);
    imageLabel_->setMinimumSize(kMinimumImageWidth, kMinimumImageHeight);
    imageLabel_->setAlignment(Qt::AlignCenter);
    imageLabel_->setText(QStringLiteral("Live B-scan"));
    imageLabel_->setStyleSheet(QStringLiteral("background-color: #101010; color: #808080;"));
    rootLayout->addWidget(imageLabel_, 7);

    spectrumPlot_ = new SpectrumPlotWidget(central);
    rootLayout->addWidget(spectrumPlot_, 3);

    setCentralWidget(central);

    // editingFinished fires on Enter or focus-out
    connect(c2Edit_, &QLineEdit::editingFinished, this, &OctMainWindow::onDispersionEdited);
    connect(c3Edit_, &QLineEdit::editingFinished, this, &OctMainWindow::onDispersionEdited);
    connect(yStepsPerVolumeEdit_, &QLineEdit::textChanged, this, &OctMainWindow::onYStepsChanged);

    // Every field that can change the geometry, rate, volumes, or interval
    // recalculates the estimate.
    for (QLineEdit* const edit : {spectralSamplesEdit_, activeLinesEdit_, aLineRateKHzEdit_, xMinEdit_,
             xMaxEdit_, xOffsetEdit_, yAmplitudeEdit_, yOffsetEdit_, yStepsPerVolumeEdit_,
             bScansPerYStepEdit_, leadInSamplesEdit_, flybackSamplesEdit_, volumesToSaveEdit_,
             volumeIntervalEdit_}) {
        connect(edit, &QLineEdit::textChanged, this, &OctMainWindow::updateCaptureEstimate);
    }
    connect(browseButton_, &QPushButton::clicked, this, &OctMainWindow::onBrowse);
    connect(browseOutputButton_, &QPushButton::clicked, this, &OctMainWindow::onBrowseOutput);
    connect(startButton_, &QPushButton::clicked, this, &OctMainWindow::onStart);
    connect(saveButton_, &QPushButton::clicked, this, &OctMainWindow::onSave);
    connect(stopButton_, &QPushButton::clicked, this, &OctMainWindow::onStop);

    setControlState(oct::OctControlState::Idle);
    updateCaptureEstimate();
}

void OctMainWindow::updateCaptureEstimate() {
    oct::OctSessionConfig config;
    QString error;
    bool ok = readConfig(config, error, false);

    oct::VolumeIntervalSchedule schedule;
    if (ok) {
        try {
            // The engine's calculation, the same one the capture uses.
            schedule = oct::volumeIntervalScheduleFor(config);
        } catch (const std::exception& e) {
            error = QString::fromUtf8(e.what());
            ok = false;
        }
    }

    if (!ok) {
        for (QLabel* const label : {volumeDurationLabel_, actualIntervalLabel_, totalDurationLabel_}) {
            label->setText(QStringLiteral("—"));
        }
        volumeDurationLabel_->setToolTip(error);
        actualIntervalLabel_->setToolTip(error);
        return;
    }

    volumeDurationLabel_->setToolTip(QString());
    actualIntervalLabel_->setToolTip(QString());
    volumeDurationLabel_->setText(QString::number(schedule.volumeDurationSeconds, 'f', 6));
    actualIntervalLabel_->setText(QStringLiteral("%1 (%2 skipped volume(s))")
        .arg(schedule.actualIntervalSeconds, 0, 'f', 6)
        .arg(static_cast<qulonglong>(schedule.skippedVolumesPerInterval)));
    totalDurationLabel_->setText(QString::number(schedule.estimatedTotalSeconds, 'f', 6));
}

void OctMainWindow::onBrowse() {
    const QString path = QFileDialog::getOpenFileName(this, QStringLiteral("Select calibration CSV"),
        calibrationEdit_->text(), QStringLiteral("CSV files (*.csv);;All files (*)"));
    if (!path.isEmpty()) {
        calibrationEdit_->setText(path);
    }
}

void OctMainWindow::onBrowseOutput() {
    const QString path = QFileDialog::getExistingDirectory(this,
        QStringLiteral("Select the capture output directory"), outputDirectoryEdit_->text());
    if (!path.isEmpty()) {
        outputDirectoryEdit_->setText(path);
    }
}

bool OctMainWindow::readConfig(oct::OctSessionConfig& config, QString& error, bool requireCalibration) const {
    const QString calibration = calibrationEdit_->text().trimmed();
    if (calibration.isEmpty() && requireCalibration) {
        error = QStringLiteral("A calibration file is required.");
        return false;
    }

    config.calibrationPath = calibration.toStdString();

    struct SizeField {
        const QLineEdit* edit;
        const char* name;
        std::size_t* target;
    };

    const SizeField sizeFields[] = {
        {spectralSamplesEdit_, "Spectral samples", &config.spectralSamples},
        {activeLinesEdit_, "Active A-lines", &config.activeLines},
        {yStepsPerVolumeEdit_, "Y steps per volume", &config.yStepsPerVolume},
        {bScansPerYStepEdit_, "B-scans per Y step", &config.bScansPerYStep},
        {leadInSamplesEdit_, "Lead-in samples", &config.leadInSamples},
        {flybackSamplesEdit_, "Flyback samples", &config.flybackSamples},
        {volumesToSaveEdit_, "Volumes to save", &config.volumesToSave},
    };

    for (const SizeField& field : sizeFields) {
        bool ok = false;
        const qulonglong value = field.edit->text().trimmed().toULongLong(&ok);
        if (!ok) {
            error = QStringLiteral("%1 must be a whole number.").arg(QString::fromUtf8(field.name));
            return false;
        }

        *field.target = static_cast<std::size_t>(value);
    }

    struct DoubleField {
        const QLineEdit* edit;
        const char* name;
        double* target;
    };
    const DoubleField doubleFields[] = {
        {xMinEdit_, "X min", &config.xMinVolts},
        {xMaxEdit_, "X max", &config.xMaxVolts},
        {yAmplitudeEdit_, "Y amplitude", &config.yAmplitudeVolts},
        {xOffsetEdit_, "X offset", &config.xOffsetVolts},
        {yOffsetEdit_, "Y offset", &config.yOffsetVolts},
    };

    for (const DoubleField& field : doubleFields) {
        bool ok = false;
        const double value = field.edit->text().trimmed().toDouble(&ok);
        if (!ok) {
            error = QStringLiteral("%1 must be a number.").arg(QString::fromUtf8(field.name));
            return false;
        }
        *field.target = value;
    }

    bool rateOk = false;
    const double aLineRateKHz = aLineRateKHzEdit_->text().trimmed().toDouble(&rateOk);
    if (!rateOk) {
        error = QStringLiteral("A-line rate must be a number, in kHz.");
        return false;
    }

    config.aLineRateHz = aLineRateKHz * 1000.0;

    bool c2Ok = false;
    const double c2 = c2Edit_->text().trimmed().toDouble(&c2Ok);
    bool c3Ok = false;
    const double c3 = c3Edit_->text().trimmed().toDouble(&c3Ok);
    if (!c2Ok || !c3Ok) {
        error = QStringLiteral("C2 and C3 must be numbers.");
        return false;
    }

    config.c2 = static_cast<float>(c2);
    config.c3 = static_cast<float>(c3);

    bool intervalOk = false;
    const double volumeInterval = volumeIntervalEdit_->text().trimmed().toDouble(&intervalOk);
    if (!intervalOk) {
        error = QStringLiteral("Volume interval must be a number, in seconds.");
        return false;
    }
    config.volumeIntervalSeconds = volumeInterval;

    config.outputDirectory = outputDirectoryEdit_->text().trimmed().toStdString();
    return true;
}

void OctMainWindow::setConfigEnabled(bool enabled) {
    calibrationEdit_->setEnabled(enabled);
    browseButton_->setEnabled(enabled);
    spectralSamplesEdit_->setEnabled(enabled);
    activeLinesEdit_->setEnabled(enabled);
    aLineRateKHzEdit_->setEnabled(enabled);
    xMinEdit_->setEnabled(enabled);
    xMaxEdit_->setEnabled(enabled);
    yAmplitudeEdit_->setEnabled(enabled);
    xOffsetEdit_->setEnabled(enabled);
    yOffsetEdit_->setEnabled(enabled);
    yStepsPerVolumeEdit_->setEnabled(enabled);
    leadInSamplesEdit_->setEnabled(enabled);
    flybackSamplesEdit_->setEnabled(enabled);
    volumesToSaveEdit_->setEnabled(enabled);
    volumeIntervalEdit_->setEnabled(enabled);
    outputDirectoryEdit_->setEnabled(enabled);
    browseOutputButton_->setEnabled(enabled);

    applyYStepRule(enabled);
}

void OctMainWindow::applyYStepRule(bool configurationEnabled) {
    bool ok = false;
    const qulonglong ySteps = yStepsPerVolumeEdit_->text().trimmed().toULongLong(&ok);
    const bool volumetric = ok && ySteps > 1;

    if (!volumetric) {
        bScansPerYStepEdit_->setText(QStringLiteral("1"));
    }

    bScansPerYStepEdit_->setEnabled(configurationEnabled && volumetric);
}

void OctMainWindow::onDispersionEdited() {
    if (!running_ || !session_) {
        return;
    }

    // Both must parse
    bool c2Ok = false;
    const double c2 = c2Edit_->text().trimmed().toDouble(&c2Ok);
    bool c3Ok = false;
    const double c3 = c3Edit_->text().trimmed().toDouble(&c3Ok);
    if (!c2Ok || !c3Ok) {
        return;
    }

    try {
        // Only queues the pair. The worker thread owns every CUDA call.
        session_->requestDispersion(static_cast<float>(c2), static_cast<float>(c3));
    } catch (const std::exception& e) {
        showMessage(QString::fromUtf8(e.what()), true);
    }
}

void OctMainWindow::onYStepsChanged() {
    applyYStepRule(true);
}

void OctMainWindow::setControlState(oct::OctControlState state) {
    controlState_ = state;
    const oct::OctControlEnables enables = oct::controlEnablesFor(state, captureEnabledForRun_);
    startButton_->setEnabled(enables.start);
    saveButton_->setEnabled(enables.save);
    stopButton_->setEnabled(enables.stop);
    setConfigEnabled(enables.configuration);
}

void OctMainWindow::setStatus(const QString& text) {
    statusLabel_->setText(QStringLiteral("Status: %1").arg(text));
}

void OctMainWindow::showMessage(const QString& text, bool warning) {
    messageLabel_->setStyleSheet(warning ? QStringLiteral("color: #b00000;") : QString());
    messageLabel_->setText(text);
}

void OctMainWindow::joinWorker() {
    if (worker_.joinable()) {
        worker_.join();
    }
}

void OctMainWindow::onStart() {
    if (running_) {
        return;
    }

    oct::OctSessionConfig config;
    QString error;
    if (!readConfig(config, error)) {
        showMessage(error, true);
        return;
    }

    try {
        session_.reset(new oct::OctSession(config));
    } catch (const std::exception& e) {
        showMessage(QString::fromUtf8(e.what()), true);
        setStatus(QStringLiteral("Error"));
        session_.reset();
        return;
    }

    // Any previous run's worker has already been joined in onSessionFinished.
    joinWorker();

    previewsDisplayed_ = 0;
    previewsReplaced_ = 0;
    {
        std::lock_guard<std::mutex> lock(previewMutex_);
        latestPreview_.reset();
        previewNotificationPending_ = false;
    }

    spectrumPlot_->clear();

    // Every callback below runs on the worker thread, so each one only hands
    // over through a queued signal and returns.
    session_->setStateCallback([this](oct::OctSessionState state) {
        emit sessionStateChanged(static_cast<int>(state));
    });

    session_->setStatsCallback([this](const oct::OctSessionStats& stats) {
        emit statsReady(stats);
    });

    session_->setLogCallback([this](oct::OctLogLevel level, const std::string& message) {
        emit sessionLog(QString::fromStdString(message), level == oct::OctLogLevel::Warning);
    });

    session_->setPreviewCallback([this](oct::OctSession::PreviewFramePtr frame) {
        {
            std::lock_guard<std::mutex> lock(previewMutex_);
            if (latestPreview_) {
                previewsReplaced_++;
            }

            latestPreview_ = std::move(frame);
            if (previewNotificationPending_) {
                return;
            }

            previewNotificationPending_ = true;
        }

        emit previewReady();
    });

    captureEnabledForRun_ = oct::rawCaptureEnabled(config);

    setControlState(oct::OctControlState::Starting);
    showMessage(QString(), false);
    setStatus(QStringLiteral("Starting"));
    running_ = true;

    // Nothing here touches Qt: the thread only runs the session and reports the outcome through a queued signal.
    auto workerFunction = [this]() {
        QString failure;
        try {
            session_->run();
        } catch (const std::exception& e) {
            failure = QString::fromUtf8(e.what());
        } catch (...) {
            failure = QStringLiteral("unknown session failure");
        }

        emit sessionFinished(failure);
    };

    worker_ = std::thread(workerFunction);
}

void OctMainWindow::onSave() {
    if (!running_ || controlState_ != oct::OctControlState::FreeRun) {
        return;
    }

    if (session_) {
        session_->requestSave();
    }

    setControlState(oct::OctControlState::Armed);
}

void OctMainWindow::onStop() {
    if (!running_) {
        return;
    }

    stopButton_->setEnabled(false);
    setStatus(QStringLiteral("Stopping"));
    if (session_) {
        session_->requestStop();
    }
}

void OctMainWindow::onPreviewReady() {
    std::shared_ptr<const oct::OctPreviewFrame> frame;
    {
        std::lock_guard<std::mutex> lock(previewMutex_);
        frame = std::move(latestPreview_);
        latestPreview_.reset();
        previewNotificationPending_ = false;
    }

    if (!frame || frame->pixels.empty()) {
        return;
    }

    const QImage image(frame->pixels.data(), static_cast<int>(frame->width),
        static_cast<int>(frame->height), static_cast<int>(frame->bytesPerLine),
        QImage::Format_Grayscale8);

    // Qt-owned from here on.
    const QPixmap pixmap = QPixmap::fromImage(image);

    previewsDisplayed_++;
    imageLabel_->setPixmap(pixmap.scaled(imageLabel_->size(), Qt::KeepAspectRatio, Qt::FastTransformation));

    spectrumPlot_->setSpectrum(frame->rawSpectrum, frame->spectrumALine);
}

void OctMainWindow::onStatsReady(oct::OctSessionStats stats) {
    processingLabel_->setText(QStringLiteral(
        "Processing:\n"
        "  interval: %1 frames (%2)\n"
        "  frames: %3\n"
        "  missed: %4\n"
        "  processing mean: %5 ms\n"
        "  CPU capacity: %6 B-scans/s\n"
        "  GPU processing: %7 ms\n"
        "  GPU capacity: %8 B-scans/s\n"
        "    background: %9 ms\n"
        "    preprocessing: %10 ms\n"
        "    FFT: %11 ms\n"
        "    image formation: %12 ms\n"
        "    conversion amortized: %13 ms / B-scan\n"
        "  max:  %14 ms\n"
        "  p95:  %15 ms\n"
        "  p99:  %16 ms")
        .arg(stats.intervalFrames)
        .arg(stats.intervalComplete ? QStringLiteral("complete") : QStringLiteral("partial"))
        .arg(stats.processedFrames)
        .arg(stats.droppedFrames)
        .arg(stats.processingMeanMs, 0, 'f', 3)
        .arg(std::llround(stats.cpuProcessingRateBScansPerSecond()))
        .arg(stats.gpuProcessingMeanMs(), 0, 'f', 3)
        .arg(std::llround(stats.gpuProcessingRateBScansPerSecond()))
        .arg(stats.backgroundMeanMs, 0, 'f', 3)
        .arg(stats.spectralPreprocessingMeanMs, 0, 'f', 3)
        .arg(stats.fftMeanMs, 0, 'f', 3)
        .arg(stats.imageFormationMeanMs, 0, 'f', 3)
        .arg(stats.previewConversionAmortizedMeanMs, 0, 'f', 3)
        .arg(stats.processingMaxMs, 0, 'f', 3)
        .arg(stats.processingP95Ms, 0, 'f', 3)
        .arg(stats.processingP99Ms, 0, 'f', 3));

    previewLabel_->setText(QStringLiteral(
        "Preview:\n"
        "  B-scan rate: %1 Hz\n"
        "  target rate: %2 Hz\n"
        "  actual rate: %3 Hz\n"
        "  generated: %4 (%5 this interval)\n"
        "  displayed: %6\n"
        "  replaced: %7\n"
        "  conversion mean: %8 ms / preview\n"
        "  D2H mean: %9 ms / preview\n"
        "  host prep mean: %10 ms")
        .arg(stats.nominalBScanRateHz, 0, 'f', 1)
        .arg(stats.previewTargetRateHz, 0, 'f', 1)
        .arg(stats.previewRateHz, 0, 'f', 1)
        .arg(stats.previewsGenerated)
        .arg(stats.intervalPreviews)
        .arg(previewsDisplayed_)
        .arg(previewsReplaced_)
        .arg(stats.previewConversionMeanMs, 0, 'f', 3)
        .arg(stats.previewDownloadMeanMs, 0, 'f', 3)
        .arg(stats.previewHostFrameMeanMs, 0, 'f', 3));
}

void OctMainWindow::onSessionLog(QString message, bool warning) {
    showMessage(message, warning);
}

void OctMainWindow::onSessionStateChanged(int state) {
    const oct::OctSessionState sessionState = static_cast<oct::OctSessionState>(state);
    setStatus(stateName(sessionState));

    if (sessionState == oct::OctSessionState::Running && controlState_ == oct::OctControlState::Starting) {
        setControlState(oct::OctControlState::FreeRun);
    } else if (sessionState == oct::OctSessionState::Writing) {
        setControlState(oct::OctControlState::Writing);
    }
}

void OctMainWindow::onSessionFinished(QString error) {
    joinWorker();
    running_ = false;
    session_.reset();

    // Any frame still held owns its own pixels, so releasing it frees plain
    // heap memory and touches nothing CUDA-related.
    {
        std::lock_guard<std::mutex> lock(previewMutex_);
        latestPreview_.reset();
        previewNotificationPending_ = false;
    }

    spectrumPlot_->clear();

    captureEnabledForRun_ = false;
    setControlState(oct::OctControlState::Idle);

    if (error.isEmpty()) {
        setStatus(QStringLiteral("Idle"));
    } else {
        // run() already stopped BitFlow, stopped the MCC scan, and parked the
        // galvos before throwing.
        setStatus(QStringLiteral("Error"));
        showMessage(error, true);
    }

    if (closeAfterStop_) {
        closeAfterStop_ = false;
        close();
    }
}

void OctMainWindow::closeEvent(QCloseEvent* event) {
    if (!running_) {
        joinWorker();
        event->accept();
        return;
    }

    closeAfterStop_ = true;
    stopButton_->setEnabled(false);
    setStatus(QStringLiteral("Stopping"));
    if (session_) {
        session_->requestStop();
    }

    event->ignore();
}
