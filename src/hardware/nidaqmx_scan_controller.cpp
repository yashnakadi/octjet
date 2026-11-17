// NI-DAQmx galvo output for the Windows workstation. Built only when
// OCT_ENABLE_NIDAQMX=ON.

#include "oct/nidaqmx_scan_controller.hpp"

#include "oct/processing_error.hpp"

#include <NIDAQmx.h>

#include <chrono>
#include <cstdio>
#include <exception>
#include <string>
#include <thread>

namespace oct {

namespace {

// Seconds DAQmx may take to accept a buffer or an on-demand write.
constexpr float64 kWriteTimeoutSeconds = 10.0;

[[noreturn]] void throwDaqmx(const std::string& stage, int32 status) {
    char message[2048] = {0};
    (void)DAQmxGetExtendedErrorInfo(message, static_cast<uInt32>(sizeof(message)));
    throw ProcessingError("NI-DAQmx scan controller failed at " + stage + ": " +
        (message[0] != '\0' ? std::string(message) : "status " + std::to_string(static_cast<long>(status))));
}

void check(int32 status, const std::string& stage) {
    if (DAQmxFailed(status)) {
        throwDaqmx(stage, status);
    }
    if (status > 0) {
        std::fprintf(stderr, "NI-DAQmx warning %ld at %s\n", static_cast<long>(status), stage.c_str());
    }
}

TaskHandle handle(void* task) {
    return static_cast<TaskHandle>(task);
}

// An on-demand task on the two galvo channels. Cleared on destruction, which
// releases the channels for the clocked task. The outputs keep their last
// value after the task is cleared.
class StaticOutputTask {
private:
    TaskHandle task_;

public:
    explicit StaticOutputTask(const NiDaqmxScanConfig& config) : task_(nullptr) {
        check(DAQmxCreateTask("", &task_), "DAQmxCreateTask (static output)");
        try {
            check(DAQmxCreateAOVoltageChan(task_, config.aoXChannel.c_str(), "", config.aoMinVolts,
                config.aoMaxVolts, DAQmx_Val_Volts, nullptr), "DAQmxCreateAOVoltageChan (" + config.aoXChannel + ")");
            check(DAQmxCreateAOVoltageChan(task_, config.aoYChannel.c_str(), "", config.aoMinVolts,
                config.aoMaxVolts, DAQmx_Val_Volts, nullptr), "DAQmxCreateAOVoltageChan (" + config.aoYChannel + ")");
        } catch (...) {
            (void)DAQmxClearTask(task_);
            throw;
        }
    }

    ~StaticOutputTask() {
        (void)DAQmxClearTask(task_);
    }

    StaticOutputTask(const StaticOutputTask&) = delete;
    StaticOutputTask& operator=(const StaticOutputTask&) = delete;

    // The caller validates the voltages.
    void write(double xVolts, double yVolts) {
        // Not const: older NIDAQmx.h versions declare writeArray non-const.
        float64 values[2] = {xVolts, yVolts};
        int32 written = 0;
        check(DAQmxWriteAnalogF64(task_, 1, 1, kWriteTimeoutSeconds, DAQmx_Val_GroupByChannel, values,
            &written, nullptr), "DAQmxWriteAnalogF64 (static output)");
        if (written != 1) {
            throw ProcessingError("NI-DAQmx static output wrote " + std::to_string(static_cast<long>(written)) +
                " samples per channel instead of 1");
        }
    }
};

} // namespace

NiDaqmxScanController::NiDaqmxScanController(const NiDaqmxScanConfig& config, const GalvoScanParameters& scan,
    const std::vector<double>& xWaveform, const std::vector<double>& yWaveform, double maximumClockRateHz)
    : config_(config),
    plan_(makeNiDaqmxScanPlan(config, scan, xWaveform, yWaveform, maximumClockRateHz)),
    aoTask_(nullptr),
    gateTask_(nullptr),
    aoStarted_(false),
    gateStarted_(false) {
    // Every voltage, tick count, and name has been validated above. Nothing
    // below writes an output or starts a task.
    try {
        TaskHandle ao = nullptr;
        check(DAQmxCreateTask("", &ao), "DAQmxCreateTask (AO)");
        aoTask_ = ao;

        // X first, then Y: the order of the interleaved buffer.
        check(DAQmxCreateAOVoltageChan(ao, config_.aoXChannel.c_str(), "", config_.aoMinVolts, config_.aoMaxVolts,
            DAQmx_Val_Volts, nullptr), "DAQmxCreateAOVoltageChan (" + config_.aoXChannel + ")");
        check(DAQmxCreateAOVoltageChan(ao, config_.aoYChannel.c_str(), "", config_.aoMinVolts, config_.aoMaxVolts,
            DAQmx_Val_Volts, nullptr), "DAQmxCreateAOVoltageChan (" + config_.aoYChannel + ")");

        // External clock: the rate is the fastest edge rate DAQmx should
        // expect, not a rate it generates.
        check(DAQmxCfgSampClkTiming(ao, config_.sampleClockSource.c_str(), plan_.maximumClockRateHz,
            DAQmx_Val_Rising, DAQmx_Val_ContSamps, static_cast<uInt64>(plan_.samplesPerVolume)),
            "DAQmxCfgSampClkTiming (" + config_.sampleClockSource + ")");

        // One volume, repeated, as the MCC repeats its buffer.
        check(DAQmxSetWriteRegenMode(ao, DAQmx_Val_AllowRegen), "DAQmxSetWriteRegenMode");

        check(DAQmxCfgDigEdgeStartTrig(ao, config_.startTriggerSource.c_str(), DAQmx_Val_Rising),
            "DAQmxCfgDigEdgeStartTrig (AO, " + config_.startTriggerSource + ")");

        // Verify does not reserve the channels, so the static output task can
        // still use them for the ramp.
        check(DAQmxTaskControl(ao, DAQmx_Val_Task_Verify), "DAQmxTaskControl (AO verify)");

        TaskHandle gate = nullptr;
        check(DAQmxCreateTask("", &gate), "DAQmxCreateTask (gate)");
        gateTask_ = gate;

        // Idle low; high for the lead-in and active lines, low for the flyback.
        check(DAQmxCreateCOPulseChanTicks(gate, config_.counterChannel.c_str(), "", config_.counterSource.c_str(),
            DAQmx_Val_Low, static_cast<int32>(plan_.gateInitialDelayTicks),
            static_cast<int32>(plan_.gateLowTicks), static_cast<int32>(plan_.gateHighTicks)),
            "DAQmxCreateCOPulseChanTicks (" + config_.counterChannel + ", source " + config_.counterSource + ")");
        check(DAQmxCfgImplicitTiming(gate, DAQmx_Val_ContSamps, static_cast<uInt64>(plan_.samplesPerVolume)),
            "DAQmxCfgImplicitTiming (gate)");
        check(DAQmxCfgDigEdgeStartTrig(gate, config_.startTriggerSource.c_str(), DAQmx_Val_Rising),
            "DAQmxCfgDigEdgeStartTrig (gate, " + config_.startTriggerSource + ")");
        check(DAQmxTaskControl(gate, DAQmx_Val_Task_Verify), "DAQmxTaskControl (gate verify)");
    } catch (...) {
        releaseEverything();
        throw;
    }
}

NiDaqmxScanController::~NiDaqmxScanController() {
    releaseEverything();
}

void NiDaqmxScanController::releaseEverything() noexcept {
    if (gateTask_ != nullptr) {
        (void)DAQmxStopTask(handle(gateTask_));
        (void)DAQmxClearTask(handle(gateTask_));
        gateTask_ = nullptr;
        gateStarted_ = false;
    }

    const bool hadTasks = (aoTask_ != nullptr);
    if (aoTask_ != nullptr) {
        (void)DAQmxStopTask(handle(aoTask_));
        (void)DAQmxClearTask(handle(aoTask_));
        aoTask_ = nullptr;
        aoStarted_ = false;
    }

    if (hadTasks) {
        // Fallback only. Controlled parking is stopScanAndPark().
        try {
            StaticOutputTask park(config_);
            park.write(kParkedGalvoVolts, kParkedGalvoVolts);
        } catch (...) {
        }
    }
}

void NiDaqmxScanController::writeStatic(double xVolts, double yVolts) {
    validateNiDaqmxCommandVolts(config_, xVolts, yVolts);
    StaticOutputTask output(config_);
    output.write(xVolts, yVolts);
}

void NiDaqmxScanController::rampXStatic(double startVolts, double endVolts) {
    validateRampParameters(startVolts, endVolts, kParkingRampSteps);
    validateNiDaqmxCommandVolts(config_, startVolts, kParkedGalvoVolts);
    validateNiDaqmxCommandVolts(config_, endVolts, kParkedGalvoVolts);

    const std::chrono::nanoseconds stepDelay =
        std::chrono::duration_cast<std::chrono::nanoseconds>(kParkingRampDuration) /
        static_cast<long long>(kParkingRampSteps);

    // One task for the whole ramp; cleared at the end of this scope.
    StaticOutputTask output(config_);
    for (std::size_t i = 0; i < kParkingRampSteps; i++) {
        const double x = rampVoltageAt(startVolts, endVolts, i, kParkingRampSteps);
        validateNiDaqmxCommandVolts(config_, x, kParkedGalvoVolts);
        output.write(x, kParkedGalvoVolts);
        std::this_thread::sleep_for(stepDelay);
    }

    // To bypass cosine rounding, as the MCC ramp does.
    output.write(endVolts, kParkedGalvoVolts);
}

void NiDaqmxScanController::startScanFromPark() {
    if (aoStarted_) {
        return;
    }

    std::printf("Parking galvos at 0 V...\n");
    writeStatic(kParkedGalvoVolts, kParkedGalvoVolts);

    std::printf("Moving X to scan start: 0.000 -> %.3f V\n", plan_.xStartVolts);
    rampXStatic(kParkedGalvoVolts, plan_.xStartVolts);

    writeStatic(plan_.xStartVolts, kParkedGalvoVolts);

    start();
    std::printf("NI-DAQmx external-clock scan armed; waiting for the start trigger.\n");
}

void NiDaqmxScanController::start() {
    if (aoStarted_) {
        return;
    }

    int32 written = 0;
    check(DAQmxWriteAnalogF64(handle(aoTask_), static_cast<int32>(plan_.samplesPerVolume), 0, kWriteTimeoutSeconds,
        DAQmx_Val_GroupByScanNumber, plan_.interleaved.data(), &written, nullptr),
        "DAQmxWriteAnalogF64 (scan buffer)");
    if (static_cast<std::size_t>(written) != plan_.samplesPerVolume) {
        throw ProcessingError("NI-DAQmx accepted " + std::to_string(static_cast<long>(written)) + " of " +
            std::to_string(plan_.samplesPerVolume) + " AO samples per channel");
    }

    // AO, then the gate. Both then wait for the trigger.
    check(DAQmxStartTask(handle(aoTask_)), "DAQmxStartTask (AO)");
    aoStarted_ = true;

    try {
        check(DAQmxStartTask(handle(gateTask_)), "DAQmxStartTask (gate)");
        gateStarted_ = true;
    } catch (...) {
        try {
            stop();
        } catch (...) {
        }
        throw;
    }
}

void NiDaqmxScanController::stop() {
    std::exception_ptr firstFailure;

    // The gate first, so the frame grabber is held off, then the AO. Each
    // is unreserved so the static output task can park the galvos.
    if (gateStarted_) {
        gateStarted_ = false;
        try {
            check(DAQmxStopTask(handle(gateTask_)), "DAQmxStopTask (gate)");
            check(DAQmxTaskControl(handle(gateTask_), DAQmx_Val_Task_Unreserve), "DAQmxTaskControl (gate unreserve)");
        } catch (...) {
            firstFailure = std::current_exception();
        }
    }

    if (aoStarted_) {
        aoStarted_ = false;
        try {
            check(DAQmxStopTask(handle(aoTask_)), "DAQmxStopTask (AO)");
            check(DAQmxTaskControl(handle(aoTask_), DAQmx_Val_Task_Unreserve), "DAQmxTaskControl (AO unreserve)");
        } catch (...) {
            if (!firstFailure) {
                firstFailure = std::current_exception();
            }
        }
    }

    if (firstFailure) {
        std::rethrow_exception(firstFailure);
    }
}

NiDaqmxScanStatus NiDaqmxScanController::status() const {
    NiDaqmxScanStatus result;
    if (!aoStarted_) {
        return result;
    }

    // A task that stopped because of an error, an underrun included, returns
    // that error here.
    bool32 done = 0;
    check(DAQmxIsTaskDone(handle(aoTask_), &done), "DAQmxIsTaskDone (AO)");

    uInt64 generated = 0;
    check(DAQmxGetWriteTotalSampPerChanGenerated(handle(aoTask_), &generated),
        "DAQmxGetWriteTotalSampPerChanGenerated");

    result.running = (done == 0);
    result.currentScanCount = static_cast<unsigned long long>(generated);
    result.currentTotalCount = static_cast<unsigned long long>(generated) * 2ull;
    result.currentIndex = static_cast<long long>((generated % plan_.samplesPerVolume) * 2u);
    return result;
}

void NiDaqmxScanController::stopScanAndPark() {
    std::exception_ptr firstFailure;

    try {
        stop();
    } catch (...) {
        firstFailure = std::current_exception();
    }

    std::printf("Parking analog outputs at 0 V...\n");

    try {
        writeStatic(kParkedGalvoVolts, kParkedGalvoVolts);
    } catch (...) {
        if (!firstFailure) {
            firstFailure = std::current_exception();
        }
    }

    if (firstFailure) {
        std::rethrow_exception(firstFailure);
    }

    std::printf("Galvos parked at 0 V.\n");
}

} // namespace oct
