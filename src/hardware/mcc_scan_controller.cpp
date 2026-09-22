#include "oct/mcc_scan_controller.hpp"

#include <cstdio>
#include <limits>
#include <exception>
#include <string>
#include <thread>

namespace oct {

namespace {

constexpr int kMaxDeviceCount = 16;
constexpr int kXChannel = 0;
constexpr int kYChannel = 1;

// The AO update rate is supplied only so uldaq can size its transfers; with
// SO_EXTCLOCK the actual update rate is set by the external clock on XDPCR.
constexpr double kNominalRateHz = 100000.0;

[[noreturn]] void throwUl(const char* stage, UlError error) {
    char message[ERR_MSG_LEN];
    if (ulGetErrMsg(error, message) == ERR_NO_ERROR) {
        throw ProcessingError(std::string("MCC scan controller failed at ") + stage + ": " + message);
    }
    throw ProcessingError(std::string("MCC scan controller failed at ") + stage +
        ": UlError " + std::to_string(static_cast<int>(error)));
}

} // namespace

MccScanController::MccScanController(std::size_t samplesPerVolume, const std::vector<double>& xWaveform,
    const std::vector<double>& yWaveform, std::size_t bufferedFrames)
    : samplesPerVolume_(samplesPerVolume),
    bufferedFrames_(bufferedFrames),
    xScanStartVolts_(0.0),
    device_(0),
    connected_(false),
    running_(false) {
    // Validates and lays out the frame-periodic interleaved buffer. Throws
    // before any hardware is touched if the scan configuration is unusable.
    buffer_ = buildInterleavedScanBuffer(samplesPerVolume_, xWaveform, yWaveform, bufferedFrames_);

    // ulAOutScan takes the per-channel sample count as int, which is a real
    // API limit rather than an arbitrary cap. A large volume makes this
    // reachable in principle, so it is checked before the device is opened.
    if (scanCount() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw ProcessingError("AO scan count does not fit ulAOutScan's int parameter: " +
            std::to_string(scanCount()));
    }

    xScanStartVolts_ = xWaveform.front();

    validateGalvoXCommandVolts(xScanStartVolts_);

    try {
        DaqDeviceDescriptor descriptors[kMaxDeviceCount];
        unsigned int deviceCount = kMaxDeviceCount;

        UlError error = ulGetDaqDeviceInventory(ANY_IFC, descriptors, &deviceCount);
        if (error != ERR_NO_ERROR) {
            throwUl("ulGetDaqDeviceInventory", error);
        }
        if (deviceCount == 0) {
            throw ProcessingError("no MCC DAQ device found");
        }

        // The first device is used.
        device_ = ulCreateDaqDevice(descriptors[0]);
        if (device_ == 0) {
            throw ProcessingError("cannot create a handle for the MCC DAQ device");
        }

        // The device must actually have analog output with a pacer, since the scan is hardware clocked.
        long long hasAnalogOutput = 0;
        error = ulDevGetInfo(device_, DEV_INFO_HAS_AO_DEV, 0, &hasAnalogOutput);
        if (error != ERR_NO_ERROR) {
            throwUl("ulDevGetInfo(DEV_INFO_HAS_AO_DEV)", error);
        }
        if (hasAnalogOutput == 0) {
            throw ProcessingError("the MCC device has no analog output");
        }

        long long hasPacer = 0;
        error = ulAOGetInfo(device_, AO_INFO_HAS_PACER, 0, &hasPacer);
        if (error != ERR_NO_ERROR) {
            throwUl("ulAOGetInfo(AO_INFO_HAS_PACER)", error);
        }
        if (hasPacer == 0) {
            throw ProcessingError("the MCC device has no analog output pacer, so it cannot run an externally clocked scan");
        }

        error = ulConnectDaqDevice(device_);
        if (error != ERR_NO_ERROR) {
            throwUl("ulConnectDaqDevice", error);
        }
        connected_ = true;
    } catch (...) {
        releaseEverything();
        throw;
    }
}

MccScanController::~MccScanController() {
    releaseEverything();
}

void MccScanController::releaseEverything() noexcept {
    if (device_ != 0) {
        if (running_) {
            (void)ulAOutScanStop(device_);
            running_ = false;
        }
        if (connected_) {
            // Fallback only. Controlled parking is implemenetd through stopScanAndPark();
            (void)ulAOut(device_, kXChannel, BIP10VOLTS, AOUT_FF_DEFAULT, kParkedGalvoVolts);
            (void)ulAOut(device_, kYChannel, BIP10VOLTS, AOUT_FF_DEFAULT, kParkedGalvoVolts);

            (void)ulDisconnectDaqDevice(device_);
            connected_ = false;
        }
        (void)ulReleaseDaqDevice(device_);
        device_ = 0;
    }
}

void MccScanController::writeAnalogOutput(int channel, double volts) {
    if (channel == kXChannel) {
        validateGalvoXCommandVolts(volts);
    } else if (channel == kYChannel) {
        validateGalvoYCommandVolts(volts);
    } else {
        throw ProcessingError("unknown MCC analog output channel: " + std::to_string(channel));
    }

    const UlError error = ulAOut(device_, channel, BIP10VOLTS, AOUT_FF_DEFAULT, volts);
    if (error != ERR_NO_ERROR) {
        throwUl("ulAOut", error);
    }
}

void MccScanController::rampAnalogOutput(int channel, double startVolts, double endVolts, std::size_t steps,
    std::chrono::milliseconds duration) {
    validateRampParameters(startVolts, endVolts, steps);

    if (duration < std::chrono::milliseconds::zero()) {
        throw ProcessingError("ramp duration must not be negative");
    }

    const std::chrono::nanoseconds stepDelay =
        std::chrono::duration_cast<std::chrono::nanoseconds>(duration) / static_cast<long long>(steps);

    for (std::size_t i = 0; i < steps; i++) {
        writeAnalogOutput(channel, rampVoltageAt(startVolts, endVolts, i, steps));
        std::this_thread::sleep_for(stepDelay);
    }

    // To bypass cosine rounding
    writeAnalogOutput(channel, endVolts);
}

void MccScanController::startScanFromPark() {
    if (running_) {
        return;
    }

    std::printf("Parking galvos at 0 V...\n");
    writeAnalogOutput(kXChannel, 0.0);
    writeAnalogOutput(kYChannel, 0.0);

    std::printf("Moving X to scan start: 0.000 -> %.3f V\n", xScanStartVolts_);
    rampAnalogOutput(kXChannel, 0.0, xScanStartVolts_, kParkingRampSteps, kParkingRampDuration);

    writeAnalogOutput(kXChannel, xScanStartVolts_);

    start();
    std::printf("MCC external-clock scan started.\n");
}

void MccScanController::stopScanAndPark() {
    std::exception_ptr firstFailure;

    try {
        stop();
    } catch (...) {
        firstFailure = std::current_exception();
    }

    std::printf("Parking analog outputs at 0 V...\n");

    try {
        writeAnalogOutput(kXChannel, kParkedGalvoVolts);
    } catch (...) {
        if (!firstFailure) {
            firstFailure = std::current_exception();
        }
    }

    try {
        writeAnalogOutput(kYChannel, kParkedGalvoVolts);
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

void MccScanController::start() {
    if (running_) {
        return;
    }

    // SO_BLOCKIO     stream the host buffer in blocks
    // SO_CONTINUOUS  wrap the buffer forever
    // SO_EXTCLOCK    every update is clocked from XDPCR (the Axion line clock)
    const ScanOption scanOptions = static_cast<ScanOption>(SO_BLOCKIO | SO_CONTINUOUS | SO_EXTCLOCK);

    double rate = kNominalRateHz;

    const UlError error = ulAOutScan(device_, kXChannel, kYChannel, BIP10VOLTS, 
        static_cast<int>(scanCount()), &rate, scanOptions, AOUTSCAN_FF_DEFAULT, buffer_.data());
    if (error != ERR_NO_ERROR) {
        throwUl("ulAOutScan", error);
    }

    running_ = true;
}

MccScanStatus MccScanController::status() const {
    MccScanStatus result;

    if (device_ == 0) {
        return result;
    }

    ScanStatus scanStatus{};
    TransferStatus transferStatus{};

    const UlError error = ulAOutScanStatus(device_, &scanStatus, &transferStatus);
    if (error != ERR_NO_ERROR) {
        throwUl("ulAOutScanStatus", error);
    }

    result.running = (scanStatus == SS_RUNNING);
    result.currentScanCount = transferStatus.currentScanCount;
    result.currentTotalCount = transferStatus.currentTotalCount;
    result.currentIndex = transferStatus.currentIndex;
    return result;
}

void MccScanController::stop() {
    if (!running_) {
        return;
    }

    running_ = false;
    const UlError error = ulAOutScanStop(device_);
    if (error != ERR_NO_ERROR) {
        throwUl("ulAOutScanStop", error);
    }
}

} // namespace oct
