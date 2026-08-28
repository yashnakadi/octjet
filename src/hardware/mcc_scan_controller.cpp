#include "oct/mcc_scan_controller.hpp"

#include <string>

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

MccScanController::MccScanController(std::size_t scanCycleSamples, const std::vector<double>& xWaveform,
    const std::vector<double>& yWaveform, std::size_t bufferedFrames)
    : scanCycleSamples_(scanCycleSamples),
    bufferedFrames_(bufferedFrames),
    device_(0),
    connected_(false),
    running_(false) {
    // Validates and lays out the frame-periodic interleaved buffer. Throws
    // before any hardware is touched if the scan configuration is unusable.
    buffer_ = buildInterleavedScanBuffer(scanCycleSamples_, xWaveform, yWaveform, bufferedFrames_);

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
            (void)ulDisconnectDaqDevice(device_);
            connected_ = false;
        }
        (void)ulReleaseDaqDevice(device_);
        device_ = 0;
    }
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
