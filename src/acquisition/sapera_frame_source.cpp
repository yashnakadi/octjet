// Sapera LT acquisition for the Windows workstation. Built only when
// OCT_ENABLE_SAPERA=ON.

#include "oct/sapera_frame_source.hpp"

#include "oct/bitflow_geometry.hpp"
#include "oct/cuda_helpers.hpp"
#include "oct/processing_error.hpp"

#include <SapClassBasic.h>

#include <cuda_runtime.h>

#include <chrono>
#include <climits>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <memory>
#include <string>
#include <system_error>
#include <vector>

namespace oct {

namespace {

std::string saperaStatus() {
    const char* const status = SapManager::GetLastStatus();
    return (status != nullptr && status[0] != '\0') ? std::string(status) : std::string("no status message");
}

[[noreturn]] void throwSapera(const std::string& stage) {
    throw ProcessingError("Sapera acquisition failed at " + stage + ": " + saperaStatus());
}

int readAcquisitionParameter(SapAcquisition& acquisition, int parameter, const char* name) {
    int value = 0;
    if (!acquisition.GetParameter(parameter, &value)) {
        throwSapera(std::string("SapAcquisition::GetParameter(") + name + ")");
    }
    return value;
}

// For a parameter whose read-back is informative but not essential: false,
// rather than an exception, when Sapera cannot report it.
bool tryReadAcquisitionParameter(SapAcquisition& acquisition, int parameter, int& value) {
    int read = 0;
    if (!acquisition.GetParameter(parameter, &read)) {
        return false;
    }
    value = read;
    return true;
}

void writeAcquisitionParameter(SapAcquisition& acquisition, int parameter, int value, const char* name) {
    if (!acquisition.SetParameter(parameter, value, TRUE)) {
        throwSapera(std::string("SapAcquisition::SetParameter(") + name + ", " + std::to_string(value) + ")");
    }
}

std::size_t nonNegative(int value, const char* what) {
    if (value < 0) {
        throw ProcessingError(std::string("Sapera reported a negative ") + what + ": " + std::to_string(value));
    }
    return static_cast<std::size_t>(value);
}

} // namespace

struct SaperaFrameSource::Impl {
    SaperaSourceConfig config;
    FrameDimensions dims;
    std::size_t frameBytes;

    // Ownership between the transfer callback and nextFrame(). Declared
    // before the Sapera objects so it outlives the transfer that calls into it.
    std::unique_ptr<SaperaBufferRing> ring;
    CameraSampleMonitor sampleMonitor;

    // Declared in creation order, so if they were ever destroyed implicitly
    // the transfer would go first. releaseEverything() normally does it.
    std::unique_ptr<SapAcquisition> acquisition;
    std::unique_ptr<SapBufferWithTrash> buffers;
    std::unique_ptr<SapAcqToBuf> transfer;
    bool acquisitionCreated;
    bool buffersCreated;
    bool transferCreated;

    bool grabbing;
    bool strobeEnabled;

    // False only if a stop could not confirm that Sapera stopped writing.
    // Then nothing it might still write into is unregistered or destroyed.
    bool transferQuiet;

    std::vector<void*> addresses;
    // Buffers page-locked in place with cudaHostRegister. Empty when the
    // pinned staging buffer is used instead.
    std::vector<void*> registeredAddresses;
    std::unique_ptr<cuda_helpers::PinnedHostBuffer> staging;
    std::unique_ptr<cuda_helpers::DeviceBuffer> deviceFrame;

    bool holding;
    std::size_t heldIndex;

    std::uint64_t delivered;
    double uploadSumMs;
    double uploadMaxMs;

    // The internal line-trigger frequency: the session's A-line rate in
    // whole Hz, and Sapera's read-back of it.
    std::int32_t lineTriggerRequestedHz;
    bool lineTriggerReadBackAvailable;
    std::int32_t lineTriggerReadBackHz;

    Impl(const SaperaSourceConfig& sourceConfig, FrameDimensions frameDims)
        : config(sourceConfig),
        dims(frameDims),
        frameBytes(0),
        sampleMonitor(kBitFlowBitsPerPixel),
        acquisitionCreated(false),
        buffersCreated(false),
        transferCreated(false),
        grabbing(false),
        strobeEnabled(false),
        transferQuiet(true),
        holding(false),
        heldIndex(0),
        delivered(0),
        uploadSumMs(0.0),
        uploadMaxMs(0.0),
        lineTriggerRequestedHz(0),
        lineTriggerReadBackAvailable(false),
        lineTriggerReadBackHz(0) {}

    // Runs on Sapera's callback thread. Never throws into Sapera.
    static void onTransfer(SapXferCallbackInfo* info);

    void stopAcquisition();
    void releaseEverything() noexcept;
};

void SaperaFrameSource::Impl::onTransfer(SapXferCallbackInfo* info) {
    Impl* const self = static_cast<Impl*>(info->GetContext());
    if (self == nullptr || !self->ring) {
        return;
    }

    try {
        if (info->IsTrash()) {
            self->ring->onTrashFrame();
            return;
        }

        const int index = self->buffers->GetIndex();
        if (index < 0) {
            self->ring->fail("Sapera reported a negative buffer index");
            return;
        }

        self->ring->onFrameFilled(static_cast<std::size_t>(index));
    } catch (...) {
        self->ring->fail("unexpected failure in the Sapera transfer callback");
    }
}

void SaperaFrameSource::Impl::stopAcquisition() {
    std::exception_ptr firstFailure;

    // The strobe is the NI sample clock. Silencing it first stops the AO and
    // the gate advancing before anything else is torn down, as the BitFlow
    // source forces its line clock low first.
    if (strobeEnabled) {
        strobeEnabled = false;
        try {
            writeAcquisitionParameter(*acquisition, CORACQ_PRM_STROBE_ENABLE, 0, "STROBE_ENABLE");
        } catch (...) {
            firstFailure = std::current_exception();
        }
    }

    if (grabbing) {
        grabbing = false;

        // Freeze ends the transfer after the frame in progress, and Wait
        // confirms it has ended. With the gate stopped that frame may never
        // complete, so a timeout falls back to Abort.
        const bool frozen = transfer->Freeze() != FALSE;
        const bool stopped = frozen && transfer->Wait(static_cast<int>(config.frameTimeoutMs)) != FALSE;

        if (!stopped) {
            const std::string status = saperaStatus();
            if (transfer->Abort() == FALSE) {
                transferQuiet = false;
            }
            if (!firstFailure) {
                firstFailure = std::make_exception_ptr(ProcessingError(
                    "Sapera transfer did not stop after Freeze (" + status + "); " +
                    (transferQuiet ? std::string("it was aborted")
                                   : std::string("Abort also failed, so its buffers are left allocated"))));
            }
        }

        const double meanMs = (delivered == 0) ? 0.0 : uploadSumMs / static_cast<double>(delivered);
        std::printf("Sapera: %llu frame(s) delivered, %llu lost to the trash buffer; "
            "host-to-device upload mean %.3f ms, max %.3f ms (%s)\n",
            static_cast<unsigned long long>(delivered),
            static_cast<unsigned long long>(ring ? ring->trashFrames() : 0),
            meanMs, uploadMaxMs,
            staging ? "pinned staging buffer" : "registered Sapera buffers");
        std::fflush(stdout);
    }

    if (firstFailure) {
        std::rethrow_exception(firstFailure);
    }
}

void SaperaFrameSource::Impl::releaseEverything() noexcept {
    try {
        stopAcquisition();
    } catch (...) {
    }

    if (!transferQuiet) {
        // Leaked on purpose: unregistering or freeing memory a DMA may still
        // be writing into is worse than the leak.
        std::fprintf(stderr, "Sapera: the transfer could not be confirmed stopped; its buffers stay "
            "allocated and page-locked\n");
        (void)transfer.release();
        (void)buffers.release();
        (void)acquisition.release();
        registeredAddresses.clear();
        return;
    }

    if (transfer) {
        if (transferCreated) {
            (void)transfer->Destroy();
            transferCreated = false;
        }
        transfer.reset();
    }

    // The transfer is gone, so Sapera can no longer write into the buffers:
    // only now are they unregistered.
    for (void* const address : registeredAddresses) {
        (void)cudaHostUnregister(address);
    }
    registeredAddresses.clear();

    if (buffers) {
        if (buffersCreated) {
            (void)buffers->Destroy();
            buffersCreated = false;
        }
        buffers.reset();
    }

    if (acquisition) {
        if (acquisitionCreated) {
            (void)acquisition->SetParameter(CORACQ_PRM_STROBE_ENABLE, 0, TRUE);
            (void)acquisition->Destroy();
            acquisitionCreated = false;
        }
        acquisition.reset();
    }
}

SaperaFrameSource::SaperaFrameSource(const SaperaSourceConfig& config, FrameDimensions dims,
    double lineTriggerRateHz)
    : impl_(new Impl(config, dims)) {
    Impl& s = *impl_;

    // Everything that can be checked without hardware is checked first,
    // including the A-line rate as Sapera's whole-hertz frequency.
    validateSaperaSourceConfig(config);
    validateSaperaFrameDimensions(dims);
    s.lineTriggerRequestedHz = saperaLineTriggerFrequencyHz(lineTriggerRateHz);
    s.frameBytes = dims.byteCount();

    if (dims.aLines > static_cast<std::size_t>(INT_MAX)) {
        throw ProcessingError("Sapera frame height does not fit Sapera's int parameter");
    }

    std::error_code fileError;
    if (!std::filesystem::is_regular_file(config.cameraFile, fileError)) {
        throw ProcessingError("Sapera camera file not found: " + config.cameraFile);
    }

    try {
        // Report failures through return values and GetLastStatus() instead
        // of Sapera's message boxes.
        SapManager::SetDisplayStatusMode(SapManager::StatusLog);

        const SapLocation location(config.serverName.c_str(), config.resourceIndex);
        s.acquisition.reset(new SapAcquisition(location, config.cameraFile.c_str()));
        if (!s.acquisition->Create()) {
            throwSapera("SapAcquisition::Create (server " + config.serverName + ", resource " +
                std::to_string(config.resourceIndex) + ", camera file " + config.cameraFile + ")");
        }
        s.acquisitionCreated = true;

        // The strobe carries the line clock to the NI sample clock and start
        // trigger. It stays off until start(), so the DAQ cannot be clocked
        // while the engine is still setting up.
        writeAcquisitionParameter(*s.acquisition, CORACQ_PRM_STROBE_ENABLE, 0, "STROBE_ENABLE");

        writeAcquisitionParameter(*s.acquisition, CORACQ_PRM_CROP_WIDTH,
            static_cast<int>(dims.spectralSamples), "CROP_WIDTH");
        writeAcquisitionParameter(*s.acquisition, CORACQ_PRM_CROP_HEIGHT,
            static_cast<int>(dims.aLines), "CROP_HEIGHT");

        try {
            writeAcquisitionParameter(*s.acquisition, CORACQ_PRM_INT_LINE_TRIGGER_FREQ,
                static_cast<int>(s.lineTriggerRequestedHz), "INT_LINE_TRIGGER_FREQ");
        } catch (const ProcessingError& e) {
            throw ProcessingError(std::string(e.what()) + ". The A-line rate " +
                std::to_string(s.lineTriggerRequestedHz) + " Hz was rejected as the internal line-trigger "
                "frequency; check the rate against the frame grabber's supported range and the .ccf");
        }

        // Read back to confirm what the board accepted. A value that differs
        // by more than kSaperaLineTriggerReadbackTolerance refuses the run.
        int readBackHz = 0;
        if (tryReadAcquisitionParameter(*s.acquisition, CORACQ_PRM_INT_LINE_TRIGGER_FREQ, readBackHz)) {
            s.lineTriggerReadBackAvailable = true;
            s.lineTriggerReadBackHz = static_cast<std::int32_t>(readBackHz);
            if (classifySaperaLineTriggerReadback(s.lineTriggerRequestedHz, s.lineTriggerReadBackHz) ==
                SaperaLineTriggerReadback::Mismatch) {
                throw ProcessingError(describeSaperaLineTrigger(s.lineTriggerRequestedHz, true,
                    s.lineTriggerReadBackHz) + ". Refusing to run with a line rate other than the one the B-scan "
                    "rate and the NI sample clock assume");
            }
        }

        const int pixelDepth = readAcquisitionParameter(*s.acquisition, CORACQ_PRM_PIXEL_DEPTH, "PIXEL_DEPTH");

        // Mono16, declaring the acquisition's own pixel depth, so Sapera has
        // no reason to rescale: the samples stay exactly as the camera sent
        // them. validateSaperaBufferGeometry() rejects anything but 10 bits.
        s.buffers.reset(new SapBufferWithTrash(static_cast<int>(config.bufferCount),
            static_cast<int>(dims.spectralSamples), static_cast<int>(dims.aLines),
            SapFormatMono16, SapBuffer::TypeScatterGather));
        // Its effect is checked below by reading the depth back.
        s.buffers->SetPixelDepth(pixelDepth);
        if (!s.buffers->Create()) {
            throwSapera("SapBufferWithTrash::Create");
        }
        s.buffersCreated = true;

        SaperaBufferGeometry geometry;
        geometry.width = nonNegative(s.buffers->GetWidth(), "buffer width");
        geometry.height = nonNegative(s.buffers->GetHeight(), "buffer height");
        geometry.pitchBytes = nonNegative(s.buffers->GetPitch(), "buffer pitch");
        geometry.bytesPerPixel = nonNegative(s.buffers->GetBytesPerPixel(), "buffer bytes per pixel");
        geometry.mono16 = (s.buffers->GetFormat() == SapFormatMono16);
        geometry.acquisitionPixelDepth = static_cast<std::uint32_t>(nonNegative(pixelDepth, "pixel depth"));
        geometry.bufferPixelDepth =
            static_cast<std::uint32_t>(nonNegative(s.buffers->GetPixelDepth(), "buffer pixel depth"));
        validateSaperaBufferGeometry(dims, geometry);

        const std::size_t bufferCount = nonNegative(s.buffers->GetCount(), "buffer count");
        if (bufferCount < config.bufferCount) {
            throw ProcessingError("Sapera created " + std::to_string(bufferCount) + " buffers, " +
                std::to_string(config.bufferCount) + " were requested");
        }
        s.ring.reset(new SaperaBufferRing(bufferCount));

        s.addresses.assign(bufferCount, nullptr);
        for (std::size_t i = 0; i < bufferCount; i++) {
            void* address = nullptr;
            if (!s.buffers->GetAddress(static_cast<int>(i), &address) || address == nullptr) {
                throwSapera("SapBuffer::GetAddress(" + std::to_string(i) + ")");
            }
            s.addresses[i] = address;
        }

        s.deviceFrame.reset(new cuda_helpers::DeviceBuffer("Sapera device frame", s.frameBytes));

        // Page-lock the Sapera buffers in place, so the upload is a direct DMA copy.
        // If any registration fails, none is kept and every frame goes through one pinned staging buffer.
        for (void* const address : s.addresses) {
            const cudaError_t registerError = cudaHostRegister(address, s.frameBytes, cudaHostRegisterDefault);
            if (registerError != cudaSuccess) {
                (void)cudaGetLastError();
                for (void* const registered : s.registeredAddresses) {
                    (void)cudaHostUnregister(registered);
                }
                s.registeredAddresses.clear();
                s.staging.reset(new cuda_helpers::PinnedHostBuffer("Sapera staging buffer", s.frameBytes));
                std::printf("Sapera: cudaHostRegister failed (%s); using a pinned staging buffer\n",
                    cudaGetErrorString(registerError));
                break;
            }
            s.registeredAddresses.push_back(address);
        }

        if (!s.staging) {
            std::printf("Sapera: %zu buffers registered with CUDA for direct upload\n", s.registeredAddresses.size());
        }

        s.transfer.reset(new SapAcqToBuf(s.acquisition.get(), s.buffers.get(), &Impl::onTransfer, &s));

        // The engine, not Sapera, decides when a buffer may be filled again:
        // a buffer stays full until nextFrame() hands it back, and a frame
        // arriving with no empty buffer goes to the trash buffer instead of
        // over a buffer the engine is reading. Their return values are not
        // relied on: Create() reports a configuration it cannot apply, and
        // SaperaBufferRing stops the run if Sapera ever fills a buffer the
        // engine still owns.
        s.transfer->SetAutoEmpty(FALSE);
        SapXferPair* const pair = s.transfer->GetPair(0);
        if (pair == nullptr) {
            throw ProcessingError("Sapera transfer has no acquisition-to-buffer pair");
        }
        pair->SetEventType(SapXferPair::EventEndOfFrame);
        pair->SetCycleMode(SapXferPair::CycleWithTrash);

        if (!s.transfer->Create()) {
            throwSapera("SapAcqToBuf::Create");
        }
        s.transferCreated = true;
    } catch (...) {
        s.releaseEverything();
        throw;
    }
}

SaperaFrameSource::~SaperaFrameSource() {
    if (impl_) {
        impl_->releaseEverything();
    }
}

FrameDimensions SaperaFrameSource::dimensions() const noexcept {
    return impl_->dims;
}

std::size_t SaperaFrameSource::bufferCount() const noexcept {
    return impl_->ring ? impl_->ring->bufferCount() : 0;
}

std::size_t SaperaFrameSource::frameBytes() const noexcept {
    return impl_->frameBytes;
}

std::int32_t SaperaFrameSource::lineTriggerRequestedHz() const noexcept {
    return impl_->lineTriggerRequestedHz;
}

bool SaperaFrameSource::lineTriggerReadBackAvailable() const noexcept {
    return impl_->lineTriggerReadBackAvailable;
}

std::int32_t SaperaFrameSource::lineTriggerReadBackHz() const noexcept {
    return impl_->lineTriggerReadBackHz;
}

void SaperaFrameSource::start() {
    Impl& s = *impl_;
    if (s.grabbing) {
        return;
    }

    if (!s.transfer->Grab()) {
        throwSapera("SapTransfer::Grab");
    }
    s.grabbing = true;

    try {
        // Its first edge starts the AO and gate tasks the scan controller armed.
        writeAcquisitionParameter(*s.acquisition, CORACQ_PRM_STROBE_ENABLE, 1, "STROBE_ENABLE");
        s.strobeEnabled = true;
    } catch (...) {
        try {
            s.stopAcquisition();
        } catch (...) {
        }
        throw;
    }
}

void SaperaFrameSource::stop() {
    impl_->stopAcquisition();
}

SaperaAcquiredFrame SaperaFrameSource::nextFrame() {
    Impl& s = *impl_;
    if (!s.grabbing) {
        throw ProcessingError("Sapera acquisition has not been started");
    }

    // The engine has finished with the previous frame once it asks for the
    // next. The ring is updated before Sapera is told, so an immediate refill
    // can never look like an ownership violation.
    if (s.holding) {
        s.holding = false;
        s.ring->releaseHeld(s.heldIndex);
        if (!s.buffers->SetState(static_cast<int>(s.heldIndex), SapBuffer::StateEmpty)) {
            throwSapera("SapBuffer::SetState(" + std::to_string(s.heldIndex) + ", StateEmpty)");
        }
    }

    SaperaFrameEvent event;
    if (!s.ring->waitForFrame(std::chrono::milliseconds(s.config.frameTimeoutMs), event)) {
        throw ProcessingError("timed out after " + std::to_string(s.config.frameTimeoutMs) +
            " ms waiting for a Sapera frame (" + std::to_string(s.delivered) + " delivered, " +
            std::to_string(s.ring->trashFrames()) + " lost to the trash buffer). Check the camera, the "
            ".ccf, the strobe-to-NI clock wiring, and the gate counter");
    }
    s.holding = true;
    s.heldIndex = event.bufferIndex;

    const std::uint16_t* const host = static_cast<const std::uint16_t*>(s.addresses[event.bufferIndex]);

    // Samples that are not 10-bit LSB-aligned stop the run; they are never
    // shifted to fit.
    s.sampleMonitor.check(host, s.dims);

    const auto uploadStart = std::chrono::steady_clock::now();

    const void* uploadSource = host;
    if (s.staging) {
        std::memcpy(s.staging->get(), host, s.frameBytes);
        uploadSource = s.staging->get();
    }

    // Synchronous: the copy has finished, and the device frame is complete,
    // before the pipeline is given it.
    const cudaError_t copyError =
        cudaMemcpy(s.deviceFrame->get(), uploadSource, s.frameBytes, cudaMemcpyHostToDevice);
    if (copyError != cudaSuccess) {
        throw ProcessingError(std::string("Sapera frame upload failed at cudaMemcpy: ") +
            cudaGetErrorString(copyError));
    }

    const std::chrono::steady_clock::time_point inputReadyAt =
        std::chrono::steady_clock::now();
    const double uploadMs =
        std::chrono::duration<double, std::milli>(inputReadyAt - uploadStart).count();
    const double stagingMs =
        std::chrono::duration<double, std::milli>(inputReadyAt - event.frameReadyAt).count();
    s.delivered++;
    s.uploadSumMs += uploadMs;
    if (uploadMs > s.uploadMaxMs) {
        s.uploadMaxMs = uploadMs;
    }

    return SaperaAcquiredFrame{event.frameId,
        CudaRawFrameView(static_cast<const std::uint16_t*>(s.deviceFrame->get()), s.dims), host,
        event.frameReadyAt, stagingMs, uploadMs};
}

} // namespace oct
