#include "oct/bitflow_frame_source.hpp"

#include "BFPCI2PCI.h"

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <cstdio>
#include <string>

namespace oct {

namespace {

// Every BitFlow call returns tCIRC; CiErrStr turns it into readable text.
[[noreturn]] void throwBitFlow(const char* stage, tCIRC code) {
    throw ProcessingError(std::string("BitFlow acquisition failed at ") + stage + ": " + CiErrStr(code));
}

[[noreturn]] void throwCudaCall(const char* stage, cudaError_t code) {
    throw ProcessingError(std::string("BitFlow acquisition failed at ") + stage + ": " + cudaGetErrorString(code));
}


// --- Timing Sequencer field access ------------------------------------
// Field names are resolved at runtime against the driver's field table.
// The installed driver may expose either the documented name or a REG_
// prefixed form, so both are tried, matching the verified standalone test.

int timingFieldIndex(tCIp device, const char* fieldName) {
    char name[128];

    std::snprintf(name, sizeof(name), "%s", fieldName);
    int index = CiFieldNdxFromStr(device, name);
    if (index >= 0) {
        return index;
    }

    std::snprintf(name, sizeof(name), "REG_%s", fieldName);
    index = CiFieldNdxFromStr(device, name);
    if (index >= 0) {
        return index;
    }

    return -1;
}

void writeField(tCIp device, const char* fieldName, tCIU32 value) {
    const int index = timingFieldIndex(device, fieldName);
    if (index < 0) {
        throw ProcessingError(std::string("BitFlow timing field not found: ") + fieldName);
    }

    const tCIRC result = CiFieldPoke(device, static_cast<tCIU32>(index), value);
    if (kCIEnoErr != result) {
        throwBitFlow(fieldName, result);
    }
}

tCIU32 readField(tCIp device, const char* fieldName) {
    const int index = timingFieldIndex(device, fieldName);
    if (index < 0) {
        throw ProcessingError(std::string("BitFlow timing field not found: ") + fieldName);
    }

    tCIU32 value = 0;
    const tCIRC result = CiFieldPeek(device, static_cast<tCIU32>(index), &value);
    if (kCIEnoErr != result) {
        throwBitFlow(fieldName, result);
    }
    return value;
}

void requireTimingFields(tCIp device) {
    static const char* const kRequiredFields[] = {
        "TS_RUN_LEVEL", "TS_IDX_JUMP", "TS_IDX_ACCESS", "TS_NEXT", "TS_RESOLUTION", "TS_COUNT",
        "TS_CONDITION", "TS_TERMINATE", "TS_END_OF_SEQUENCE", "TS_STATE_CT0", "TS_STATE_CT1",
        "TS_STATE_CT2", "TS_STATE_CT3", "TS_CT0_DEFAULT_STATE", "TS_CT1_DEFAULT_STATE",
        "TS_CT2_DEFAULT_STATE", "TS_CT3_DEFAULT_STATE", "TS_TRIG_SEL_SEL", "TS_TRIG_SEL_0",
        "TS_TRIG_SEL_1"};

    std::string missing;
    for (const char* field : kRequiredFields) {
        if (timingFieldIndex(device, field) < 0) {
            if (!missing.empty()) {
                missing += ", ";
            }
            missing += field;
        }
    }

    if (!missing.empty()) {
        throw ProcessingError(
            "the installed BitFlow driver does not expose the Timing Sequencer fields "
            "required for camera-to-MCC synchronization. Missing: " + missing);
    }
}

// Writes one Timing Sequencer table entry.
//
// trigSelSel picks which of the two trigger sources this entry waits on:
//   0 -> TS_TRIG_SEL_0 (AE end of frame)
//   1 -> TS_TRIG_SEL_1 (LVAL rising)
void writeTimingEntry(tCIp device, tCIU32 entryIndex, tCIU32 nextIndex, tCIU32 ct0State,
    tCIU32 count, tCIU32 condition, tCIU32 trigSelSel) {
    // Select which table entry is being modified.
    writeField(device, "TS_IDX_ACCESS", entryIndex);

    // Where to go after this entry finishes.
    writeField(device, "TS_NEXT", nextIndex);

    // 0 = 100 ns resolution.
    writeField(device, "TS_RESOLUTION", 0);

    // CT output states during this entry; only CT0 drives pin 50.
    writeField(device, "TS_STATE_CT0", ct0State);
    writeField(device, "TS_STATE_CT1", 0);
    writeField(device, "TS_STATE_CT2", 0);
    writeField(device, "TS_STATE_CT3", 0);

    // Which of the two trigger selectors this entry uses.
    writeField(device, "TS_TRIG_SEL_SEL", trigSelSel);

    // Segment duration = count * 100 ns.
    writeField(device, "TS_COUNT", count);

    // 0 = immediate, 1 = rising edge.
    writeField(device, "TS_CONDITION", condition);

    // Never stop; always follow TS_NEXT.
    writeField(device, "TS_TERMINATE", 0);

    // Not using synchronous sequence switching.
    writeField(device, "TS_END_OF_SEQUENCE", 0);
}

} // namespace

BitFlowFrameSource::BitFlowFrameSource(int deviceIndex, FrameDimensions dims, std::size_t bufferCount)
    : dims_(dims),
    bufferCount_(bufferCount),
    frameBytes_(0),
    device_(NULL),
    buffersConfigured_(false),
    buffersMapped_(false),
    started_(false),
    lineClockConfigured_(false) {
    // Reject impossible requests before touching hardware.
    frameBytes_ = bitFlowFrameBytes(dims_);

    if (bufferCount_ == 0) {
        throw ProcessingError("BitFlow acquisition needs at least one DMA buffer");
    }

    // From here on any failure must undo whatever already succeeded, so every
    // throw goes through releaseEverything() first.
    try {
        // 1. Open the VFG. Exclusive write access is required because GPUD
        //    installs non-standard scatter-gather DMA buffers.
        tCIRC circ = CiVFGopen(deviceIndex, kCIBO_exclusiveWrAccess, &device_);
        if (kCIEnoErr != circ) {
            device_ = NULL;
            throwBitFlow("CiVFGopen", circ);
        }

        // 2. Initialize from the camera configuration selected on the board.
        //    NULL means "the config file chosen by the DIP switches", which is
        //    what the verified GPUD path uses; the geometry it yields is
        //    validated below rather than requested here.
        circ = CiVFGinitialize(device_, NULL);
        if (kCIEnoErr != circ) {
            throwBitFlow("CiVFGinitialize", circ);
        }

        // 3. Temporarily configure one driver buffer at the geometry the
        //    engine wants, so the interrogation below reports whether the
        //    board will actually accept it.
        const BitFlowRoiRequest roi = makeBitFlowRoiRequest(dims_);

        circ = CiDrvrBuffConfigure(device_, 1, roi.hROIoffset, roi.hROIsize, roi.vROIoffset, roi.vROIsize);
        if (kCIEnoErr != circ) {
            throwBitFlow("CiDrvrBuffConfigure (interrogate)", circ);
        }

        tCIU32 nFrames = 0;
        tCIU32 bitsPerPix = 0;
        tCIU32 hROIoffset = 0;
        tCIU32 hROIsize = 0;
        tCIU32 vROIoffset = 0;
        tCIU32 vROIsize = 0;
        tCIU32 stride = 0;
        circ = CiBufferInterrogate(device_, &nFrames, &bitsPerPix, &hROIoffset, &hROIsize,
            &vROIoffset, &vROIsize, &stride);
        if (kCIEnoErr != circ) {
            (void)CiDrvrBuffConfigure(device_, 0, 0, 0, 0, 0);
            throwBitFlow("CiBufferInterrogate", circ);
        }

        // 4. Release the temporary driver buffers before installing GPUD ones.
        circ = CiDrvrBuffConfigure(device_, 0, 0, 0, 0, 0);
        if (kCIEnoErr != circ) {
            throwBitFlow("CiDrvrBuffConfigure (release)", circ);
        }

        // 5. The reported geometry must match exactly.
        BitFlowGeometry geometry;
        geometry.bitsPerPix = bitsPerPix;
        geometry.hROIsize = hROIsize;
        geometry.vROIsize = vROIsize;
        geometry.stride = stride;
        validateBitFlowGeometry(dims_, geometry);

        // 6. Allocate the acquisition buffers once, one whole DMA frame each.
        //    The GPUD path on Jetson uses cudaHostAlloc and adds a page of
        //    slack, matching the verified example.
        const std::size_t pageSlack = (static_cast<std::size_t>(1) << 12) - 1;
        hostAllocations_.assign(bufferCount_, NULL);
        dmaBuffers_.assign(bufferCount_, NULL);

        for (std::size_t i = 0; i < bufferCount_; i++) {
            void* allocation = NULL;
            const cudaError_t allocError = cudaHostAlloc(&allocation, frameBytes_ + pageSlack, cudaHostAllocDefault);
            if (cudaSuccess != allocError) {
                throwCudaCall("cudaHostAlloc", allocError);
            }
            hostAllocations_[i] = allocation;

            // BitFlow's GPUD path requires synchronous memory operations on
            // these pointers.
            unsigned int flag = 1;
            const CUresult pointerResult = cuPointerSetAttribute(
                &flag, CU_POINTER_ATTRIBUTE_SYNC_MEMOPS, (CUdeviceptr)allocation);
            if (CUDA_SUCCESS != pointerResult) {
                throw ProcessingError(
                    "BitFlow acquisition failed at cuPointerSetAttribute for buffer " +
                    std::to_string(i));
            }

            // On Jetson the DMA address is the allocation address itself.
            dmaBuffers_[i] = static_cast<tCIU8*>(allocation);
        }

        // 7. Hand the buffers to the driver, at the same ROI.
        circ = CiGPUDbuffConfigure(device_, static_cast<tCIU32>(bufferCount_),
            dmaBuffers_.data(), frameBytes_, roi.hROIoffset, roi.hROIsize, roi.vROIoffset, roi.vROIsize);
        if (kCIEnoErr != circ) {
            throwBitFlow("CiGPUDbuffConfigure", circ);
        }
        buffersConfigured_ = true;

        // 8. Required to promote the VFG state. The pointers it returns are
        //    not valid for pixel access, so they are deliberately unused.
        tCIU32 mappedCount = 0;
        tCIU8** mappedPointers = NULL;
        circ = CiMapFrameBuffers(device_, 0, &mappedCount, &mappedPointers);
        if (kCIEnoErr != circ) {
            throwBitFlow("CiMapFrameBuffers", circ);
        }
        buffersMapped_ = true;

        // 9. Confirm the geometry the DMA will actually use.
        tCIU32 finalFrames = 0;
        tCIU32 finalBitsPerPix = 0;
        tCIU32 finalHROIoffset = 0;
        tCIU32 finalHROIsize = 0;
        tCIU32 finalVROIoffset = 0;
        tCIU32 finalVROIsize = 0;
        tCIU32 finalStride = 0;
        circ = CiBufferInterrogate(device_, &finalFrames, &finalBitsPerPix,
            &finalHROIoffset, &finalHROIsize, &finalVROIoffset, &finalVROIsize, &finalStride);
        if (kCIEnoErr != circ) {
            throwBitFlow("CiBufferInterrogate (after GPUD configuration)", circ);
        }

        BitFlowGeometry finalGeometry;
        finalGeometry.bitsPerPix = finalBitsPerPix;
        finalGeometry.hROIsize = finalHROIsize;
        finalGeometry.vROIsize = finalVROIsize;
        finalGeometry.stride = finalStride;
        validateBitFlowGeometry(dims_, finalGeometry);

        // 10. Clear any latched error state before acquisition begins.
        circ = CiAqSWreset(device_);
        if (kCIEnoErr != circ) {
            throwBitFlow("CiAqSWreset", circ);
        }

        // 11. Program the gated camera line clock that drives MCC XDPCR.
        configureSynchronizedLineClock();
    } catch (...) {
        releaseEverything();
        throw;
    }
}

BitFlowFrameSource::~BitFlowFrameSource() {
    // Must not throw; releaseEverything swallows secondary failures.
    releaseEverything();
}

void BitFlowFrameSource::releaseEverything() noexcept {
    // Tolerates any partially initialized state and never calls
    // cudaDeviceReset(), because CudaOctPipeline owns CUDA resources in this
    // same process.
    if (NULL != device_) {
        // The line clock is silenced first so XDPCR stops advancing the MCC
        // AO stream before anything else is torn down.
        stopSynchronizedLineClock();

        if (started_) {
            (void)CiAqSWreset(device_);
            started_ = false;
        }

        if (buffersMapped_) {
            (void)CiUnmapFrameBuffers(device_);
            buffersMapped_ = false;
        }

        if (buffersConfigured_) {
            (void)CiGPUDbuffConfigure(device_, 0, NULL, 0, 0, 0, 0, 0);
            buffersConfigured_ = false;
        }

        (void)CiVFGclose(device_);
        device_ = NULL;
    }

    // The host allocations are freed last, after the driver has been told to
    // stop using them.
    for (std::size_t i = 0; i < hostAllocations_.size(); i++) {
        if (NULL != hostAllocations_[i]) {
            (void)cudaFreeHost(hostAllocations_[i]);
            hostAllocations_[i] = NULL;
        }
    }
    hostAllocations_.clear();
    dmaBuffers_.clear();
}


void BitFlowFrameSource::configureSynchronizedLineClock() {
    // Every required field must exist in this driver's table before any
    // register is written.
    requireTimingFields(device_);

    // Stop the sequencer before editing its table.
    // TS_RUN_LEVEL: 0 = Idle, 1 = Run, 4 = Abort.
    writeField(device_, "TS_RUN_LEVEL", 4);

    // All CT signals stay LOW whenever the sequencer is idle, so pin 50 is
    // LOW from power-up until the state machine deliberately pulses it.
    writeField(device_, "TS_CT0_DEFAULT_STATE", 0);
    writeField(device_, "TS_CT1_DEFAULT_STATE", 0);
    writeField(device_, "TS_CT2_DEFAULT_STATE", 0);
    writeField(device_, "TS_CT3_DEFAULT_STATE", 0);

    // Selector 0 = 7  = AE end of frame (Y window closes)
    // Selector 1 = 12 = LVAL rising edge
    writeField(device_, "TS_TRIG_SEL_0", static_cast<tCIU32>(kBFTSTeof));
    writeField(device_, "TS_TRIG_SEL_1", static_cast<tCIU32>(kBFTSTlvalRising));

    // Entry 0: hold CT0 LOW and wait for the end of one whole acquisition
    // frame. This is the synchronization frame; the caller discards it. Its
    // EOF is what releases the gate. Entry 0 is never re-entered.
    writeTimingEntry(device_, 0, 1, 0, 10, static_cast<tCIU32>(kBFTSrisingEdge), 0);

    // Entry 1: wait for the next LVAL rising edge, which is A-line 0 of the
    // next frame, and drive CT0 HIGH for 10 * 100 ns = 1 us. That pulse
    // clocks MCC AO waveform sample 0.
    writeTimingEntry(device_, 1, 2, 1, 10, static_cast<tCIU32>(kBFTSrisingEdge), 1);

    // Entry 2: immediately drive CT0 LOW for 1 us, then return to entry 1 to
    // await the next LVAL. Entries 1 and 2 ping-pong forever, so once locked
    // the clock never resynchronizes.
    writeTimingEntry(device_, 2, 1, 0, 10, static_cast<tCIU32>(kBFTSnoWait), 1);

    // Route Timing Sequencer CT0 to CC2, which is Axion pin 50 -> MCC XDPCR.
    const tCIRC routed = CiCCnCONset(device_, 2, kCICCCCXP_CT0);
    if (kCIEnoErr != routed) {
        throwBitFlow("CiCCnCONset(CC2 <- CT0)", routed);
    }

    // Start at entry 0 so the gate is closed until the first EOF.
    writeField(device_, "TS_IDX_JUMP", 0);
    writeField(device_, "TS_RUN_LEVEL", 1);

    lineClockConfigured_ = true;

    // Readback so the programmed table is visible in the run log.
    std::printf("Axion line clock programmed (CT0 -> CC2 -> pin 50):\n");
    std::printf("  TS_TRIG_SEL_0 = %u (AE end of frame)\n",
        static_cast<unsigned>(readField(device_, "TS_TRIG_SEL_0")));
    std::printf("  TS_TRIG_SEL_1 = %u (LVAL rising)\n",
        static_cast<unsigned>(readField(device_, "TS_TRIG_SEL_1")));
    for (tCIU32 entry = 0; entry < 3; entry++) {
        writeField(device_, "TS_IDX_ACCESS", entry);
        std::printf("  entry %u: next=%u ct0=%u trigSel=%u condition=%u resolution=%u count=%u terminate=%u\n",
            static_cast<unsigned>(entry), static_cast<unsigned>(readField(device_, "TS_NEXT")),
            static_cast<unsigned>(readField(device_, "TS_STATE_CT0")),
            static_cast<unsigned>(readField(device_, "TS_TRIG_SEL_SEL")),
            static_cast<unsigned>(readField(device_, "TS_CONDITION")),
            static_cast<unsigned>(readField(device_, "TS_RESOLUTION")),
            static_cast<unsigned>(readField(device_, "TS_COUNT")),
            static_cast<unsigned>(readField(device_, "TS_TERMINATE")));
    }
}

void BitFlowFrameSource::stopSynchronizedLineClock() noexcept {
    if (NULL == device_ || !lineClockConfigured_) {
        return;
    }

    lineClockConfigured_ = false;

    // Abort the sequencer, ignoring secondary failures during cleanup.
    try {
        writeField(device_, "TS_RUN_LEVEL", 4);
    } catch (...) {
    }

    // Force CC2 to constant 0 so pin 50 is LOW and XDPCR stops clocking.
    (void)CiCCnCONset(device_, 2, kCICCCCXP_0);
}

void BitFlowFrameSource::start() {
    if (started_) {
        return;
    }

    const tCIRC circ = CiAqStart(device_, 0);
    if (kCIEnoErr != circ) {
        throwBitFlow("CiAqStart", circ);
    }

    started_ = true;
}

void BitFlowFrameSource::stop() {
    // Silence the line clock first, whether or not acquisition is running.
    // Pin 50 must be LOW before any MCC AO teardown, otherwise XDPCR could
    // keep consuming samples while those resources are released.
    stopSynchronizedLineClock();

    // Safe when acquisition was never started or was already stopped.
    if (!started_) {
        return;
    }

    started_ = false;
    const tCIRC circ = CiAqSWreset(device_);
    if (kCIEnoErr != circ) {
        throwBitFlow("CiAqSWreset (stop)", circ);
    }
}

AcquiredFrame BitFlowFrameSource::nextFrame() {
    if (!started_) {
        throw ProcessingError("BitFlow acquisition has not been started");
    }

    tCIU32 frameId = 0;
    tCIU8* framePointer = NULL;
    std::chrono::steady_clock::time_point frameReadyAt;
    bool frameReadyTimestamped = false;

    // Block until a completed frame exists.
    while (true) {
        const tCIRC circ = CiGetOldestNotDeliveredFrame(device_, &frameId, &framePointer);
        if (kCIEnoErr == circ) {
            // If the frame was already queued, this is the first host
            // observation of it. Normally the blocking wait below timestamps
            // completion slightly earlier, as soon as BitFlow wakes us.
            if (!frameReadyTimestamped) {
                frameReadyAt = std::chrono::steady_clock::now();
            }
            break;
        }

        if (kCIEnoNewData == circ) {
            // Wait indefinitely for the next frame, then look again.
            const tCIRC waitResult = CiWaitNextUndeliveredFrame(device_, -1);
            if (kCIEnoErr == waitResult) {
                frameReadyAt = std::chrono::steady_clock::now();
                frameReadyTimestamped = true;
                continue;
            }

            if (kCIEaqAbortedErr == waitResult) {
                throw ProcessingError("BitFlow acquisition was aborted while waiting for a frame");
            }

            throwBitFlow("CiWaitNextUndeliveredFrame", waitResult);
        }

        if (kCIEaqAbortedErr == circ) {
            throw ProcessingError("BitFlow acquisition was aborted");
        }

        throwBitFlow("CiGetOldestNotDeliveredFrame", circ);
    }

    // The frame lives in the ring buffer selected by the frame counter. The
    // pointer BitFlow returns is not usable for pixel access on the GPUD
    // path, so the matching cudaHostAlloc buffer is used instead.
    const std::size_t bufferIndex = static_cast<std::size_t>(frameId) % bufferCount_;
    const std::uint16_t* samples = reinterpret_cast<const std::uint16_t*>(hostAllocations_[bufferIndex]);
    const CudaRawFrameView frame(samples, dims_);

    const double stagingMs = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - frameReadyAt).count();
    AcquiredFrame acquired{static_cast<std::uint32_t>(frameId), frame, frameReadyAt, stagingMs, 0.0};
    return acquired;
}

} // namespace oct
