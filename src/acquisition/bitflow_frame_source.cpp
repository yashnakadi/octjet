#include "oct/bitflow_frame_source.hpp"

#include "BFPCI2PCI.h"

#include <cuda.h>
#include <cuda_runtime_api.h>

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

} // namespace

BitFlowFrameSource::BitFlowFrameSource(int deviceIndex, FrameDimensions dims, std::size_t bufferCount)
    : dims_(dims),
    bufferCount_(bufferCount),
    frameBytes_(0),
    device_(NULL),
    buffersConfigured_(false),
    buffersMapped_(false),
    started_(false) {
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

        // 3. Temporarily configure one driver buffer so the geometry can be
        //    interrogated.
        circ = CiDrvrBuffConfigure(device_, 1, 0, 0, 0, 0);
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

        // 5. The reported geometry must match exactly; nothing is adapted.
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

        // 7. Hand the buffers to the driver.
        circ = CiGPUDbuffConfigure(device_, static_cast<tCIU32>(bufferCount_),
            dmaBuffers_.data(), frameBytes_, 0, 0, 0, 0);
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

        // 9. Clear any latched error state before acquisition begins.
        circ = CiAqSWreset(device_);
        if (kCIEnoErr != circ) {
            throwBitFlow("CiAqSWreset", circ);
        }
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

    // Block until a completed frame exists.
    while (true) {
        const tCIRC circ = CiGetOldestNotDeliveredFrame(device_, &frameId, &framePointer);
        if (kCIEnoErr == circ) {
            break;
        }

        if (kCIEnoNewData == circ) {
            // Wait indefinitely for the next frame, then look again.
            const tCIRC waitResult = CiWaitNextUndeliveredFrame(device_, -1);
            if (kCIEnoErr == waitResult) {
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

    AcquiredFrame acquired{static_cast<std::uint32_t>(frameId), CudaRawFrameView(samples, dims_)};
    return acquired;
}

} // namespace oct
