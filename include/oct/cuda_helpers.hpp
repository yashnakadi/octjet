// Public CUDA helper types. This header includes <cuda_runtime.h>, so C++
// targets that include it (directly or via oct/background_subtraction.hpp)
// need the CUDA toolkit include directories; linking against oct_core
// provides them through its PUBLIC CUDA::cudart dependency.
#pragma once

#include "oct/processing_error.hpp"
#include "oct/raw_frame.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <memory>
#include <string>

namespace oct {
namespace cuda_helpers {

class DeviceBuffer {
private:
    void* ptr_ = nullptr;

public:
    DeviceBuffer(const char* context, std::size_t bytes);
    ~DeviceBuffer() { cudaFree(ptr_); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    void* get() const noexcept { return ptr_; }
};

class PinnedHostBuffer {
private:
    void* ptr_ = nullptr;

public:
    PinnedHostBuffer(const char* context, std::size_t bytes) {
        const cudaError_t errorCode = cudaHostAlloc(&ptr_, bytes, cudaHostAllocDefault);
        if (errorCode != cudaSuccess) {
            throw ProcessingError(std::string(context) + " failed at cudaHostAlloc: " +
                cudaGetErrorString(errorCode));
        }
    }
    
    ~PinnedHostBuffer() { cudaFreeHost(ptr_); }
    PinnedHostBuffer(const PinnedHostBuffer&) = delete;
    PinnedHostBuffer& operator=(const PinnedHostBuffer&) = delete;

    void* get() const noexcept { return ptr_; }
};

// RAII timing event, created once and re-recorded every frame.
class CudaEvent {
private:
    cudaEvent_t event_ = nullptr;

public:
    explicit CudaEvent(const char* context) {
        const cudaError_t errorCode = cudaEventCreate(&event_);
        if (errorCode != cudaSuccess) {
            throw ProcessingError(std::string(context) + " failed at cudaEventCreate: " +
                cudaGetErrorString(errorCode));
        }
    }

    ~CudaEvent() { cudaEventDestroy(event_); }
    CudaEvent(const CudaEvent&) = delete;
    CudaEvent& operator=(const CudaEvent&) = delete;

    cudaEvent_t get() const noexcept { return event_; }
};

} // namespace cuda_helpers
} // namespace oct