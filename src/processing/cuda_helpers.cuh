// Internal helpers shared by the CUDA processing sources; only included
// from .cu files. The DeviceBuffer class definition lives in the public
// oct/cuda_helpers.hpp; its constructor is defined inline below because
// only CUDA translation units construct device buffers.
#pragma once

#include "oct/processing_error.hpp"
#include "oct/cuda_helpers.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <string>

namespace oct {
namespace cuda_helpers {

// Throws a ProcessingError naming the stage and the failing CUDA call.
[[noreturn]] inline void throwCuda(const char* context, const char* stage, cudaError_t errorCode) {
    throw ProcessingError(std::string(context) + " failed at " + stage + ": " + cudaGetErrorString(errorCode));
}

// RAII device allocation; allocated once and never resized.
inline DeviceBuffer::DeviceBuffer(const char* context, std::size_t bytes) {
    const cudaError_t errorCode = cudaMalloc(&ptr_, bytes);
    if (errorCode != cudaSuccess) {
        throwCuda(context, "cudaMalloc", errorCode);
    }
}

inline bool deviceAvailable() {
    int deviceCount = 0;
    return cudaGetDeviceCount(&deviceCount) == cudaSuccess && deviceCount > 0;
}

} // namespace cuda_helpers
} // namespace oct
