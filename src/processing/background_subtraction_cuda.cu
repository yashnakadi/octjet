#include "oct/background_subtraction.hpp"

#include <cuda_runtime.h>

#include <limits>
#include <string>

namespace oct {

namespace {

[[noreturn]] void throwCuda(const char* stage, cudaError_t err) {
    throw ProcessingError(std::string("CUDA background subtraction failed at ") + stage +
                          ": " + cudaGetErrorString(err));
}

// RAII device allocation; never resized after construction.
class DeviceBuffer {
private:
    void* ptr_ = nullptr;

public:
    explicit DeviceBuffer(std::size_t bytes) {
        const cudaError_t err = cudaMalloc(&ptr_, bytes);
        if (err != cudaSuccess) {
            throwCuda("cudaMalloc", err);
        }
    }
    ~DeviceBuffer() { cudaFree(ptr_); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    void* get() const noexcept { return ptr_; }
};

__global__ void subtractBackgroundKernel(const std::uint16_t* raw,
                                         const float* background,
                                         float* output,
                                         std::size_t sampleCount,
                                         std::size_t spectralSamples) {
    const std::size_t i =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < sampleCount) {
        output[i] = static_cast<float>(raw[i]) - background[i % spectralSamples];
    }
}

} // namespace

struct CudaBackgroundSubtractor::Impl {
private:
    FrameDimensions dims_;
    std::size_t sampleCount_;
    DeviceBuffer dRaw_;
    DeviceBuffer dBackground_;
    DeviceBuffer dOutput_;

public:
    explicit Impl(const FrameDimensions& dims)
        : dims_(dims),
        sampleCount_(dims.sampleCount()),
        dRaw_(sampleCount_ * sizeof(std::uint16_t)),
        dBackground_(dims.spectralSamples * sizeof(float)),
        dOutput_(sampleCount_ * sizeof(float)) {}

    void subtract(const RawFrameView& frame,
                  const BackgroundSpectrum& background,
                  float* output,
                  std::size_t outputCount) {
        validateBackgroundSubtraction(frame.dimensions(), background, output, outputCount);
        if (frame.dimensions().spectralSamples != dims_.spectralSamples ||
            frame.dimensions().aLines != dims_.aLines) {
            throw ProcessingError(
                "frame dimensions do not match preallocated CUDA buffers: frame=" +
                std::to_string(frame.dimensions().spectralSamples) + "x" +
                std::to_string(frame.dimensions().aLines) + ", buffers=" +
                std::to_string(dims_.spectralSamples) + "x" +
                std::to_string(dims_.aLines));
        }

        cudaError_t err = cudaMemcpy(dRaw_.get(), frame.data(),
                                     sampleCount_ * sizeof(std::uint16_t),
                                     cudaMemcpyHostToDevice);
        if (err != cudaSuccess) throwCuda("upload raw frame", err);

        // The background is small (one float per spectral sample), so it is
        // re-uploaded per call rather than cached across calls.
        err = cudaMemcpy(dBackground_.get(), background.data(),
                         dims_.spectralSamples * sizeof(float),
                         cudaMemcpyHostToDevice);
        if (err != cudaSuccess) throwCuda("upload background", err);

        constexpr unsigned int kThreads = 256;
        const std::size_t blocks = (sampleCount_ + kThreads - 1) / kThreads;
        if (blocks > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
            throw ProcessingError("frame too large for one-thread-per-sample launch");
        }
        subtractBackgroundKernel<<<static_cast<unsigned int>(blocks), kThreads>>>(
            static_cast<const std::uint16_t*>(dRaw_.get()),
            static_cast<const float*>(dBackground_.get()),
            static_cast<float*>(dOutput_.get()),
            sampleCount_, dims_.spectralSamples);
        err = cudaGetLastError();
        if (err != cudaSuccess) throwCuda("kernel launch", err);

        err = cudaMemcpy(output, dOutput_.get(), sampleCount_ * sizeof(float),
                         cudaMemcpyDeviceToHost);
        if (err != cudaSuccess) throwCuda("download output", err);
    }
};

bool cudaProcessingAvailable() {
    int deviceCount = 0;
    return cudaGetDeviceCount(&deviceCount) == cudaSuccess && deviceCount > 0;
}

CudaBackgroundSubtractor::CudaBackgroundSubtractor(FrameDimensions dims) {
    (void)dims.sampleCount(); // invalid dimensions fail the same way on every build
    if (!cudaProcessingAvailable()) {
        throw ProcessingError(
            "CUDA background subtraction unavailable: no usable CUDA device");
    }
    impl_ = std::make_unique<Impl>(dims);
}

CudaBackgroundSubtractor::~CudaBackgroundSubtractor() = default;
CudaBackgroundSubtractor::CudaBackgroundSubtractor(CudaBackgroundSubtractor&&) noexcept = default;
CudaBackgroundSubtractor&
CudaBackgroundSubtractor::operator=(CudaBackgroundSubtractor&&) noexcept = default;

void CudaBackgroundSubtractor::subtract(const RawFrameView& frame,
                                        const BackgroundSpectrum& background,
                                        float* output,
                                        std::size_t outputCount) {
    if (!impl_) {
        throw ProcessingError("CudaBackgroundSubtractor is empty (moved-from)");
    }
    impl_->subtract(frame, background, output, outputCount);
}

} // namespace oct
