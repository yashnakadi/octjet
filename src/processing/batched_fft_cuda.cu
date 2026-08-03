#include "oct/batched_fft.hpp"

#include "cuda_helpers.cuh"

#include <limits>
#include <string>

namespace oct {

namespace {

const char* const kContext = "CUDA batched complex FFT";

// cufftResult is a distinct enumeration from cudaError_t and has no
// cudaGetErrorString equivalent, so it is translated explicitly here.
const char* cufftResultText(cufftResult result) {
    switch (result) {
    case CUFFT_SUCCESS:
        return "success";
    case CUFFT_INVALID_PLAN:
        return "invalid plan handle";
    case CUFFT_ALLOC_FAILED:
        return "failed to allocate GPU resources";
    case CUFFT_INVALID_TYPE:
        return "invalid transform type";
    case CUFFT_INVALID_VALUE:
        return "invalid parameter value";
    case CUFFT_INTERNAL_ERROR:
        return "internal driver error";
    case CUFFT_EXEC_FAILED:
        return "failed to execute the transform on the GPU";
    case CUFFT_SETUP_FAILED:
        return "cuFFT library failed to initialize";
    case CUFFT_INVALID_SIZE:
        return "invalid transform size";
    case CUFFT_UNALIGNED_DATA:
        return "unaligned data";
    case CUFFT_INCOMPLETE_PARAMETER_LIST:
        return "incomplete parameter list";
    case CUFFT_INVALID_DEVICE:
        return "plan used with a different device than it was created on";
    case CUFFT_PARSE_ERROR:
        return "parse error";
    case CUFFT_NO_WORKSPACE:
        return "no workspace provided";
    case CUFFT_NOT_IMPLEMENTED:
        return "not implemented";
    case CUFFT_NOT_SUPPORTED:
        return "not supported";
    default:
        return "unknown cuFFT error";
    }
}

[[noreturn]] void throwCufft(const char* stage, cufftResult result) {
    throw ProcessingError(std::string(kContext) + " failed at " + stage + ": " +
                          cufftResultText(result) + " (cufftResult " +
                          std::to_string(static_cast<int>(result)) + ")");
}

FrameDimensions validateFftDimensions(FrameDimensions dims) {
    // Throws FrameError when either dimension is zero or the product of the
    // dimensions overflows.
    (void)dims.sampleCount();

    // cufftPlan1d takes the transform length and the batch count as int.
    const std::size_t maximumInt = static_cast<std::size_t>(std::numeric_limits<int>::max());
    if (dims.spectralSamples > maximumInt) {
        throw ProcessingError("spectralSamples does not fit cuFFT's int parameter: " + std::to_string(dims.spectralSamples));
    }
    if (dims.aLines > maximumInt) {
        throw ProcessingError("aLines does not fit cuFFT's int batch parameter: " + std::to_string(dims.aLines));
    }

    if (!cuda_helpers::deviceAvailable()) {
        throw ProcessingError("CUDA batched complex FFT unavailable: no usable CUDA device");
    }

    return dims;
}

} // namespace

CudaBatchedComplexFft::CudaBatchedComplexFft(FrameDimensions dims)
    : dims_(validateFftDimensions(dims)),
    complexSampleCount_(this->dims_.sampleCount()),
    plan_(0) {
    // One contiguous batch of aLines transforms, each of length
    // spectralSamples. Created once and reused for every frame.
    const cufftResult result = cufftPlan1d(&this->plan_,
                                           static_cast<int>(this->dims_.spectralSamples),
                                           CUFFT_C2C,
                                           static_cast<int>(this->dims_.aLines));
    if (result != CUFFT_SUCCESS) {
        throwCufft("cufftPlan1d", result);
    }
}

CudaBatchedComplexFft::~CudaBatchedComplexFft() {
    // The plan is only created when the constructor completed successfully.
    cufftDestroy(this->plan_);
}

void CudaBatchedComplexFft::execute(DeviceComplexFrameBuffer& buffer) {
    const FrameDimensions bufferDims = buffer.dimensions();
    if (bufferDims.spectralSamples != this->dims_.spectralSamples || bufferDims.aLines != this->dims_.aLines) {
        throw ProcessingError(
            "buffer dimensions do not match the FFT plan: buffer=" +
            std::to_string(bufferDims.spectralSamples) + "x" +
            std::to_string(bufferDims.aLines) + ", plan=" +
            std::to_string(this->dims_.spectralSamples) + "x" +
            std::to_string(this->dims_.aLines));
    }

    if (buffer.complexSampleCount() != this->complexSampleCount_) {
        throw ProcessingError("buffer complex element count does not match the FFT plan: buffer=" +
                              std::to_string(buffer.complexSampleCount()) + ", plan=" +
                              std::to_string(this->complexSampleCount_));
    }

    // In place: the same pointer is passed as input and output. The forward
    // transform is unnormalized; the result is not scaled here.
    const cufftResult result = cufftExecC2C(this->plan_, buffer.deviceData(), buffer.deviceData(), CUFFT_FORWARD);
    if (result != CUFFT_SUCCESS) {
        throwCufft("cufftExecC2C", result);
    }

    // The transformed data stays on the device; synchronize so execution
    // errors are reported here instead of in a later stage.
    const cudaError_t errorCode = cudaDeviceSynchronize();
    if (errorCode != cudaSuccess) {
        cuda_helpers::throwCuda(kContext, "transform execution", errorCode);
    }
}

} // namespace oct
