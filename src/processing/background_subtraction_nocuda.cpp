// Stand-in compiled when no CUDA toolchain is available (e.g. macOS
// development machines). There is deliberately no CPU fallback: construction
// and processing fail with a clear ProcessingError. The Jetson build uses
// background_subtraction_cuda.cu.
#include "oct/background_subtraction.hpp"

namespace oct {

namespace {
[[noreturn]] void throwUnavailable() {
    throw ProcessingError(
        "CUDA background subtraction unavailable: engine built without CUDA");
}
} // namespace

// Empty definition so unique_ptr<Impl> members can be destroyed in this TU.
struct CudaBackgroundSubtractor::Impl {};

bool cudaProcessingAvailable() { return false; }

CudaBackgroundSubtractor::CudaBackgroundSubtractor(FrameDimensions dims) {
    (void)dims.sampleCount(); // invalid dimensions fail the same way on every build
    throwUnavailable();
}

CudaBackgroundSubtractor::~CudaBackgroundSubtractor() = default;
CudaBackgroundSubtractor::CudaBackgroundSubtractor(CudaBackgroundSubtractor&&) noexcept = default;
CudaBackgroundSubtractor&
CudaBackgroundSubtractor::operator=(CudaBackgroundSubtractor&&) noexcept = default;

void CudaBackgroundSubtractor::subtract(const RawFrameView& frame,
                                        const BackgroundSpectrum& background,
                                        float* output,
                                        std::size_t outputCount) {
    // Unreachable in practice (the constructor always throws), but validates
    // and fails clearly if ever called.
    validateBackgroundSubtraction(frame.dimensions(), background, output, outputCount);
    throwUnavailable();
}

} // namespace oct
