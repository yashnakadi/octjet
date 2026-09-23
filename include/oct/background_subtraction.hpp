#pragma once

#include "oct/device_frame_buffer.hpp"
#include "oct/processing_error.hpp"
#include "oct/raw_frame.hpp"
#include "oct/cuda_helpers.hpp"

#include <cstddef>
#include <memory>
#include <vector>

namespace oct {

class BackgroundSpectrum {
private:
    std::vector<float> values_;

public:
    // Throws ProcessingError when empty or containing non-finite values.
    explicit BackgroundSpectrum(std::vector<float> values);

    std::size_t size() const noexcept { return values_.size(); }
    const float* data() const noexcept { return values_.data(); }

    // Bounds-checked access; throws ProcessingError on out-of-range k.
    float value(std::size_t k) const;
};

void validateBackgroundSubtraction(const FrameDimensions& dims, const BackgroundSpectrum& background);

class CudaMeanSpectrumSubtractor {
private:
    FrameDimensions dims_;
    std::size_t sampleCount_;
    // A-line chunks the first mean-spectrum pass splits the frame into.
    std::size_t chunkCount_;
    // One float per spectral sample; reused for every frame.
    cuda_helpers::DeviceBuffer dMeanSpectrum_;
    // chunkCount_ * spectralSamples partial sums, reused for every frame.
    cuda_helpers::DeviceBuffer dPartialSums_;

public:
    explicit CudaMeanSpectrumSubtractor(FrameDimensions dims);
    ~CudaMeanSpectrumSubtractor();
    CudaMeanSpectrumSubtractor(CudaMeanSpectrumSubtractor&&) = delete;
    CudaMeanSpectrumSubtractor& operator=(CudaMeanSpectrumSubtractor&&) = delete;
    CudaMeanSpectrumSubtractor(const CudaMeanSpectrumSubtractor&) = delete;
    CudaMeanSpectrumSubtractor& operator=(const CudaMeanSpectrumSubtractor&) = delete;

    FrameDimensions dimensions() const noexcept { return dims_; }

    void subtract(CudaRawFrameView frame, DeviceFrameBuffer& output);

    // Copies the most recently computed mean spectrum to the host.
    void downloadMeanSpectrum(float* output, std::size_t outputCount) const;
};

} // namespace oct
