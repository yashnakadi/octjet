#include "oct/gpu_smoke.hpp"

#include <cuda_runtime.h>

#include <vector>

namespace oct {
namespace {

__global__ void addKernel(const float* a, const float* b, float* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = a[i] + b[i];
    }
}

SmokeResult cpuFallback(const char* reason) {
    SmokeResult result;
    result.used_cuda = false;
    result.detail = reason;

    constexpr int n = 1024;
    result.ok = true;
    for (int i = 0; i < n; ++i) {
        const float sum = static_cast<float>(i) + static_cast<float>(2 * i);
        if (sum != static_cast<float>(3 * i)) {
            result.ok = false;
            break;
        }
    }
    return result;
}

} // namespace

bool built_with_cuda() { return true; }

SmokeResult run_smoke_test() {
    int deviceCount = 0;
    if (cudaGetDeviceCount(&deviceCount) != cudaSuccess || deviceCount == 0) {
        return cpuFallback("no CUDA device available; ran on CPU");
    }

    constexpr int n = 1024;
    std::vector<float> a(n), b(n), out(n, 0.0f);
    for (int i = 0; i < n; ++i) {
        a[i] = static_cast<float>(i);
        b[i] = static_cast<float>(2 * i);
    }

    SmokeResult result;
    result.used_cuda = true;

    float* dA = nullptr;
    float* dB = nullptr;
    float* dOut = nullptr;
    cudaError_t err = cudaSuccess;

    const auto fail = [&](const char* stage, cudaError_t e) {
        result.ok = false;
        result.detail = std::string(stage) + ": " + cudaGetErrorString(e);
        cudaFree(dA);
        cudaFree(dB);
        cudaFree(dOut);
        return result;
    };

    const size_t bytes = n * sizeof(float);
    if ((err = cudaMalloc(&dA, bytes)) != cudaSuccess) return fail("cudaMalloc a", err);
    if ((err = cudaMalloc(&dB, bytes)) != cudaSuccess) return fail("cudaMalloc b", err);
    if ((err = cudaMalloc(&dOut, bytes)) != cudaSuccess) return fail("cudaMalloc out", err);
    if ((err = cudaMemcpy(dA, a.data(), bytes, cudaMemcpyHostToDevice)) != cudaSuccess)
        return fail("cudaMemcpy a", err);
    if ((err = cudaMemcpy(dB, b.data(), bytes, cudaMemcpyHostToDevice)) != cudaSuccess)
        return fail("cudaMemcpy b", err);

    const int threads = 256;
    const int blocks = (n + threads - 1) / threads;
    addKernel<<<blocks, threads>>>(dA, dB, dOut, n);
    if ((err = cudaGetLastError()) != cudaSuccess) return fail("kernel launch", err);
    if ((err = cudaDeviceSynchronize()) != cudaSuccess) return fail("kernel execution", err);
    if ((err = cudaMemcpy(out.data(), dOut, bytes, cudaMemcpyDeviceToHost)) != cudaSuccess)
        return fail("cudaMemcpy out", err);

    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dOut);

    result.ok = true;
    for (int i = 0; i < n; ++i) {
        if (out[i] != static_cast<float>(3 * i)) {
            result.ok = false;
            result.detail = "GPU result mismatch at index " + std::to_string(i);
            return result;
        }
    }

    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) {
        result.detail = prop.name;
    }
    return result;
}

} // namespace oct
