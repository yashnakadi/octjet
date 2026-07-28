// CPU-only stand-in compiled when no CUDA toolchain is available
// (e.g. macOS development machines). The Jetson build uses gpu_smoke.cu.
#include "oct/gpu_smoke.hpp"

#include <vector>

namespace oct {

bool built_with_cuda() { return false; }

SmokeResult run_smoke_test() {
    constexpr int n = 1024;
    std::vector<float> a(n), b(n);
    for (int i = 0; i < n; ++i) {
        a[i] = static_cast<float>(i);
        b[i] = static_cast<float>(2 * i);
    }

    SmokeResult result;
    result.used_cuda = false;
    result.detail = "built without CUDA; ran on CPU";
    result.ok = true;
    for (int i = 0; i < n; ++i) {
        if (a[i] + b[i] != static_cast<float>(3 * i)) {
            result.ok = false;
            result.detail = "CPU result mismatch at index " + std::to_string(i);
            break;
        }
    }
    return result;
}

} // namespace oct
