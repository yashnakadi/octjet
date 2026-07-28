#include "oct/gpu_smoke.hpp"

#include <cstdio>

// Minimal CTest smoke test: the build's compute path (GPU or CPU fallback)
// must produce correct results.
int main() {
    const oct::SmokeResult result = oct::run_smoke_test();
    std::printf("used_cuda=%d ok=%d detail=%s\n",
                result.used_cuda ? 1 : 0, result.ok ? 1 : 0, result.detail.c_str());
    if (!result.ok) {
        std::fprintf(stderr, "smoke test failed\n");
        return 1;
    }
    return 0;
}
