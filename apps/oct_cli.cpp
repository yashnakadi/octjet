#include "oct/gpu_smoke.hpp"
#include "oct/version.hpp"

#include <cstdio>

int main() {
    std::printf("%s %s\n", oct::kEngineName, oct::kEngineVersion);
    std::printf("built with CUDA: %s\n", oct::built_with_cuda() ? "yes" : "no");

    const oct::SmokeResult result = oct::run_smoke_test();
    std::printf("smoke test: %s (%s, %s)\n",
                result.ok ? "PASS" : "FAIL",
                result.used_cuda ? "GPU" : "CPU",
                result.detail.c_str());

    return result.ok ? 0 : 1;
}
