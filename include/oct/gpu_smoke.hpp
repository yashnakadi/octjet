#pragma once

#include <string>

namespace oct {

struct SmokeResult {
    bool ok = false;        // computation produced the expected values
    bool used_cuda = false; // ran on a CUDA device (false on CPU fallback)
    std::string detail;     // device name, or error text when !ok
};

// Adds two small vectors and verifies the result — on the GPU when built
// with CUDA and a device is present, on the CPU otherwise. Exists only to
// prove the toolchain and runtime work end to end.
SmokeResult run_smoke_test();

// True when the library was compiled with the CUDA toolchain.
bool built_with_cuda();

} // namespace oct
