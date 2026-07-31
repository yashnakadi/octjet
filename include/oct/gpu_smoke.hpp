#pragma once

#include <string>

namespace oct {

struct SmokeResult {
    bool ok = false;    // computation produced the expected values
    std::string detail; // device name, or error text when !ok
};

// Adds two small vectors on the GPU and verifies the result. Exists only to
// prove the CUDA toolchain and runtime work end to end. Fails (ok == false)
// when no CUDA device is usable.
SmokeResult run_smoke_test();

} // namespace oct
