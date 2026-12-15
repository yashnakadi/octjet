# Installation

Required vendor SDKs must be installed separately. See
[THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).

## Requirements

- CMake 3.18 or newer.
- C++17-compatible compiler.
- NVIDIA CUDA Toolkit with cuFFT.
- Qt 5 Widgets (optional, for the Qt desktop interface).
- Boost (optional, for the web interface).

## Jetson AGX Orin

### Reference Environment

The embedded system described in the associated manuscript used:

| Component | Specification |
|---|---|
| Computing platform | NVIDIA Jetson AGX Orin 64 GB |
| Operating system | Ubuntu 20.04.6 LTS (ARM64) |
| JetPack | 5.1.2 |
| Linux for Tegra | R35.4.1 |
| CUDA Toolkit | 11.4 |

Check compatibility with vendor SDKs and drivers before upgrading
the operating system, JetPack, or CUDA.

### Dependencies

Install the development tools:

```bash
sudo apt update
sudo apt install build-essential
```

For the optional Qt desktop and web interfaces:

```bash
sudo apt install qtbase5-dev libboost-dev
```

Ubuntu 20.04 provides a CMake version older than the required
minimum of 3.18. Install a compatible newer version separately.

Install the following hardware-specific dependencies:

- [MCC Universal Library for Linux (ULDAQ)](https://github.com/mccdaq/uldaq)
  and its libusb dependency.
- BitFlow Linux SDK and compatible Axion driver with GPUDirect
  and Timing Sequencer support.

### Build

From the repository root:

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DOCT_ENABLE_BITFLOW=ON \
  -DBITFLOW_SDK_ROOT=/path/to/bitflow/sdk \
  -DOCT_ENABLE_MCC=ON

cmake --build build -j"$(nproc)"
```

Replace `/path/to/bitflow/sdk` with the actual SDK installation path.

The default CUDA architecture is `87` for Jetson AGX Orin.

Executables are generated under `build/`.

## Windows

### Dependencies

- Windows x64.
- Visual Studio with the MSVC C++ toolset.
- NVIDIA CUDA Toolkit compatible with the installed MSVC version.
- Teledyne DALSA Sapera LT SDK.
- NI-DAQmx with ANSI C development support.

Install the vendor SDKs according to their respective installation
instructions.

CMake uses the `SAPERADIR` environment variable to locate Sapera LT.
The SDK installation paths can also be specified through the
`SAPERA_ROOT` and `NIDAQMX_ROOT` CMake variables.

### Build

The following PowerShell example uses Visual Studio 2022 and an
NVIDIA GPU with compute capability 8.6:

```powershell
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 `
  -DCMAKE_CUDA_ARCHITECTURES=86 `
  -DOCT_ENABLE_SAPERA=ON `
  -DOCT_ENABLE_NIDAQMX=ON

cmake --build build --config Release
```

Select the Visual Studio generator compatible with your CUDA
toolkit and the CUDA architecture appropriate for your GPU.

Executables are generated under `build/Release/` when using the
Visual Studio generator.

The complete installation procedure for the current Windows
implementation has not been independently validated.

## Build Configuration

Select one acquisition and scan-control hardware pair per build.

Additional CMake options and dependency discovery paths are defined
in [CMakeLists.txt](../CMakeLists.txt).

Some resource paths are resolved at build time. Rebuild the software
after relocating the source or build directory if these paths no
longer resolve.

## Performance Configuration

The associated manuscript used the following performance settings:

- **Jetson:** MAXN mode with `jetson_clocks` enabled.
- **Windows:** High Performance power plan and NVIDIA
  maximum-performance power management.

These settings are not required for ordinary operation.

See the [associated manuscript](https://arxiv.org/abs/2611.28423)
for the experimental methodology.

## Usage

See the [usage guide](usage.md) for hardware configuration,
calibration, acquisition, and safety instructions.
