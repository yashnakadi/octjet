# OCTJet

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25254190.svg)](https://doi.org/10.5281/zenodo.25254190)

**Version:** 0.1.0 | **Released:** December 15, 2026

A native C++17/CUDA engine for real-time spectral-domain optical coherence
tomography (SD-OCT), integrating high-speed acquisition, GPU reconstruction,
hardware-synchronized galvanometer control, live visualization, and raw
data capture.

Designed primarily for the NVIDIA Jetson AGX Orin, with support for
Windows workstations.

**Developer:** Yash Nakadi, Department of Computer Science and Engineering,
University at Buffalo.

Developed in the laboratory of Prof. Jungeun Won, Department of Biomedical
Engineering, University at Buffalo.

## Development Status

This initial release is based on the implementation described in
the associated [preprint](https://arxiv.org/abs/2611.28423).
The manuscript is currently under review, and subsequent releases
may incorporate changes arising from peer review, bug fixes, and
further software improvements.

This software was developed and evaluated as research software using
specific OCT hardware configurations. Compatibility with other
acquisition devices and system configurations has not been validated.
Support for custom hardware configurations and feature requests is
not guaranteed.

## Features

- Real-time OCT acquisition and reconstruction at a 250-kHz A-scan rate.
- CUDA-accelerated spectral processing and batched FFT.
- Direct GPU access to acquisition buffers on Jetson.
- Hardware-synchronized galvanometer scanning.
- B-scan, volumetric, and repeated B-scan acquisition.
- Live B-scan, spectrum, and en face visualization.
- Volume-aligned raw data capture with JSON metadata.
- Desktop, browser-based, and headless interfaces.

## Architecture

The Jetson implementation uses camera-derived hardware timing and
CUDA-accessible pinned acquisition buffers, eliminating explicit
host-to-device transfers of acquired B-scans.

The system architecture and reconstruction pipeline are described
in the associated [manuscript](https://arxiv.org/abs/2611.28423).

## Platform Support

| | Jetson | Windows |
|---|---|---|
| Computing platform | NVIDIA Jetson AGX Orin | NVIDIA GPU workstation |
| Acquisition | BitFlow Axion | Sapera LT |
| Scan control | MCC ULDAQ | NI-DAQmx |
| Desktop interface | Qt | Win32 |
| Web interface | Yes | Yes |
| Headless interface | Yes | Yes |

Both platforms share the C++/CUDA reconstruction pipeline and session
runtime. Live acquisition and reconstruction on both platforms were
experimentally evaluated in the associated manuscript.

## Performance

Measured on the NVIDIA Jetson AGX Orin at a 250-kHz A-scan acquisition rate.

| Metric | 512 active A-scans | 1024 active A-scans |
|---|---:|---:|
| B-scan acquisition interval | 2.648 ms | 4.696 ms |
| Mean GPU execution time | 0.296 ms | 0.552 ms |
| Mean processing latency | 0.634 ms | 0.889 ms |

- 800,000 B-scans processed over 62.6 minutes without reported frame loss.
- Real-time visualization at a target preview rate of 30 Hz.
- 67 W measured active wall power, compared with 155 W for the
  reference workstation.
- Approximately 2.3 times the wall-energy efficiency of the reference
  workstation.

The tabulated measurements were performed with visualization disabled.
The sustained acquisition measurement was performed with the GUI enabled.

Wall-power measurements included the computing platform and the
Camera Link-powered camera under the matched visualization-disabled
1024-A-scan workload.

These results are from the evaluated implementation described in the
[manuscript](https://arxiv.org/abs/2611.28423).

## Requirements

- CMake 3.18+
- C++17 compiler
- NVIDIA CUDA Toolkit with cuFFT
- Qt 5 Widgets (optional)
- Boost (optional)

Hardware-specific dependencies:

- **Jetson:** BitFlow SDK and MCC ULDAQ.
- **Windows:** Sapera LT and NI-DAQmx.

Required SDKs and libraries must be obtained and installed separately.

## Installation

See the [installation guide](docs/installation.md) for platform-specific
dependencies and build instructions.

## Usage

| Interface | Executable |
|---|---|
| Qt desktop | `oct_gui` |
| Windows desktop | `oct_gui_win32` |
| Browser | `oct_web` |
| Headless | `oct_headless` |

See the [usage guide](docs/usage.md) for hardware configuration,
calibration, acquisition, and data capture.

## Adapting to Other OCT Systems

OCTJet separates acquisition, scan control, reconstruction, and
application logic to facilitate customization.

| Directory | Purpose |
|---|---|
| `src/acquisition/` | Camera and frame-grabber integration |
| `src/hardware/` | Scan waveform generation and analog-output control |
| `src/processing/` | CUDA reconstruction and spectral processing |
| `src/app/` | Session management and acquisition workflows |
| `src/storage/` | Calibration input and raw-capture output |
| `src/network/` | Web server and communication protocol |
| `src/common/` | Shared frame representations |
| `include/oct/` | Shared definitions and interfaces |
| `apps/` | Application entry points and desktop interfaces |
| `web/` | Browser interface |
| `config/` | Windows hardware configuration |
| `calibration/` | Instrument-specific spectral calibration files |

Additional acquisition and scan-control hardware can be supported
by extending the hardware implementations, build configuration,
and hardware selection in `src/app/live_hardware.hpp`.

The current implementation uses 2048 spectral samples and 10-bit
camera data. Other acquisition formats require corresponding
source-code modifications.

## Safety and Security

OCTJet is research software and is not intended for clinical
diagnosis or treatment.

External optical safety controls and appropriate hardware interlocks
are required. Acquisition failure or abnormal termination may prevent
normal hardware shutdown.

The web interface has no authentication or encryption and must only
be used on an isolated, access-controlled network.

Review the [safety instructions](docs/usage.md#safety) before operating
connected hardware.

## Citation

If you use OCTJet in your research, please cite the software
([CITATION.cff](CITATION.cff)) and the associated preprint:

> Y. Nakadi, A. Yetter, T. Lobel, and J. Won,
> "Real-Time 250-kHz Spectral-Domain Optical Coherence Tomography
> Using a Jetson AGX Orin," arXiv:2611.28423, 2026.
> https://arxiv.org/abs/2611.28423

## Acknowledgments

The associated research was supported by the National Center for
Advancing Translational Sciences of the National Institutes of Health
under award K12TR005295 to the University at Buffalo, the UB SEAS
Summer Undergraduate Research Experience (SURE) Program, and
start-up research funds.

The content is solely the responsibility of the authors and does
not necessarily represent the official views of the NIH.

## Contact

- **Yash Nakadi (Developer):** ynakadi@buffalo.edu
- **Prof. Jungeun Won (Principal Investigator):** jungeunw@buffalo.edu

## License

© The Research Foundation for the State University of New York, 2026

OCTJet is licensed under the [MIT License](LICENSE).

External dependencies, third-party acknowledgments, and applicable
licensing information are provided in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
