# Third-Party Notices

OCTJet is licensed under the MIT License (see [LICENSE](LICENSE)).
Third-party components and materials remain subject to their respective
license terms.

## External Dependencies

The following dependencies are obtained and installed separately.

| Dependency | Purpose | License |
|---|---|---|
| NVIDIA CUDA Toolkit and cuFFT | GPU-accelerated reconstruction | NVIDIA CUDA Toolkit license terms |
| Qt 5 Widgets | Desktop graphical interface | Qt open-source or commercial license |
| Boost | HTTP and WebSocket interface | Boost Software License 1.0 |
| MCC Universal Library for Linux (ULDAQ) | Analog output | MIT License |
| libusb | ULDAQ dependency | LGPL-2.1-or-later |
| BitFlow SDK | Frame acquisition and GPUDirect | Proprietary |
| Teledyne DALSA Sapera LT | Windows frame acquisition | Proprietary |
| NI-DAQmx | Windows scan control | Proprietary |
| Microsoft Windows SDK | Native Windows interface | Microsoft Windows SDK license terms |

Vendor SDKs, headers, libraries, binaries, and complete example
programs are not bundled with this repository.

Redistribution of compiled binaries is subject to the applicable
licenses of their linked dependencies.

## Vendor References

The development of OCTJet was informed by vendor-provided SDK
documentation and example programs from NVIDIA, BitFlow, Measurement
Computing, Teledyne DALSA, and National Instruments.

The BitFlow acquisition implementation was developed with reference
to the BitFlow SDK's `CIsimpleCUDAGPUD.cu` example.

## OCTSharp

[OCTSharp](https://github.com/openoct/OCTSharp) was consulted as a
behavioral reference for compatibility with an existing laboratory
OCT system. No OCTSharp source files are bundled with this repository.

The version consulted (v1.4.8) carried the
[CC BY-NC-SA 4.0 license](https://creativecommons.org/licenses/by-nc-sa/4.0/).
The upstream project subsequently adopted the
[Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0).

## Research Manuscript

OCTJet is associated with the following research manuscript:

Y. Nakadi, A. Yetter, T. Lobel, and J. Won,
"Real-Time 250-kHz Spectral-Domain Optical Coherence Tomography
Using a Jetson AGX Orin," arXiv:2611.28423, 2026.

https://arxiv.org/abs/2611.28423
