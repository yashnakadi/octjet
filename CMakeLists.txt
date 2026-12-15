cmake_minimum_required(VERSION 3.18)
project(octjet VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# CUDA is required. OCTJet targets the NVIDIA Jetson AGX Orin, and also
# builds on the Windows OCT workstation (MSVC + CUDA).
#
# On Windows the compute capability of the workstation GPU must be given
# explicitly, for example -DCMAKE_CUDA_ARCHITECTURES=86. It is checked here,
# before enable_language(CUDA), because that call would otherwise fill in the
# compiler's default and hide the omission.
if(WIN32 AND NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
  message(FATAL_ERROR
    "Windows builds need the workstation GPU's compute capability: pass "
    "-DCMAKE_CUDA_ARCHITECTURES=<cc>, for example 86 for an RTX 30-series "
    "or 89 for an RTX 40-series GPU. No default is assumed.")
endif()

include(CheckLanguage)
check_language(CUDA)
if(NOT CMAKE_CUDA_COMPILER)
  message(FATAL_ERROR
    "OCTJet requires the CUDA toolchain and targets the NVIDIA Jetson "
    "AGX Orin. No CUDA compiler was found; install the JetPack CUDA toolkit "
    "or set CMAKE_CUDA_COMPILER to the nvcc path.")
endif()
enable_language(CUDA)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 87) # Jetson AGX Orin
endif()

# MSVC reads source files in the system code page unless told otherwise; the
# sources are UTF-8 (a few comments and GUI strings use non-ASCII text).
add_compile_options(
  $<$<COMPILE_LANG_AND_ID:CXX,MSVC>:/utf-8>
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:MSVC>>:-Xcompiler=/utf-8>
)

# Host C++ translation units include public headers that need
# <cuda_runtime.h> (via oct/cuda_helpers.hpp), so the toolkit include
# directories must reach ordinary CXX compiles as well.
find_package(CUDAToolkit REQUIRED)

# BitFlow live acquisition is Jetson-only hardware support. With it OFF the
# core library and its hardware-independent tests still build; oct_gui is not
# built because it is purely a live-hardware application.
option(OCT_ENABLE_BITFLOW "Enable BitFlow live acquisition" OFF)

# MCC USB-2627 galvo scan output. Independent of BitFlow so either can be
# built alone; the scan waveform code itself is hardware-free and always in
# oct_core.
option(OCT_ENABLE_MCC "Enable MCC USB-2627 scan output" OFF)

if(OCT_ENABLE_MCC)
  find_path(ULDAQ_INCLUDE_DIR NAMES uldaq.h)
  find_library(ULDAQ_LIBRARY NAMES uldaq)
  if(NOT ULDAQ_INCLUDE_DIR OR NOT ULDAQ_LIBRARY)
    message(FATAL_ERROR
      "OCT_ENABLE_MCC=ON requires the MCC UL for Linux SDK (uldaq.h and "
      "libuldaq). Install it, or pass -DULDAQ_INCLUDE_DIR=... and "
      "-DULDAQ_LIBRARY=...")
  endif()
  message(STATUS "uldaq include: ${ULDAQ_INCLUDE_DIR}")
  message(STATUS "uldaq library: ${ULDAQ_LIBRARY}")
endif()

# --- Windows workstation hardware -------------------------------------------
#
# Teledyne DALSA Sapera LT (Xtium2-CL MX4 frame grabber) and NI-DAQmx (galvo
# output, external sample clock, start trigger, gate counter). Windows-only,
# OFF by default, and never needed by a Jetson build. Together they replace
# BitFlow and the MCC; the CUDA pipeline, session, frontends, and tests are
# the same sources on both platforms.
option(OCT_ENABLE_SAPERA "Enable Teledyne DALSA Sapera LT acquisition (Windows workstation)" OFF)
option(OCT_ENABLE_NIDAQMX "Enable NI-DAQmx galvo scan output (Windows workstation)" OFF)

if((OCT_ENABLE_SAPERA OR OCT_ENABLE_NIDAQMX) AND NOT WIN32)
  message(FATAL_ERROR "OCT_ENABLE_SAPERA and OCT_ENABLE_NIDAQMX are Windows-only.")
endif()

if((OCT_ENABLE_SAPERA OR OCT_ENABLE_NIDAQMX) AND (OCT_ENABLE_BITFLOW OR OCT_ENABLE_MCC))
  message(FATAL_ERROR
    "Choose one live hardware platform per build: BitFlow/MCC (Jetson) or "
    "Sapera/NI-DAQmx (Windows).")
endif()

if(OCT_ENABLE_SAPERA)
  # The SDK layout is located through cache paths rather than assumed. The
  # hints are where Sapera LT normally installs (SAPERADIR is set by its
  # installer); override any of the four variables if they differ.
  set(SAPERA_ROOT "$ENV{SAPERADIR}" CACHE PATH "Sapera LT install directory")
  find_path(SAPERA_CLASSES_INCLUDE_DIR NAMES SapClassBasic.h
    HINTS "${SAPERA_ROOT}" PATH_SUFFIXES Classes/Basic Include)
  find_path(SAPERA_CORE_INCLUDE_DIR NAMES corapi.h
    HINTS "${SAPERA_ROOT}" PATH_SUFFIXES Include)
  find_library(SAPERA_CLASSES_LIBRARY NAMES SapClassBasic
    HINTS "${SAPERA_ROOT}" PATH_SUFFIXES Lib/Win64 Lib/x64 Lib)
  find_library(SAPERA_CORE_LIBRARY NAMES corapi
    HINTS "${SAPERA_ROOT}" PATH_SUFFIXES Lib/Win64 Lib/x64 Lib)
  if(NOT SAPERA_CLASSES_INCLUDE_DIR OR NOT SAPERA_CORE_INCLUDE_DIR OR
     NOT SAPERA_CLASSES_LIBRARY OR NOT SAPERA_CORE_LIBRARY)
    message(FATAL_ERROR
      "OCT_ENABLE_SAPERA=ON requires the Sapera LT SDK. Set SAPERA_ROOT, or "
      "SAPERA_CLASSES_INCLUDE_DIR (SapClassBasic.h), SAPERA_CORE_INCLUDE_DIR "
      "(corapi.h), SAPERA_CLASSES_LIBRARY and SAPERA_CORE_LIBRARY directly.")
  endif()
  message(STATUS "Sapera classes include: ${SAPERA_CLASSES_INCLUDE_DIR}")
  message(STATUS "Sapera core include: ${SAPERA_CORE_INCLUDE_DIR}")
  message(STATUS "Sapera libraries: ${SAPERA_CLASSES_LIBRARY}; ${SAPERA_CORE_LIBRARY}")
endif()

if(OCT_ENABLE_NIDAQMX)
  # The ANSI C support NI-DAQmx installs for external compilers.
  set(NIDAQMX_ROOT
    "C:/Program Files (x86)/National Instruments/Shared/ExternalCompilerSupport/C"
    CACHE PATH "NI-DAQmx ANSI C support directory")
  find_path(NIDAQMX_INCLUDE_DIR NAMES NIDAQmx.h
    HINTS "${NIDAQMX_ROOT}" PATH_SUFFIXES include)
  find_library(NIDAQMX_LIBRARY NAMES NIDAQmx
    HINTS "${NIDAQMX_ROOT}" PATH_SUFFIXES lib64/msvc lib32/msvc)
  if(NOT NIDAQMX_INCLUDE_DIR OR NOT NIDAQMX_LIBRARY)
    message(FATAL_ERROR
      "OCT_ENABLE_NIDAQMX=ON requires NI-DAQmx with its ANSI C support. Set "
      "NIDAQMX_ROOT, or NIDAQMX_INCLUDE_DIR (NIDAQmx.h) and NIDAQMX_LIBRARY "
      "(NIDAQmx.lib) directly.")
  endif()
  message(STATUS "NI-DAQmx include: ${NIDAQMX_INCLUDE_DIR}")
  message(STATUS "NI-DAQmx library: ${NIDAQMX_LIBRARY}")
endif()

if(OCT_ENABLE_BITFLOW)
  if(NOT DEFINED BITFLOW_SDK_ROOT)
    message(FATAL_ERROR
      "OCT_ENABLE_BITFLOW=ON requires BITFLOW_SDK_ROOT, for example "
      "-DBITFLOW_SDK_ROOT=/home/octlab/bitflow/sdk")
  endif()

  set(BITFLOW_INCLUDE_DIR
    "${BITFLOW_SDK_ROOT}/inc")

  set(BITFLOW_GPUD_INCLUDE_DIR
    "${BITFLOW_SDK_ROOT}/src")

  set(BITFLOW_CI_LIBRARY
    "${BITFLOW_SDK_ROOT}/64b/lib/libBFciLib.a")

  if(NOT EXISTS "${BITFLOW_INCLUDE_DIR}/BFciLib.h")
    message(FATAL_ERROR
      "BitFlow header not found: "
      "${BITFLOW_INCLUDE_DIR}/BFciLib.h")
  endif()

  if(NOT EXISTS "${BITFLOW_GPUD_INCLUDE_DIR}/BFPCI2PCI.h")
    message(FATAL_ERROR
      "BitFlow GPUD header not found: "
      "${BITFLOW_GPUD_INCLUDE_DIR}/BFPCI2PCI.h")
  endif()

  if(NOT EXISTS "${BITFLOW_CI_LIBRARY}")
    message(FATAL_ERROR
      "BitFlow library not found: "
      "${BITFLOW_CI_LIBRARY}")
  endif()

  message(STATUS "BitFlow SDK root: ${BITFLOW_SDK_ROOT}")
  message(STATUS "BitFlow include: ${BITFLOW_INCLUDE_DIR}")
  message(STATUS "BitFlow GPUD include: ${BITFLOW_GPUD_INCLUDE_DIR}")
  message(STATUS "BitFlow library: ${BITFLOW_CI_LIBRARY}")
endif()

add_library(oct_warnings INTERFACE)
target_compile_options(oct_warnings INTERFACE
  $<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic>
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-Xcompiler=-Wall,-Wextra>
  # MSVC: cl.exe does not understand -Wextra, and /Wall floods with system
  # header warnings, so /W4 is the equivalent level.
  $<$<COMPILE_LANG_AND_ID:CXX,MSVC>:/W4>
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:MSVC>>:-Xcompiler=/W4>
)

add_library(oct_core STATIC
  src/acquisition/bitflow_geometry.cpp
  src/app/oct_diagnostics.cpp
  src/app/oct_session_config.cpp
  src/app/en_face.cpp
  src/app/preview_scheduler.cpp
  src/app/raw_capture.cpp
  src/hardware/scan_waveform.cpp
  src/common/raw_frame.cpp
  src/processing/background_subtraction.cpp
  src/processing/k_linearization.cpp
  src/processing/spectral_window.cpp
  src/processing/dispersion.cpp
  src/storage/calibration_csv.cpp
  src/storage/background_file.cpp
  src/storage/image_writer.cpp
  src/storage/raw_capture_writer.cpp
  src/processing/gpu_smoke.cu
  src/processing/background_subtraction_cuda.cu
  src/processing/device_frame_buffer_cuda.cu
  src/processing/device_complex_frame_buffer_cuda.cu
  src/processing/k_linearization_cuda.cu
  src/processing/spectral_window_cuda.cu
  src/processing/real_to_complex_cuda.cu
  src/processing/spectral_preprocessing_cuda.cu
  src/processing/batched_fft_cuda.cu
  src/processing/device_image_buffer_cuda.cu
  src/processing/image_formation_cuda.cu
  src/processing/oct_pipeline_cuda.cu
  src/processing/oct_preview_cuda.cu
  src/processing/en_face_projection_cuda.cu
)
target_include_directories(oct_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
# CUDA::cudart and CUDA::cufft are PUBLIC so their include directories
# propagate to every consumer of the public headers (tests, oct_gui).
# <cufft.h> is needed publicly because DeviceComplexFrameBuffer exposes
# cufftComplex and CudaBatchedComplexFft owns a cufftHandle.
target_link_libraries(oct_core PUBLIC CUDA::cudart CUDA::cufft PRIVATE oct_warnings)

# oct_bitflow is the live acquisition support library. It can be built on its
# own, without MCC scan control.
if(OCT_ENABLE_BITFLOW)
  add_library(oct_bitflow STATIC
    src/acquisition/bitflow_frame_source.cpp
  )

  target_include_directories(oct_bitflow
    PUBLIC
      "${BITFLOW_INCLUDE_DIR}"
    PRIVATE
      "${BITFLOW_GPUD_INCLUDE_DIR}"
  )

  target_link_libraries(oct_bitflow
    PUBLIC
      oct_core
      "${BITFLOW_CI_LIBRARY}"
      CUDA::cuda_driver
      CUDA::cudart
    PRIVATE
      oct_warnings
  )
endif()

# oct_mcc is the galvo scan-output support library. It can be built on its
# own, without BitFlow acquisition.
if(OCT_ENABLE_MCC)
  add_library(oct_mcc STATIC
    src/hardware/mcc_scan_controller.cpp
  )

  target_include_directories(oct_mcc
    PUBLIC
      "${ULDAQ_INCLUDE_DIR}"
  )

  target_link_libraries(oct_mcc
    PUBLIC
      oct_core
      "${ULDAQ_LIBRARY}"
    PRIVATE
      oct_warnings
  )
endif()

# The vendor-free half of the Windows hardware layer: workstation
# configuration, Sapera geometry and buffer ownership, the 10-bit sample
# check, and the NI-DAQmx scan plan. No Sapera or NI header, so it is built on
# every platform and its tests run on the Jetson and any host too.
add_library(oct_windows_support STATIC
  src/acquisition/sapera_geometry.cpp
  src/app/windows_hardware_config.cpp
  src/hardware/nidaqmx_scan_plan.cpp
)
target_link_libraries(oct_windows_support PUBLIC oct_core PRIVATE oct_warnings)

# Sapera LT acquisition. The SDK include paths are PRIVATE: no header outside
# src/acquisition/sapera_frame_source.cpp includes Sapera.
if(OCT_ENABLE_SAPERA)
  add_library(oct_sapera STATIC
    src/acquisition/sapera_frame_source.cpp
  )
  target_include_directories(oct_sapera PRIVATE
    "${SAPERA_CLASSES_INCLUDE_DIR}"
    "${SAPERA_CORE_INCLUDE_DIR}"
  )
  # Sapera includes <windows.h>; NOMINMAX keeps its min/max macros away from
  # std::min, std::max, and std::numeric_limits.
  target_compile_definitions(oct_sapera PRIVATE NOMINMAX)
  target_link_libraries(oct_sapera
    PUBLIC
      oct_windows_support
      oct_core
      CUDA::cudart
    PRIVATE
      "${SAPERA_CLASSES_LIBRARY}"
      "${SAPERA_CORE_LIBRARY}"
      oct_warnings
  )
endif()

# NI-DAQmx galvo output. NIDAQmx.h stays inside
# src/hardware/nidaqmx_scan_controller.cpp.
if(OCT_ENABLE_NIDAQMX)
  add_library(oct_nidaqmx STATIC
    src/hardware/nidaqmx_scan_controller.cpp
  )
  target_include_directories(oct_nidaqmx PRIVATE "${NIDAQMX_INCLUDE_DIR}")
  target_compile_definitions(oct_nidaqmx PRIVATE NOMINMAX)
  target_link_libraries(oct_nidaqmx
    PUBLIC
      oct_windows_support
      oct_core
    PRIVATE
      "${NIDAQMX_LIBRARY}"
      oct_warnings
  )
endif()

# The live hardware pair OctSession drives. One per build; see
# src/app/live_hardware.hpp.
set(OCT_LIVE_HARDWARE OFF)
if(OCT_ENABLE_BITFLOW AND OCT_ENABLE_MCC)
  set(OCT_LIVE_HARDWARE ON)
elseif(OCT_ENABLE_SAPERA AND OCT_ENABLE_NIDAQMX)
  set(OCT_LIVE_HARDWARE ON)

  # The workstation hardware file compiled into the Windows session. The
  # OCT_HARDWARE_CONFIG environment variable overrides it at run time.
  set(OCT_WINDOWS_HARDWARE_CONFIG "${CMAKE_CURRENT_SOURCE_DIR}/config/windows_workstation.cfg"
    CACHE FILEPATH "Windows workstation hardware configuration file")
  file(TO_CMAKE_PATH "${OCT_WINDOWS_HARDWARE_CONFIG}" OCT_WINDOWS_HARDWARE_CONFIG_PATH)
endif()

# oct_session is the live OCT runtime: acquisition, CUDA processing, scan
# control, preview transfer, diagnostics, and safe shutdown. It drives one
# acquisition and one scan output, BitFlow and the MCC on the Jetson or
# Sapera and NI-DAQmx on Windows, so it is built only when a pair is enabled.
#
# It depends on no GUI or image library, which is what keeps Qt out of the
# engine and lets the runtime be tested without a display.
if(OCT_LIVE_HARDWARE)
  # OctSession is run on a worker thread by oct_gui, so consumers need pthreads
  # on Linux.
  find_package(Threads REQUIRED)

  add_library(oct_session STATIC
    src/app/oct_session.cpp
  )

  if(OCT_ENABLE_BITFLOW AND OCT_ENABLE_MCC)
    target_link_libraries(oct_session
      PUBLIC
        oct_bitflow
        oct_mcc
        oct_core
        Threads::Threads
      PRIVATE
        oct_warnings
    )
  else()
    target_link_libraries(oct_session
      PUBLIC
        oct_sapera
        oct_nidaqmx
        oct_windows_support
        oct_core
        Threads::Threads
      PRIVATE
        oct_warnings
    )
    target_compile_definitions(oct_session PRIVATE
      OCT_LIVE_WINDOWS
      OCT_WINDOWS_HARDWARE_CONFIG_DEFAULT="${OCT_WINDOWS_HARDWARE_CONFIG_PATH}"
    )
  endif()

  # Dependency-free frontend for sustained, display-free measurements. It
  # drives the same OctSession on both live-hardware platforms and writes the
  # identical interval diagnostics to CSV; no Qt, Boost, or browser is used.
  add_executable(oct_headless
    apps/oct_headless.cpp
  )
  target_link_libraries(oct_headless
    PRIVATE
      oct_session
      oct_warnings
  )

  # Native Windows frontend, functionally equivalent to oct_gui, built only
  # from Windows SDK APIs: no Qt, MFC, WinUI, .NET, or other GUI library.
  # Windows-only, and only with the workstation hardware pair. A GUI-subsystem
  # (WIN32) executable with Unicode Win32 APIs.
  if(WIN32 AND OCT_ENABLE_SAPERA AND OCT_ENABLE_NIDAQMX)
    add_executable(oct_gui_win32 WIN32
      apps/oct_gui_win32.cpp
      apps/oct_win32_main_window.cpp
      apps/oct_win32_main_window.hpp
      apps/oct_win32_bscan_view.cpp
      apps/oct_win32_bscan_view.hpp
      apps/oct_win32_spectrum_plot.cpp
      apps/oct_win32_spectrum_plot.hpp
      apps/oct_win32_gui_model.cpp
      apps/oct_win32_gui_model.hpp
    )

    target_compile_definitions(oct_gui_win32
      PRIVATE
        UNICODE
        _UNICODE
        NOMINMAX
        _WIN32_WINNT=0x0A00
    )

    target_include_directories(oct_gui_win32
      PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/apps
    )

    target_link_libraries(oct_gui_win32
      PRIVATE
        oct_session
        oct_warnings
        user32
        gdi32
        comctl32
        comdlg32
        ole32
        shell32
    )
  endif()

  # oct_gui is the user-facing frontend. Qt is confined to this target: the
  # shared libraries never see it.
  #
  # Qt5 is what JetPack 5.1.2 / Ubuntu 20.04 ships.
  find_package(Qt5 QUIET COMPONENTS Widgets)

  if(Qt5_FOUND)
    message(STATUS "Qt5 Widgets version: ${Qt5Widgets_VERSION}")

    add_executable(oct_gui
      apps/oct_gui.cpp
      apps/oct_main_window.cpp
      apps/oct_main_window.hpp
      apps/spectrum_plot_widget.cpp
      apps/spectrum_plot_widget.hpp
    )

    # OctMainWindow uses Q_OBJECT, so it needs moc.
    set_target_properties(oct_gui PROPERTIES AUTOMOC ON)

    target_link_libraries(oct_gui
      PRIVATE
        oct_session
        oct_warnings
        Qt5::Widgets
    )

    target_include_directories(oct_gui
      PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/apps
    )
  else()
    message(STATUS
      "Qt5 Widgets not found: oct_gui will not be built. Install qtbase5-dev "
      "to build the GUI. The libraries and tests are unaffected.")
  endif()
endif()

# --- Web frontend ----------------------------------------------------------
#
# The route table is hardware-free and kept in its own library so its tests
# need no Boost, CUDA, BitFlow, MCC, or Qt.
add_library(oct_web_routes STATIC
  src/network/oct_web_routes.cpp
)
target_include_directories(oct_web_routes PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(oct_web_routes PRIVATE oct_warnings)

# The wire protocol: the JSON the browser sends, the configuration conversion,
# and the published messages. Boost-free and hardware-free, so its tests need
# no web server and no Jetson. It links oct_core because a start command is
# put through the engine's own validateOctSessionConfig().
add_library(oct_web_protocol STATIC
  src/network/oct_web_protocol.cpp
)
target_include_directories(oct_web_protocol PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(oct_web_protocol PUBLIC oct_core PRIVATE oct_warnings)

# oct_web is now a real hardware frontend: it runs an OctSession exactly as
# oct_gui does, so it needs the same hardware options, plus Boost. Boost is
# required by nothing else in the project.
#
#   oct_core -> oct_bitflow -> oct_mcc -> oct_session -> oct_gui (Qt)
#                                                     -> oct_web (Boost)
if(TARGET oct_session)
  # Probed rather than REQUIRED so a machine without Boost can still configure
  # and build everything else.
  #
  # Only the headers are required: Beast and Asio are header-only, and
  # Boost.System became header-only in 1.69. Boost 1.71 (Ubuntu 20.04, the
  # Jetson) still ships the compiled stub, while Boost 1.87 and later removed
  # it entirely, so the component is linked only when it actually exists.
  find_package(Boost QUIET)

  if(Boost_FOUND)
    message(STATUS "Boost version: ${Boost_VERSION}")

    add_executable(oct_web
      apps/oct_web.cpp
      src/network/oct_web_server.cpp
    )

    target_link_libraries(oct_web
      PRIVATE
        oct_session
        oct_web_routes
        oct_web_protocol
        oct_warnings
        Boost::boost
    )

    # Boost.Asio needs the target Windows version (0x0A00 is Windows 10).
    if(WIN32)
      target_compile_definitions(oct_web PRIVATE _WIN32_WINNT=0x0A00)
    endif()

    find_package(Boost QUIET COMPONENTS system)
    if(TARGET Boost::system)
      target_link_libraries(oct_web PRIVATE Boost::system)
      message(STATUS "Boost.System: linking the compiled library")
    else()
      message(STATUS "Boost.System: header-only, nothing to link")
    endif()

    # The frontend is copied next to the executable and its absolute path is
    # compiled in, so oct_web finds it regardless of the working directory it
    # is launched from.
    set(OCT_WEB_ROOT "${CMAKE_CURRENT_BINARY_DIR}/web")
    target_compile_definitions(oct_web PRIVATE OCT_WEB_DEFAULT_ROOT="${OCT_WEB_ROOT}")

    # The browser configures the session, so this is only the calibration path
    # the form is pre-filled with. It is the same file the calibration and
    # k-linearization tests already use; oct_gui has no default here because
    # the operator Browses for one.
    target_compile_definitions(oct_web PRIVATE
      OCT_WEB_CALIBRATION_FILE="${CMAKE_CURRENT_SOURCE_DIR}/calibration/human_eye.csv")

    add_custom_command(TARGET oct_web POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_directory
        "${CMAKE_CURRENT_SOURCE_DIR}/web" "${OCT_WEB_ROOT}"
      COMMENT "Copying web frontend to ${OCT_WEB_ROOT}"
    )
  else()
    message(STATUS
      "Boost not found: oct_web will not be built. Install libboost-dev "
      "(Beast and Asio are header-only). Everything else is unaffected.")
  endif()
else()
  message(STATUS
    "oct_web will not be built: it runs an OctSession, so it needs "
    "OCT_ENABLE_BITFLOW=ON and OCT_ENABLE_MCC=ON (Jetson), or "
    "OCT_ENABLE_SAPERA=ON and OCT_ENABLE_NIDAQMX=ON (Windows). oct_web_routes "
    "and its tests are unaffected.")
endif()

# --- Tests -----------------------------------------------------------------
#
# The test suite is kept outside the published repository. OFF by default, so
# a fresh clone configures and builds the production targets without tests/.
# Turn it on only where a tests/ directory is present.
option(OCT_BUILD_TESTS "Build the local test suite in tests/ (not part of the published repository)" OFF)

if(OCT_BUILD_TESTS)
if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests")
  message(FATAL_ERROR
    "OCT_BUILD_TESTS=ON, but ${CMAKE_CURRENT_SOURCE_DIR}/tests does not exist. "
    "The test suite is not part of the published repository; configure with "
    "-DOCT_BUILD_TESTS=OFF (the default).")
endif()

enable_testing()

# Test-only helpers (for example tests/cuda_raw_test_frame.hpp) live under
# tests/ and are never part of oct_core.
set(OCT_TEST_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/tests")

add_executable(oct_smoke_test tests/test_smoke.cpp)
target_link_libraries(oct_smoke_test PRIVATE oct_core oct_warnings)
add_test(NAME smoke COMMAND oct_smoke_test)

add_executable(oct_frame_test tests/test_frame_loading.cpp)
target_link_libraries(oct_frame_test PRIVATE oct_core oct_warnings)
add_test(NAME frame_loading COMMAND oct_frame_test)

# A/B benchmark for the mean-spectrum memory access pattern. Not a CTest
# test: it reports timings rather than passing or failing, and it carries its
# own copy of the previous kernel so the engine keeps only the current one.
# add_executable(oct_mean_spectrum_bench tests/bench_mean_spectrum.cu)
# target_link_libraries(oct_mean_spectrum_bench PRIVATE CUDA::cudart oct_warnings)

add_executable(oct_background_test tests/test_background_subtraction.cpp)
target_link_libraries(oct_background_test PRIVATE oct_core oct_warnings)
target_include_directories(oct_background_test PRIVATE ${OCT_TEST_INCLUDE_DIR})
add_test(NAME background_subtraction COMMAND oct_background_test)

# add_executable(oct_spectral_preprocessing_test tests/test_spectral_preprocessing.cpp)
# target_link_libraries(oct_spectral_preprocessing_test PRIVATE oct_core oct_warnings)
# add_test(NAME spectral_preprocessing COMMAND oct_spectral_preprocessing_test)

# A/B benchmark for the fused preprocessing stage against the three standalone
# stages it replaces. Not a CTest test: it reports timings.
# add_executable(oct_preprocessing_bench tests/bench_spectral_preprocessing.cpp)
# target_link_libraries(oct_preprocessing_bench PRIVATE oct_core oct_warnings)

add_executable(oct_window_test tests/test_spectral_window.cpp)
target_link_libraries(oct_window_test PRIVATE oct_core oct_warnings)
target_include_directories(oct_window_test PRIVATE ${OCT_TEST_INCLUDE_DIR})
add_test(NAME spectral_window COMMAND oct_window_test)

# The calibration tests read the CSV file shipped in calibration/, so they
# need the source-tree path.
add_executable(oct_calibration_test tests/test_calibration_csv.cpp)
target_link_libraries(oct_calibration_test PRIVATE oct_core oct_warnings)
target_compile_definitions(oct_calibration_test
  PRIVATE OCT_CALIBRATION_DIR="${CMAKE_CURRENT_SOURCE_DIR}/calibration")
add_test(NAME calibration_csv COMMAND oct_calibration_test)

add_executable(oct_klinearization_test tests/test_k_linearization.cpp)
target_link_libraries(oct_klinearization_test PRIVATE oct_core oct_warnings)
target_include_directories(oct_klinearization_test PRIVATE ${OCT_TEST_INCLUDE_DIR})
target_compile_definitions(oct_klinearization_test
  PRIVATE OCT_CALIBRATION_DIR="${CMAKE_CURRENT_SOURCE_DIR}/calibration")
add_test(NAME k_linearization COMMAND oct_klinearization_test)

add_executable(oct_real_to_complex_test tests/test_real_to_complex.cpp)
target_link_libraries(oct_real_to_complex_test PRIVATE oct_core oct_warnings)
add_test(NAME real_to_complex COMMAND oct_real_to_complex_test)

add_executable(oct_fft_test tests/test_batched_fft.cpp)
target_link_libraries(oct_fft_test PRIVATE oct_core oct_warnings)
target_include_directories(oct_fft_test PRIVATE ${OCT_TEST_INCLUDE_DIR})
add_test(NAME batched_fft COMMAND oct_fft_test)

add_executable(oct_image_formation_test tests/test_image_formation.cpp)
target_link_libraries(oct_image_formation_test PRIVATE oct_core oct_warnings)
target_include_directories(oct_image_formation_test PRIVATE ${OCT_TEST_INCLUDE_DIR})
add_test(NAME image_formation COMMAND oct_image_formation_test)

add_executable(oct_scan_waveform_test tests/test_scan_waveform.cpp)
target_link_libraries(oct_scan_waveform_test PRIVATE oct_core oct_warnings)
add_test(NAME scan_waveform COMMAND oct_scan_waveform_test)

add_executable(oct_bitflow_geometry_test tests/test_bitflow_geometry.cpp)
target_link_libraries(oct_bitflow_geometry_test PRIVATE oct_core oct_warnings)
add_test(NAME bitflow_geometry COMMAND oct_bitflow_geometry_test)

add_executable(oct_dispersion_test tests/test_dispersion.cpp)
target_link_libraries(oct_dispersion_test PRIVATE oct_core oct_warnings)
add_test(NAME dispersion COMMAND oct_dispersion_test)

add_executable(oct_pipeline_test tests/test_oct_pipeline.cpp)
target_link_libraries(oct_pipeline_test PRIVATE oct_core oct_warnings)
target_include_directories(oct_pipeline_test PRIVATE ${OCT_TEST_INCLUDE_DIR})
add_test(NAME oct_pipeline COMMAND oct_pipeline_test)

# The session's configuration validation and diagnostic arithmetic are
# hardware-free, so they test on any host even without the BitFlow/MCC SDKs.
add_executable(oct_session_config_test tests/test_oct_session_config.cpp)
target_link_libraries(oct_session_config_test PRIVATE oct_core oct_warnings)
add_test(NAME oct_session_config COMMAND oct_session_config_test)

# The finite raw capture: sizing arithmetic, the volume-aligned state
# machine, and the file/metadata writer. No CUDA, BitFlow, uldaq, or Qt.
# add_executable(oct_raw_capture_test tests/test_raw_capture.cpp)
# target_link_libraries(oct_raw_capture_test PRIVATE oct_core oct_warnings)
# add_test(NAME raw_capture COMMAND oct_raw_capture_test)

# Deterministic live preview frame selection: the derived B-scan rate, rate
# validation, and the fractional accumulator. Driven by synthetic B-scan
# counts, so it reads no clock, never sleeps, and needs no hardware.
# add_executable(oct_preview_scheduler_test tests/test_preview_scheduler.cpp)
# target_link_libraries(oct_preview_scheduler_test PRIVATE oct_core oct_warnings)
# add_test(NAME preview_scheduler COMMAND oct_preview_scheduler_test)

# The vendor-free Windows hardware glue: the workstation file, Sapera geometry,
# buffer ownership, the 10-bit sample check, and the NI-DAQmx scan plan. No
# Sapera, NI-DAQmx, CUDA device, or Windows needed. tests/ is git-ignored, so
# the target exists only where the source does.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_windows_hardware.cpp")
  add_executable(oct_windows_hardware_test tests/test_windows_hardware.cpp)
  target_link_libraries(oct_windows_hardware_test PRIVATE oct_windows_support oct_warnings)
  target_compile_definitions(oct_windows_hardware_test
    PRIVATE OCT_CONFIG_DIR="${CMAKE_CURRENT_SOURCE_DIR}/config")
  add_test(NAME windows_hardware COMMAND oct_windows_hardware_test)
endif()

# The Windows hardware factories in src/app/live_hardware.hpp: the session's
# A-line rate reaching both the Sapera line trigger and the NI-DAQmx clock.
# The vendor adapters' constructors are recording stand-ins defined in the
# test, so it needs no Sapera, NI-DAQmx, or Windows. tests/ is git-ignored, so
# the target exists only where the source does.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_windows_live_hardware.cpp")
  add_executable(oct_windows_live_hardware_test
    tests/test_windows_live_hardware.cpp
    apps/oct_win32_gui_model.cpp
  )
  target_include_directories(oct_windows_live_hardware_test
    PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/src/app
      ${CMAKE_CURRENT_SOURCE_DIR}/apps
  )
  target_link_libraries(oct_windows_live_hardware_test PRIVATE oct_windows_support oct_core oct_warnings)
  add_test(NAME windows_live_hardware COMMAND oct_windows_live_hardware_test)
endif()

# The platform-neutral half of oct_gui_win32: field parsing, status text,
# drawing geometry, and the bounded worker-to-UI mailbox. No Windows header,
# so it tests on every host. tests/ is git-ignored, so the target exists only
# where the source does.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_win32_gui_model.cpp")
  find_package(Threads REQUIRED)
  add_executable(oct_win32_gui_model_test
    tests/test_win32_gui_model.cpp
    apps/oct_win32_gui_model.cpp
  )
  target_include_directories(oct_win32_gui_model_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/apps)
  target_link_libraries(oct_win32_gui_model_test PRIVATE oct_core oct_warnings Threads::Threads)
  add_test(NAME win32_gui_model COMMAND oct_win32_gui_model_test)
endif()

add_executable(oct_preview_test tests/test_oct_preview.cpp)
target_link_libraries(oct_preview_test PRIVATE oct_core oct_warnings)
add_test(NAME oct_preview COMMAND oct_preview_test)

# Live en face projection. tests/ is git-ignored, so each test is registered
# only when its source is present: a clone without them still configures.
#   en_face             position tracking, alignment, drops, toggling, and the
#                       projection arithmetic against a CPU reference. No CUDA
#                       device needed at run time.
#   en_face_projection  the CUDA stage and the pipeline integration against
#                       the same reference. Needs a CUDA device.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_en_face.cpp")
  add_executable(oct_en_face_test tests/test_en_face.cpp)
  target_link_libraries(oct_en_face_test PRIVATE oct_core oct_warnings)
  target_include_directories(oct_en_face_test PRIVATE ${OCT_TEST_INCLUDE_DIR})
  add_test(NAME en_face COMMAND oct_en_face_test)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_en_face_projection.cpp")
  add_executable(oct_en_face_projection_test tests/test_en_face_projection.cpp)
  target_link_libraries(oct_en_face_projection_test PRIVATE oct_core oct_warnings)
  target_include_directories(oct_en_face_projection_test PRIVATE ${OCT_TEST_INCLUDE_DIR})
  add_test(NAME en_face_projection COMMAND oct_en_face_projection_test)
endif()

# Needs no Boost, CUDA, Qt, or hardware.
# add_executable(oct_web_routes_test tests/test_oct_web_routes.cpp)
# target_link_libraries(oct_web_routes_test PRIVATE oct_web_routes oct_warnings)
# target_compile_definitions(oct_web_routes_test
#   PRIVATE OCT_WEB_SOURCE_ROOT="${CMAKE_CURRENT_SOURCE_DIR}/web")
# add_test(NAME oct_web_routes COMMAND oct_web_routes_test)

# The browser-facing protocol: JSON parsing, the start command's
# configuration conversion, the command/state rules, and the published
# messages. No Boost, no CUDA, no hardware.
# add_executable(oct_web_protocol_test tests/test_oct_web_protocol.cpp)
# target_link_libraries(oct_web_protocol_test PRIVATE oct_web_protocol oct_warnings)
# add_test(NAME oct_web_protocol COMMAND oct_web_protocol_test)

# One diagnostics interval: the 10,000-frame report, the shared sample count,
# the partial final interval, and the reset after a report.
# add_executable(oct_diagnostics_test tests/test_oct_diagnostics.cpp)
# target_link_libraries(oct_diagnostics_test PRIVATE oct_core oct_warnings)
# add_test(NAME oct_diagnostics COMMAND oct_diagnostics_test)
endif() # OCT_BUILD_TESTS
