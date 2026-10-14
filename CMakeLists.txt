cmake_minimum_required(VERSION 3.18)
project(oct-engine VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# CUDA is required: oct-engine targets the NVIDIA Jetson AGX Orin only.
include(CheckLanguage)
check_language(CUDA)
if(NOT CMAKE_CUDA_COMPILER)
  message(FATAL_ERROR
    "oct-engine requires the CUDA toolchain and targets the NVIDIA Jetson "
    "AGX Orin. No CUDA compiler was found; install the JetPack CUDA toolkit "
    "or set CMAKE_CUDA_COMPILER to the nvcc path.")
endif()
enable_language(CUDA)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 87) # Jetson AGX Orin
endif()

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
  $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>
)

add_library(oct_core STATIC
  src/acquisition/bitflow_geometry.cpp
  src/app/oct_diagnostics.cpp
  src/app/oct_session_config.cpp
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

# oct_session is the live OCT runtime: acquisition, CUDA processing, scan
# control, preview transfer, diagnostics, and safe shutdown. It drives both
# BitFlow and the MCC, so it is built only when both are enabled.
#
# It depends on no GUI or image library, which is what keeps Qt out of the
# engine and lets the runtime be tested without a display.
if(OCT_ENABLE_BITFLOW AND OCT_ENABLE_MCC)
  # OctSession is run on a worker thread by oct_gui, so consumers need pthreads
  # on Linux.
  find_package(Threads REQUIRED)

  add_library(oct_session STATIC
    src/app/oct_session.cpp
  )

  target_link_libraries(oct_session
    PUBLIC
      oct_bitflow
      oct_mcc
      oct_core
      Threads::Threads
    PRIVATE
      oct_warnings
  )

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
    "OCT_ENABLE_BITFLOW=ON and OCT_ENABLE_MCC=ON. oct_web_routes and its "
    "tests are unaffected.")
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

add_executable(oct_preview_test tests/test_oct_preview.cpp)
target_link_libraries(oct_preview_test PRIVATE oct_core oct_warnings)
add_test(NAME oct_preview COMMAND oct_preview_test)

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

