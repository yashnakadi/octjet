#pragma once

// The Windows workstation's hardware names
//
// Format, one setting per line:
//
//   # comment (only at the start of a line, so paths may contain '#')
//   sapera.server = Xtium2-CL_MX4_1
//
// Every key below is required, and an unknown or repeated key is an error, so
// a typo cannot silently leave a default in place.
//
//   sapera.server                    Sapera server name
//   sapera.resource_index            acquisition resource index on that server
//   sapera.camera_file               CamExpert .ccf path on the workstation
//   sapera.buffer_count              acquisition buffers in the ring
//   sapera.frame_timeout_ms          longest wait for one frame
//   daqmx.ao_x_channel               X galvo analog output channel
//   daqmx.ao_y_channel               Y galvo analog output channel
//   daqmx.ao_min_volts               output range declared to DAQmx
//   daqmx.ao_max_volts
//   daqmx.sample_clock_source        terminal carrying the camera line clock
//   daqmx.start_trigger_source       terminal whose first edge starts AO and gate
//   daqmx.counter_channel            counter generating the frame-grabber gate
//   daqmx.counter_source             terminal clocking that counter
//   daqmx.counter_initial_delay_ticks

#include "oct/nidaqmx_scan_plan.hpp"
#include "oct/sapera_geometry.hpp"

#include <string>

namespace oct {

struct WindowsHardwareConfig {
    SaperaSourceConfig sapera;
    NiDaqmxScanConfig daqmx;
};

// Parses and validates the whole file. `origin` names the source in error
// messages, normally the path.
WindowsHardwareConfig parseWindowsHardwareConfig(const std::string& text, const std::string& origin);

// Reads the file at `path` and parses it.
WindowsHardwareConfig loadWindowsHardwareConfig(const std::string& path);

} // namespace oct
