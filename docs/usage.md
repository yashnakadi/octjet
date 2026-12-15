# Usage

For build instructions, see [installation.md](installation.md).

Review the [Safety](#safety) section before operating connected hardware.

## Hardware Configuration

### Jetson AGX Orin

The BitFlow Axion Timing Sequencer generates a 1 µs pulse per A-line
on pin 50 using the camera's line-valid signal (LVAL).

Connect pin 50 to the MCC USB-2627 external analog-output clock
input (`XDPCR`). Analog-output channels 0 and 1 control the X and Y
galvanometers, respectively.

Configure the BitFlow frame-grabber camera file for 2048 spectral
samples and eight-tap, 10-bit acquisition.

Configure the camera using BitFlow's `SimpleCom` utility as described
in [oct-system-startup.txt](oct-system-startup.txt).

The A-line rate specified in OCTJet must match the configured
camera rate.

### Windows

Configure the hardware parameters in `config/windows_workstation.cfg`,
including the Sapera camera file (`.ccf`), NI-DAQmx channels, clock
sources, and counter settings.

The Windows backend programs the Sapera internal line-trigger
frequency using the requested A-line rate.

The frame grabber's strobe provides the analog-output sample clock,
while an NI counter generates the acquisition gate.

An alternative configuration file can be selected using:

```powershell
$env:OCT_HARDWARE_CONFIG = "C:\path\to\workstation.cfg"
```

## Calibration

The k-linearization calibration file must contain 2048 measured
interferometric phase values, with one numeric value per line in
spectral pixel order.

The files in `calibration/` are instrument-specific.

Dispersion compensation coefficients (C2 and C3) can be adjusted
during acquisition through the desktop interfaces. The web interface
applies these coefficients when acquisition starts.

## Launching the Software

Run the applications from the repository root.

### Jetson

```bash
./build/oct_gui
./build/oct_web
```

### Windows

```powershell
.\build\Release\oct_gui_win32.exe
.\build\Release\oct_web.exe
```

Run only one application instance against the connected hardware
at a time.

### Browser Interface

After launching `oct_web`, open:

```text
http://<host-address>:8080
```

Only one browser client can connect at a time. Calibration and
output paths refer to the host computer.

Disconnecting the browser requests acquisition shutdown.

See [Network Security](#network-security) before using this interface.

## Acquisition and Visualization

Configure the calibration, acquisition, scan, and dispersion parameters
before pressing **Start**.

- Lead-in and flyback samples are excluded from reconstruction and capture.
- Flyback must contain at least one sample.
- When `Y steps per volume` is 1, `B-scans per Y step` must also be 1.
- Combined scan voltages and offsets must remain within ±2 V on each axis.
- The default target preview rate is 30 Hz.

En face visualization averages linear intensity along the depth dimension
of the latest complete volume. Initial depth samples can be excluded
using the corresponding display parameter. Repeated B-scans at each
Y position are averaged.

## Raw Data Capture

Specify the number of volumes, output directory, and optional volume
interval. Press **Start**, followed by **Save**.

Recording begins at the next complete volume boundary. Acquisition
stops automatically once the requested volumes have been collected.

The volume interval specifies the minimum time between the end of one
saved volume and the start of the next, rounded up to complete volume
boundaries.

Capture size is limited by available host memory. Incomplete captures
are not saved, and recording is aborted if frames are missed.

### Output Format

Each completed capture produces:

- `oct_capture_YYYYMMDD_HHMMSS.raw`: unsigned 16-bit spectral data,
  stored in little-endian byte order.
- `oct_capture_YYYYMMDD_HHMMSS.json`: acquisition and capture metadata.

Filenames use UTC timestamps.

Data ordering:

```text
Volume → B-scan → Active A-line → Spectral sample
```

## Headless Operation

The headless application supports acquisition and performance measurements
without visualization or raw data capture.

Jetson example:

```bash
./build/oct_headless \
  --calibration calibration/my_system.csv \
  --duration-seconds 600 \
  --stats run1_stats.csv
```

Windows example:

```powershell
.\build\Release\oct_headless.exe `
  --calibration calibration/my_system.csv `
  --duration-seconds 600 `
  --stats run1_stats.csv
```

The statistics output file must not already exist.

Use `--help` to list available parameters. Press Ctrl+C to request
acquisition shutdown.

## Safety

OCTJet is research software and is not intended for clinical
diagnosis or treatment.

- Follow institutional optical and laser-safety requirements.
- Use independent optical-source controls and hardware interlocks.
- Perform initial synchronization tests with the optical source
  disabled and galvanometer drivers disconnected.
- Verify electrical compatibility, timing, and scanner voltage limits
  before operating connected hardware.
- Normal shutdown sets the analog outputs directly to 0 V without a ramp.
- Abnormal termination may leave analog outputs at their previous
  commanded voltages.
- On Jetson, acquisition may block indefinitely if camera frames
  stop arriving, preventing normal shutdown.

Do not rely on software Stop as the sole hardware safety mechanism.
Stopping or parking the galvanometers does not establish safe
optical exposure.

## Network Security

The web interface listens on all network interfaces on port 8080
without authentication, encryption, or WebSocket Origin validation.

Clients that can access the server can control acquisition and
specify host-side file paths.

Use the web interface only on an isolated, access-controlled network
with appropriate firewall restrictions. Use a trusted client device
and close the server when not in use.

Do not expose the service to the internet. Prefer the desktop
interface on shared networks.
