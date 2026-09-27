// oct_web: web frontend for the OCT engine.

#include "oct/oct_session.hpp"
#include "oct/oct_web_server.hpp"

#include <boost/asio/io_context.hpp>
#include <boost/asio/post.hpp>
#include <boost/asio/signal_set.hpp>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <exception>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace {

#ifndef OCT_WEB_DEFAULT_ROOT
#error "OCT_WEB_DEFAULT_ROOT must be defined by the build"
#endif

#ifndef OCT_WEB_CALIBRATION_FILE
#error "OCT_WEB_CALIBRATION_FILE must be defined by the build"
#endif

constexpr const char* kJetsonLanAddress = "192.168.0.10";
constexpr const char* kBindAddress = "0.0.0.0";

oct::OctSessionConfig makeSessionConfig() {
    oct::OctSessionConfig config;
    config.calibrationPath = OCT_WEB_CALIBRATION_FILE;

    config.volumesToSave = 1;
    config.outputDirectory = ".";
    return config;
}

constexpr std::size_t kPreviewHeaderBytes = 12;

void writeLittleEndian32(std::uint8_t* destination, std::uint32_t value) {
    destination[0] = static_cast<std::uint8_t>(value & 0xFFu);
    destination[1] = static_cast<std::uint8_t>((value >> 8) & 0xFFu);
    destination[2] = static_cast<std::uint8_t>((value >> 16) & 0xFFu);
    destination[3] = static_cast<std::uint8_t>((value >> 24) & 0xFFu);
}

// Binary preview packet
//   bytes 0..3    width         uint32 little-endian
//   bytes 4..7    height        uint32 little-endian
//   bytes 8..11   bytesPerLine  uint32 little-endian
//   bytes 12..    grayscale pixels, height rows of bytesPerLine bytes
//
// Built on the networking thread
std::vector<std::uint8_t> makePreviewPacket(const oct::OctPreviewFrame& frame) {
    const std::size_t maximum32 = static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max());
    if (frame.width == 0 || frame.height == 0 || frame.bytesPerLine < frame.width) {
        return {};
    }

    if (frame.width > maximum32 || frame.height > maximum32 || frame.bytesPerLine > maximum32) {
        return {};
    }

    // Guards the multiplication before it becomes a length.
    if (frame.height > maximum32 / frame.bytesPerLine) {
        return {};
    }

    const std::size_t pixelBytes = frame.bytesPerLine * frame.height;
    if (frame.pixels.size() < pixelBytes) {
        return {};
    }

    std::vector<std::uint8_t> packet(kPreviewHeaderBytes + pixelBytes);
    writeLittleEndian32(&packet[0], static_cast<std::uint32_t>(frame.width));
    writeLittleEndian32(&packet[4], static_cast<std::uint32_t>(frame.height));
    writeLittleEndian32(&packet[8], static_cast<std::uint32_t>(frame.bytesPerLine));
    std::memcpy(&packet[kPreviewHeaderBytes], frame.pixels.data(), pixelBytes);
    return packet;
}

std::string jsonFixed(double value) {
    char text[64];
    std::snprintf(text, sizeof(text), "%.2f", value);
    return std::string(text);
}

std::string stateMessage(const char* state) {
    return std::string("{\"type\":\"state\",\"state\":\"") + state + "\"}";
}

std::string statsMessage(const oct::OctSessionStats& stats, const char* state) {
    return std::string("{\"type\":\"stats\",\"state\":\"") + state + "\""
           ",\"processed\":" + std::to_string(stats.processedFrames) +
           ",\"missed\":" + std::to_string(stats.droppedFrames) +
           ",\"meanMs\":" + jsonFixed(stats.processingMeanMs) +
           ",\"maxMs\":" + jsonFixed(stats.processingMaxMs) +
           ",\"p95Ms\":" + jsonFixed(stats.processingP95Ms) +
           ",\"p99Ms\":" + jsonFixed(stats.processingP99Ms) +
           ",\"previews\":" + std::to_string(stats.previewsGenerated) +
           ",\"d2hMeanMs\":" + jsonFixed(stats.previewDownloadMeanMs) +
           ",\"d2hMaxMs\":" + jsonFixed(stats.previewDownloadMaxMs) +
           ",\"hostMeanMs\":" + jsonFixed(stats.previewHostFrameMeanMs) +
           ",\"hostMaxMs\":" + jsonFixed(stats.previewHostFrameMaxMs) +
           "}";
}

enum class AppState { Idle, Starting, Running, Stopping, Error };

const char* appStateName(AppState state) {
    switch (state) {
    case AppState::Idle:
        return "idle";
    case AppState::Starting:
        return "starting";
    case AppState::Running:
        return "running";
    case AppState::Stopping:
        return "stopping";
    case AppState::Error:
        return "error";
    }

    return "unknown";
}

} // namespace

int main() {
    try {
        boost::asio::io_context ioContext;

        oct::OctWebServer server(ioContext, kBindAddress, oct::kDefaultWebPort, OCT_WEB_DEFAULT_ROOT);
        server.start();

        AppState appState = AppState::Idle;
        std::unique_ptr<oct::OctSession> session;
        std::thread worker;
        bool exitWhenIdle = false;

        auto publishState = [&server, &appState]() {
            server.publish(stateMessage(appStateName(appState)));
        };

        auto setState = [&appState, &publishState](AppState state) {
            appState = state;
            publishState();
        };

        auto onWorkerFinished = [&](bool failed) {
            if (worker.joinable()) {
                worker.join();
            }

            session.reset();

            setState(failed ? AppState::Error : AppState::Idle);

            if (exitWhenIdle) {
                ioContext.stop();
            }
        };

        auto startSession = [&]() {
            if (appState != AppState::Idle && appState != AppState::Error) {
                return;
            }

            if (exitWhenIdle) {
                return;
            }

            try {
                session = std::unique_ptr<oct::OctSession>(new oct::OctSession(makeSessionConfig()));
            } catch (const std::exception& e) {
                std::fprintf(stderr, "error: %s\n", e.what());
                setState(AppState::Error);
                return;
            }

            session->setStateCallback([&ioContext, &appState, &publishState](oct::OctSessionState state) {
                boost::asio::post(ioContext, [&appState, &publishState, state]() {
                    switch (state) {
                    case oct::OctSessionState::Starting:
                        appState = AppState::Starting;
                        break;
                    case oct::OctSessionState::Running:
                        appState = AppState::Running;
                        break;
                    case oct::OctSessionState::Stopping:
                    case oct::OctSessionState::Writing:
                        appState = AppState::Stopping;
                        break;
                    case oct::OctSessionState::Stopped:
                        return;
                    }

                    publishState();
                });
            });

            session->setStatsCallback([&ioContext, &server, &appState](const oct::OctSessionStats& stats) {
                boost::asio::post(ioContext, [&server, &appState, stats]() {
                    server.publish(statsMessage(stats, appStateName(appState)));
                });
            });

            session->setPreviewCallback([&ioContext, &server, previewCallbackCount = std::uint64_t{0}](
                    oct::OctSession::PreviewFramePtr frame) mutable {
                    previewCallbackCount++;
                    if ((previewCallbackCount % 2) != 0) {
                        return;
                    }

                    if (!frame) {
                        return;
                    }

                    boost::asio::post(ioContext, [&server, frame]() {
                        std::vector<std::uint8_t> packet = makePreviewPacket(*frame);
                        if (!packet.empty()) {
                            server.publishBinary(std::move(packet));
                        }
                    });
                });

            session->setLogCallback([](oct::OctLogLevel level, const std::string& message) {
                if (level == oct::OctLogLevel::Warning) {
                    std::fprintf(stderr, "warning: %s\n", message.c_str());
                } else {
                    std::printf("%s\n", message.c_str());
                    std::fflush(stdout);
                }
            });

            setState(AppState::Starting);

            oct::OctSession* const running = session.get();
            worker = std::thread([running, &ioContext, &onWorkerFinished]() {
                bool failed = false;
                try {
                    running->run();
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "error: %s\n", e.what());
                    failed = true;
                } catch (...) {
                    std::fprintf(stderr, "error: unknown session failure\n");
                    failed = true;
                }

                // One OCT run ending never stops the web server.
                boost::asio::post(ioContext, [&onWorkerFinished, failed]() {
                    onWorkerFinished(failed);
                });
            });
        };

        auto stopSession = [&session]() {
            if (session) {
                session->requestStop();
            }
        };

        server.setCommandCallback([&startSession, &stopSession](const std::string& message) {
            if (message == "{\"command\":\"start\"}") {
                startSession();
            } else if (message == "{\"command\":\"stop\"}") {
                stopSession();
            }
        });

        server.setConnectCallback([&publishState]() { publishState(); });

        server.setDisconnectCallback([&session, &stopSession]() {
            if (session) {
                std::printf("browser disconnected; stopping the OCT session\n");
                std::fflush(stdout);
                stopSession();
            }
        });

        boost::asio::signal_set signals(ioContext, SIGINT, SIGTERM);
        signals.async_wait([&](const boost::system::error_code& error, int) {
            if (error) {
                return;
            }

            exitWhenIdle = true;

            if (session) {
                // Exit is deferred until run() returns and the worker joins
                std::printf("\nstopping; waiting for a safe hardware shutdown\n");
                std::fflush(stdout);
                session->requestStop();
            } else {
                ioContext.stop();
            }
        });

        std::printf("OCT web server listening on port %u\n",
            static_cast<unsigned>(oct::kDefaultWebPort));
        std::printf("Open http://%s:%u\n", kJetsonLanAddress,
            static_cast<unsigned>(oct::kDefaultWebPort));
        std::printf("web root: %s\n", OCT_WEB_DEFAULT_ROOT);
        std::printf("calibration: %s\n", OCT_WEB_CALIBRATION_FILE);
        std::printf("idle; press Start in the browser to begin\n");
        std::fflush(stdout);

        ioContext.run();

        if (worker.joinable()) {
            worker.join();
        }

        std::printf("stopped\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
