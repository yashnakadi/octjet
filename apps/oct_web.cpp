// oct_web: web frontend for the OCT engine.

#include "oct/oct_session.hpp"
#include "oct/oct_web_protocol.hpp"
#include "oct/oct_web_server.hpp"

#include <boost/asio/io_context.hpp>
#include <boost/asio/post.hpp>
#include <boost/asio/signal_set.hpp>

#include <chrono>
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

#if defined(_WIN32)
constexpr const char* kJetsonLanAddress = "localhost";
#else
constexpr const char* kJetsonLanAddress = "192.168.0.10";
#endif
constexpr const char* kBindAddress = "0.0.0.0";

oct::OctSessionConfig defaultSessionConfig() {
    oct::OctSessionConfig config;
    config.calibrationPath = OCT_WEB_CALIBRATION_FILE;
    config.volumesToSave = 0;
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

} // namespace

int main() {
    try {
        boost::asio::io_context ioContext;

        oct::OctWebServer server(ioContext, kBindAddress, oct::kDefaultWebPort, OCT_WEB_DEFAULT_ROOT);
        server.start();

        oct::OctWebAppState appState = oct::OctWebAppState::Idle;
        std::unique_ptr<oct::OctSession> session;
        std::thread worker;
        bool exitWhenIdle = false;

        // What the form shows. Starts at the engine's defaults and becomes
        // whatever the operator last started successfully, so a browser that
        // joins mid-run sees the configuration the run is actually using.
        oct::OctSessionConfig currentConfig = defaultSessionConfig();

        // The sequence of the en face image last handed to the socket.
        std::uint64_t lastEnFaceSequence = 0;

        auto publishState = [&server, &appState]() {
            server.publish(oct::webStateMessage(appState));
        };

        auto publishConfig = [&server, &appState, &currentConfig]() {
            server.publish(oct::webConfigMessage(currentConfig, appState));
        };

        auto setState = [&appState, &publishState, &publishConfig](oct::OctWebAppState state) {
            appState = state;
            publishState();
            // The form's enabled state follows the application state, so the
            // two are published together.
            publishConfig();
        };

        auto onWorkerFinished = [&](bool failed) {
            if (worker.joinable()) {
                worker.join();
            }

            session.reset();

            setState(failed ? oct::OctWebAppState::Error : oct::OctWebAppState::Idle);

            if (exitWhenIdle) {
                ioContext.stop();
            }
        };

        auto startSession = [&](const oct::OctSessionConfig& config) {
            if (exitWhenIdle) {
                server.publish(oct::webErrorMessage("the server is shutting down"));
                return;
            }

            try {
                session = std::unique_ptr<oct::OctSession>(new oct::OctSession(config));
            } catch (const std::exception& e) {
                std::fprintf(stderr, "error: %s\n", e.what());
                server.publish(oct::webErrorMessage(e.what()));
                setState(oct::OctWebAppState::Error);
                return;
            }

            currentConfig = config;
            lastEnFaceSequence = 0;

            session->setStateCallback([&ioContext, &appState, &publishState, &publishConfig](
                    oct::OctSessionState state) {
                boost::asio::post(ioContext, [&appState, &publishState, &publishConfig, state]() {
                    switch (state) {
                    case oct::OctSessionState::Starting:
                        appState = oct::OctWebAppState::Starting;
                        break;
                    case oct::OctSessionState::Running:
                        appState = oct::OctWebAppState::Running;
                        break;
                    case oct::OctSessionState::Stopping:
                    case oct::OctSessionState::Writing:
                        appState = oct::OctWebAppState::Stopping;
                        break;
                    case oct::OctSessionState::Stopped:
                        return;
                    }

                    publishState();
                    publishConfig();
                });
            });

            session->setStatsCallback([&ioContext, &server, &appState](const oct::OctSessionStats& stats) {
                boost::asio::post(ioContext, [&server, &appState, stats]() {
                    server.publish(oct::webStatsMessage(stats, appState));
                });
            });

            session->setPreviewCallback([&ioContext, &server, &lastEnFaceSequence](
                    oct::OctSession::PreviewFramePtr frame) {
                if (!frame) {
                    return;
                }

                boost::asio::post(ioContext, [&server, &lastEnFaceSequence, frame]() {
                    std::vector<std::uint8_t> packet = makePreviewPacket(*frame);
                    if (!packet.empty()) {
                        server.publishBinary(std::move(packet));
                    }

                    if (frame->enFace && frame->enFace->sequence != lastEnFaceSequence) {
                        std::vector<std::uint8_t> enFacePacket = oct::webEnFacePacket(*frame->enFace);
                        if (!enFacePacket.empty()) {
                            lastEnFaceSequence = frame->enFace->sequence;
                            server.publishEnFace(std::move(enFacePacket));
                        }
                    }
                });
            });

            // The console keeps every line. The browser gets at most one every
            // kLogPublishInterval: a sustained frame-gap warning can arrive
            // hundreds of times a second, and text messages are queued rather
            // than dropped by the socket, so publishing all of them would grow
            // without bound. The dropped-frame count in the statistics is the
            // reliable record; this is a convenience.
            session->setLogCallback([&ioContext, &server,
                    lastPublish = std::chrono::steady_clock::time_point{}](
                    oct::OctLogLevel level, const std::string& message) mutable {
                if (level == oct::OctLogLevel::Warning) {
                    std::fprintf(stderr, "warning: %s\n", message.c_str());
                } else {
                    std::printf("%s\n", message.c_str());
                    std::fflush(stdout);
                }

                constexpr std::chrono::milliseconds kLogPublishInterval(250);
                const std::chrono::steady_clock::time_point now =
                    std::chrono::steady_clock::now();
                if (lastPublish != std::chrono::steady_clock::time_point{} &&
                    now - lastPublish < kLogPublishInterval) {
                    return;
                }
                lastPublish = now;

                boost::asio::post(ioContext, [&server, level, message]() {
                    server.publish(oct::webLogMessage(level, message));
                });
            });

            setState(oct::OctWebAppState::Starting);

            oct::OctSession* const running = session.get();
            worker = std::thread([running, &ioContext, &server, &onWorkerFinished]() {
                bool failed = false;
                std::string error;
                try {
                    running->run();
                } catch (const std::exception& e) {
                    error = e.what();
                    failed = true;
                } catch (...) {
                    error = "unknown session failure";
                    failed = true;
                }

                if (failed) {
                    std::fprintf(stderr, "error: %s\n", error.c_str());
                    boost::asio::post(ioContext, [&server, error]() {
                        server.publish(oct::webErrorMessage(error));
                    });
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

        server.setCommandCallback([&](const std::string& message) {
            oct::WebCommand command;

            try {
                command = oct::parseWebCommand(message);
            } catch (const std::exception& e) {
                server.publish(oct::webErrorMessage(e.what()));
                return;
            }

            const std::string rejection = oct::webCommandRejection(command.type, appState);
            if (!rejection.empty()) {
                server.publish(oct::webErrorMessage(rejection));
                return;
            }

            switch (command.type) {
            case oct::WebCommandType::Start:
                startSession(command.config);
                return;

            case oct::WebCommandType::Estimate:
                // The engine's own schedule calculation for the form's
                // current values; no session or hardware is involved.
                server.publish(oct::webCaptureEstimateMessage(command));
                return;

            case oct::WebCommandType::Stop:
                stopSession();
                return;

            case oct::WebCommandType::EnFace:
                if (!session) {
                    server.publish(oct::webErrorMessage("there is no running session"));
                    return;
                }
                try {
                    // Validates the depth against the running geometry and takes effect at the next B-scan.
                    session->requestEnFace(command.enFaceEnabled, command.enFaceExcludedDepthSamples);
                } catch (const std::exception& e) {
                    server.publish(oct::webErrorMessage(e.what()));
                    return;
                }
                // So a browser that joins now shows the live setting.
                currentConfig.enFaceEnabled = command.enFaceEnabled;
                currentConfig.enFaceExcludedDepthSamples = command.enFaceExcludedDepthSamples;
                publishConfig();
                return;

            case oct::WebCommandType::Save: {
                const std::string saveRejection = oct::webSaveRejection(session->config());
                if (!saveRejection.empty()) {
                    server.publish(oct::webErrorMessage(saveRejection));
                    return;
                }

                session->requestSave();
                server.publish(oct::webLogMessage(oct::OctLogLevel::Info,
                    "capture armed; recording starts at the next complete volume"));
                return;
            }
            }
        });

        // A new browser is told the state and handed the current
        // configuration, so the form is initialized from the server.
        server.setConnectCallback([&publishState, &publishConfig, &lastEnFaceSequence]() {
            lastEnFaceSequence = 0;
            publishState();
            publishConfig();
        });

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
        std::printf("default calibration: %s\n", OCT_WEB_CALIBRATION_FILE);
        std::printf("paths in the form are resolved on this machine, not in the browser\n");
        std::printf("idle; configure the session in the browser and press Start\n");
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
