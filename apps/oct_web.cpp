// oct_web: read-only web frontend for the OCT engine.

#include "oct/oct_session.hpp"
#include "oct/oct_web_server.hpp"

#include <boost/asio/io_context.hpp>
#include <boost/asio/post.hpp>
#include <boost/asio/signal_set.hpp>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <string>
#include <thread>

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
    return config;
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

const char* stateName(oct::OctSessionState state) {
    switch (state) {
    case oct::OctSessionState::Starting:
        return "starting";
    case oct::OctSessionState::Running:
        return "running";
    case oct::OctSessionState::Stopping:
        return "stopping";
    case oct::OctSessionState::Stopped:
        return "stopped";
    }
    return "unknown";
}

} // namespace

int main() {
    try {
        boost::asio::io_context ioContext;

        oct::OctWebServer server(ioContext, kBindAddress, oct::kDefaultWebPort, OCT_WEB_DEFAULT_ROOT);
        server.start();

        oct::OctSession session(makeSessionConfig());

        // These fire on the OCT worker thread. publish() posts to the network
        // io_context, so none of them performs socket I/O or blocks the
        // acquisition loop.
        const char* lastState = stateName(oct::OctSessionState::Starting);

        session.setStateCallback([&server, &lastState](oct::OctSessionState state) {
            lastState = stateName(state);
            server.publish(stateMessage(lastState));
        });

        session.setStatsCallback([&server, &lastState](const oct::OctSessionStats& stats) {
            server.publish(statsMessage(stats, lastState));
        });

        session.setLogCallback([](oct::OctLogLevel level, const std::string& message) {
            if (level == oct::OctLogLevel::Warning) {
                std::fprintf(stderr, "warning: %s\n", message.c_str());
            } else {
                std::printf("%s\n", message.c_str());
                std::fflush(stdout);
            }
        });

        boost::asio::signal_set signals(ioContext, SIGINT, SIGTERM);
        signals.async_wait([&session](const boost::system::error_code& error, int signalNumber) {
            if (!error) {
                std::printf("\nstopping; waiting for a safe hardware shutdown\n");
                std::fflush(stdout);
                session.requestStop();
            }
        });

        std::printf("OCT web server listening on port %u\n",
            static_cast<unsigned>(oct::kDefaultWebPort));
        std::printf("Open http://%s:%u\n", kJetsonLanAddress,
            static_cast<unsigned>(oct::kDefaultWebPort));
        std::printf("web root: %s\n", OCT_WEB_DEFAULT_ROOT);
        std::printf("calibration: %s\n", OCT_WEB_CALIBRATION_FILE);
        std::fflush(stdout);

        std::atomic<bool> sessionFailed(false);

        std::thread worker([&session, &server, &ioContext, &sessionFailed]() {
            try {
                session.run();
            } catch (const std::exception& e) {
                std::fprintf(stderr, "error: %s\n", e.what());
                sessionFailed.store(true);
                // run() already shut the hardware down before throwing; this
                // only tells the browser.
                server.publish(stateMessage("error"));
            } catch (...) {
                std::fprintf(stderr, "error: unknown session failure\n");
                sessionFailed.store(true);
                server.publish(stateMessage("error"));
            }

            boost::asio::post(ioContext, [&ioContext]() { ioContext.stop(); });
        });

        ioContext.run();

        worker.join();

        std::printf("stopped\n");
        return sessionFailed.load() ? 1 : 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
