// oct_web: HTTP + WebSocket for the OCT web control.

#include "oct/oct_web_server.hpp"

#include <boost/asio/io_context.hpp>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <string>

namespace {

#ifndef OCT_WEB_DEFAULT_ROOT
#define OCT_WEB_DEFAULT_ROOT "web"
#endif

void printUsage(std::FILE* out) {
    std::fprintf(out,
                 "usage:\n"
                 "  oct_web [--address <addr>] [--port <n>] [--web-root <dir>]\n"
                 "\n"
                 "  Serves the OCT web-control prototype over HTTP and WebSocket on one\n"
                 "  port. Defaults to %s:%u, which is reachable only from this machine.\n"
                 "  Pass --address 0.0.0.0 to expose it on the network.\n"
                 "\n"
                 "  --web-root defaults to the frontend installed beside the executable:\n"
                 "  %s\n",
                 oct::kDefaultWebAddress, static_cast<unsigned>(oct::kDefaultWebPort),
                 OCT_WEB_DEFAULT_ROOT);
}

bool parsePort(const char* text, unsigned short& out) {
    if (text == nullptr || *text == '\0') {
        return false;
    }

    char* end = nullptr;
    const unsigned long value = std::strtoul(text, &end, 10);
    if (end == text || *end != '\0' || value == 0 || value > 65535) {
        return false;
    }
    
    out = static_cast<unsigned short>(value);
    return true;
}

} // namespace

int main(int argc, char** argv) {
    std::string address = oct::kDefaultWebAddress;
    unsigned short port = oct::kDefaultWebPort;
    std::string webRoot = OCT_WEB_DEFAULT_ROOT;

    for (int i = 1; i < argc; i++) {
        const char* const flag = argv[i];

        if (std::strcmp(flag, "--help") == 0 || std::strcmp(flag, "-h") == 0) {
            printUsage(stdout);
            return 0;
        }

        if (i + 1 >= argc) {
            std::fprintf(stderr, "error: %s needs a value\n", flag);
            printUsage(stderr);
            return 2;
        }

        const char* const value = argv[++i];

        if (std::strcmp(flag, "--address") == 0) {
            address = value;
        } else if (std::strcmp(flag, "--port") == 0) {
            if (!parsePort(value, port)) {
                std::fprintf(stderr, "error: invalid --port value '%s'\n", value);
                return 2;
            }
        } else if (std::strcmp(flag, "--web-root") == 0) {
            webRoot = value;
        } else {
            std::fprintf(stderr, "error: unknown option '%s'\n", flag);
            printUsage(stderr);
            return 2;
        }
    }

    try {
        boost::asio::io_context ioContext;

        oct::OctWebServer server(ioContext, address, port, webRoot);
        server.start();

        std::printf("OCT web server listening on http://%s:%u\n", address.c_str(), static_cast<unsigned>(port));
        std::printf("web root: %s\n", webRoot.c_str());
        std::fflush(stdout);
        ioContext.run();
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
