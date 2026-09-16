// Static-resource routing for the web prototype. Deliberately free of Boost,
// CUDA, Qt, and any hardware, so it runs anywhere and needs no browser.
#include "oct/oct_web_routes.hpp"

#include <cstdio>
#include <string>

namespace {

int g_failures = 0;

#define CHECK(cond)                                                        \
    do {                                                                   \
        if (!(cond)) {                                                     \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);    \
            ++g_failures;                                                  \
        }                                                                  \
    } while (0)

void testKnownResources() {
    CHECK(oct::isKnownWebResource("/"));
    CHECK(oct::isKnownWebResource("/index.html"));
    CHECK(oct::isKnownWebResource("/app.js"));
    CHECK(oct::isKnownWebResource("/style.css"));

    // The root serves the page.
    CHECK(oct::webResourceFileName("/") == "index.html");
    CHECK(oct::webResourceFileName("/index.html") == "index.html");
    CHECK(oct::webResourceFileName("/app.js") == "app.js");
    CHECK(oct::webResourceFileName("/style.css") == "style.css");
}

void testMimeTypes() {
    CHECK(oct::webMimeType("/") == "text/html");
    CHECK(oct::webMimeType("/index.html") == "text/html");
    CHECK(oct::webMimeType("/app.js") == "application/javascript");
    CHECK(oct::webMimeType("/style.css") == "text/css");

    // Unknown targets are not guessed at.
    CHECK(oct::webMimeType("/nothing.png") == "application/octet-stream");
    CHECK(oct::webMimeType("") == "application/octet-stream");
}

void testUnknownResources() {
    CHECK(!oct::isKnownWebResource(""));
    CHECK(!oct::isKnownWebResource("/missing.html"));
    CHECK(!oct::isKnownWebResource("/favicon.ico"));

    // The WebSocket endpoint is not a static file; it is handled before
    // routing ever reaches this table.
    CHECK(!oct::isKnownWebResource("/ws"));

    // An unknown target yields no file name, so a caller that skips the
    // isKnownWebResource() check still cannot open anything.
    CHECK(oct::webResourceFileName("/missing.html").empty());
    CHECK(oct::webResourceFileName("/ws").empty());
}

// The allow-list is what prevents escaping the web root, so these are the
// cases that matter most: none of them may resolve to a file name.
void testPathTraversalRejected() {
    const char* const attempts[] = {
        "/../style.css",
        "/../../etc/passwd",
        "../../etc/passwd",
        "/./app.js",
        "//app.js",
        "/web/../app.js",
        "/app.js/../../etc/passwd",
        "/%2e%2e/style.css",
        "/..%2fstyle.css",
        "/app.js%00.txt",
        "/APP.JS",
        "/app.js ",
        " /app.js",
        "/app.js?x=1",
        "/style.css#fragment",
        "/etc/passwd",
        "\\app.js",
    };

    for (const char* attempt : attempts) {
        const std::string target(attempt);
        if (oct::isKnownWebResource(target)) {
            std::printf("FAIL %s:%d: '%s' must not be servable\n", __FILE__, __LINE__, attempt);
            ++g_failures;
        }
        if (!oct::webResourceFileName(target).empty()) {
            std::printf("FAIL %s:%d: '%s' must not map to a file\n", __FILE__, __LINE__, attempt);
            ++g_failures;
        }
    }
}

// Every servable target must name a file, and every file name must be a bare
// name: no directory component can ever reach the filesystem call.
void testFileNamesAreBare() {
    const char* const targets[] = {"/", "/index.html", "/app.js", "/style.css"};

    for (const char* target : targets) {
        const std::string fileName = oct::webResourceFileName(target);
        CHECK(!fileName.empty());
        CHECK(fileName.find('/') == std::string::npos);
        CHECK(fileName.find('\\') == std::string::npos);
        CHECK(fileName.find("..") == std::string::npos);
    }
}

void testWebSocketTarget() {
    CHECK(std::string(oct::kWebSocketTarget) == "/ws");
}

} // namespace

int main() {
    testKnownResources();
    testMimeTypes();
    testUnknownResources();
    testPathTraversalRejected();
    testFileNamesAreBare();
    testWebSocketTarget();

    if (g_failures != 0) {
        std::printf("%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("all web route checks passed\n");
    return 0;
}
