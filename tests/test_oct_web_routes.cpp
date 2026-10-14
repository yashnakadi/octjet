// Static-resource routing for the web prototype. Deliberately free of Boost,
// CUDA, Qt, and any hardware, so it runs anywhere and needs no browser.
#include "oct/oct_web_routes.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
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

#ifdef OCT_WEB_SOURCE_ROOT
// The route table and the files on disk have to agree: a target that routes
// to a missing file is a 404 in the browser, and a file nothing routes to is
// unreachable. The build points this at the source web/ directory, which is
// what gets copied next to the executable.
std::string readFile(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    std::ostringstream contents;
    contents << file.rdbuf();
    return contents.str();
}

void testStaticAssetsExist() {
    const std::filesystem::path root(OCT_WEB_SOURCE_ROOT);
    CHECK(std::filesystem::is_directory(root));

    const char* const targets[] = {"/", "/index.html", "/app.js", "/style.css"};
    for (const char* target : targets) {
        const std::filesystem::path file = root / oct::webResourceFileName(target);
        if (!std::filesystem::is_regular_file(file)) {
            std::printf("FAIL %s:%d: '%s' routes to the missing file %s\n", __FILE__, __LINE__,
                target, file.string().c_str());
            ++g_failures;
            continue;
        }
        CHECK(std::filesystem::file_size(file) > 0);
    }

    // Nothing in the web root is left unroutable.
    for (const std::filesystem::directory_entry& entry : std::filesystem::directory_iterator(root)) {
        if (!entry.is_regular_file()) {
            continue;
        }
        const std::string name = entry.path().filename().string();
        if (!oct::isKnownWebResource("/" + name)) {
            std::printf("FAIL %s:%d: web/%s is not in the route table\n", __FILE__, __LINE__,
                name.c_str());
            ++g_failures;
        }
    }
}

// The page's own references have to match the routes, and the frontend has to
// carry the controls the protocol expects.
void testIndexReferencesItsAssets() {
    const std::filesystem::path root(OCT_WEB_SOURCE_ROOT);
    const std::string index = readFile(root / "index.html");
    const std::string script = readFile(root / "app.js");

    CHECK(index.find("/style.css") != std::string::npos);
    CHECK(index.find("/app.js") != std::string::npos);
    CHECK(index.find("id=\"preview\"") != std::string::npos);

    // Session controls, including Save, which only exists because the browser
    // can configure the capture.
    CHECK(index.find("id=\"start\"") != std::string::npos);
    CHECK(index.find("id=\"stop\"") != std::string::npos);
    CHECK(index.find("id=\"save\"") != std::string::npos);
    CHECK(index.find("id=\"message\"") != std::string::npos);

    // Every configuration field the start command requires has an input, and
    // the A-line rate field says what it does not do.
    const char* const configFields[] = {
        "calibrationPath", "spectralSamples", "activeLines", "aLineRateKHz",
        "leadInSamples", "flybackSamples", "c2", "c3", "xMinVolts", "xMaxVolts",
        "xOffsetVolts", "yAmplitudeVolts", "yOffsetVolts", "yStepsPerVolume",
        "bScansPerYStep", "previewRateHz", "volumesToSave", "outputDirectory",
    };
    for (const char* field : configFields) {
        const std::string attribute = std::string("data-config=\"") + field + "\"";
        if (index.find(attribute) == std::string::npos) {
            std::printf("FAIL %s:%d: index.html has no input for %s\n", __FILE__, __LINE__, field);
            ++g_failures;
        }
    }

    CHECK(index.find("does not program the camera") != std::string::npos);
    CHECK(index.find("not on this computer") != std::string::npos);
    // The Y amplitude field carries the tested envelope as its own limit.
    CHECK(index.find("max=\"2\"") != std::string::npos);

    // Every statistic the server publishes has somewhere to go.
    const char* const statFields[] = {
        "intervalFrames", "intervalComplete", "processed", "missed",
        "meanMs", "cpuCapacityBScansPerSecond", "maxMs", "p95Ms", "p99Ms",
        "gpuMeanMs", "gpuCapacityBScansPerSecond", "backgroundMeanMs",
        "preprocessingMeanMs", "fftMeanMs", "imageFormationMeanMs",
        "conversionMeanMs", "conversionAmortizedMeanMs",
        "bScanRateHz", "previewTargetRateHz", "previewRateHz", "previews",
        "intervalPreviews", "d2hMeanMs", "d2hMaxMs", "hostMeanMs", "hostMaxMs",
    };
    for (const char* field : statFields) {
        const std::string attribute = std::string("data-stat=\"") + field + "\"";
        if (index.find(attribute) == std::string::npos) {
            std::printf("FAIL %s:%d: index.html does not display %s\n", __FILE__, __LINE__, field);
            ++g_failures;
        }
    }

    // A capacity is never labelled as an acquisition or display rate.
    CHECK(index.find("Processing capacity") != std::string::npos);
    CHECK(index.find("acquisition rate") != std::string::npos);   // in the explanatory hint

    // The script sends structured commands and handles the message types the
    // server publishes.
    CHECK(script.find("command: \"start\"") != std::string::npos);
    CHECK(script.find("command: \"stop\"") != std::string::npos);
    CHECK(script.find("command: \"save\"") != std::string::npos);
    CHECK(script.find("JSON.stringify") != std::string::npos);
    CHECK(script.find("\"config\"") != std::string::npos);
    CHECK(script.find("\"error\"") != std::string::npos);
    CHECK(script.find("\"stats\"") != std::string::npos);
    CHECK(script.find("\"state\"") != std::string::npos);
    CHECK(script.find("\"log\"") != std::string::npos);
}
#endif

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
#ifdef OCT_WEB_SOURCE_ROOT
    testStaticAssetsExist();
    testIndexReferencesItsAssets();
#endif

    if (g_failures != 0) {
        std::printf("%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("all web route checks passed\n");
    return 0;
}
