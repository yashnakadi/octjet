#pragma once

// Static-resource routing for the web prototype.

#include <cstddef>
#include <string>

namespace oct {

// The WebSocket endpoint. HTTP and WebSocket share one port.
constexpr const char* kWebSocketTarget = "/ws";

// True when the request target names one of the known frontend files.
bool isKnownWebResource(const std::string& target);

// The file name within the web root for a known target. Returns an empty
// string when the target is not a known resource.
//   "/"           -> "index.html"
//   "/index.html" -> "index.html"
//   "/app.js"     -> "app.js"
//   "/style.css"  -> "style.css"
std::string webResourceFileName(const std::string& target);

// Content-Type for a known target. Returns "application/octet-stream" for
// anything unrecognized rather than guessing.
std::string webMimeType(const std::string& target);

} // namespace oct
