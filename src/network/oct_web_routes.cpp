#include "oct/oct_web_routes.hpp"

namespace oct {

namespace {

struct WebResource {
    const char* target;
    const char* fileName;
    const char* mimeType;
};

constexpr WebResource kResources[] = {
    {"/", "index.html", "text/html"},
    {"/index.html", "index.html", "text/html"},
    {"/app.js", "app.js", "application/javascript"},
    {"/style.css", "style.css", "text/css"},
};

const WebResource* findResource(const std::string& target) {
    for (const WebResource& resource : kResources) {
        if (target == resource.target) {
            return &resource;
        }
    }

    return nullptr;
}

} // namespace

bool isKnownWebResource(const std::string& target) {
    return findResource(target) != nullptr;
}

std::string webResourceFileName(const std::string& target) {
    const WebResource* const resource = findResource(target);
    return (resource == nullptr) ? std::string() : std::string(resource->fileName);
}

std::string webMimeType(const std::string& target) {
    const WebResource* const resource = findResource(target);
    return (resource == nullptr) ? std::string("application/octet-stream") : std::string(resource->mimeType);
}

} // namespace oct
