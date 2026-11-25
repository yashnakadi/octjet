#include "oct/oct_web_server.hpp"

#include "oct/oct_web_routes.hpp"

#include <boost/asio/strand.hpp>
#include <boost/beast/core.hpp>
#include <boost/beast/http.hpp>
#include <boost/beast/websocket.hpp>

#include <cstdint>
#include <cstdio>
#include <deque>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace oct {

namespace {

namespace beast = boost::beast;
namespace http = beast::http;
namespace websocket = beast::websocket;
namespace net = boost::asio;
using tcp = net::ip::tcp;

// Expected client and network conditions
bool isExpectedDisconnect(const beast::error_code& error) {
    return error == http::error::end_of_stream ||
           error == websocket::error::closed ||
           error == net::error::connection_reset ||
           error == net::error::connection_aborted ||
           error == net::error::eof ||
           error == net::error::operation_aborted ||
           error == net::error::broken_pipe;
}

void logError(const char* what, const beast::error_code& error) {
    if (isExpectedDisconnect(error)) {
        return;
    }

    std::fprintf(stderr, "web server: %s: %s\n", what, error.message().c_str());
}

} // namespace

// WebSocket session
class WebSocketSession : public std::enable_shared_from_this<WebSocketSession> {
private:
    websocket::stream<beast::tcp_stream> stream_;
    // Received data
    beast::flat_buffer buffer_;

    enum class Kind { Text, Preview, EnFace };

    struct OutgoingMessage {
        bool binary = false;
        Kind kind = Kind::Text;
        std::vector<std::uint8_t> payload;
    };

    std::deque<OutgoingMessage> outgoing_;
    bool previewPending_ = false;
    // The server outlives the io_context that drives this session.
    OctWebServer* server_;
    // True once the handshake succeeded
    bool connected_ = false;
    // Disconnect is reported once, whichever operation notices it first.
    bool disconnectReported_ = false;

    void reportDisconnect() {
        if (!connected_ || disconnectReported_) {
            return;
        }

        disconnectReported_ = true;

        std::printf("WebSocket client disconnected\n");
        std::fflush(stdout);

        server_->notifyDisconnected();
    }

    // Start waiting for browser to send websocket message
    void doRead() {
        stream_.async_read(buffer_, beast::bind_front_handler(&WebSocketSession::onRead, shared_from_this()));
    }

    void onAccept(const beast::error_code& error) {
        if (error) {
            server_->cancelWebSocketConnection();
            logError("websocket accept", error);
            return;
        }

        server_->completeWebSocketConnection(shared_from_this());
        connected_ = true;

        std::printf("WebSocket client connected\n");
        std::fflush(stdout);

        server_->notifyConnected();
        doRead();
    }

    void onRead(const beast::error_code& error, std::size_t bytesTransferred) {
        (void)bytesTransferred;

        if (error) {
            if (!isExpectedDisconnect(error)) {
                logError("websocket read", error);
            }

            reportDisconnect();
            return;
        }

        const std::string message = beast::buffers_to_string(buffer_.data());
        buffer_.consume(buffer_.size());

        server_->dispatchCommand(message);

        doRead();
    }

    void writeFront() {
        const OutgoingMessage& front = outgoing_.front();
        stream_.binary(front.binary);
        stream_.async_write(net::buffer(front.payload),
            beast::bind_front_handler(&WebSocketSession::onWrite, shared_from_this()));
    }

    void onWrite(const beast::error_code& error, std::size_t bytesTransferred) {
        (void)bytesTransferred;

        if (error) {
            if (!isExpectedDisconnect(error)) {
                logError("websocket write", error);
            }

            reportDisconnect();
            return;
        }

        if (outgoing_.front().kind == Kind::Preview) {
            previewPending_ = false;
        }

        outgoing_.pop_front();
        if (!outgoing_.empty()) {
            writeFront();
        }
    }

public:
    WebSocketSession(tcp::socket&& socket, OctWebServer* server)
        : stream_(std::move(socket)), server_(server) {}

    // Takes over the connection from the HTTP session that read the upgrade.
    template <typename Body, typename Allocator>
    void run(http::request<Body, http::basic_fields<Allocator>> request) {
        stream_.set_option(websocket::stream_base::timeout::suggested(beast::role_type::server));
        stream_.set_option(websocket::stream_base::decorator([](websocket::response_type& response) {
            response.set(http::field::server, "oct-engine");
        }));

        stream_.async_accept(request, beast::bind_front_handler(&WebSocketSession::onAccept, shared_from_this()));
    }

    void send(std::string message) {
        net::post(stream_.get_executor(),
            [self = shared_from_this(), text = std::move(message)]() mutable {
                OutgoingMessage entry;
                entry.binary = false;
                entry.payload.assign(text.begin(), text.end());

                const bool idle = self->outgoing_.empty();
                self->outgoing_.push_back(std::move(entry));
                if (idle) {
                    self->writeFront();
                }
            });
    }

    void sendBinary(std::vector<std::uint8_t> message) {
        net::post(stream_.get_executor(),
            [self = shared_from_this(), bytes = std::move(message)]() mutable {
                if (self->previewPending_) {
                    return;
                }

                self->previewPending_ = true;
                OutgoingMessage entry;
                entry.binary = true;
                entry.kind = Kind::Preview;
                entry.payload = std::move(bytes);
                const bool idle = self->outgoing_.empty();
                self->outgoing_.push_back(std::move(entry));
                if (idle) {
                    self->writeFront();
                }
            });
    }

    // At most one en face image waits behind the message being written. A
    // newer one replaces a queued one in place. The front entry is never
    // touched, because its payload is being written.
    void sendEnFace(std::vector<std::uint8_t> message) {
        net::post(stream_.get_executor(),
            [self = shared_from_this(), bytes = std::move(message)]() mutable {
                for (std::size_t i = 1; i < self->outgoing_.size(); i++) {
                    if (self->outgoing_[i].kind == Kind::EnFace) {
                        self->outgoing_[i].payload = std::move(bytes);
                        return;
                    }
                }

                OutgoingMessage entry;
                entry.binary = true;
                entry.kind = Kind::EnFace;
                entry.payload = std::move(bytes);
                const bool idle = self->outgoing_.empty();
                self->outgoing_.push_back(std::move(entry));
                if (idle) {
                    self->writeFront();
                }
            });
    }
};

namespace {

// HTTP session
// Reads one request, either upgrades it to a WebSocket or answers it with a
// static file, and then keeps the connection alive for the next request.
class HttpSession : public std::enable_shared_from_this<HttpSession> {
private:
    beast::tcp_stream stream_;
    beast::flat_buffer buffer_;
    std::string webRoot_;
    OctWebServer* server_;
    http::request<http::string_body> request_;
    std::shared_ptr<void> response_;

    void doRead() {
        request_ = {};
        stream_.expires_after(std::chrono::seconds(30));
        http::async_read(stream_, buffer_, request_,
            beast::bind_front_handler(&HttpSession::onRead, shared_from_this()));
    }

    template <typename Body>
    void send(http::response<Body>&& response) {
        auto owned = std::make_shared<http::response<Body>>(std::move(response));
        response_ = owned;

        const bool keepAlive = owned->keep_alive();
        http::async_write(stream_, *owned,
            beast::bind_front_handler(&HttpSession::onWrite, shared_from_this(), keepAlive));
    }

    http::response<http::string_body> makeError(http::status status, const std::string& why) {
        http::response<http::string_body> response{status, request_.version()};
        response.set(http::field::server, "oct-engine");
        response.set(http::field::content_type, "text/plain");
        response.keep_alive(request_.keep_alive());
        response.body() = why;
        response.prepare_payload();
        return response;
    }

    // Reads a known frontend file from the web root.
    bool readWebFile(const std::string& fileName, std::string& contents) const {
        std::ifstream file(webRoot_ + "/" + fileName, std::ios::binary);
        if (!file) {
            return false;
        }
        std::ostringstream buffer;
        buffer << file.rdbuf();
        contents = buffer.str();
        return true;
    }

    void handleRequest() {
        const std::string target(request_.target());

        if (request_.method() != http::verb::get && request_.method() != http::verb::head) {
            auto response = makeError(http::status::method_not_allowed, "only GET and HEAD are supported\n");
            response.set(http::field::allow, "GET, HEAD");
            send(std::move(response));
            return;
        }

        if (!isKnownWebResource(target)) {
            send(makeError(http::status::not_found, "not found: " + target + "\n"));
            return;
        }

        std::string contents;
        if (!readWebFile(webResourceFileName(target), contents)) {
            std::fprintf(stderr, "web server: cannot read %s from web root %s\n",
                webResourceFileName(target).c_str(), webRoot_.c_str());
            send(makeError(http::status::internal_server_error,
                "frontend file missing from the server's web root\n"));
            return;
        }

        http::response<http::string_body> response{http::status::ok, request_.version()};
        response.set(http::field::server, "oct-engine");
        response.set(http::field::content_type, webMimeType(target));
        response.keep_alive(request_.keep_alive());
        response.body() = std::move(contents);
        response.prepare_payload();
        send(std::move(response));
    }

    void onRead(const beast::error_code& error, std::size_t bytesTransferred) {
        (void)bytesTransferred;

        if (error) {
            if (!isExpectedDisconnect(error)) {
                logError("http read", error);
            }
            return;
        }

        // The WebSocket lives on the same port; only /ws upgrades.
        if (websocket::is_upgrade(request_)) {
            if (std::string(request_.target()) != kWebSocketTarget) {
                send(makeError(http::status::not_found,
                    "websocket endpoint is " + std::string(kWebSocketTarget) + "\n"));
                return;
            }

            if (!server_->beginWebSocketConnection()) {
                send(makeError(http::status::conflict, "an OCT web client is already connected\n"));
                return;
            }

            stream_.expires_never();
            std::make_shared<WebSocketSession>(stream_.release_socket(), server_)
                ->run(std::move(request_));
            return;
        }

        handleRequest();
    }

    void onWrite(bool keepAlive, const beast::error_code& error, std::size_t bytesTransferred) {
        (void)bytesTransferred;

        if (error) {
            logError("http write", error);
            return;
        }

        response_.reset();

        if (!keepAlive) {
            beast::error_code shutdownError;
            stream_.socket().shutdown(tcp::socket::shutdown_send, shutdownError);
            return;
        }

        doRead();
    }

public:
    HttpSession(tcp::socket&& socket, std::string webRoot, OctWebServer* server)
        : stream_(std::move(socket)), webRoot_(std::move(webRoot)), server_(server) {}

    void start() { doRead(); }
};

} // namespace

OctWebServer::OctWebServer(net::io_context& ioContext, const std::string& address, unsigned short port,
    std::string webRoot)
    : ioContext_(ioContext),
    acceptor_(ioContext),
    endpoint_(net::ip::make_address(address), port),
    webRoot_(std::move(webRoot)) {
    acceptor_.open(endpoint_.protocol());
    acceptor_.set_option(net::socket_base::reuse_address(true));
    acceptor_.bind(endpoint_);
    acceptor_.listen(net::socket_base::max_listen_connections);
}

void OctWebServer::start() {
    accept();
}

void OctWebServer::setCommandCallback(std::function<void(const std::string&)> callback) {
    commandCallback_ = std::move(callback);
}

void OctWebServer::setConnectCallback(std::function<void()> callback) {
    connectCallback_ = std::move(callback);
}

void OctWebServer::setDisconnectCallback(std::function<void()> callback) {
    disconnectCallback_ = std::move(callback);
}

void OctWebServer::dispatchCommand(const std::string& message) {
    if (commandCallback_) {
        commandCallback_(message);
    }
}

void OctWebServer::notifyConnected() {
    if (connectCallback_) {
        connectCallback_();
    }
}

void OctWebServer::notifyDisconnected() {
    if (disconnectCallback_) {
        disconnectCallback_();
    }
}

bool OctWebServer::beginWebSocketConnection() {
    if (webSocketPending_ || !client_.expired()) {
        return false;
    }

    webSocketPending_ = true;
    return true;
}

void OctWebServer::completeWebSocketConnection(const std::shared_ptr<WebSocketSession>& client) {
    client_ = client;
    webSocketPending_ = false;
}

void OctWebServer::cancelWebSocketConnection() {
    webSocketPending_ = false;
}

void OctWebServer::publishBinary(std::vector<std::uint8_t> message) {
    net::post(ioContext_, [this, bytes = std::move(message)]() mutable {
        if (const std::shared_ptr<WebSocketSession> client = client_.lock()) {
            client->sendBinary(std::move(bytes));
        }
    });
}

void OctWebServer::publishEnFace(std::vector<std::uint8_t> message) {
    net::post(ioContext_, [this, bytes = std::move(message)]() mutable {
        if (const std::shared_ptr<WebSocketSession> client = client_.lock()) {
            client->sendEnFace(std::move(bytes));
        }
    });
}

void OctWebServer::publish(std::string message) {
    net::post(ioContext_, [this, text = std::move(message)]() mutable {
        if (const std::shared_ptr<WebSocketSession> client = client_.lock()) {
            client->send(std::move(text));
        }
    });
}

void OctWebServer::accept() {
    acceptor_.async_accept(ioContext_,
        beast::bind_front_handler(&OctWebServer::onAccept, this));
}

void OctWebServer::onAccept(const boost::system::error_code& error, tcp::socket socket) {
    if (error) {
        logError("accept", error);
    } else {
        std::make_shared<HttpSession>(std::move(socket), webRoot_, this)->start();
    }

    accept();
}

} // namespace oct
