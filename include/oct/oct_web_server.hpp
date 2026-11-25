#pragma once

// A HTTP + WebSocket server for the OCT web-control.
//
//   Browser --HTTP GET / ------------> index.html / app.js / style.css
//           --GET /ws (Upgrade) -----> WebSocketSession
//
// HTTP and WebSocket share one port.

#include <boost/asio/io_context.hpp>
#include <boost/asio/ip/tcp.hpp>

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace oct {

constexpr const char* kDefaultWebAddress = "127.0.0.1";
constexpr unsigned short kDefaultWebPort = 8080;

class WebSocketSession;

// Accepts connections and hands each one to an HTTP session.
class OctWebServer {
private:
    boost::asio::io_context& ioContext_;
    boost::asio::ip::tcp::acceptor acceptor_;
    boost::asio::ip::tcp::endpoint endpoint_;
    std::string webRoot_;
    std::weak_ptr<WebSocketSession> client_;

    bool webSocketPending_ = false;

    // Set by the application; all invoked on the networking thread.
    std::function<void(const std::string&)> commandCallback_;
    std::function<void()> connectCallback_;
    std::function<void()> disconnectCallback_;

    void accept();
    void onAccept(const boost::system::error_code& error, boost::asio::ip::tcp::socket socket);

public:
    // Opens and binds the acceptor.
    OctWebServer(boost::asio::io_context& ioContext, const std::string& address, unsigned short port, std::string webRoot);

    OctWebServer(const OctWebServer&) = delete;
    OctWebServer& operator=(const OctWebServer&) = delete;

    void start();

    void publish(std::string message);

    // Sends one binary message to the connected client.
    // Binary messages can be disposed.
    void publishBinary(std::vector<std::uint8_t> message);

    // Sends one en face image. Never dropped: a newer image replaces one that
    // is still queued, so at most one waits.
    void publishEnFace(std::vector<std::uint8_t> message);

    // One text message from the browser, exactly as it is.
    void setCommandCallback(std::function<void(const std::string&)> callback);

    // The active WebSocket client connected.
    void setConnectCallback(std::function<void()> callback);

    // The active WebSocket client went away.
    void setDisconnectCallback(std::function<void()> callback);

    // Internal: called by the WebSocket session.
    void dispatchCommand(const std::string& message);
    void notifyConnected();
    void notifyDisconnected();

    bool beginWebSocketConnection();
    void completeWebSocketConnection(const std::shared_ptr<WebSocketSession>& client);
    void cancelWebSocketConnection();

    const boost::asio::ip::tcp::endpoint& endpoint() const noexcept { return endpoint_; }
    const std::string& webRoot() const noexcept { return webRoot_; }
};

} // namespace oct
