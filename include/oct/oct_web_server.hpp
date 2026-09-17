#pragma once

// A HTTP + WebSocket server for the OCT web-control.
//
//   Browser --HTTP GET / ------------> index.html / app.js / style.css
//           --GET /ws (Upgrade) -----> WebSocketSession
//
// HTTP and WebSocket share one port.

#include <boost/asio/io_context.hpp>
#include <boost/asio/ip/tcp.hpp>

#include <memory>
#include <string>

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

    void accept();
    void onAccept(const boost::system::error_code& error, boost::asio::ip::tcp::socket socket);

public:
    // Opens and binds the acceptor.
    OctWebServer(boost::asio::io_context& ioContext, const std::string& address, unsigned short port, std::string webRoot);

    OctWebServer(const OctWebServer&) = delete;
    OctWebServer& operator=(const OctWebServer&) = delete;

    void start();

    void publish(std::string message);
    bool beginWebSocketConnection();
    void completeWebSocketConnection(const std::shared_ptr<WebSocketSession>& client);
    void cancelWebSocketConnection();

    const boost::asio::ip::tcp::endpoint& endpoint() const noexcept { return endpoint_; }
    const std::string& webRoot() const noexcept { return webRoot_; }
};

} // namespace oct
