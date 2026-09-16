#pragma once

// A HTTP + WebSocket server for the OCT web-control.
//
//   Browser --HTTP GET / ------------> index.html / app.js / style.css
//           --GET /ws (Upgrade) -----> WebSocketSession
//
// HTTP and WebSocket share one port.

#include <boost/asio/io_context.hpp>
#include <boost/asio/ip/tcp.hpp>

#include <string>

namespace oct {

constexpr const char* kDefaultWebAddress = "127.0.0.1";
constexpr unsigned short kDefaultWebPort = 8080;

// Accepts connections and hands each one to an HTTP session.
class OctWebServer {
private:
    boost::asio::io_context& ioContext_;
    boost::asio::ip::tcp::acceptor acceptor_;
    boost::asio::ip::tcp::endpoint endpoint_;
    std::string webRoot_;

    void accept();
    void onAccept(const boost::system::error_code& error, boost::asio::ip::tcp::socket socket);

public:
    // Opens and binds the acceptor.
    OctWebServer(boost::asio::io_context& ioContext, const std::string& address, unsigned short port, std::string webRoot);

    OctWebServer(const OctWebServer&) = delete;
    OctWebServer& operator=(const OctWebServer&) = delete;

    // Begins accepting. Returns immediately; nothing happens until the io_context is run.
    void start();

    const boost::asio::ip::tcp::endpoint& endpoint() const noexcept { return endpoint_; }
    const std::string& webRoot() const noexcept { return webRoot_; }
};

} // namespace oct
