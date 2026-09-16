"use strict";

// WebSocket test client for the OCT web-control.

(function () {
    const statusElement = document.getElementById("status");
    const logElement = document.getElementById("log");
    const messageInput = document.getElementById("message");
    const sendForm = document.getElementById("send-form");
    const sendButton = document.getElementById("send");

    const reconnectDelayMs = 2000;
    let socket = null;

    function setStatus(text, className) {
        statusElement.textContent = text;
        statusElement.className = className;
    }

    function log(line) {
        logElement.textContent += line + "\n";
        logElement.scrollTop = logElement.scrollHeight;
    }

    function webSocketUrl() {
        const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
        return protocol + "//" + window.location.host + "/ws";
    }

    function connect() {
        setStatus("Connecting", "connecting");
        socket = new WebSocket(webSocketUrl());

        socket.onopen = function () {
            setStatus("Connected", "connected");
            sendButton.disabled = false;
        };

        socket.onmessage = function (event) {
            log(event.data);
        };

        socket.onerror = function () {
            setStatus("Error", "error");
        };

        socket.onclose = function () {
            sendButton.disabled = true;
            if (statusElement.className !== "error") {
                setStatus("Disconnected", "disconnected");
            }
            socket = null;
            window.setTimeout(connect, reconnectDelayMs);
        };
    }

    sendForm.addEventListener("submit", function (event) {
        event.preventDefault();

        const text = messageInput.value;
        if (socket === null || socket.readyState !== WebSocket.OPEN || text === "") {
            return;
        }

        socket.send(text);
    });

    sendButton.disabled = true;
    connect();
})();
