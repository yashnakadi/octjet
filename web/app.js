"use strict";

// Read-only OCT status display.
//
// The WebSocket endpoint is derived from whatever host served this page, so
// opening http://192.168.0.10:8080 connects to ws://192.168.0.10:8080/ws with
// nothing hardcoded.

(function () {
    const stateElement = document.getElementById("state");
    const headerStateElement = document.getElementById("headerState");
    const connectionElement = document.getElementById("connection");
    const canvas = document.getElementById("preview");
    const context = canvas.getContext("2d");
    let imageData = null;

    const startButton = document.getElementById("start");
    const stopButton = document.getElementById("stop");

    // Counts are shown as-is; everything else is a millisecond duration.
    const countFields = ["processed", "missed", "previews"];
    const millisecondFields = [
        "meanMs", "maxMs", "p95Ms", "p99Ms",
        "d2hMeanMs", "d2hMaxMs", "hostMeanMs", "hostMaxMs"
    ];

    const reconnectDelayMs = 2000;
    let socket = null;

    function setState(text, className) {
        stateElement.textContent = text;
        stateElement.className = "state " + className;
        // The header shows the same state; one source, two views.
        headerStateElement.textContent = text;
        headerStateElement.className = "state " + className;
    }

    function setField(id, text) {
        const element = document.getElementById(id);
        if (element !== null) {
            element.textContent = text;
        }
    }

    function applyStats(message) {
        countFields.forEach(function (field) {
            if (typeof message[field] === "number") {
                setField(field, message[field].toLocaleString());
            }
        });

        millisecondFields.forEach(function (field) {
            if (typeof message[field] === "number") {
                setField(field, message[field].toFixed(2) + " ms");
            }
        });
    }

    function applyButtons(name) {
        const connected = socket !== null && socket.readyState === WebSocket.OPEN;
        const canStart = connected && (name === "idle" || name === "error");
        const canStop = connected && (name === "starting" || name === "running");
        startButton.disabled = !canStart;
        stopButton.disabled = !canStop;
    }

    function applyState(name) {
        const labels = {
            starting: "Starting",
            running: "Running",
            stopping: "Stopping",
            stopped: "Stopped",
            error: "Error"
        };

        setState(labels[name] || name, name);
        applyButtons(name);
    }

    function webSocketUrl() {
        const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
        return protocol + "//" + window.location.host + "/ws";
    }

    const previewHeaderBytes = 12;

    function renderPreview(buffer) {
        if (buffer.byteLength < previewHeaderBytes) {
            return;
        }

        const header = new DataView(buffer, 0, previewHeaderBytes);
        const width = header.getUint32(0, true);
        const height = header.getUint32(4, true);
        const bytesPerLine = header.getUint32(8, true);

        if (width === 0 || height === 0 || bytesPerLine < width) {
            return;
        }
        if (buffer.byteLength < previewHeaderBytes + bytesPerLine * height) {
            return;
        }

        const pixels = new Uint8Array(buffer, previewHeaderBytes, bytesPerLine * height);

        // Reallocated only when the geometry actually changes.
        if (canvas.width !== width || canvas.height !== height || imageData === null) {
            canvas.width = width;
            canvas.height = height;
            imageData = context.createImageData(width, height);
        }

        const rgba = imageData.data;
        let destination = 0;
        for (let y = 0; y < height; y++) {
            let source = y * bytesPerLine;
            for (let x = 0; x < width; x++) {
                const value = pixels[source++];
                rgba[destination++] = value;
                rgba[destination++] = value;
                rgba[destination++] = value;
                rgba[destination++] = 255;
            }
        }

        context.putImageData(imageData, 0, 0);
    }

    function sendCommand(command) {
        if (socket === null || socket.readyState !== WebSocket.OPEN) {
            return;
        }

        socket.send("{\"command\":\"" + command + "\"}");
    }

    function connect() {
        setState("Connecting", "connecting");
        socket = new WebSocket(webSocketUrl());
        socket.binaryType = "arraybuffer";

        socket.onopen = function () {
            connectionElement.textContent = "Connected to " + window.location.host;
            setState("Connected", "connected");
        };

        socket.onmessage = function (event) {
            if (event.data instanceof ArrayBuffer) {
                renderPreview(event.data);
                return;
            }

            let message;
            try {
                message = JSON.parse(event.data);
            } catch (error) {
                return;
            }

            if (message.type === "state") {
                applyState(message.state);
            } else if (message.type === "stats") {
                // Stats restate the state, so a browser that joins mid-run shows the right status
                // without waiting for a transition.
                if (typeof message.state === "string") {
                    applyState(message.state);
                }
                applyStats(message);
            }
        };

        socket.onerror = function () {
            setState("Error", "error");
        };

        socket.onclose = function () {
            connectionElement.textContent = "Disconnected from " + window.location.host + "; reconnecting";
            // Losing the browser stops the OCT session server-side.
            startButton.disabled = true;
            stopButton.disabled = true;
            if (stateElement.className.indexOf("error") === -1) {
                setState("Disconnected", "disconnected");
            }
            socket = null;
            window.setTimeout(connect, reconnectDelayMs);
        };
    }

    startButton.addEventListener("click", function () { sendCommand("start"); });
    stopButton.addEventListener("click", function () { sendCommand("stop"); });

    connect();
})();
