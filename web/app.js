"use strict";

// Read-only OCT status display.
//
// The WebSocket endpoint is derived from whatever host served this page, so
// opening http://192.168.0.10:8080 connects to ws://192.168.0.10:8080/ws with
// nothing hardcoded.

(function () {
    const stateElement = document.getElementById("state");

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

    function applyState(name) {
        // The server sends the session's own lifecycle, plus "error".
        const labels = {
            starting: "Starting",
            running: "Running",
            stopping: "Stopping",
            stopped: "Stopped",
            error: "Error"
        };
        setState(labels[name] || name, name);
    }

    function webSocketUrl() {
        const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
        return protocol + "//" + window.location.host + "/ws";
    }

    function connect() {
        setState("Connecting", "connecting");
        socket = new WebSocket(webSocketUrl());

        socket.onopen = function () {
            // The real state arrives with the next state message; until then
            // only the transport is known to be up.
            setState("Connected", "connected");
        };

        socket.onmessage = function (event) {
            let message;
            try {
                message = JSON.parse(event.data);
            } catch (error) {
                // Not JSON: nothing this page understands.
                return;
            }

            if (message.type === "state") {
                applyState(message.state);
            } else if (message.type === "stats") {
                // Stats restate the state, so a browser that joins mid-run
                // shows the right status without waiting for a transition.
                if (typeof message.state === "string") {
                    applyState(message.state);
                }
                applyStats(message);
            }
        };

        socket.onerror = function () {
            // onclose always follows, which is where the retry is scheduled.
            setState("Error", "error");
        };

        socket.onclose = function () {
            if (stateElement.className.indexOf("error") === -1) {
                setState("Disconnected", "disconnected");
            }
            socket = null;
            // Closing the browser never stops the OCT session, so reopening
            // simply reconnects and resumes receiving.
            window.setTimeout(connect, reconnectDelayMs);
        };
    }

    connect();
})();
