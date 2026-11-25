"use strict";

// OCT control and status for the browser.
//
// The WebSocket endpoint is derived from whatever host served this page, so
// opening http://192.168.0.10:8080 connects to ws://192.168.0.10:8080/ws with
// nothing hardcoded.
//
// The form's values and limits come from the server, which publishes its own
// configuration when the browser connects: the defaults are not duplicated
// here. Every value typed here is re-parsed and re-validated server-side, so
// the checks below are a convenience, never the authority.

(function () {
    const stateElement = document.getElementById("state");
    const headerStateElement = document.getElementById("headerState");
    const connectionElement = document.getElementById("connection");
    const messageElement = document.getElementById("message");
    const canvas = document.getElementById("preview");
    const context = canvas.getContext("2d");
    let imageData = null;

    // En face: a live display setting. Off leaves the B-scan view exactly as
    // it was; on, the en face panel covers the lower half of the B-scan.
    const canvasFrame = document.getElementById("canvasFrame");
    const enFacePanel = document.getElementById("enFacePanel");
    const enFaceCanvas = document.getElementById("enFace");
    const enFaceContext = enFaceCanvas.getContext("2d");
    const enFaceToggle = document.getElementById("enFaceToggle");
    const excludedDepthInput = document.getElementById("cfg-enFaceExcludedDepthSamples");
    let enFaceImageData = null;
    let enFaceOn = false;

    const startButton = document.getElementById("start");
    const stopButton = document.getElementById("stop");
    const saveButton = document.getElementById("save");

    const configInputs = Array.prototype.slice.call(
        document.querySelectorAll("[data-config]"));
    const statElements = Array.prototype.slice.call(
        document.querySelectorAll("[data-stat]"));

    const yStepsInput = document.getElementById("cfg-yStepsPerVolume");
    const bScansPerYStepInput = document.getElementById("cfg-bScansPerYStep");
    const volumesToSaveInput = document.getElementById("cfg-volumesToSave");

    // The volume-interval estimate is calculated by the engine (an "estimate"
    // command), never in the browser, so every frontend shows one result.
    const estimateVolumeDuration = document.getElementById("est-volumeDuration");
    const estimateActualInterval = document.getElementById("est-actualInterval");
    const estimateTotalDuration = document.getElementById("est-totalDuration");
    const estimateDebounceMs = 150;
    let estimateTimer = null;

    const reconnectDelayMs = 2000;
    let socket = null;
    let appState = "disconnected";
    // Whether the server says the configuration may be edited right now.
    let configEditable = false;
    // The volumesToSave the running session was started with, which is what
    // decides whether Save can do anything.
    let runVolumesToSave = 0;

    function setState(text, className) {
        stateElement.textContent = text;
        stateElement.className = "state " + className;
        // The header shows the same state; one source, two views.
        headerStateElement.textContent = text;
        headerStateElement.className = "state " + className;
    }

    function showMessage(text, kind) {
        messageElement.textContent = text;
        messageElement.className = "message " + (kind || "");
    }

    function clearMessage() {
        showMessage("", "");
    }

    // --- Statistics -------------------------------------------------------

    function formatStat(value, unit) {
        if (unit === "count") {
            return value.toLocaleString();
        }
        if (unit === "ms") {
            return value.toFixed(3) + " ms";
        }
        if (unit === "ms-preview") {
            return value.toFixed(3) + " ms / preview";
        }
        if (unit === "ms-bscan") {
            return value.toFixed(3) + " ms / B-scan";
        }
        if (unit === "hz") {
            return value.toFixed(2) + " Hz";
        }
        if (unit === "bscans") {
            return value.toFixed(1) + " B-scans/s";
        }
        return String(value);
    }

    function applyStats(message) {
        statElements.forEach(function (element) {
            const field = element.dataset.stat;
            const unit = element.dataset.unit;
            const value = message[field];

            if (unit === "interval") {
                // A partial interval is labelled, so its sample count is
                // never read as a full one.
                if (typeof value === "boolean") {
                    element.textContent = value ? "complete" : "partial";
                    element.className = "stat-value" + (value ? "" : " partial");
                }
                return;
            }

            if (typeof value === "number") {
                element.textContent = formatStat(value, unit);
            }
        });
    }

    // --- Configuration ----------------------------------------------------

    function applyConfig(message) {
        const config = message.config;
        if (config) {
            configInputs.forEach(function (input) {
                const name = input.dataset.config;
                if (!Object.prototype.hasOwnProperty.call(config, name)) {
                    return;
                }

                // While a field has focus the operator is typing in it, so a
                // republished configuration must not overwrite the entry.
                if (document.activeElement === input) {
                    return;
                }

                input.value = config[name];
            });

            if (typeof config.volumesToSave === "number") {
                runVolumesToSave = config.volumesToSave;
            }
        }

        // The envelope the engine enforces, so the form's own limit is not a
        // second copy of the engine's constant.
        if (message.limits && typeof message.limits.yAmplitudeMaxVolts === "number") {
            const yAmplitude = document.getElementById("cfg-yAmplitudeVolts");
            if (yAmplitude !== null) {
                yAmplitude.max = message.limits.yAmplitudeMaxVolts;
            }
        }

        if (typeof message.editable === "boolean") {
            configEditable = message.editable;
        }

        // The server's value is the running session's live setting (or the
        // one the next run starts with), so the toggle follows it.
        if (config && typeof config.enFaceEnabled === "boolean" && config.enFaceEnabled !== enFaceOn) {
            setEnFace(config.enFaceEnabled, false);
        }

        applyFormEnabled();
        applyYStepRule();
        // Whether Save can do anything depends on the volumesToSave this
        // message carries, so the buttons are refreshed after it, not before.
        applyButtons();
    }

    function applyFormEnabled() {
        const connected = socket !== null && socket.readyState === WebSocket.OPEN;
        const enabled = connected && configEditable;
        configInputs.forEach(function (input) {
            // Live display settings stay usable during a run.
            input.disabled = input.dataset.live === "true" ? !connected : !enabled;
        });
        enFaceToggle.disabled = !connected;

        if (enabled) {
            applyYStepRule();
        }
    }

    // One Y step is the non-volumetric case, where repeats are meaningless:
    // the engine refuses anything but 1, so the form does not offer it.
    function applyYStepRule() {
        if (yStepsInput === null || bScansPerYStepInput === null) {
            return;
        }

        const steps = Number(yStepsInput.value);
        const singleStep = Number.isFinite(steps) && steps === 1;

        if (singleStep) {
            bScansPerYStepInput.value = "1";
            bScansPerYStepInput.disabled = true;
        } else {
            bScansPerYStepInput.disabled = yStepsInput.disabled;
        }
    }

    // Strict: a blank, non-numeric, non-finite, negative, or fractional value
    // is refused here rather than sent as something the server has to guess
    // about. The server re-checks all of it anyway.
    function readConfig() {
        const config = {};

        for (let i = 0; i < configInputs.length; i++) {
            const input = configInputs[i];
            const name = input.dataset.config;
            const kind = input.dataset.kind;
            const label = labelFor(input);
            const raw = input.value.trim();

            if (kind === "text") {
                config[name] = raw;
                continue;
            }

            if (raw === "") {
                return { error: label + " is required." };
            }

            const value = Number(raw);
            if (!Number.isFinite(value)) {
                return { error: label + " must be a finite number." };
            }

            if (kind === "count") {
                if (value < 0) {
                    return { error: label + " cannot be negative." };
                }
                if (!Number.isInteger(value)) {
                    return { error: label + " must be a whole number." };
                }
            }

            config[name] = value;
        }

        config.enFaceEnabled = enFaceOn;
        const depthError = excludedDepthError(config.enFaceExcludedDepthSamples, config.spectralSamples);
        if (depthError !== "") {
            return { error: depthError };
        }

        if (!(config.aLineRateKHz > 0)) {
            return { error: "A-line rate must be greater than zero." };
        }
        if (!(config.previewRateHz > 0)) {
            return { error: "Preview target must be greater than zero." };
        }

        return { config: config };
    }

    function showEstimate(volumeDuration, actualInterval, totalDuration, title) {
        if (estimateVolumeDuration === null) {
            return;
        }
        estimateVolumeDuration.textContent = volumeDuration;
        estimateActualInterval.textContent = actualInterval;
        estimateTotalDuration.textContent = totalDuration;
        [estimateVolumeDuration, estimateActualInterval, estimateTotalDuration].forEach(function (element) {
            element.title = title || "";
        });
    }

    function applyEstimate(message) {
        if (!message.ok) {
            showEstimate("—", "—", "—", message.error || "");
            return;
        }
        const skipped = message.skippedVolumesPerInterval;
        showEstimate(
            message.volumeDurationSeconds.toFixed(6),
            message.actualIntervalSeconds.toFixed(6) + " (" + skipped + " skipped volume" +
                (skipped === 1 ? "" : "s") + ")",
            message.estimatedTotalSeconds.toFixed(6),
            "");
    }

    // Asks the engine for the schedule of the form's current values, at most
    // once per estimateDebounceMs while typing.
    function requestEstimate() {
        if (estimateTimer !== null) {
            window.clearTimeout(estimateTimer);
        }
        estimateTimer = window.setTimeout(function () {
            estimateTimer = null;
            const parsed = readConfig();
            if (parsed.error) {
                showEstimate("—", "—", "—", parsed.error);
                return;
            }
            if (socket !== null && socket.readyState === WebSocket.OPEN) {
                socket.send(JSON.stringify({ command: "estimate", config: parsed.config }));
            }
        }, estimateDebounceMs);
    }

    // A convenience check; the engine validates again.
    function excludedDepthError(excluded, spectralSamples) {
        const depth = Math.floor(spectralSamples / 2);
        if (Number.isFinite(depth) && depth > 0 && !(excluded < depth)) {
            return "Excluded Depth Samples must be smaller than the reconstructed depth (" +
                depth + " samples).";
        }
        return "";
    }

    // --- En face ------------------------------------------------------------

    // Shows the "waiting" note until the next image arrives. Used whenever
    // the displayed image would no longer match the settings or the run.
    function clearEnFace() {
        enFacePanel.classList.remove("has-image");
    }

    function setEnFace(on, notify) {
        enFaceOn = on;
        enFaceToggle.setAttribute("aria-pressed", on ? "true" : "false");
        canvasFrame.classList.toggle("en-face-on", on);
        clearEnFace();
        if (notify) {
            sendEnFace();
        }
    }

    // Live while a session exists; otherwise the setting is sent with Start.
    function sendEnFace() {
        if (appState !== "starting" && appState !== "running") {
            return;
        }

        const raw = excludedDepthInput.value.trim();
        const excluded = Number(raw);
        if (raw === "" || !Number.isInteger(excluded) || excluded < 0) {
            showMessage("Excluded Depth Samples must be a whole number, zero or more.", "error");
            return;
        }
        const spectralSamples = Number(document.getElementById("cfg-spectralSamples").value);
        const depthError = excludedDepthError(excluded, spectralSamples);
        if (depthError !== "") {
            showMessage(depthError, "error");
            return;
        }

        send({ command: "enFace", enabled: enFaceOn, excludedDepthSamples: excluded });
    }

    const enFaceHeaderBytes = 32;

    function renderEnFace(buffer) {
        if (!enFaceOn || buffer.byteLength < enFaceHeaderBytes) {
            return;
        }

        const header = new DataView(buffer, 0, enFaceHeaderBytes);
        const width = header.getUint32(8, true);
        const height = header.getUint32(12, true);
        const bytesPerLine = header.getUint32(16, true);
        const excluded = header.getUint32(28, true);

        if (width === 0 || height === 0 || bytesPerLine < width) {
            return;
        }
        if (buffer.byteLength < enFaceHeaderBytes + bytesPerLine * height) {
            return;
        }
        // An image made with an older depth setting is never shown.
        if (excluded !== Number(excludedDepthInput.value.trim())) {
            return;
        }

        const pixels = new Uint8Array(buffer, enFaceHeaderBytes, bytesPerLine * height);
        if (enFaceCanvas.width !== width || enFaceCanvas.height !== height || enFaceImageData === null) {
            enFaceCanvas.width = width;
            enFaceCanvas.height = height;
            enFaceImageData = enFaceContext.createImageData(width, height);
        }

        const rgba = enFaceImageData.data;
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

        enFaceContext.putImageData(enFaceImageData, 0, 0);
        enFacePanel.classList.add("has-image");
    }

    function labelFor(input) {
        const label = document.querySelector("label[for=\"" + input.id + "\"]");
        return label === null ? input.dataset.config : label.textContent;
    }

    // --- Buttons and state ------------------------------------------------

    function applyButtons() {
        const connected = socket !== null && socket.readyState === WebSocket.OPEN;
        startButton.disabled = !(connected && (appState === "idle" || appState === "error"));
        stopButton.disabled = !(connected && (appState === "starting" || appState === "running"));
        saveButton.disabled = !(connected && appState === "running" && runVolumesToSave > 0);
        saveButton.title = (appState === "running" && runVolumesToSave === 0)
            ? "This session was started with 0 volumes to save."
            : "Records the configured volumes, starting at the next complete volume.";
    }

    function applyState(name) {
        const labels = {
            idle: "Idle",
            starting: "Starting",
            running: "Running",
            stopping: "Stopping",
            stopped: "Stopped",
            error: "Error"
        };

        // A new run never shows the previous run's projection.
        if (name === "starting" && appState !== "starting") {
            clearEnFace();
        }

        appState = name;
        setState(labels[name] || name, name);
        applyButtons();
        applyFormEnabled();
    }

    function webSocketUrl() {
        const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
        return protocol + "//" + window.location.host + "/ws";
    }

    // --- Preview ----------------------------------------------------------

    const previewHeaderBytes = 12;

    function renderPreview(buffer) {
        if (buffer.byteLength < previewHeaderBytes) {
            return;
        }

        const header = new DataView(buffer, 0, previewHeaderBytes);
        // A B-scan packet starts with its non-zero width; zero marks the en
        // face packet (oct_web_protocol.hpp).
        if (header.getUint32(0, true) === 0) {
            renderEnFace(buffer);
            return;
        }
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

    // --- Commands ---------------------------------------------------------

    function send(message) {
        if (socket === null || socket.readyState !== WebSocket.OPEN) {
            return false;
        }

        socket.send(JSON.stringify(message));
        return true;
    }

    function sendStart() {
        const parsed = readConfig();
        if (parsed.error) {
            showMessage(parsed.error, "error");
            return;
        }

        clearMessage();
        send({ command: "start", config: parsed.config });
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
            } else if (message.type === "config") {
                if (typeof message.state === "string") {
                    applyState(message.state);
                }
                applyConfig(message);
                requestEstimate();
            } else if (message.type === "captureEstimate") {
                applyEstimate(message);
            } else if (message.type === "stats") {
                // Stats restate the state, so a browser that joins mid-run shows the right status
                // without waiting for a transition.
                if (typeof message.state === "string") {
                    applyState(message.state);
                }
                applyStats(message);
            } else if (message.type === "error") {
                // The server refused something. Nothing was started, and the
                // form is still usable.
                showMessage(message.message, "error");
            } else if (message.type === "log") {
                showMessage(message.message, message.level === "warning" ? "warning" : "info");
            }
        };

        socket.onerror = function () {
            setState("Error", "error");
        };

        socket.onclose = function () {
            connectionElement.textContent = "Disconnected from " + window.location.host + "; reconnecting";
            // Losing the browser stops the OCT session server-side.
            appState = "disconnected";
            startButton.disabled = true;
            stopButton.disabled = true;
            saveButton.disabled = true;
            enFaceToggle.disabled = true;
            if (stateElement.className.indexOf("error") === -1) {
                setState("Disconnected", "disconnected");
            }
            socket = null;
            applyFormEnabled();
            window.setTimeout(connect, reconnectDelayMs);
        };
    }

    enFaceToggle.addEventListener("click", function () {
        setEnFace(!enFaceOn, true);
    });
    // Committed on Enter or focus loss, like the desktop field.
    excludedDepthInput.addEventListener("change", function () {
        clearEnFace();
        sendEnFace();
    });

    startButton.addEventListener("click", sendStart);
    stopButton.addEventListener("click", function () { send({ command: "stop" }); });
    saveButton.addEventListener("click", function () { send({ command: "save" }); });

    if (yStepsInput !== null) {
        yStepsInput.addEventListener("input", applyYStepRule);
    }

    // Any configuration field can change the geometry, rate, volumes, or
    // interval the estimate depends on.
    configInputs.forEach(function (input) {
        input.addEventListener("input", requestEstimate);
    });
    if (volumesToSaveInput !== null) {
        volumesToSaveInput.addEventListener("input", function () {
            // Only the running session's own value decides whether Save is
            // usable, so editing the field while idle changes nothing yet.
            if (appState === "idle" || appState === "error") {
                runVolumesToSave = Number(volumesToSaveInput.value) || 0;
                applyButtons();
            }
        });
    }

    applyFormEnabled();
    connect();
})();
