"""Client script template for phone publisher page."""
def render_client_script(vio_ws_port: int) -> str:
    script = """<script>
    const video = document.getElementById("video");
    const statusEl = document.getElementById("status");
    const consentBtn = document.getElementById("consentBtn");
    const switchBtn = document.getElementById("switchBtn");
    const vioWsPort = __VIO_WS_PORT__;
    let stream = null;
    let publisherPc = null;
    let facingMode = "environment";
    let vioSocket = null;
    let vioSendTimer = null;
    let vioReconnectTimer = null;
    let latestMotion = null;
    let latestOrientation = null;
    let vioMotionEvents = 0;
    let vioOrientEvents = 0;
    let vioSent = 0;
    let vioSentWs = 0;
    let vioSentHttp = 0;
    let vioWsAttempts = 0;
    let vioWsState = "idle";
    let vioStreaming = false;
    let motionPermState = "unknown";
    let vioConnectSinceMs = 0;
    let vioHttpLastMs = 0;
    function hasRealtimeCameraApi() {
      return !!(navigator.mediaDevices && navigator.mediaDevices.getUserMedia);
    }
    function explainNoRealtimeSupport() {
      const reasons = [];
      if (!window.isSecureContext) reasons.push("Not secure context: try HTTPS.");
      if (!navigator.mediaDevices) reasons.push("navigator.mediaDevices unavailable.");
      else if (!navigator.mediaDevices.getUserMedia) reasons.push("getUserMedia unavailable.");
      if (reasons.length === 0) reasons.push("Browser blocks camera API.");
      statusEl.textContent = "Realtime camera unavailable.\\n" + reasons.join("\\n");
    }
    function switchLabel() {
      return facingMode === "environment" ? "Switch Camera: Rear" : "Switch Camera: Front";
    }
    function refreshSwitchButton() {
      switchBtn.textContent = switchLabel();
    }
    function stopCameraTracks() {
      if (!stream) return;
      stream.getTracks().forEach((track) => track.stop());
      stream = null;
    }
    function hasMotionApi() {
      return typeof DeviceMotionEvent !== "undefined" || typeof DeviceOrientationEvent !== "undefined";
    }
    async function requestMotionPermissions() {
      if (typeof DeviceMotionEvent !== "undefined" && typeof DeviceMotionEvent.requestPermission === "function") {
        const motion = await DeviceMotionEvent.requestPermission();
        if (motion !== "granted") throw new Error("DeviceMotion permission denied");
      }
      if (typeof DeviceOrientationEvent !== "undefined" && typeof DeviceOrientationEvent.requestPermission === "function") {
        const orient = await DeviceOrientationEvent.requestPermission();
        if (orient !== "granted") throw new Error("DeviceOrientation permission denied");
      }
    }
    async function primeMotionPermissionFromGesture() {
      if (!hasMotionApi()) {
        motionPermState = "unavailable";
        vioWsState = "unsupported";
        return;
      }
      if (!window.isSecureContext) {
        motionPermState = "insecure";
        vioWsState = "insecure";
        return;
      }
      const explicitPrompt =
        (typeof DeviceMotionEvent !== "undefined" && typeof DeviceMotionEvent.requestPermission === "function") ||
        (typeof DeviceOrientationEvent !== "undefined" && typeof DeviceOrientationEvent.requestPermission === "function");
      try {
        await requestMotionPermissions();
        motionPermState = explicitPrompt ? "granted" : "implicit";
      } catch (_err) {
        motionPermState = "denied";
        vioWsState = "perm_denied";
        throw new Error("Motion permission denied. Enable Safari Motion & Orientation Access.");
      }
    }
    function stopVioStreaming() {
      vioStreaming = false;
      if (vioSendTimer) {
        clearInterval(vioSendTimer);
        vioSendTimer = null;
      }
      if (vioReconnectTimer) {
        clearTimeout(vioReconnectTimer);
        vioReconnectTimer = null;
      }
      window.removeEventListener("devicemotion", onDeviceMotion);
      window.removeEventListener("deviceorientation", onDeviceOrientation);
      if (vioSocket) {
        try { vioSocket.close(); } catch (_e) {}
      }
      vioSocket = null;
      vioWsState = "stopped";
    }
    function vioWsUrl() {
      if (!vioWsPort || vioWsPort <= 0) return "";
      const wsScheme = window.location.protocol === "https:" ? "wss" : "ws";
      const host = window.location.hostname;
      const base = wsScheme + "://" + host + ":" + vioWsPort;
      const paths = ["/ws/vio", "/"];
      return base + paths[vioWsAttempts % paths.length];
    }
    function onDeviceMotion(event) {
      const rot = event.rotationRate || {};
      const acc = event.accelerationIncludingGravity || event.acceleration || {};
      vioMotionEvents += 1;
      latestMotion = { gyro: [Number(rot.alpha || 0), Number(rot.beta || 0), Number(rot.gamma || 0)], acc: [Number(acc.x || 0), Number(acc.y || 0), Number(acc.z || 0)] };
    }
    function onDeviceOrientation(event) {
      vioOrientEvents += 1;
      latestOrientation = [Number(event.alpha || 0), Number(event.beta || 0), Number(event.gamma || 0)];
    }
    function sendVioSample() {
      if (!latestMotion && !latestOrientation) return;
      const payload = { t: Date.now() / 1000.0, gyro: latestMotion ? latestMotion.gyro : [0, 0, 0], acc: latestMotion ? latestMotion.acc : [0, 0, 0], rot: latestOrientation || [0, 0, 0] };
      if (vioSocket && vioSocket.readyState === WebSocket.OPEN) {
        try {
          vioSocket.send(JSON.stringify(payload));
          vioSent += 1;
          vioSentWs += 1;
          if (vioWsState !== "open") vioWsState = "open";
          return;
        } catch (_err) {
          vioWsState = "send_error";
          try { vioSocket.close(); } catch (_e) {}
          vioSocket = null;
          scheduleVioReconnect(200);
        }
      }
      if (vioSocket && vioSocket.readyState === WebSocket.CONNECTING && Date.now() - vioConnectSinceMs > 1500) {
        try { vioSocket.close(); } catch (_e) {}
        vioSocket = null;
        vioWsState = "connect_timeout";
        scheduleVioReconnect(200);
      }
      if (Date.now() - vioHttpLastMs < 20) return;
      vioWsState = "http";
      vioHttpLastMs = Date.now();
      fetch("/api/vio", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload), keepalive: true }).then(() => {
        vioSent += 1;
        vioSentHttp += 1;
      }).catch(() => {});
    }
    function scheduleVioReconnect(delayMs) {
      if (!vioStreaming) return;
      if (vioReconnectTimer) return;
      vioReconnectTimer = setTimeout(() => { vioReconnectTimer = null; openVioSocket(); }, delayMs);
    }
    function openVioSocket() {
      if (!vioStreaming) return;
      const url = vioWsUrl();
      if (!url) {
        vioWsState = "disabled";
        return;
      }
      if (vioSocket && (vioSocket.readyState === WebSocket.CONNECTING || vioSocket.readyState === WebSocket.OPEN)) return;
      vioWsAttempts += 1;
      vioWsState = "connecting";
      vioConnectSinceMs = Date.now();
      try {
        vioSocket = new WebSocket(url);
      } catch (_err) {
        vioWsState = "connect_error";
        scheduleVioReconnect(800);
        return;
      }
      vioSocket.onopen = () => { vioWsState = "open"; };
      vioSocket.onerror = () => { vioWsState = "error"; };
      vioSocket.onclose = () => {
        vioWsState = "closed";
        vioSocket = null;
        scheduleVioReconnect(800);
      };
    }
    async function startVioStreaming() {
      stopVioStreaming();
      vioStreaming = true;
      if (!hasMotionApi()) {
        vioWsState = "unsupported";
        motionPermState = "unavailable";
        return;
      }
      if (!window.isSecureContext) {
        vioWsState = "insecure";
        motionPermState = "insecure";
        return;
      }
      if (motionPermState === "denied") {
        vioWsState = "perm_denied";
        return;
      }
      if (motionPermState === "unknown") motionPermState = "not_requested";
      window.addEventListener("devicemotion", onDeviceMotion);
      window.addEventListener("deviceorientation", onDeviceOrientation);
      openVioSocket();
      vioSendTimer = setInterval(sendVioSample, 20);
    }
    function updateRuntimeStatus(prefix) {
      const head = prefix || "Publishing WebRTC stream...";
      const lines = [head, "Motion api=" + (hasMotionApi() ? "yes" : "no") + " perm=" + motionPermState + " secure=" + (window.isSecureContext ? "yes" : "no"), "VIO ws=" + vioWsState + " sent=" + vioSent + " (ws=" + vioSentWs + " http=" + vioSentHttp + " attempts=" + vioWsAttempts + ")", "VIO events motion=" + vioMotionEvents + " orient=" + vioOrientEvents];
      statusEl.textContent = lines.join("\\n");
    }
    function waitIceGatheringComplete(pc) {
      if (pc.iceGatheringState === "complete") return Promise.resolve();
      return new Promise((resolve) => {
        function checkState() {
          if (pc.iceGatheringState === "complete") {
            pc.removeEventListener("icegatheringstatechange", checkState);
            resolve();
          }
        }
        pc.addEventListener("icegatheringstatechange", checkState);
      });
    }
    async function postSdp(url, sdp) {
      const resp = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ sdp }) });
      if (!resp.ok) {
        const text = await resp.text();
        try {
          const data = JSON.parse(text);
          throw new Error(data.error || text);
        } catch (_err) {
          throw new Error(text);
        }
      }
      return resp.json();
    }
    async function openCamera() {
      stopCameraTracks();
      stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: { ideal: facingMode }, width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30, max: 30 } }, audio: false });
      video.srcObject = stream;
      statusEl.textContent = "Camera ready.";
    }
    async function sendConsent() {
      const body = { consent: true, user_agent: navigator.userAgent };
      await fetch("/api/consent", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    }
    async function startPublish() {
      if (!stream) throw new Error("camera stream not ready");
      if (publisherPc) {
        publisherPc.close();
        publisherPc = null;
      }
      const pc = new RTCPeerConnection();
      stream.getTracks().forEach((track) => pc.addTrack(track, stream));
      pc.onconnectionstatechange = () => {
        statusEl.textContent = "Publisher: " + pc.connectionState;
      };
      const offer = await pc.createOffer();
      await pc.setLocalDescription(offer);
      await waitIceGatheringComplete(pc);
      const answer = await postSdp("/api/webrtc/publish", pc.localDescription.sdp);
      await pc.setRemoteDescription({ type: "answer", sdp: answer.sdp });
      publisherPc = pc;
    }
    async function startCapture() {
      if (!hasRealtimeCameraApi()) {
        explainNoRealtimeSupport();
        return;
      }
      await openCamera();
      await sendConsent();
      await startPublish();
      await startVioStreaming();
      switchBtn.disabled = false;
      refreshSwitchButton();
      updateRuntimeStatus("Publishing WebRTC stream...");
    }
    consentBtn.addEventListener("click", async () => { consentBtn.disabled = true; try { await primeMotionPermissionFromGesture(); await startCapture(); } catch (err) { consentBtn.disabled = false; statusEl.textContent = "Start failed: " + err.message; } });
    switchBtn.addEventListener("click", async () => {
      if (!hasRealtimeCameraApi()) { explainNoRealtimeSupport(); return; }
      const previous = facingMode;
      facingMode = facingMode === "environment" ? "user" : "environment";
      switchBtn.disabled = true;
      refreshSwitchButton();
      try { await openCamera(); await startPublish(); updateRuntimeStatus("Camera switched."); }
      catch (err) { facingMode = previous; refreshSwitchButton(); statusEl.textContent = "Switch failed: " + err.message; }
      finally { switchBtn.disabled = false; }
    });
    setInterval(() => updateRuntimeStatus("Publishing WebRTC stream..."), 1000);
  </script>"""
    return script.replace("__VIO_WS_PORT__", str(vio_ws_port))
