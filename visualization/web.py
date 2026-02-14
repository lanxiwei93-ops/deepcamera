"""Static pages for visualization server."""


def render_dashboard_page() -> str:
    """Return dashboard HTML."""
    return """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>DEEPCAMERA Visualization</title>
  <style>
    :root {
      --bg: #f5f7fb;
      --ink: #101828;
      --card: #ffffff;
      --line: #d0d5dd;
      --accent: #0b6ef3;
    }
    body {
      margin: 0;
      font-family: "Segoe UI", "PingFang SC", sans-serif;
      color: var(--ink);
      background: radial-gradient(circle at top right, #d6e8ff, var(--bg));
    }
    .wrap {
      max-width: 960px;
      margin: 24px auto;
      padding: 0 12px 24px;
    }
    .card {
      background: var(--card);
      border: 1px solid var(--line);
      border-radius: 12px;
      padding: 14px;
      box-shadow: 0 8px 24px rgba(16, 24, 40, 0.08);
    }
    .grid {
      display: grid;
      gap: 12px;
      grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
    }
    h1 { margin: 0 0 12px; }
    video, img {
      width: 100%;
      border: 1px solid var(--line);
      border-radius: 10px;
      background: #0f172a;
      min-height: 160px;
      object-fit: contain;
    }
    pre {
      margin: 0;
      white-space: pre-wrap;
      word-break: break-word;
      line-height: 1.45;
    }
    .meta {
      margin: 8px 0 0;
      color: #475467;
      font-size: 14px;
    }
    .dot {
      display: inline-block;
      width: 8px;
      height: 8px;
      border-radius: 99px;
      margin-right: 6px;
      background: #98a2b3;
    }
    .dot.live { background: var(--accent); }
  </style>
</head>
<body>
  <div class="wrap">
    <h1>DEEPCAMERA Visualization</h1>
    <div class="grid">
      <div class="card">
        <h3>Realtime Stream</h3>
        <video id="liveVideo" autoplay playsinline muted></video>
        <p class="meta"><span id="streamDot" class="dot"></span><span id="streamText">connecting...</span></p>
      </div>
      <div class="card">
        <h3>Decoded Frame</h3>
        <img id="rawImage" src="/render/raw/latest.jpg" alt="raw frame" />
        <p class="meta"><span id="liveDot" class="dot"></span><span id="liveText">waiting for decoder...</span></p>
      </div>
      <div class="card">
        <h3>Depth Acceptance</h3>
        <img id="depthImage" src="/render/depth/latest.jpg" alt="depth frame" />
        <p class="meta"><span id="depthDot" class="dot"></span><span id="depthText">waiting for depth...</span></p>
      </div>
    </div>
    <div style="height: 12px;"></div>
    <div class="card">
      <pre id="status">loading...</pre>
    </div>
  </div>
  <script>
    const liveVideo = document.getElementById("liveVideo");
    const rawImage = document.getElementById("rawImage");
    const depthImage = document.getElementById("depthImage");
    const statusEl = document.getElementById("status");
    const liveDot = document.getElementById("liveDot");
    const liveText = document.getElementById("liveText");
    const streamDot = document.getElementById("streamDot");
    const streamText = document.getElementById("streamText");
    const depthDot = document.getElementById("depthDot");
    const depthText = document.getElementById("depthText");
    const FRAME_INTERVAL_MS = 33;
    const DEPTH_INTERVAL_MS = 66;
    let viewerPc = null;

    function refreshImage() {
      rawImage.src = "/render/raw/latest.jpg?t=" + Date.now();
    }

    function refreshDepthImage() {
      depthImage.src = "/render/depth/latest.jpg?t=" + Date.now();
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

    async function connectViewer() {
      if (viewerPc) {
        viewerPc.close();
        viewerPc = null;
      }
      const pc = new RTCPeerConnection();
      pc.addTransceiver("video", { direction: "recvonly" });
      pc.ontrack = (event) => {
        if (event.streams && event.streams[0]) {
          liveVideo.srcObject = event.streams[0];
        }
      };
      pc.onconnectionstatechange = () => {
        streamText.textContent = "viewer: " + pc.connectionState;
        if (pc.connectionState === "connected") {
          streamDot.classList.add("live");
        } else if (pc.connectionState === "failed" || pc.connectionState === "closed") {
          streamDot.classList.remove("live");
        }
      };
      const offer = await pc.createOffer();
      await pc.setLocalDescription(offer);
      await waitIceGatheringComplete(pc);
      const resp = await fetch("/api/webrtc/play", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ sdp: pc.localDescription.sdp })
      });
      if (!resp.ok) throw new Error(await resp.text());
      const answer = await resp.json();
      await pc.setRemoteDescription({ type: "answer", sdp: answer.sdp });
      viewerPc = pc;
    }

    async function refreshStatus() {
      const resp = await fetch("/api/status");
      if (!resp.ok) {
        statusEl.textContent = "status request failed: HTTP " + resp.status;
        liveText.textContent = "disconnected";
        liveDot.classList.remove("live");
        return;
      }
      const data = await resp.json();
      statusEl.textContent = JSON.stringify(data, null, 2);
      const decoder = ((data || {}).decoder || {});
      const count = (decoder.frame_count || 0);
      const fps = (decoder.fps || 0);
      if (count > 0) {
        liveDot.classList.add("live");
        liveText.textContent = "decoded: " + count + " | fps: " + fps;
      } else {
        liveDot.classList.remove("live");
        liveText.textContent = "waiting for decoder...";
      }

      const depth = ((data || {}).depth || {});
      const depthCount = (depth.frame_count || 0);
      const depthFps = (depth.dfm_fps || 0);
      const confidence = (depth.confidence || 0);
      const degraded = !!depth.degraded;
      if (depthCount > 0) {
        depthDot.classList.add("live");
        depthText.textContent = "depth: " + depthCount + " | fps: " + depthFps + " | conf: " + confidence + (degraded ? " | DEGRADED" : "");
      } else {
        depthDot.classList.remove("live");
        depthText.textContent = "waiting for depth...";
      }
    }

    setInterval(refreshImage, FRAME_INTERVAL_MS);
    setInterval(refreshDepthImage, DEPTH_INTERVAL_MS);
    setInterval(() => refreshStatus().catch((err) => {
      statusEl.textContent = "status error: " + err.message;
      liveText.textContent = "error";
      liveDot.classList.remove("live");
      depthText.textContent = "error";
      depthDot.classList.remove("live");
    }), 500);
    connectViewer().catch((err) => {
      streamText.textContent = "viewer error: " + err.message;
      streamDot.classList.remove("live");
    });
    refreshImage();
    refreshDepthImage();
    refreshStatus();
  </script>
</body>
</html>
"""
