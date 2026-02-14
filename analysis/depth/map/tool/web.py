"""HTML page for WebGL point-cloud viewer."""

from __future__ import annotations


def render_page() -> str:
    """Return point-cloud viewer page."""
    return """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>DEEPCAMERA PointCloud Tool</title>
  <style>
    :root { --bg:#0f1421; --panel:#1a2336; --ink:#e6edf7; --muted:#9fb0cc; --line:#2d3a54; --accent:#48b2ff; }
    body { margin:0; font-family:"Segoe UI","PingFang SC",sans-serif; background:radial-gradient(circle at top,#1d2940,var(--bg)); color:var(--ink); }
    .wrap { display:grid; grid-template-columns:340px 1fr; gap:12px; height:100vh; padding:12px; box-sizing:border-box; }
    .panel { background:var(--panel); border:1px solid var(--line); border-radius:14px; padding:12px; box-sizing:border-box; overflow:auto; }
    .title { margin:0 0 10px; font-size:20px; }
    label { display:block; margin:8px 0 4px; color:var(--muted); font-size:13px; }
    select,input,button { width:100%; box-sizing:border-box; border:1px solid var(--line); border-radius:10px; background:#10192c; color:var(--ink); padding:9px 10px; }
    .row { display:grid; grid-template-columns:1fr 1fr; gap:8px; }
    button { background:linear-gradient(135deg,#1580ff,#00a9ff); border:none; color:#fff; cursor:pointer; font-weight:600; }
    button:hover { filter:brightness(1.08); }
    .meta { margin-top:12px; padding:10px; border-radius:10px; background:#111a2f; border:1px solid var(--line); font-size:13px; line-height:1.45; white-space:pre-wrap; }
    .viewport { position:relative; border:1px solid var(--line); border-radius:14px; overflow:hidden; background:#0b1020; }
    #view { width:100%; height:100%; min-height:420px; display:block; }
    .badge { position:absolute; top:10px; left:10px; background:rgba(7,12,24,.75); border:1px solid #2e3a57; color:#c3d3ef; border-radius:8px; padding:6px 8px; font-size:12px; }
    @media (max-width: 900px) { .wrap { grid-template-columns:1fr; grid-template-rows:auto 1fr; } }
  </style>
</head>
<body>
  <div class="wrap">
    <section class="panel">
      <h1 class="title">PointCloud Tool</h1>
      <label>Frame</label>
      <select id="frameSelect"></select>
      <div class="row">
        <div>
          <label>Stride</label>
          <input id="strideInput" type="number" min="1" step="1" value="4" />
        </div>
        <div>
          <label>Max Points</label>
          <input id="maxInput" type="number" min="1000" step="1000" value="250000" />
        </div>
      </div>
      <div class="row" style="margin-top:10px;">
        <button id="refreshBtn" type="button">Refresh Frames</button>
        <button id="playBtn" type="button">Pause</button>
      </div>
      <div class="row" style="margin-top:8px;">
        <button id="prevBtn" type="button">Prev Frame</button>
        <button id="nextBtn" type="button">Next Frame</button>
      </div>
      <div class="row" style="margin-top:8px;">
        <div>
          <label>Playback FPS</label>
          <input id="fpsInput" type="number" min="1" max="60" step="1" value="8" />
        </div>
        <div>
          <label>Frame Index</label>
          <input id="indexInput" type="number" min="1" step="1" value="1" />
        </div>
      </div>
      <div class="meta" id="metaBlock">loading...</div>
    </section>
    <section class="viewport">
      <div class="badge" id="badge">initializing...</div>
      <canvas id="view"></canvas>
    </section>
  </div>
  <script async src="https://ga.jspm.io/npm:es-module-shims@1.10.0/dist/es-module-shims.js"></script>
  <script type="importmap">
  {
    "imports": {
      "three": "https://cdn.jsdelivr.net/npm/three@0.161.0/build/three.module.js",
      "three/addons/": "https://cdn.jsdelivr.net/npm/three@0.161.0/examples/jsm/"
    }
  }
  </script>
  <script type="module">
    import * as THREE from "three";
    import { OrbitControls } from "three/addons/controls/OrbitControls.js";

    const canvas = document.getElementById("view");
    const badge = document.getElementById("badge");
    const metaBlock = document.getElementById("metaBlock");
    const frameSelect = document.getElementById("frameSelect");
    const strideInput = document.getElementById("strideInput");
    const maxInput = document.getElementById("maxInput");
    const refreshBtn = document.getElementById("refreshBtn");
    const playBtn = document.getElementById("playBtn");
    const prevBtn = document.getElementById("prevBtn");
    const nextBtn = document.getElementById("nextBtn");
    const fpsInput = document.getElementById("fpsInput");
    const indexInput = document.getElementById("indexInput");

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x0b1020);
    const camera = new THREE.PerspectiveCamera(60, 1, 0.01, 10000000);
    camera.position.set(0, 0, 8);
    const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    const axes = new THREE.AxesHelper(2);
    scene.add(axes);
    const grid = new THREE.GridHelper(8, 16, 0x304060, 0x24324a);
    scene.add(grid);
    let pointsObject = null;
    let currentFrames = [];
    let currentIndex = 0;
    let playing = true;
    let lastTick = 0;

    function fitCamera(bounds) {
      const min = new THREE.Vector3(...bounds.min);
      const max = new THREE.Vector3(...bounds.max);
      const center = min.clone().add(max).multiplyScalar(0.5);
      const size = max.clone().sub(min);
      const radius = Math.max(size.x, size.y, size.z, 1e-3) * 0.7;
      camera.near = Math.max(radius * 0.001, 0.001);
      camera.far = Math.max(radius * 50, 1000);
      camera.updateProjectionMatrix();
      camera.position.set(center.x + radius * 1.6, center.y + radius * 1.2, center.z + radius * 1.6);
      controls.target.copy(center);
      controls.update();
      axes.position.copy(center);
      grid.position.set(center.x, center.y, center.z);
      grid.scale.setScalar(Math.max(radius, 1.0));
    }

    function decodeFloat32Base64(base64Text) {
      if (!base64Text) return new Float32Array(0);
      const binary = atob(base64Text);
      const bytes = new Uint8Array(binary.length);
      for (let i = 0; i < binary.length; i += 1) bytes[i] = binary.charCodeAt(i);
      return new Float32Array(bytes.buffer);
    }

    function setPoints(raw) {
      const values = decodeFloat32Base64(raw.points_b64);
      if (pointsObject) {
        scene.remove(pointsObject);
        pointsObject.geometry.dispose();
        pointsObject.material.dispose();
      }
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute("position", new THREE.BufferAttribute(values, 3));
      const spanX = raw.bounds.max[0] - raw.bounds.min[0];
      const spanY = raw.bounds.max[1] - raw.bounds.min[1];
      const spanZ = raw.bounds.max[2] - raw.bounds.min[2];
      const diag = Math.max(Math.hypot(spanX, spanY, spanZ), 1e-6);
      const size = Math.max(diag * 0.002, 0.01);
      const material = new THREE.PointsMaterial({ color: 0xffde59, size, sizeAttenuation: true });
      pointsObject = new THREE.Points(geometry, material);
      scene.add(pointsObject);
      fitCamera(raw.bounds);
    }

    async function fetchJson(url) {
      const resp = await fetch(url);
      if (!resp.ok) throw new Error(`HTTP ${resp.status}: ${await resp.text()}`);
      return await resp.json();
    }

    async function refreshFrames() {
      const data = await fetchJson("/api/frames");
      currentFrames = data.frames || [];
      frameSelect.innerHTML = "";
      for (const frame of currentFrames) {
        const opt = document.createElement("option");
        opt.value = frame.file_name;
        opt.textContent = `#${frame.frame_id}  ${frame.file_name}`;
        frameSelect.appendChild(opt);
      }
      currentIndex = Math.min(currentIndex, Math.max(currentFrames.length - 1, 0));
      frameSelect.selectedIndex = currentIndex;
      indexInput.value = String(currentIndex + 1);
      indexInput.max = String(Math.max(currentFrames.length, 1));
      badge.textContent = `frames: ${currentFrames.length}`;
    }

    async function loadSelected() {
      if (!currentFrames.length) {
        badge.textContent = "no frames";
        return;
      }
      const frame = currentFrames[currentIndex].file_name;
      const stride = Math.max(parseInt(strideInput.value || "1", 10), 1);
      const maxPoints = Math.max(parseInt(maxInput.value || "100000", 10), 1000);
      badge.textContent = `loading ${frame}...`;
      const url = `/api/points?frame=${encodeURIComponent(frame)}&stride=${stride}&max_points=${maxPoints}`;
      const payload = await fetchJson(url);
      setPoints(payload);
      const frameInfo = currentFrames[currentIndex];
      badge.textContent = `frame ${currentIndex + 1}/${currentFrames.length} | #${frameInfo.frame_id} | ${payload.point_count} points`;
      metaBlock.textContent = JSON.stringify(payload, null, 2);
      frameSelect.selectedIndex = currentIndex;
      indexInput.value = String(currentIndex + 1);
    }

    async function loadByIndex(index) {
      if (!currentFrames.length) return;
      const total = currentFrames.length;
      currentIndex = ((index % total) + total) % total;
      await loadSelected();
    }

    function togglePlay() {
      playing = !playing;
      playBtn.textContent = playing ? "Pause" : "Play";
    }

    function onFrameSelectChanged() {
      const idx = Math.max(frameSelect.selectedIndex, 0);
      loadByIndex(idx).catch((e) => badge.textContent = e.message);
    }

    function onIndexInputChanged() {
      const raw = parseInt(indexInput.value || "1", 10);
      const idx = Math.max(raw - 1, 0);
      loadByIndex(idx).catch((e) => badge.textContent = e.message);
    }

    function playbackTick(timeMs) {
      requestAnimationFrame(playbackTick);
      if (!playing || !currentFrames.length) return;
      const fps = Math.max(parseInt(fpsInput.value || "8", 10), 1);
      const intervalMs = 1000.0 / fps;
      if (timeMs - lastTick < intervalMs) return;
      lastTick = timeMs;
      loadByIndex(currentIndex + 1).catch((e) => badge.textContent = e.message);
    }

    function onResize() {
      const rect = canvas.getBoundingClientRect();
      camera.aspect = rect.width / Math.max(rect.height, 1);
      camera.updateProjectionMatrix();
      renderer.setSize(rect.width, rect.height, false);
    }

    function animate() {
      controls.update();
      renderer.render(scene, camera);
      requestAnimationFrame(animate);
    }

    refreshBtn.addEventListener("click", () => refreshFrames().then(() => loadSelected()).catch((e) => badge.textContent = e.message));
    playBtn.addEventListener("click", togglePlay);
    prevBtn.addEventListener("click", () => loadByIndex(currentIndex - 1).catch((e) => badge.textContent = e.message));
    nextBtn.addEventListener("click", () => loadByIndex(currentIndex + 1).catch((e) => badge.textContent = e.message));
    frameSelect.addEventListener("change", onFrameSelectChanged);
    indexInput.addEventListener("change", onIndexInputChanged);
    window.addEventListener("resize", onResize);

    await refreshFrames();
    await loadSelected();
    requestAnimationFrame(playbackTick);
    onResize();
    animate();
  </script>
</body>
</html>
"""
