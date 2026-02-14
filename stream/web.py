"""Static web pages."""

from stream.web_client_script import render_client_script


def render_index_page(vio_ws_port: int) -> str:
    """Return phone publisher page."""
    script = render_client_script(vio_ws_port)
    return """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>DEEPCAMERA</title>
  <style>
    body { font-family: sans-serif; max-width: 760px; margin: 24px auto; padding: 0 12px; }
    video { width: 100%; border: 1px solid #ddd; border-radius: 10px; background: #111; }
    button, input { padding: 10px 14px; margin-top: 12px; }
    #status { margin-top: 12px; color: #222; white-space: pre-line; }
  </style>
</head>
<body>
  <h1>DEEPCAMERA</h1>
  <p>Allow camera access, then publish WebRTC stream to local server.</p>
  <video id="video" autoplay muted playsinline></video>
  <div>
    <button id="consentBtn">Agree and Publish</button>
    <button id="switchBtn" disabled>Switch Camera: Rear</button>
  </div>
  <div id="status">Idle</div>
""" + script + """
</body>
</html>
"""
