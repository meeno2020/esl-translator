"""Zero-dependency local HTTP + SSE subtitle broadcast server for OBS Browser Source."""

from __future__ import annotations

import json
import queue
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from loguru import logger

OBS_OVERLAY_HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>ESL Translator — OBS Pure Subtitle Feed</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    width: 100%;
    height: 100%;
    background: transparent !important;
    overflow: hidden;
    font-family: "Microsoft YaHei UI", "PingFang SC", "Segoe UI", sans-serif;
  }
  #stage {
    position: fixed;
    left: 4%;
    right: 4%;
    bottom: 5%;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: flex-end;
    gap: 6px;
    text-align: center;
    pointer-events: none;
  }
  .line-src {
    color: #E2E8F0;
    font-size: calc(var(--base-size, 36px) * 0.68);
    font-weight: 600;
    line-height: 1.3;
    text-shadow:
      -2px -2px 0 #000,
       2px -2px 0 #000,
      -2px  2px 0 #000,
       2px  2px 0 #000,
       0px  3px 10px rgba(0,0,0,0.85);
    transition: opacity 0.18s ease;
  }
  .line-dst {
    color: #FFFFFF;
    font-size: var(--base-size, 36px);
    font-weight: 800;
    line-height: 1.32;
    letter-spacing: 0.3px;
    text-shadow:
      -2.5px -2.5px 0 #000,
       2.5px -2.5px 0 #000,
      -2.5px  2.5px 0 #000,
       2.5px  2.5px 0 #000,
       0px  4px 14px rgba(0,0,0,0.92);
    transition: opacity 0.18s ease;
  }
  .speaker-self {
    color: #60A5FA;
  }
  .hidden { display: none !important; }
</style>
</head>
<body>
  <div id="stage">
    <div id="src" class="line-src"></div>
    <div id="dst" class="line-dst"></div>
  </div>
<script>
  const srcEl = document.getElementById('src');
  const dstEl = document.getElementById('dst');
  let mode = 'bilingual';

  function applyStyle(cfg) {
    if (cfg.mode) mode = cfg.mode;
    if (cfg.font_size) {
      document.documentElement.style.setProperty('--base-size', cfg.font_size + 'px');
    }
    srcEl.classList.toggle('hidden', mode === 'target_only');
    dstEl.classList.toggle('hidden', mode === 'source_only');
  }

  function connect() {
    const es = new EventSource('/events');
    es.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data);
        if (msg.type === 'clear') {
          srcEl.textContent = '';
          dstEl.textContent = '';
          return;
        }
        if (msg.type === 'style') {
          applyStyle(msg);
          return;
        }
        if (msg.type === 'subtitle') {
          if (msg.mode) applyStyle(msg);
          srcEl.textContent = msg.source || '';
          dstEl.textContent = msg.target || msg.source || '';
          dstEl.classList.toggle('speaker-self', msg.speaker === 'self');
        }
      } catch (e) {}
    };
    es.onerror = () => {
      es.close();
      setTimeout(connect, 1500);
    };
  }
  connect();
</script>
</body>
</html>
"""


class OBSSubtitleServer:
    """Lightweight stdlib HTTP + SSE server pushing clean subtitles to OBS Browser Source."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 18080,
        display_mode: str = "bilingual",
        font_size: int = 36,
    ) -> None:
        self._host = host
        self._port = port
        self._display_mode = display_mode
        self._font_size = font_size
        self._paused = False
        self._running = False
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._clients_lock = threading.Lock()
        self._clients: list[queue.Queue[str | None]] = []

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def is_paused(self) -> bool:
        return self._paused

    @property
    def port(self) -> int:
        return self._port

    @property
    def url(self) -> str:
        return f"http://{self._host}:{self._port}/obs"

    @property
    def client_count(self) -> int:
        with self._clients_lock:
            return len(self._clients)

    def start(self, port: int | None = None) -> str:
        if self._running:
            return self.url
        if port is not None:
            self._port = port

        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                pass  # Silence noisy stdout HTTP access logs

            def do_GET(self) -> None:  # noqa: N802
                path = self.path.split("?", 1)[0]
                if path in {"/", "/obs"}:
                    body = OBS_OVERLAY_HTML.encode("utf-8")
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                if path == "/health":
                    payload = json.dumps(
                        {
                            "status": "ok",
                            "clients": parent.client_count,
                            "paused": parent.is_paused,
                            "mode": parent._display_mode,
                        }
                    ).encode("utf-8")
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return

                if path == "/events":
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "keep-alive")
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.end_headers()

                    q: queue.Queue[str | None] = queue.Queue(maxsize=32)
                    with parent._clients_lock:
                        parent._clients.append(q)
                    try:
                        # Immediately push current style configuration
                        init_msg = json.dumps(
                            {
                                "type": "style",
                                "mode": parent._display_mode,
                                "font_size": parent._font_size,
                            },
                            ensure_ascii=False,
                        )
                        self.wfile.write(f"data: {init_msg}\n\n".encode("utf-8"))
                        self.wfile.flush()

                        while parent._running:
                            try:
                                msg = q.get(timeout=5.0)
                            except queue.Empty:
                                self.wfile.write(b": keepalive\n\n")
                                self.wfile.flush()
                                continue
                            if msg is None:
                                break
                            self.wfile.write(f"data: {msg}\n\n".encode("utf-8"))
                            self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                        pass
                    finally:
                        with parent._clients_lock:
                            if q in parent._clients:
                                parent._clients.remove(q)
                    return

                self.send_error(HTTPStatus.NOT_FOUND)

        self._server = ThreadingHTTPServer((self._host, self._port), _Handler)
        self._server.daemon_threads = True
        self._port = int(self._server.server_address[1])
        self._running = True
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            name="esl-obs-http",
            daemon=True,
        )
        self._thread.start()
        logger.info("OBS Subtitle Server started at {}", self.url)
        return self.url

    def stop(self) -> None:
        if not self._running:
            return
        self._running = False
        with self._clients_lock:
            for q in self._clients:
                try:
                    q.put_nowait(None)
                except queue.Full:
                    pass
        if self._server is not None:
            try:
                self._server.shutdown()
                self._server.server_close()
            except Exception as exc:
                logger.debug("Error stopping OBS server: {}", exc)
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        logger.info("OBS Subtitle Server stopped")

    def _broadcast(self, payload: dict[str, Any]) -> None:
        if not self._running:
            return
        data = json.dumps(payload, ensure_ascii=False)
        with self._clients_lock:
            for q in list(self._clients):
                try:
                    q.put_nowait(data)
                except queue.Full:
                    try:
                        q.get_nowait()
                        q.put_nowait(data)
                    except queue.Empty:
                        pass

    def publish_subtitle(
        self,
        source_text: str,
        translated_text: str = "",
        speaker: str = "other",
        is_partial: bool = False,
    ) -> None:
        if self._paused or not self._running:
            return
        self._broadcast(
            {
                "type": "subtitle",
                "source": source_text,
                "target": translated_text,
                "speaker": speaker,
                "is_partial": is_partial,
                "mode": self._display_mode,
            }
        )

    def clear_screen(self) -> None:
        self._broadcast({"type": "clear"})

    def set_paused(self, paused: bool) -> None:
        self._paused = paused
        if paused:
            self.clear_screen()

    def update_style(self, display_mode: str | None = None, font_size: int | None = None) -> None:
        if display_mode:
            self._display_mode = display_mode
        if font_size:
            self._font_size = font_size
        self._broadcast(
            {
                "type": "style",
                "mode": self._display_mode,
                "font_size": self._font_size,
            }
        )
