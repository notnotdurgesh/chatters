from __future__ import annotations

import json
import time
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from ai_chatter.config import APP_DIR, load_config


class ChatUiHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, directory: str | None = None, **kwargs):
        self.workspace = APP_DIR
        self.web_dir = self.workspace / "web"
        self.data_dir = self.workspace / "data"
        super().__init__(*args, directory=str(self.web_dir), **kwargs)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/state":
            self._serve_state()
            return
        if parsed.path == "/":
            self.path = "/index.html"
        elif parsed.path == "/obs":
            self.path = "/obs.html"
        return super().do_GET()

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/layout":
            content_length = int(self.headers.get("Content-Length", 0))
            try:
                data = json.loads(self.rfile.read(content_length).decode("utf-8"))
                layout_path = self.data_dir / "layout.json"
                layout_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"status":"ok"}')
            except Exception as e:
                self.send_response(HTTPStatus.BAD_REQUEST)
                self.end_headers()
            return
        self.send_response(HTTPStatus.NOT_FOUND)
        self.end_headers()

    def _serve_state(self) -> None:
        runtime_state = self._read_json(self.data_dir / "runtime_state.json", {})
        chat_log = self._read_jsonl(self.data_dir / "chat_log.jsonl", limit=80)
        config = load_config()
        payload = {
            "title": config.ui.title,
            "app": runtime_state.get("app", "unknown"),
            "window_title": runtime_state.get("window_title", ""),
            "mic_transcript": runtime_state.get("mic_transcript", ""),
            "system_audio_transcript": runtime_state.get("system_audio_transcript", ""),
            "transcript_source": runtime_state.get("transcript_source", ""),
            "system_audio_source": runtime_state.get("system_audio_source", ""),
            "conversation": runtime_state.get("conversation", {}),
            "pending_messages": runtime_state.get("pending_messages", 0),
            "inflight_generations": runtime_state.get("inflight_generations", 0),
            "typing_usernames": runtime_state.get("typing_usernames", []),
            "provider_error": runtime_state.get("provider_error", ""),
            "chat_log": chat_log,
            "layout": self._read_json(self.data_dir / "layout.json", {}),
            "server_time": time.time(),
        }
        body = json.dumps(payload).encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args) -> None:
        return

    @staticmethod
    def _read_json(path: Path, default: dict) -> dict:
        if not path.exists():
            return default
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return default

    @staticmethod
    def _read_jsonl(path: Path, limit: int) -> list[dict]:
        if not path.exists():
            return []
        rows: list[dict] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return rows[-limit:]


def run_server() -> int:
    config = load_config()
    server = ThreadingHTTPServer((config.ui.host, config.ui.port), ChatUiHandler)
    print(f"PulseChat UI running at http://{config.ui.host}:{config.ui.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(run_server())
