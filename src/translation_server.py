import argparse
import hmac
import json
import os
from pathlib import Path
import re
import secrets
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from uuid import uuid4


MODEL_ID = "skyrim-translator"
QUERY = "XTRANSLATOR_BRIDGE_V1 %lang_source% %lang_dest%"
MAX_BODY_BYTES = 256 * 1024
MAX_TEXT_CHARS = 32000
ERROR_DRAIN_TIMEOUT = 0.5
ERROR_DRAIN_MAX_BYTES = MAX_BODY_BYTES


class BridgeError(Exception):
    def __init__(self, status, message, code="invalid_request"):
        super().__init__(message)
        self.status = status
        self.code = code


def parse_request(payload):
    if not isinstance(payload, dict):
        raise BridgeError(400, "The request must be a JSON object.")
    if payload.get("model") != MODEL_ID:
        raise BridgeError(400, f"Set the OpenAI model to {MODEL_ID}.")
    if payload.get("stream", False) is not False:
        raise BridgeError(400, "Streaming is not supported.")
    messages = payload.get("messages")
    if not isinstance(messages, list) or len(messages) != 1:
        raise BridgeError(400, "Send exactly one user message.")
    message = messages[0]
    if not isinstance(message, dict) or message.get("role") != "user":
        raise BridgeError(400, "Send exactly one user message.")
    content = message.get("content")
    if not isinstance(content, str):
        raise BridgeError(400, "Message content must be text.")
    match = re.match(r"\AXTRANSLATOR_BRIDGE_V1 ([A-Za-z_-]+) ([A-Za-z_-]+)\r?\n", content)
    if not match:
        raise BridgeError(400, f"Set the xTranslator OpenAI query to: {QUERY}")
    if match[2].lower() not in {"chinese", "zh", "zh-cn", "zh-hans", "cn", "zhhans"}:
        raise BridgeError(400, "This translation engine only supports Simplified Chinese output.")
    text = content[match.end():]
    if not text.strip():
        raise BridgeError(400, "The source text is empty.")
    if len(text) > MAX_TEXT_CHARS:
        raise BridgeError(413, f"Source text exceeds {MAX_TEXT_CHARS} characters.")
    if any(0xD800 <= ord(char) <= 0xDFFF for char in text):
        raise BridgeError(400, "Source text contains invalid Unicode surrogates.")
    return text


def translate_content(translator, text):
    translation, debug = translator.translate_text(
        text, return_debug_info=True,
        context_hint={"whitespace_policy": "strict"},
    )
    if debug.get("result_status") == "failed" or not isinstance(translation, str) or not translation.strip():
        raise BridgeError(502, "Translation failed quality checks; no text was applied.", "translation_failed")
    try:
        translation.encode("utf-8")
    except UnicodeEncodeError:
        raise BridgeError(502, "Translation contains invalid Unicode; no text was applied.", "translation_failed") from None
    if re.findall(r"\r\n|\r|\n", translation) != re.findall(r"\r\n|\r|\n", text):
        raise BridgeError(502, "Translation changed line boundaries; no text was applied.", "line_mismatch")
    for source_line, target_line in zip(re.split(r"\r\n|\r|\n", text), re.split(r"\r\n|\r|\n", translation)):
        if (bool(source_line.strip()) != bool(target_line.strip())
                or source_line.count("<L_F>") != target_line.count("<L_F>")):
            raise BridgeError(502, "Translation changed xTranslator line markers; no text was applied.", "line_mismatch")
    return translation


class TranslationHTTPServer(ThreadingHTTPServer):
    daemon_threads = False

    def __init__(self, port, translator, api_key):
        if not api_key or len(api_key) > 256 or any(not "!" <= char <= "~" for char in api_key):
            raise ValueError("The bridge key must be 1-256 printable ASCII characters without spaces.")
        self.translator = translator
        self.api_key = api_key
        self.translation_lock = threading.Lock()
        self.connection_slots = threading.BoundedSemaphore(8)
        super().__init__(("127.0.0.1", port), TranslationRequestHandler)

    def process_request(self, request, client_address):
        if not self.connection_slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except Exception:
            self.connection_slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.connection_slots.release()


class TranslationRequestHandler(BaseHTTPRequestHandler):
    server_version = "SkyrimTranslationBridge/1"
    sys_version = ""
    timeout = 15

    def log_message(self, format, *args):
        pass

    def finish(self):
        try:
            if getattr(self, "_drain_on_finish", False):
                # Half-close after flushing to keep unread bodies from resetting TCP on Windows.
                self.wfile.flush()
                self.connection.shutdown(socket.SHUT_WR)
                deadline = time.monotonic() + ERROR_DRAIN_TIMEOUT
                remaining = ERROR_DRAIN_MAX_BYTES
                while remaining > 0:
                    timeout = deadline - time.monotonic()
                    if timeout <= 0:
                        break
                    self.connection.settimeout(timeout)
                    # Reader read-ahead has already left the kernel; drain only the socket.
                    data = self.connection.recv(min(8192, remaining))
                    if not data:
                        break
                    remaining -= len(data)
        except OSError:
            pass
        finally:
            super().finish()

    def _json(self, status, body):
        raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.close_connection = True
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)
            self._drain_on_finish = status >= 400
        except OSError:
            pass

    def _error(self, error):
        self._json(error.status, {"error": {
            "message": str(error), "type": "bridge_error", "code": error.code,
        }})

    def _authorize(self):
        port = self.server.server_port
        hosts = self.headers.get_all("Host", [])
        if len(hosts) != 1 or hosts[0].lower() not in {f"127.0.0.1:{port}", f"localhost:{port}"}:
            raise BridgeError(403, "Only direct loopback requests are allowed.", "forbidden")
        if self.headers.get("Origin") is not None:
            raise BridgeError(403, "Browser-origin requests are not allowed.", "forbidden")
        auth = self.headers.get_all("Authorization", [])
        expected = f"Bearer {self.server.api_key}".encode("ascii")
        if len(auth) != 1 or not hmac.compare_digest(auth[0].encode("utf-8"), expected):
            raise BridgeError(401, "Invalid local bridge API key.", "unauthorized")

    def do_GET(self):
        try:
            self._authorize()
            if self.path == "/health":
                self._json(200, {"status": "ok", "model": MODEL_ID, "target_language": "zh"})
            elif self.path == "/v1/models":
                self._json(200, {"object": "list", "data": [{
                    "id": MODEL_ID, "object": "model", "created": 0, "owned_by": "local",
                }]})
            else:
                raise BridgeError(404, "Unknown endpoint.", "not_found")
        except BridgeError as error:
            self._error(error)

    def do_POST(self):
        try:
            self._authorize()
            if self.path != "/v1/chat/completions":
                raise BridgeError(404, "Unknown endpoint.", "not_found")
            if self.headers.get_content_type() != "application/json":
                raise BridgeError(415, "Content-Type must be application/json.")
            lengths = self.headers.get_all("Content-Length", [])
            if self.headers.get("Transfer-Encoding") is not None or len(lengths) != 1 or not lengths[0].isascii() or not lengths[0].isdigit():
                raise BridgeError(400, "Send one Content-Length; chunked requests are not supported.")
            if len(lengths[0]) > 9:
                raise BridgeError(413, "Request body is too large.")
            length = int(lengths[0])
            if not 0 < length <= MAX_BODY_BYTES:
                raise BridgeError(413, "Request body is empty or too large.")
            raw = self.rfile.read(length)
            if len(raw) != length:
                raise BridgeError(400, "Incomplete request body.")
            try:
                payload = json.loads(raw.decode("utf-8"))
            except (ValueError, RecursionError):
                raise BridgeError(400, "Request body is not valid UTF-8 JSON.") from None
            text = parse_request(payload)
            if not self.server.translation_lock.acquire(blocking=False):
                raise BridgeError(429, "A translation is already running; retry after it finishes.", "busy")
            try:
                content = translate_content(self.server.translator, text)
            except BridgeError:
                raise
            except Exception:
                # Provider exceptions can contain API keys and source text.
                raise BridgeError(502, "Translation failed; check the application log. No text was applied.", "translation_failed") from None
            finally:
                self.server.translation_lock.release()
            self._json(200, {
                "id": f"chatcmpl-{uuid4().hex}", "object": "chat.completion",
                "created": int(time.time()), "model": MODEL_ID,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                             "finish_reason": "stop"}],
            })
        except BridgeError as error:
            self._error(error)
        except OSError:
            self.close_connection = True


def main(argv=None):
    if os.name == "nt" and sys.stdout is None:
        import ctypes

        if not ctypes.windll.kernel32.AllocConsole():
            raise RuntimeError("Could not open the bridge console.")
        sys.stdout = open("CONOUT$", "w", encoding="utf-8", buffering=1)
        sys.stderr = open("CONOUT$", "w", encoding="utf-8", buffering=1)
        sys.stdin = open("CONIN$", "r", encoding="utf-8")

    parser = argparse.ArgumentParser(
        description="Local xTranslator bridge (Simplified Chinese output).",
        epilog="Set XTRANSLATOR_BRIDGE_KEY to reuse a local key; otherwise a new key is printed at startup.",
    )
    base_dir = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent.parent
    parser.add_argument("--config", default=str(base_dir / "config.json"), help="Existing application config file")
    parser.add_argument("--port", type=int, default=8765, help="Loopback port (default: 8765)")
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    config_path = Path(os.path.expandvars(os.path.expanduser(args.config))).resolve()
    if not config_path.is_file():
        parser.error("Configuration file not found; configure the desktop application first.")
    api_key = os.environ.get("XTRANSLATOR_BRIDGE_KEY") or secrets.token_urlsafe(24)

    from src.config.manager import ConfigManager
    from src.llm.client import LLMClient
    from src.rag.engine import RAGEngine
    from src.translation.translator import Translator

    client = None
    translator = None
    try:
        with TranslationHTTPServer(args.port, None, api_key) as server:
            config = ConfigManager(str(config_path))
            if config._load_failed:
                parser.error("Could not load configuration; check the application log.")
            client = LLMClient(config)
            if client.llm_client is None:
                parser.error("Translation LLM is not configured; configure it in the desktop application first.")
            translator = Translator(client, RAGEngine(config, client))
            server.translator = translator
            print(f"URL: http://127.0.0.1:{args.port}/v1/chat/completions", flush=True)
            print(f"API key: {api_key}", flush=True)
            print(f"Model: {MODEL_ID}\nQuery: {QUERY}", flush=True)
            print("Target: Simplified Chinese. Keep this process running; Ctrl+C stops it.", flush=True)
            print("Configuration and glossary changes require a restart.", flush=True)
            print("xTranslator has a 45-second request timeout. Start with one entry and a fast model.", flush=True)
            print("A timed-out request may still finish and populate the translation cache; avoid overlapping retries.", flush=True)
            try:
                server.serve_forever(poll_interval=0.2)
            except KeyboardInterrupt:
                print("Stopping; waiting for active translation to finish...", flush=True)
    finally:
        try:
            if translator is not None:
                translator.save_translation_cache()
        finally:
            if client is not None:
                client.close_clients()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
