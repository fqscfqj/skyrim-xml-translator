"""Offline bridge contracts, real loopback HTTP, and headless entry-point tests."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, redirect_stdout, redirect_stderr
import http.client
import io
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

from src import translation_server as bridge


ROOT = Path(__file__).resolve().parents[1]
TEST_KEY = "offline-bridge-test-key"
CHAT_PATH = "/v1/chat/completions"


def request_payload(text="Wait here.", target="Chinese", newline="\n"):
    return {
        "model": bridge.MODEL_ID,
        "messages": [{
            "role": "user",
            "content": f"XTRANSLATOR_BRIDGE_V1 English {target}{newline}{text}",
        }],
    }


def fake_translator(text="请稍候。", status="success"):
    translator = Mock(spec=["translate_text"])
    translator.translate_text.return_value = (text, {"result_status": status})
    return translator


@contextmanager
def running_server(translator):
    server = bridge.TranslationHTTPServer(0, translator, TEST_KEY)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        if thread.is_alive():
            raise AssertionError("Bridge serving thread did not stop")


def http_request(server, method="POST", path=CHAT_PATH, payload=None,
                 body=None, headers=None):
    """Use low-level headers so duplicate/missing header tests stay on the wire."""
    if body is None:
        body = json.dumps(request_payload() if payload is None else payload,
                          ensure_ascii=False).encode("utf-8") if method == "POST" else b""
    if headers is None:
        headers = [
            ("Host", f"127.0.0.1:{server.server_port}"),
            ("Authorization", f"Bearer {TEST_KEY}"),
        ]
        if method == "POST":
            headers += [("Content-Type", "application/json"),
                        ("Content-Length", str(len(body)))]
    connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
    try:
        connection.putrequest(method, path, skip_host=True, skip_accept_encoding=True)
        for name, value in headers:
            connection.putheader(name, value)
        connection.endheaders(body)
        response = connection.getresponse()
        raw = response.read()
        return response.status, dict(response.getheaders()), json.loads(raw.decode("utf-8"))
    finally:
        connection.close()


class ParseRequestTests(unittest.TestCase):
    def assert_rejected(self, payload, status=400):
        with self.assertRaises(bridge.BridgeError) as caught:
            bridge.parse_request(payload)
        self.assertEqual(status, caught.exception.status)

    def test_schema_requires_object_model_and_single_user_text_message(self):
        invalid = [None, [], "text", 1, True, {},
                   {"model": bridge.MODEL_ID},
                   {**request_payload(), "model": None},
                   {**request_payload(), "model": "gpt-4"}]
        for messages in (None, {}, "user", [], [None], ["text"],
                         [{"role": "assistant", "content": "text"}],
                         [{"role": "system", "content": "text"}],
                         [{"role": "user"}],
                         [{"role": "user", "content": None}],
                         [{"role": "user", "content": [{"type": "text", "text": "text"}]}],
                         request_payload()["messages"] * 2):
            invalid.append({**request_payload(), "messages": messages})
        for payload in invalid:
            with self.subTest(payload=payload):
                self.assert_rejected(payload)

    def test_stream_accepts_only_literal_false_or_absence(self):
        self.assertEqual("Wait here.", bridge.parse_request(request_payload()))
        self.assertEqual("Wait here.", bridge.parse_request({**request_payload(), "stream": False}))
        for stream in (True, None, 0, 1, "false", [], {}):
            with self.subTest(stream=stream):
                self.assert_rejected({**request_payload(), "stream": stream})

    def test_prefix_is_anchored_exact_and_requires_languages_and_newline(self):
        for content in (
            "Wait here.", " XTRANSLATOR_BRIDGE_V1 English Chinese\nWait here.",
            "\ufeffXTRANSLATOR_BRIDGE_V1 English Chinese\nWait here.",
            "Intro\nXTRANSLATOR_BRIDGE_V1 English Chinese\nWait here.",
            "xtranslator_bridge_v1 English Chinese\nWait here.",
            "XTRANSLATOR_BRIDGE_V2 English Chinese\nWait here.",
            "XTRANSLATOR_BRIDGE_V1 English Chinese",
            "XTRANSLATOR_BRIDGE_V1 English Chinese\rWait here.",
            "XTRANSLATOR_BRIDGE_V1  English Chinese\nWait here.",
            "XTRANSLATOR_BRIDGE_V1 English Chinese extra\nWait here.",
            "XTRANSLATOR_BRIDGE_V1 %lang_source% %lang_dest%\nWait here.",
            "XTRANSLATOR_BRIDGE_V1 English1 Chinese\nWait here.",
        ):
            with self.subTest(content=content):
                payload = request_payload()
                payload["messages"][0]["content"] = content
                self.assert_rejected(payload)

    def test_only_simplified_chinese_targets(self):
        for target in ("Chinese", "CHINESE", "zh", "zh-CN", "zh-Hans", "cn", "zhhans"):
            with self.subTest(target=target):
                self.assertEqual("Wait here.", bridge.parse_request(request_payload(target=target)))
        for target in ("English", "French", "Japanese", "zh-TW", "zh-Hant", "zh-HK",
                       "TraditionalChinese", "en", "ChineseTraditional"):
            with self.subTest(target=target):
                self.assert_rejected(request_payload(target=target))

    def test_unicode_crlf_and_multiline_text_are_returned_verbatim(self):
        text = "  Café 龙裔 \U00020000 e\u0301<L_F>\r\n\r\nSecond line.\n"
        for newline in ("\n", "\r\n"):
            self.assertEqual(text, bridge.parse_request(request_payload(text, newline=newline)))

    def test_unicode_whitespace_only_and_surrogates_are_rejected(self):
        for text in ("", " \t\r\n", "\u3000\u00a0\u2003", "abc\ud800", "\udfff"):
            with self.subTest(text=repr(text)):
                self.assert_rejected(request_payload(text))

    def test_character_limit_counts_unicode_not_utf8_bytes(self):
        text = "\U00020000" * bridge.MAX_TEXT_CHARS
        self.assertEqual(text, bridge.parse_request(request_payload(text)))
        self.assert_rejected(request_payload(text + "龙"), status=413)


class TranslateContentTests(unittest.TestCase):
    def test_forwards_one_complete_multiline_request_with_strict_debug_contract(self):
        source = "First<L_F>line.\r\n\r\nSecond<L_F><L_F>line.\n"
        target = "第一<L_F>行。\r\n\r\n第二<L_F><L_F>行。\n"
        translator = fake_translator(target)
        self.assertEqual(target, bridge.translate_content(translator, source))
        translator.translate_text.assert_called_once_with(
            source, return_debug_info=True, context_hint={"whitespace_policy": "strict"})

    def test_nonfailed_warning_is_accepted(self):
        self.assertEqual("请稍候。", bridge.translate_content(fake_translator(status="warning"), "Wait here."))

    def test_failed_empty_and_nontext_results_are_rejected(self):
        for target, status in (("Wait here.", "failed"), ("译文", "failed"),
                               ("", "success"), (" \n\t", "success"),
                               (None, "success"), ([], "success"),
                               ("译文\ud800", "success")):
            with self.subTest(target=target, status=status):
                with self.assertRaises(bridge.BridgeError) as caught:
                    bridge.translate_content(fake_translator(target, status), "Wait here.")
                self.assertEqual(502, caught.exception.status)
                self.assertEqual("translation_failed", caught.exception.code)

    def test_line_endings_blank_lines_and_marker_alignment_cannot_change(self):
        cases = [
            ("First\nSecond", "第一第二"),
            ("First", "第一\n第二"),
            ("First\r\nSecond", "第一\n第二"),
            ("First\rSecond", "第一\n第二"),
            ("First\n\nSecond", "第一\n新增\n第二"),
            ("First\nSecond", "第一\n"),
            ("First\n\nSecond", "第一\n第二\n"),
            ("First<L_F>\nSecond", "第一\n第二<L_F>"),
            ("First<L_F><L_F>Second", "第一<L_F>第二"),
            ("First<L_F>Second", "第一第二"),
            ("First", "第一<L_F>"),
        ]
        for source, target in cases:
            with self.subTest(source=source, target=target):
                with self.assertRaises(bridge.BridgeError) as caught:
                    bridge.translate_content(fake_translator(target), source)
                self.assertEqual(502, caught.exception.status)
                self.assertEqual("line_mismatch", caught.exception.code)


class HTTPBridgeTests(unittest.TestCase):
    def setUp(self):
        self.translator = fake_translator()
        self.context = running_server(self.translator)
        self.server = self.context.__enter__()
        self.addCleanup(self.context.__exit__, None, None, None)

    def headers(self, body=b"{}"):
        return [("Host", f"127.0.0.1:{self.server.server_port}"),
                ("Authorization", f"Bearer {TEST_KEY}"),
                ("Content-Type", "application/json"), ("Content-Length", str(len(body)))]

    def assert_error(self, result, status, code=None):
        actual_status, headers, body = result
        self.assertEqual(status, actual_status)
        self.assertEqual("no-store", headers["Cache-Control"])
        self.assertTrue(headers["Content-Type"].startswith("application/json"))
        self.assertEqual({"error"}, set(body))
        self.assertEqual("bridge_error", body["error"]["type"])
        self.assertIsInstance(body["error"]["message"], str)
        if code:
            self.assertEqual(code, body["error"]["code"])
        return body

    @contextmanager
    def completed_request(self):
        """Observe worker exit only after its connection slot has been released."""
        completed = threading.Event()
        process_request = self.server.process_request_thread

        def tracked_request(*args):
            try:
                process_request(*args)
            finally:
                completed.set()

        with patch.object(self.server, "process_request_thread", side_effect=tracked_request):
            yield completed

    def send_headers(self, connection, headers):
        wire = f"POST {CHAT_PATH} HTTP/1.1\r\n"
        wire += "".join(f"{name}: {value}\r\n" for name, value in headers) + "\r\n"
        connection.sendall(wire.encode("latin-1"))

    def read_socket_error(self, connection, status, code=None):
        response = http.client.HTTPResponse(connection)
        try:
            response.begin()
            self.assert_error((response.status, dict(response.getheaders()),
                               json.loads(response.read())), status, code)
        finally:
            response.close()
        # A FIN must follow the complete JSON, while the client can still write.
        self.assertEqual(b"", connection.recv(1))

    def assert_connection_slots_released(self):
        acquired = 0
        try:
            for _ in range(8):
                self.assertTrue(self.server.connection_slots.acquire(blocking=False))
                acquired += 1
        finally:
            for _ in range(acquired):
                self.server.connection_slots.release()

    def test_rejections_allow_split_and_delayed_body_after_complete_json_and_fin(self):
        cases = [("Host", "attacker.invalid", 403, "forbidden"),
                 ("Authorization", "Bearer wrong", 401, "unauthorized"),
                 ("Content-Length", "+2", 400, "invalid_request"),
                 ("Content-Length", "9" * 5000, 413, "invalid_request")]
        for name, value, status, code in cases:
            for initial_body in (b"", b"{"):
                with self.subTest(header=name, value=value[:20], initial_body=initial_body):
                    headers = [(key, val) for key, val in self.headers() if key != name]
                    headers.append((name, value))
                    with self.completed_request() as completed, socket.create_connection(
                            ("127.0.0.1", self.server.server_port), timeout=5) as connection:
                        self.send_headers(connection, headers)
                        if initial_body:
                            connection.sendall(initial_body)
                        self.read_socket_error(connection, status, code)
                        self.assertFalse(completed.is_set(), "Worker closed before delayed body")
                        self.assertFalse(completed.wait(0.03))
                        connection.sendall(b"{}" if not initial_body else b"}")
                        connection.shutdown(socket.SHUT_WR)
                        self.assertTrue(completed.wait(1), "Worker did not finish after client FIN")
                    self.assert_connection_slots_released()
        self.translator.translate_text.assert_not_called()

    def test_idle_and_trickling_rejected_clients_release_workers_without_client_fin(self):
        for trickle in (False, True):
            with self.subTest(trickle=trickle), self.completed_request() as completed:
                with socket.create_connection(("127.0.0.1", self.server.server_port), timeout=5) as connection:
                    headers = [(key, value) for key, value in self.headers() if key != "Content-Length"]
                    headers.append(("Content-Length", "two"))
                    self.send_headers(connection, headers)
                    self.read_socket_error(connection, 400)
                    self.assertFalse(completed.is_set())
                    if trickle:
                        for _ in range(4):
                            self.assertFalse(completed.wait(0.05))
                            connection.sendall(b"x")
                    self.assertTrue(completed.wait(bridge.ERROR_DRAIN_TIMEOUT + 1),
                                    "Rejected client held a worker indefinitely")
                self.assert_connection_slots_released()
        self.translator.translate_text.assert_not_called()
        self.assertEqual(200, http_request(self.server, "GET", "/health")[0])

    def test_large_rejected_input_hits_byte_cap_without_waiting_for_timeout_or_fin(self):
        with patch.object(bridge, "ERROR_DRAIN_TIMEOUT", 3), self.completed_request() as completed:
            with socket.create_connection(("127.0.0.1", self.server.server_port), timeout=5) as connection:
                headers = [(key, value) for key, value in self.headers() if key != "Content-Length"]
                headers.append(("Content-Length", "9" * 5000))
                self.send_headers(connection, headers)
                self.read_socket_error(connection, 413)
                self.assertFalse(completed.is_set())
                # No EOF: the byte budget alone must terminate this worker. Do
                # not catch resets/retry sends or replace the JSON assertion.
                connection.sendall(b"x" * bridge.ERROR_DRAIN_MAX_BYTES)
                self.assertTrue(completed.wait(1), "Worker ignored its drain byte cap")
            self.assert_connection_slots_released()
        self.translator.translate_text.assert_not_called()

    def test_server_close_joins_rejected_worker_while_client_connection_stays_open(self):
        with socket.create_connection(("127.0.0.1", self.server.server_port), timeout=5) as connection:
            headers = [(key, value) for key, value in self.headers() if key != "Host"]
            headers.append(("Host", "attacker.invalid"))
            self.send_headers(connection, headers)
            self.read_socket_error(connection, 403, "forbidden")
            self.server.shutdown()
            with ThreadPoolExecutor(max_workers=1) as executor:
                closing = executor.submit(self.server.server_close)
                try:
                    closing.result(timeout=bridge.ERROR_DRAIN_TIMEOUT + 1)
                    self.assert_connection_slots_released()
                finally:
                    # Also unblock cleanup if the bounded-close assertion fails.
                    connection.close()
        self.translator.translate_text.assert_not_called()

    def test_binds_only_loopback_and_health_and_models_are_openai_shaped(self):
        self.assertEqual("127.0.0.1", self.server.server_address[0])
        status, _, health = http_request(self.server, "GET", "/health")
        self.assertEqual(200, status)
        self.assertEqual({"status": "ok", "model": bridge.MODEL_ID, "target_language": "zh"}, health)
        status, _, models = http_request(self.server, "GET", "/v1/models")
        self.assertEqual(200, status)
        self.assertEqual("list", models["object"])
        self.assertEqual([bridge.MODEL_ID], [model["id"] for model in models["data"]])
        self.assertEqual("model", models["data"][0]["object"])
        self.translator.translate_text.assert_not_called()

    def test_chat_completion_shape_and_utf8_full_text(self):
        source = "First<L_F>\n\nSecond line."
        target = "第一<L_F>\n\n第二行。"
        self.translator.translate_text.return_value = (target, {"result_status": "success"})
        status, headers, body = http_request(self.server, payload=request_payload(source))
        self.assertEqual(200, status)
        self.assertEqual("chat.completion", body["object"])
        self.assertTrue(body["id"].startswith("chatcmpl-"))
        self.assertIsInstance(body["created"], int)
        self.assertEqual(bridge.MODEL_ID, body["model"])
        self.assertEqual([{"index": 0, "message": {"role": "assistant", "content": target},
                           "finish_reason": "stop"}], body["choices"])
        self.assertEqual("no-store", headers["Cache-Control"])
        self.assertNotIn("Access-Control-Allow-Origin", headers)
        self.translator.translate_text.assert_called_once_with(
            source, return_debug_info=True, context_hint={"whitespace_policy": "strict"})

    def test_bearer_required_on_all_routes_and_duplicates_rejected(self):
        for method, path in (("GET", "/health"), ("GET", "/v1/models"), ("POST", CHAT_PATH)):
            for auth in ([], [("Authorization", "Bearer wrong")],
                         [("Authorization", TEST_KEY)],
                         [("Authorization", f"bearer {TEST_KEY}")],
                         [("Authorization", f"Bearer {TEST_KEY}")] * 2):
                with self.subTest(method=method, path=path, auth=auth):
                    headers = [(key, value) for key, value in self.headers() if key != "Authorization"] + auth
                    self.assert_error(http_request(self.server, method, path, body=b"{}", headers=headers),
                                      401, "unauthorized")
        self.translator.translate_text.assert_not_called()

    def test_host_validation_rejects_rebinding_missing_and_duplicate_hosts(self):
        port = self.server.server_port
        for hosts in ([], [("Host", "attacker.invalid")], [("Host", f"127.0.0.1:{port + 1}")],
                      [("Host", f"localhost.attacker.invalid:{port}")],
                      [("Host", "127.0.0.1")], [("Host", f"[::1]:{port}")],
                      [("Host", f"127.0.0.1:{port}")] * 2):
            with self.subTest(hosts=hosts):
                headers = [(key, value) for key, value in self.headers() if key != "Host"] + hosts
                self.assert_error(http_request(self.server, body=b"{}", headers=headers), 403, "forbidden")
        headers = [(key, value) for key, value in self.headers() if key != "Host"]
        headers.append(("Host", f"localhost:{port}"))
        self.assertEqual(200, http_request(self.server, "GET", "/health", body=b"", headers=headers)[0])
        self.translator.translate_text.assert_not_called()

    def test_any_origin_including_null_or_localhost_is_forbidden(self):
        for origin in ("https://attacker.invalid", "null", "", f"http://localhost:{self.server.server_port}"):
            with self.subTest(origin=origin):
                self.assert_error(http_request(self.server, body=b"{}", headers=self.headers() + [("Origin", origin)]),
                                  403, "forbidden")
        self.translator.translate_text.assert_not_called()

    def test_bad_json_invalid_utf8_and_nested_json_are_rejected(self):
        for body in (b"{", b"{} garbage", b"\xff", b"[" * 1200 + b"]" * 1200):
            with self.subTest(body=body[:30]):
                self.assert_error(http_request(self.server, body=body), 400)
        self.translator.translate_text.assert_not_called()

    def test_json_schema_is_enforced_over_http(self):
        for payload in ([], {**request_payload(), "stream": True}, request_payload(target="zh-TW"),
                        request_payload("\ud800"), request_payload(" " * 5)):
            with self.subTest(payload=repr(payload)):
                body = json.dumps(payload).encode("ascii")
                self.assert_error(http_request(self.server, body=body), 400)
        self.translator.translate_text.assert_not_called()

    def test_content_type_is_required_but_charset_parameter_is_supported(self):
        for content_type in (None, "text/plain", "application/x-www-form-urlencoded"):
            headers = [(key, value) for key, value in self.headers() if key != "Content-Type"]
            if content_type is not None:
                headers.append(("Content-Type", content_type))
            with self.subTest(content_type=content_type):
                self.assert_error(http_request(self.server, body=b"{}", headers=headers), 415)
        body = json.dumps(request_payload()).encode("utf-8")
        headers = [(key, value) for key, value in self.headers(body) if key != "Content-Type"]
        headers.append(("Content-Type", "application/json; charset=utf-8"))
        self.assertEqual(200, http_request(self.server, body=body, headers=headers)[0])

    def test_missing_duplicate_and_malformed_content_lengths_and_chunking(self):
        for lengths in ([], [("Content-Length", "2")] * 2,
                        [("Content-Length", "-1")], [("Content-Length", "+2")],
                        [("Content-Length", "2.0")], [("Content-Length", "two")],
                        [("Content-Length", "2, 2")], [("Content-Length", "²")],
                        [("Content-Length", "2"), ("Transfer-Encoding", "chunked")]):
            with self.subTest(lengths=lengths):
                headers = [(key, value) for key, value in self.headers() if key != "Content-Length"] + lengths
                self.assert_error(http_request(self.server, body=b"{}", headers=headers), 400)
        self.translator.translate_text.assert_not_called()

    def test_very_long_numeric_content_length_is_a_json_error_not_a_disconnect(self):
        headers = [(key, value) for key, value in self.headers() if key != "Content-Length"]
        headers.append(("Content-Length", "9" * 5000))
        result = http_request(self.server, body=b"", headers=headers)
        self.assertIn(result[0], (400, 413))
        self.assertEqual("bridge_error", result[2]["error"]["type"])
        self.translator.translate_text.assert_not_called()

    def test_empty_and_oversized_body_lengths_fail_before_body_read(self):
        for length in (0, bridge.MAX_BODY_BYTES + 1):
            with self.subTest(length=length):
                headers = [(key, value) for key, value in self.headers() if key != "Content-Length"]
                headers.append(("Content-Length", str(length)))
                self.assert_error(http_request(self.server, body=b"", headers=headers), 413)
        self.translator.translate_text.assert_not_called()

    def test_source_character_limit_is_also_enforced_over_http(self):
        self.assert_error(http_request(self.server, payload=request_payload("x" * (bridge.MAX_TEXT_CHARS + 1))), 413)
        self.translator.translate_text.assert_not_called()

    def test_truncated_body_returns_json_error_after_client_half_close(self):
        wire = (f"POST {CHAT_PATH} HTTP/1.1\r\nHost: 127.0.0.1:{self.server.server_port}\r\n"
                f"Authorization: Bearer {TEST_KEY}\r\nContent-Type: application/json\r\n"
                "Content-Length: 20\r\n\r\n{}").encode("ascii")
        with socket.create_connection(("127.0.0.1", self.server.server_port), timeout=5) as connection:
            connection.sendall(wire)
            connection.shutdown(socket.SHUT_WR)
            response = http.client.HTTPResponse(connection)
            try:
                response.begin()
                self.assertEqual(400, response.status)
                self.assertEqual("bridge_error", json.loads(response.read())["error"]["type"])
            finally:
                response.close()
        self.translator.translate_text.assert_not_called()

    def test_unknown_and_wrong_method_routes_are_not_translated(self):
        for method, path in (("GET", "/"), ("GET", CHAT_PATH), ("POST", "/health"),
                             ("POST", "/v1/completions"), ("POST", CHAT_PATH + "/"),
                             ("POST", CHAT_PATH + "?stream=true")):
            with self.subTest(method=method, path=path):
                self.assert_error(http_request(self.server, method, path), 404, "not_found")
        self.translator.translate_text.assert_not_called()

    def test_upstream_exception_is_sanitized_and_lock_is_released(self):
        secret = "sk-private-key-must-not-leak"
        private_source = "PRIVATE SOURCE TEXT"
        self.translator.translate_text.side_effect = RuntimeError(f"Bearer {secret}; {private_source}")
        body = self.assert_error(http_request(self.server, payload=request_payload(private_source)),
                                 502, "translation_failed")
        serialized = json.dumps(body)
        self.assertNotIn(secret, serialized)
        self.assertNotIn(private_source, serialized)
        self.assertNotIn("RuntimeError", serialized)
        self.translator.translate_text.side_effect = None
        self.assertEqual(200, http_request(self.server)[0])

    def test_quality_failure_returns_no_completion_and_releases_lock(self):
        self.translator.translate_text.return_value = ("Wait here.", {"result_status": "failed"})
        self.assert_error(http_request(self.server), 502, "translation_failed")
        self.translator.translate_text.return_value = ("请稍候。", {"result_status": "success"})
        self.assertEqual(200, http_request(self.server)[0])

    def test_concurrent_translation_is_busy_but_health_stays_responsive(self):
        entered = threading.Event()
        release = threading.Event()

        def blocking_translation(*args, **kwargs):
            entered.set()
            if not release.wait(timeout=5):
                raise RuntimeError("Test did not release blocked translator")
            return "请稍候。", {"result_status": "success"}

        self.translator.translate_text.side_effect = blocking_translation
        with ThreadPoolExecutor(max_workers=1) as executor:
            first = executor.submit(http_request, self.server)
            try:
                self.assertTrue(entered.wait(timeout=3), "First request never entered translator")
                self.assert_error(http_request(self.server), 429, "busy")
                self.assertEqual(200, http_request(self.server, "GET", "/health")[0])
                self.assertEqual(1, self.translator.translate_text.call_count)
            finally:
                release.set()
            self.assertEqual(200, first.result(timeout=5)[0])
        self.assertEqual(200, http_request(self.server)[0])
        self.assertEqual(2, self.translator.translate_text.call_count)


class HandlerFinishTests(unittest.TestCase):
    def make_handler(self):
        handler = object.__new__(bridge.TranslationRequestHandler)
        handler._drain_on_finish = True
        handler.connection = Mock(spec=["shutdown", "settimeout", "recv"])
        handler.wfile = Mock(spec=["flush"])
        handler.rfile = Mock(spec=["read"])
        handler.rfile.read.side_effect = AssertionError("Drain must not read buffered request data")
        return handler

    def test_flush_and_half_close_precede_bounded_socket_drain_and_stream_cleanup(self):
        handler = self.make_handler()
        operations = Mock()
        operations.attach_mock(handler.wfile, "output")
        operations.attach_mock(handler.connection, "socket")
        handler.connection.recv.side_effect = [b"x" * 8192, b"x" * 5]
        with patch.object(bridge, "ERROR_DRAIN_MAX_BYTES", 8197), patch.object(
                bridge.time, "monotonic", return_value=10), patch.object(
                bridge.BaseHTTPRequestHandler, "finish", autospec=True) as finish:
            operations.attach_mock(finish, "cleanup")
            handler.finish()
        self.assertEqual(["output.flush", "socket.shutdown", "socket.settimeout",
                          "socket.recv", "socket.settimeout", "socket.recv", "cleanup"],
                         [call[0] for call in operations.mock_calls])
        handler.connection.shutdown.assert_called_once_with(socket.SHUT_WR)
        self.assertEqual([(8192,), (5,)], [call.args for call in handler.connection.recv.call_args_list])
        handler.rfile.read.assert_not_called()
        finish.assert_called_once_with(handler)

    def test_continuous_input_cannot_extend_absolute_drain_deadline(self):
        handler = self.make_handler()
        handler.connection.recv.return_value = b"x"
        with patch.object(bridge, "ERROR_DRAIN_TIMEOUT", 0.5), patch.object(
                bridge.time, "monotonic", side_effect=[10, 10.1, 10.4, 10.5]), patch.object(
                bridge.BaseHTTPRequestHandler, "finish", autospec=True) as finish:
            handler.finish()
        self.assertEqual(2, handler.connection.recv.call_count)
        timeouts = [call.args[0] for call in handler.connection.settimeout.call_args_list]
        self.assertAlmostEqual(0.4, timeouts[0])
        self.assertAlmostEqual(0.1, timeouts[1])
        finish.assert_called_once_with(handler)

    def test_eof_timeout_and_disconnect_always_finish_streams(self):
        for failure in ("eof", "timeout", "disconnect"):
            with self.subTest(failure=failure):
                handler = self.make_handler()
                if failure == "eof":
                    handler.connection.recv.return_value = b""
                elif failure == "timeout":
                    handler.connection.recv.side_effect = socket.timeout()
                else:
                    handler.connection.shutdown.side_effect = OSError("Peer disconnected")
                with patch.object(bridge.BaseHTTPRequestHandler, "finish", autospec=True) as finish:
                    handler.finish()
                handler.wfile.flush.assert_called_once_with()
                finish.assert_called_once_with(handler)
                if failure == "disconnect":
                    handler.connection.recv.assert_not_called()
                else:
                    handler.connection.recv.assert_called_once()

    def test_successful_response_does_not_wait_for_a_drain(self):
        handler = self.make_handler()
        handler._drain_on_finish = False
        with patch.object(bridge.BaseHTTPRequestHandler, "finish", autospec=True) as finish:
            handler.finish()
        handler.connection.shutdown.assert_not_called()
        handler.connection.recv.assert_not_called()
        finish.assert_called_once_with(handler)


class BridgeLifecycleTests(unittest.TestCase):
    def test_key_must_be_nonempty_printable_ascii_without_whitespace(self):
        for key in ("", "含中文", "has space", "has\ttab", "has\nnewline", "nul\x00", "del\x7f", "esc\x1b"):
            with self.subTest(key=repr(key)):
                with self.assertRaises(ValueError):
                    with bridge.TranslationHTTPServer(0, None, key):
                        pass

    @contextmanager
    def mocked_runtime(self):
        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            config_path = Path(directory) / "isolated-config.json"
            config_path.write_text("{}", encoding="utf-8")
            config_cls = stack.enter_context(patch("src.config.manager.ConfigManager"))
            client_cls = stack.enter_context(patch("src.llm.client.LLMClient"))
            rag_cls = stack.enter_context(patch("src.rag.engine.RAGEngine"))
            translator_cls = stack.enter_context(patch("src.translation.translator.Translator"))
            server_cls = stack.enter_context(patch.object(bridge, "TranslationHTTPServer"))
            stack.enter_context(patch.dict(os.environ, {"XTRANSLATOR_BRIDGE_KEY": TEST_KEY}))
            stack.enter_context(redirect_stdout(io.StringIO()))
            stack.enter_context(redirect_stderr(io.StringIO()))
            config_cls.return_value._load_failed = False
            client_cls.return_value.llm_client = object()
            server = server_cls.return_value.__enter__.return_value
            server.serve_forever.side_effect = KeyboardInterrupt
            yield config_path, config_cls, client_cls, rag_cls, translator_cls, server_cls, server

    def test_main_constructs_pipeline_and_closes_server_cache_and_client(self):
        with self.mocked_runtime() as (path, config_cls, client_cls, rag_cls, translator_cls, server_cls, server):
            self.assertEqual(0, bridge.main(["--config", str(path), "--port", "18765"]))
            config_cls.assert_called_once_with(str(path.resolve()))
            client_cls.assert_called_once_with(config_cls.return_value)
            rag_cls.assert_called_once_with(config_cls.return_value, client_cls.return_value)
            translator_cls.assert_called_once_with(client_cls.return_value, rag_cls.return_value)
            self.assertIs(translator_cls.return_value, server.translator)
            server_cls.return_value.__exit__.assert_called_once()
            translator_cls.return_value.save_translation_cache.assert_called_once_with()
            client_cls.return_value.close_clients.assert_called_once_with()

    def test_serve_error_still_saves_cache_and_closes_client(self):
        with self.mocked_runtime() as (path, _, client_cls, _, translator_cls, server_cls, server):
            server.serve_forever.side_effect = RuntimeError("serve failure")
            with self.assertRaisesRegex(RuntimeError, "serve failure"):
                bridge.main(["--config", str(path)])
            server_cls.return_value.__exit__.assert_called_once()
            translator_cls.return_value.save_translation_cache.assert_called_once_with()
            client_cls.return_value.close_clients.assert_called_once_with()

    def test_cache_save_error_does_not_skip_client_cleanup(self):
        with self.mocked_runtime() as (path, _, client_cls, _, translator_cls, _, _):
            translator_cls.return_value.save_translation_cache.side_effect = OSError("cache failure")
            with self.assertRaisesRegex(OSError, "cache failure"):
                bridge.main(["--config", str(path)])
            client_cls.return_value.close_clients.assert_called_once_with()

    def test_rag_initialization_failure_closes_existing_client(self):
        with self.mocked_runtime() as (path, _, client_cls, rag_cls, translator_cls, server_cls, _):
            rag_cls.side_effect = RuntimeError("rag failure")
            with self.assertRaisesRegex(RuntimeError, "rag failure"):
                bridge.main(["--config", str(path)])
            client_cls.return_value.close_clients.assert_called_once_with()
            translator_cls.assert_not_called()
            server_cls.return_value.__exit__.assert_called_once()

    def test_unconfigured_client_and_failed_config_exit_without_serving(self):
        for failure in ("config", "client"):
            with self.subTest(failure=failure), self.mocked_runtime() as runtime:
                path, config_cls, client_cls, _, translator_cls, _, server = runtime
                if failure == "config":
                    config_cls.return_value._load_failed = True
                else:
                    client_cls.return_value.llm_client = None
                with self.assertRaises(SystemExit) as caught:
                    bridge.main(["--config", str(path)])
                self.assertEqual(2, caught.exception.code)
                server.serve_forever.assert_not_called()
                translator_cls.assert_not_called()
                if failure == "config":
                    client_cls.assert_not_called()
                else:
                    client_cls.return_value.close_clients.assert_called_once_with()

    def test_missing_config_and_invalid_ports_fail_before_runtime_construction(self):
        with self.mocked_runtime() as (path, config_cls, client_cls, _, _, server_cls, _):
            for args in (["--config", str(path.parent / "missing.json")],
                         ["--config", str(path), "--port", "0"],
                         ["--config", str(path), "--port", "65536"]):
                with self.subTest(args=args), self.assertRaises(SystemExit) as caught:
                    bridge.main(args)
                self.assertEqual(2, caught.exception.code)
            config_cls.assert_not_called()
            client_cls.assert_not_called()
            server_cls.assert_not_called()

    def test_main_serve_help_in_subprocess_never_imports_qt_gui_or_opens_config(self):
        # Fail on GUI/config access even if --help eventually prints successfully.
        script = r'''
import builtins
import os
import runpy
import sys
root = sys.argv[1]
sys.path.insert(0, root)
original_import = builtins.__import__
def guarded_import(name, *args, **kwargs):
    if name.startswith(("PyQt", "PySide", "src.gui")):
        raise AssertionError("GUI import during --serve --help: " + name)
    return original_import(name, *args, **kwargs)
builtins.__import__ = guarded_import
def audit(event, args):
    if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
        if os.path.basename(os.fsdecode(args[0])).lower() == "config.json":
            raise AssertionError("--help tried to open config.json")
sys.addaudithook(audit)
sys.argv = [os.path.join(root, "main.py"), "--serve", "--help"]
try:
    runpy.run_path(sys.argv[0], run_name="__main__")
except SystemExit as error:
    assert error.code == 0, error.code
else:
    raise AssertionError("--help did not exit")
assert not any(name.startswith(("PyQt", "PySide", "src.gui")) for name in sys.modules)
assert "src.llm.client" not in sys.modules
print("HEADLESS_HELP_OK")
'''
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run([sys.executable, "-c", script, str(ROOT)], cwd=directory,
                                    capture_output=True, text=True, timeout=20)
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)
        self.assertIn("--config", result.stdout)
        self.assertIn("--port", result.stdout)
        self.assertIn("HEADLESS_HELP_OK", result.stdout)


class RealPipelineTests(unittest.TestCase):
    def test_http_with_real_translator_rag_glossary_quality_and_cache(self):
        from src.rag.engine import RAGEngine
        from src.translation.translator import Translator

        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            glossary = base / "glossary.json"
            glossary.write_text(json.dumps({"Whiterun": "雪漫城"}, ensure_ascii=False), encoding="utf-8")

            class IsolatedConfig:
                config_path = str(base / "config.json")

                def get(self, section, key, default=None):
                    return {
                        ("paths", "glossary_file"): str(glossary),
                        ("paths", "vector_index_file"): str(base / "vector_index.npy"),
                        ("cache", "cache_persist_dir"): str(base / "cache"),
                        ("general", "log_file"): str(base / "test.log"),
                        ("general", "target_language"): "zh",
                        ("rag", "format_extra_retries"): 0,
                    }.get((section, key), default)

            llm = Mock(spec=["chat_completion", "get_embeddings"])
            llm.chat_completion.return_value = json.dumps({"translation": "欢迎来到雪漫城。"}, ensure_ascii=False)
            llm.get_embeddings.side_effect = AssertionError("Offline lexical RAG must not request embeddings")
            with patch("src.logging_helper._write_log_to_disk"):
                rag = RAGEngine(IsolatedConfig(), llm)
                translator = Translator(llm, rag)
                with running_server(translator) as server:
                    first = http_request(server, payload=request_payload("Welcome to Whiterun."))
                    self.assertEqual(200, first[0], first[2])
                    self.assertEqual("欢迎来到雪漫城。", first[2]["choices"][0]["message"]["content"])
                    self.assertEqual({"Whiterun": "雪漫城"}, translator.get_last_rag_debug_info()["matched_terms"])
                    messages = llm.chat_completion.call_args.args[0]
                    prompt = "\n".join(message["content"] for message in messages)
                    self.assertIn("Whiterun", prompt)
                    self.assertIn("雪漫城", prompt)
                    second = http_request(server, payload=request_payload("Welcome to Whiterun."))
                    self.assertEqual(200, second[0], second[2])
                    self.assertEqual(first[2]["choices"], second[2]["choices"])
                    llm.chat_completion.assert_called_once()
                    llm.get_embeddings.assert_not_called()
                translator.save_translation_cache()
                self.assertTrue(list((base / "cache").glob("*.json")))
                restarted = Translator(llm, RAGEngine(IsolatedConfig(), llm))
                self.assertEqual("欢迎来到雪漫城。", bridge.translate_content(restarted, "Welcome to Whiterun."))
                llm.chat_completion.assert_called_once()


if __name__ == "__main__":
    unittest.main()
