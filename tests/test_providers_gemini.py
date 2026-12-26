"""GeminiProvider tests — google-genai client is patched at the boundary."""

from __future__ import annotations

import contextlib
import json
import socket
import threading
import time
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from google.genai import types as genai_types

from sanctum_cli import web
from sanctum_cli.config import GeminiProvider as GeminiProviderConfig
from sanctum_cli.config import KeychainRef
from sanctum_cli.providers import base, gemini
from sanctum_cli.providers.base import ChatOpts, Message, Usage, is_outage
from sanctum_cli.providers.gemini import (
    DIRECT_MODELS,
    INPUT_USD_PER_M,
    OUTPUT_USD_PER_M,
    GeminiProvider,
)


def _cfg() -> GeminiProviderConfig:
    return GeminiProviderConfig(
        endpoint="https://generativelanguage.googleapis.com",
        model="gemini-2.5-pro",
        keychain=KeychainRef(service="google-ai-api-key", account="sanctum"),
        timeout_s=120,
        max_retries=2,
    )


def _make(client_mock: MagicMock) -> GeminiProvider:
    with patch("google.genai.Client", return_value=client_mock):
        return GeminiProvider(_cfg(), api_key="key-test")


def test_a_new_setup_asks_for_a_model_that_google_still_has() -> None:
    """Google shut down gemini-2.5-pro on December 1, 2026. Older settings still name it."""
    assert GeminiProviderConfig().model == DIRECT_MODELS[0]
    assert DIRECT_MODELS.index("gemini-2.5-pro") > 0


def test_chat_streaming_yields_text_from_chunks() -> None:
    client = MagicMock()
    chunk_a = MagicMock(text="alpha")
    chunk_b = MagicMock(text=" beta")
    chunk_empty = MagicMock(text=None)
    client.models.generate_content_stream.return_value = iter([chunk_a, chunk_empty, chunk_b])

    p = _make(client)
    chunks = list(p.chat([Message(role="user", content="x")], ChatOpts(stream=True)))
    assert chunks == ["alpha", " beta"]
    kwargs = client.models.generate_content_stream.call_args.kwargs
    assert kwargs["model"] == "gemini-2.5-pro"
    assert kwargs["contents"] == [{"role": "user", "parts": [{"text": "x"}]}]


def test_chat_assistant_role_translated_to_model() -> None:
    client = MagicMock()
    client.models.generate_content_stream.return_value = iter([MagicMock(text="")])
    p = _make(client)
    list(
        p.chat(
            [
                Message(role="user", content="hi"),
                Message(role="assistant", content="hello"),
                Message(role="user", content="continue"),
            ],
            ChatOpts(stream=True),
        )
    )
    contents = client.models.generate_content_stream.call_args.kwargs["contents"]
    assert [c["role"] for c in contents] == ["user", "model", "user"]


def test_chat_non_streaming_returns_response_text() -> None:
    client = MagicMock()
    client.models.generate_content.return_value = MagicMock(text="answer")
    p = _make(client)
    chunks = list(p.chat([Message(role="user", content="x")], ChatOpts(stream=False)))
    assert chunks == ["answer"]


def test_chat_system_message_lifted_to_system_instruction() -> None:
    client = MagicMock()
    client.models.generate_content_stream.return_value = iter([MagicMock(text="")])
    p = _make(client)
    list(
        p.chat(
            [Message(role="system", content="Be terse."), Message(role="user", content="hi")],
            ChatOpts(stream=True),
        )
    )
    config_arg = client.models.generate_content_stream.call_args.kwargs["config"]
    assert config_arg is not None
    assert config_arg["system_instruction"] == "Be terse."


def test_chat_passes_max_tokens_and_temperature() -> None:
    client = MagicMock()
    client.models.generate_content_stream.return_value = iter([MagicMock(text="")])
    p = _make(client)
    list(
        p.chat(
            [Message(role="user", content="x")],
            ChatOpts(stream=True, max_tokens=256, temperature=0.5),
        )
    )
    config_arg = client.models.generate_content_stream.call_args.kwargs["config"]
    assert config_arg["max_output_tokens"] == 256
    assert config_arg["temperature"] == 0.5


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize(
    ("ends", "reason"),
    [
        ("STOP", None),
        ("MAX_TOKENS", "max_tokens"),
        ("SAFETY", "refusal"),
        ("PROHIBITED_CONTENT", "refusal"),
    ],
)
def test_it_knows_why_an_answer_ended(stream: bool, ends: str, reason: str | None) -> None:
    """A cut answer looked like a whole one."""
    end = SimpleNamespace(finish_reason=genai_types.FinishReason(ends))
    first = SimpleNamespace(text="so far", candidates=[SimpleNamespace(finish_reason=None)])
    last = SimpleNamespace(text=None if stream else "so far", candidates=[end])
    client = MagicMock()
    client.models.generate_content_stream.return_value = iter([first, last])
    client.models.generate_content.return_value = last
    p = _make(client)
    assert list(p.chat([Message(role="user", content="x")], ChatOpts(stream=stream))) == ["so far"]
    assert p.stop_reason == reason


def test_a_question_that_google_blocks_is_no_empty_answer() -> None:
    feedback = SimpleNamespace(block_reason=genai_types.BlockedReason.SAFETY)
    client = MagicMock()
    client.models.generate_content_stream.return_value = iter(
        [SimpleNamespace(text=None, candidates=None, prompt_feedback=feedback)]
    )
    p = _make(client)
    assert list(p.chat([Message(role="user", content="x")], ChatOpts(stream=True))) == []
    assert p.stop_reason == "refusal"


@pytest.mark.parametrize(
    ("model", "asked"),
    [
        ("gemini-3.8-flash", "gemini-3.8-flash"),
        ("gemini-2.5-pro", "gemini-3.8-flash"),  # Google answers the old name with the new model
        ("a-model-of-the-user", "a-model-of-the-user"),
    ],
)
def test_health_asks_for_the_model_of_the_chat(model: str, asked: str) -> None:
    """Google can accept a key, and still not have the model for it."""
    client = MagicMock()
    p = _make(client)
    p._cfg = GeminiProviderConfig(model=model)
    snap = p.health()
    assert snap.ok is True
    assert snap.latency_ms is not None
    limit = {"http_options": {"timeout": 10000}}
    client.models.get.assert_called_once_with(model=asked, config=limit)


def test_health_failure_carries_detail() -> None:
    client = MagicMock()
    client.models.get.side_effect = RuntimeError("blocked")
    p = _make(client)
    snap = p.health()
    assert snap.ok is False
    assert snap.detail is not None
    assert "blocked" in snap.detail


def test_cost_uses_published_rates() -> None:
    p = _make(MagicMock())
    expected = (
        Decimal(1_000_000) * INPUT_USD_PER_M + Decimal(1_000_000) * OUTPUT_USD_PER_M
    ) / Decimal(1_000_000)
    assert p.cost(Usage(tokens_in=1_000_000, tokens_out=1_000_000)) == expected


def test_direct_mode_requires_api_key() -> None:
    import pytest

    with pytest.raises(ValueError, match="requires an API key"):
        GeminiProvider(_cfg(), api_key=None)


# ─── proxy mode (a program of the user) ─────────────────────────────


def _proxy_cfg(**overrides: object) -> GeminiProviderConfig:
    base: dict[str, object] = {
        "via": "proxy",
        "proxy_url": "http://127.0.0.1:6543",
        "timeout_s": 120,
        "max_retries": 2,
    }
    base.update(overrides)
    return GeminiProviderConfig.model_validate(base)


def _make_proxy(handler: object, **cfg_overrides: object) -> GeminiProvider:
    import httpx

    cfg = _proxy_cfg(**cfg_overrides)
    p = GeminiProvider(cfg, api_key=None)
    assert p._http is not None
    base_url = str(p._http.base_url)
    p._http.close()
    p._http = httpx.Client(base_url=base_url, transport=httpx.MockTransport(handler))  # type: ignore[arg-type]
    return p


def test_proxy_mode_does_not_require_api_key() -> None:
    p = GeminiProvider(_proxy_cfg(), api_key=None)
    try:
        assert p._client is None
        assert p._http is not None
    finally:
        p.close()


def test_a_proxy_streams_rare_line_ends_and_the_reason() -> None:
    """httpx also ends a line at U+2028, and a model can write it. That piece was lost."""
    import httpx

    def piece(text: str, ends: str | None) -> str:
        choice = {"delta": {"content": text}, "finish_reason": ends}
        return f"data: {json.dumps({'choices': [choice]}, ensure_ascii=False)}\n\n"

    sse = piece("1\u20282", None) + piece(" 3", "length") + "data: [DONE]\n\n"
    p = _make_proxy(lambda _r: httpx.Response(200, content=sse.encode()))
    assert list(p.chat([Message(role="user", content="x")], ChatOpts(stream=True))) == [
        "1\u20282",
        " 3",
    ]
    assert p.stop_reason == "max_tokens"


def test_make_provider_gemini_proxy_skips_keychain() -> None:
    from sanctum_cli.config import Providers
    from sanctum_cli.providers.registry import make_provider

    cfg = Providers(gemini=_proxy_cfg())
    with patch(
        "sanctum_cli.providers.registry.keychain.read",
        side_effect=AssertionError("keychain must not be read when via=proxy"),
    ):
        p = make_provider("gemini", cfg)
    try:
        assert isinstance(p, GeminiProvider)
    finally:
        p.close()


def test_make_provider_gemini_direct_reads_keychain() -> None:
    from sanctum_cli.config import Providers
    from sanctum_cli.providers.registry import make_provider

    cfg = Providers()
    with (
        patch("sanctum_cli.providers.registry.keychain.read", return_value="gm-key") as kc,
        patch("google.genai.Client", return_value=MagicMock()),
    ):
        p = make_provider("gemini", cfg)
    kc.assert_called_once_with(account="sanctum", service="google-ai-api-key")
    p.close()


def test_proxy_health_ok_checks_status_and_authenticated() -> None:
    import httpx

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert request.url.path == "/health"
        return httpx.Response(
            200,
            json={
                "status": "ok",
                "authenticated": True,
                "best_model": "Gemini 4 Carbon (Medium)",
            },
        )

    p = _make_proxy(handler)
    try:
        snap = p.health()
        assert snap.ok is True
        assert snap.latency_ms is not None and snap.latency_ms >= 0
        assert snap.detail is None
    finally:
        p.close()


def test_proxy_health_fails_when_not_authenticated() -> None:
    import httpx

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"status": "ok", "authenticated": False})

    p = _make_proxy(handler)
    try:
        snap = p.health()
        assert snap.ok is False
        assert snap.detail is not None
        assert "authenticated=False" in snap.detail
    finally:
        p.close()


def test_proxy_health_fails_when_status_not_ok() -> None:
    import httpx

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"status": "degraded", "authenticated": True})

    p = _make_proxy(handler)
    try:
        snap = p.health()
        assert snap.ok is False
        assert snap.detail is not None
        assert "status=degraded" in snap.detail
    finally:
        p.close()


def test_proxy_health_fails_on_http_503_with_error_detail() -> None:
    import httpx

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            503,
            json={
                "status": "auth_required",
                "authenticated": False,
                "error": "agy reports signed out",
            },
        )

    p = _make_proxy(handler)
    try:
        snap = p.health()
        assert snap.ok is False
        assert snap.detail is not None
        assert "503" in snap.detail
        assert "signed out" in snap.detail
    finally:
        p.close()


def test_proxy_health_transport_error_captured() -> None:
    import httpx

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    p = _make_proxy(handler)
    try:
        snap = p.health()
        assert snap.ok is False
        assert snap.latency_ms is None
        assert snap.detail is not None
        assert "connection refused" in snap.detail
    finally:
        p.close()


def test_proxy_cost_is_zero() -> None:
    p = GeminiProvider(_proxy_cfg(), api_key=None)
    try:
        assert p.cost(Usage(tokens_in=1_000_000, tokens_out=2_000_000)) == Decimal("0")
    finally:
        p.close()


def test_proxy_chat_non_streaming_maps_default_model_and_posts_openai() -> None:
    import json as _json

    import httpx

    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["body"] = _json.loads(request.content)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "pong"}}]},
        )

    p = _make_proxy(handler)
    try:
        chunks = list(
            p.chat(
                [
                    Message(role="system", content="Be terse."),
                    Message(role="user", content="ping"),
                ],
                ChatOpts(stream=False, max_tokens=64, temperature=0.2),
            )
        )
        assert chunks == ["pong"]
        assert str(captured["url"]) == "http://127.0.0.1:6543/v1/chat/completions"
        body = captured["body"]
        assert body["model"] == "gemini-best-pro"  # type: ignore[index]
        assert body["stream"] is False  # type: ignore[index]
        assert body["max_tokens"] == 64  # type: ignore[index]
        assert body["temperature"] == 0.2  # type: ignore[index]
        assert body["messages"] == [  # type: ignore[index]
            {"role": "system", "content": "Be terse."},
            {"role": "user", "content": "ping"},
        ]
    finally:
        p.close()


def test_proxy_chat_preserves_custom_model_and_endpoint_override() -> None:
    import json as _json

    import httpx

    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["body"] = _json.loads(request.content)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "ok"}}]},
        )

    p = _make_proxy(
        handler,
        endpoint="http://127.0.0.1:16543",
        model="Gemini 4 Carbon (High)",
    )
    try:
        chunks = list(p.chat([Message(role="user", content="hi")], ChatOpts(stream=False)))
        assert chunks == ["ok"]
        assert str(captured["url"]) == "http://127.0.0.1:16543/v1/chat/completions"
        assert captured["body"]["model"] == "Gemini 4 Carbon (High)"  # type: ignore[index]
    finally:
        p.close()


def test_proxy_chat_streaming_sse_yields_chunks() -> None:
    import httpx

    sse_payload = (
        'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n'
        'data: {"choices":[{"delta":{"content":"alpha"}}]}\n\n'
        'data: {"choices":[{"delta":{"content":" beta"}}]}\n\n'
        "data: [DONE]\n\n"
    )

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=sse_payload,
        )

    p = _make_proxy(handler)
    try:
        chunks = list(p.chat([Message(role="user", content="x")], ChatOpts(stream=True)))
        assert chunks == ["alpha", " beta"]
    finally:
        p.close()


def test_proxy_chat_streaming_handles_non_sse_json_response() -> None:
    """A proxy can return a single JSON completion even when stream=True."""
    import httpx

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "full reply"}}]},
        )

    p = _make_proxy(handler)
    try:
        chunks = list(p.chat([Message(role="user", content="x")], ChatOpts(stream=True)))
        assert chunks == ["full reply"]
    finally:
        p.close()


def test_proxy_chat_multimodal_attachments_encoded_as_image_url() -> None:
    import base64
    import json as _json
    from pathlib import Path

    import httpx

    from sanctum_cli.providers.base import Attachment

    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = _json.loads(request.content)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "seen"}}]},
        )

    p = _make_proxy(handler)
    try:
        raw_png = b"\x89PNG-fake"
        att = Attachment(kind="image", path=Path("x.png"), mime_type="image/png", data=raw_png)
        chunks = list(
            p.chat(
                [Message(role="user", content="describe", attachments=(att,))],
                ChatOpts(stream=False),
            )
        )
        assert chunks == ["seen"]
        msgs = captured["body"]["messages"]  # type: ignore[index]
        expected_uri = f"data:image/png;base64,{base64.b64encode(raw_png).decode('ascii')}"
        assert msgs == [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "describe"},
                    {"type": "image_url", "image_url": {"url": expected_uri}},
                ],
            }
        ]
    finally:
        p.close()


def _start_gemini_stub(
    *,
    seen_timeouts: list[str | None],
    delay_event: threading.Event | None = None,
) -> tuple[ThreadingHTTPServer, str]:
    """Local stand-in that refuses X-Server-Timeout below 10 seconds as Google does."""

    class Handler(BaseHTTPRequestHandler):
        def _respond(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            if length:
                self.rfile.read(length)
            raw_timeout = self.headers.get("X-Server-Timeout")
            seen_timeouts.append(raw_timeout)
            if delay_event is not None:
                delay_event.wait(timeout=5.0)
                return
            if raw_timeout is not None and int(raw_timeout) < 10:
                code = 400
                body: dict[str, object] = {
                    "error": {
                        "code": 400,
                        "message": (
                            f"Manually set deadline {raw_timeout}s is too short. "
                            "Minimum allowed deadline is 10s."
                        ),
                        "status": "INVALID_ARGUMENT",
                    }
                }
            elif self.command == "POST":
                code = 200
                body = {
                    "candidates": [
                        {
                            "content": {"role": "model", "parts": [{"text": "ok"}]},
                            "finishReason": "STOP",
                        }
                    ]
                }
            else:
                code = 200
                body = {"name": "models/gemini-3.8-flash", "displayName": "Gemini"}
            raw = json.dumps(body).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            self._respond()

        def do_POST(self) -> None:
            self._respond()

        def log_message(self, *_args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


def test_health_sends_server_timeout_at_least_10_seconds() -> None:
    """Google refuses X-Server-Timeout below 10s with HTTP 400."""
    seen: list[str | None] = []
    server, url = _start_gemini_stub(seen_timeouts=seen)
    cfg = GeminiProviderConfig(via="direct", endpoint=url, timeout_s=120)
    p = GeminiProvider(cfg, api_key="a-key-of-nobody-0123456789")
    try:
        snap = p.health()
        assert snap.ok is True, snap.detail
        assert seen and all(t is not None and int(t) >= 10 for t in seen)
    finally:
        p.close()
        server.shutdown()
        server.server_close()


def test_chat_never_sends_server_timeout_below_10_seconds() -> None:
    """A short timeout_s in settings still sends at least 10s in X-Server-Timeout."""
    seen: list[str | None] = []
    server, url = _start_gemini_stub(seen_timeouts=seen)
    cfg = GeminiProviderConfig(via="direct", endpoint=url, timeout_s=5)
    p = GeminiProvider(cfg, api_key="a-key-of-nobody-0123456789")
    try:
        chunks = list(p.chat([Message(role="user", content="hi")], ChatOpts(stream=False)))
        assert chunks == ["ok"]
        assert seen and all(t is not None and int(t) >= 10 for t in seen)
    finally:
        p.close()
        server.shutdown()
        server.server_close()


def test_health_ends_at_health_timeout_on_silent_server(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Health stays bounded at 10s instead of waiting for the full chat timeout."""
    assert gemini.HEALTH_TIMEOUT_S == 10.0
    monkeypatch.setattr(gemini, "HEALTH_TIMEOUT_S", 0.3)
    monkeypatch.setattr(base, "CONNECT_TIMEOUT_S", 0.3)
    stop = threading.Event()
    seen: list[str | None] = []
    server, url = _start_gemini_stub(seen_timeouts=seen, delay_event=stop)
    cfg = GeminiProviderConfig(via="direct", endpoint=url, timeout_s=120)
    p = GeminiProvider(cfg, api_key="a-key-of-nobody-0123456789")
    try:
        t0 = time.monotonic()
        snap = p.health()
        elapsed = time.monotonic() - t0
        assert snap.ok is False
        assert elapsed < 2.0
    finally:
        stop.set()
        p.close()
        server.shutdown()
        server.server_close()


def test_chat_through_dead_tunnel_reports_no_connection_without_wrong_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A dead SOCKS tunnel fails on connect and never blames the 120s answer limit."""
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(5)
    port = int(listener.getsockname()[1])
    accepted: list[socket.socket] = []

    def accept_loop() -> None:
        while True:
            try:
                conn, _ = listener.accept()
            except OSError:
                break
            accepted.append(conn)

    thread = threading.Thread(target=accept_loop, daemon=True)
    thread.start()
    opened: list[Any] = []
    real_init = web._Line.__init__

    def track_line(self: Any, stream: Any, limit: float | None, answers: int) -> None:
        opened.append(stream)
        real_init(self, stream, limit, answers)

    monkeypatch.setattr(web._Line, "__init__", track_line)
    monkeypatch.setenv("ALL_PROXY", f"socks5h://127.0.0.1:{port}")
    monkeypatch.setattr(base, "CONNECT_TIMEOUT_S", 0.2)
    cfg = GeminiProviderConfig(via="direct", endpoint="http://gemini.example", timeout_s=120)
    p = GeminiProvider(cfg, api_key="a-key-of-nobody-0123456789")
    try:
        with pytest.raises(ConnectionError) as ei:
            list(p.chat([Message(role="user", content="hi")], ChatOpts(stream=False)))
        text = str(ei.value).lower()
        assert "could not connect" in text
        assert "120" not in text
        assert "timed out after" not in text
        assert is_outage(ei.value) is True
    finally:
        p.close()
        for stream in opened:
            with contextlib.suppress(Exception):
                stream.close()
        listener.close()
        thread.join(timeout=1.0)
        for conn in accepted:
            conn.close()
