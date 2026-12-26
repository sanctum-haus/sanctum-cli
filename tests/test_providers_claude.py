"""ClaudeProvider tests — anthropic SDK is patched at the boundary."""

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

import httpx
import pytest
from anthropic import NotFoundError, Timeout

from sanctum_cli import web
from sanctum_cli.commands import onboard
from sanctum_cli.config import ClaudeProvider as ClaudeProviderConfig
from sanctum_cli.config import KeychainRef
from sanctum_cli.providers import base, claude
from sanctum_cli.providers.base import ChatOpts, Message, Usage, is_key_problem, is_outage
from sanctum_cli.providers.claude import (
    INPUT_USD_PER_M,
    OUTPUT_USD_PER_M,
    ClaudeProvider,
)


def _cfg() -> ClaudeProviderConfig:
    return ClaudeProviderConfig(
        via="direct",
        endpoint="https://api.anthropic.com",
        model="claude-opus-4-7",
        keychain=KeychainRef(service="anthropic-api-key", account="sanctum"),
        timeout_s=120,
        max_retries=2,
        max_tokens=4096,
    )


def _make(client_mock: MagicMock) -> ClaudeProvider:
    client_mock.with_options.return_value = client_mock
    with patch("anthropic.Anthropic", return_value=client_mock):
        return ClaudeProvider(_cfg(), api_key="sk-test")


def test_chat_streaming_pulls_text_from_text_stream() -> None:
    client = MagicMock()
    stream_ctx = MagicMock()
    stream_ctx.__enter__ = MagicMock(return_value=stream_ctx)
    stream_ctx.__exit__ = MagicMock(return_value=False)
    stream_ctx.text_stream = iter(["alpha", " beta"])
    client.messages.stream.return_value = stream_ctx

    p = _make(client)
    chunks = list(p.chat([Message(role="user", content="hi")], ChatOpts(stream=True)))
    assert chunks == ["alpha", " beta"]
    client.messages.stream.assert_called_once()
    kwargs = client.messages.stream.call_args.kwargs
    assert kwargs["model"] == "claude-opus-4-7"
    assert kwargs["max_tokens"] == 4096
    assert kwargs["messages"] == [{"role": "user", "content": "hi"}]


def test_chat_separates_system_messages() -> None:
    client = MagicMock()
    stream_ctx = MagicMock()
    stream_ctx.__enter__ = MagicMock(return_value=stream_ctx)
    stream_ctx.__exit__ = MagicMock(return_value=False)
    stream_ctx.text_stream = iter([""])
    client.messages.stream.return_value = stream_ctx

    p = _make(client)
    list(
        p.chat(
            [
                Message(role="system", content="You are sanctum."),
                Message(role="system", content="Be terse."),
                Message(role="user", content="ok"),
            ],
            ChatOpts(stream=True),
        )
    )
    kwargs = client.messages.stream.call_args.kwargs
    assert "system" in kwargs and "sanctum" in kwargs["system"] and "terse" in kwargs["system"]
    assert kwargs["messages"] == [{"role": "user", "content": "ok"}]


def test_chat_non_streaming_collects_text_blocks() -> None:
    client = MagicMock()
    block_text = MagicMock()
    block_text.type = "text"
    block_text.text = "answer"
    block_other = MagicMock()
    block_other.type = "tool_use"
    response = MagicMock()
    response.content = [block_text, block_other]
    client.messages.create.return_value = response

    p = _make(client)
    chunks = list(p.chat([Message(role="user", content="x")], ChatOpts(stream=False)))
    assert chunks == ["answer"]
    client.messages.create.assert_called_once()


def test_health_records_latency_on_success() -> None:
    client = MagicMock()
    p = _make(client)
    snap = p.health()
    assert snap.ok is True
    client.models.retrieve.assert_called_once_with("claude-opus-4-7")  # the one that chat uses
    client.with_options.assert_called_once_with(
        timeout=Timeout(10.0, connect=5.0), max_retries=0
    )
    assert snap.latency_ms is not None
    assert snap.latency_ms >= 0


def test_health_carries_error_detail_on_failure() -> None:
    client = MagicMock()
    client.models.retrieve.side_effect = RuntimeError("auth failed")
    p = _make(client)
    snap = p.health()
    assert snap.ok is False
    assert snap.detail is not None
    assert "auth failed" in snap.detail


def test_health_is_red_when_the_model_is_gone() -> None:
    """A good key alone gave a green check, and then every question ended with a 404."""
    client = MagicMock()
    client.models.retrieve.return_value = SimpleNamespace(lifecycle="retired")
    snap = _make(client).health()
    assert (snap.ok, snap.detail) == (False, "Anthropic retired the model claude-opus-4-7")
    response = httpx.Response(404, request=httpx.Request("GET", "https://api.anthropic.com"))
    client.models.retrieve.side_effect = NotFoundError("404", response=response, body=None)
    snap = _make(client).health()
    assert (snap.ok, snap.detail) == (False, "Anthropic has no model claude-opus-4-7")


@pytest.mark.parametrize("stream", [True, False])
def test_the_reason_why_an_answer_ended_is_kept(stream: bool) -> None:
    client = MagicMock()
    end = SimpleNamespace(content=[], stop_reason="refusal")
    client.messages.stream.return_value.__enter__.return_value = SimpleNamespace(
        text_stream=iter(()), get_final_message=lambda: end
    )
    client.messages.create.return_value = end
    p = _make(client)
    assert list(p.chat([Message(role="user", content="x")], ChatOpts(stream=stream))) == []
    assert p.stop_reason == "refusal"


def test_cost_uses_published_rates() -> None:
    p = _make(MagicMock())
    expected: Any = (
        Decimal(1_000_000) * INPUT_USD_PER_M + Decimal(2_000_000) * OUTPUT_USD_PER_M
    ) / Decimal(1_000_000)
    assert p.cost(Usage(tokens_in=1_000_000, tokens_out=2_000_000)) == expected


# ─── proxy mode (a program of the user) ─────────────────────────────


def _proxy_cfg() -> ClaudeProviderConfig:
    return ClaudeProviderConfig(
        via="proxy",
        endpoint="http://127.0.0.1:2001",
        model="claude-opus-4-7",
        keychain=KeychainRef(service="anthropic-api-key", account="sanctum"),
        timeout_s=300,
        max_retries=2,
        max_tokens=4096,
    )


def _make_proxy() -> ClaudeProvider:
    return ClaudeProvider(_proxy_cfg(), api_key=None)


def test_proxy_chat_posts_openai_format() -> None:

    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        import json as _json

        captured["url"] = str(request.url)
        captured["body"] = _json.loads(request.content)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "pong"}}]},
        )

    p = _make_proxy()
    p._http.close()
    p._http = httpx.Client(base_url=p._cfg.endpoint, transport=httpx.MockTransport(handler))

    chunks = list(p.chat([Message(role="user", content="ping")], ChatOpts(stream=False)))
    assert chunks == ["pong"]
    body = captured["body"]
    assert body["model"] == "claude-opus-4-7"  # type: ignore[index]
    assert body["messages"] == [{"role": "user", "content": "ping"}]  # type: ignore[index]
    assert body["stream"] is False  # proxy does not stream  # type: ignore[index]
    assert "/v1/chat/completions" in str(captured["url"])


def test_proxy_chat_streaming_flag_ignored_yields_full_chunk() -> None:
    """Even when caller passes stream=True, proxy returns a single chunk."""

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "full reply"}}]},
        )

    p = _make_proxy()
    p._http.close()
    p._http = httpx.Client(base_url=p._cfg.endpoint, transport=httpx.MockTransport(handler))

    chunks = list(p.chat([Message(role="user", content="x")], ChatOpts(stream=True)))
    assert chunks == ["full reply"]


def test_a_proxy_can_say_that_the_answer_is_cut() -> None:
    choice = {"message": {"content": "so far"}, "finish_reason": "length"}
    transport = httpx.MockTransport(lambda _r: httpx.Response(200, json={"choices": [choice]}))
    p = _make_proxy()
    p._http.close()
    p._http = httpx.Client(base_url=p._cfg.endpoint, transport=transport)
    assert list(p.chat([Message(role="user", content="x")], ChatOpts())) == ["so far"]
    assert p.stop_reason == "max_tokens"


def test_proxy_cost_is_zero_because_nobody_here_knows_its_price() -> None:
    p = _make_proxy()
    assert p.cost(Usage(tokens_in=1_000_000, tokens_out=1_000_000)) == Decimal(0)


def test_proxy_health_pings_models_endpoint() -> None:

    def handler(request: httpx.Request) -> httpx.Response:
        # Health probe prefers a cheap GET /v1/models — no inference spent.
        assert request.method == "GET"
        assert request.url.path == "/v1/models"
        return httpx.Response(200, json={"data": [{"id": "claude-opus-4"}]})

    p = _make_proxy()
    p._http.close()
    p._http = httpx.Client(base_url=p._cfg.endpoint, transport=httpx.MockTransport(handler))

    snap = p.health()
    assert snap.ok is True
    assert snap.latency_ms is not None


def test_proxy_health_falls_back_to_chat_when_no_models_endpoint() -> None:

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(404, text="not found")
        # Older proxies (retired :2001) lack /v1/models → fall back to chat.
        assert request.url.path == "/v1/chat/completions"
        return httpx.Response(200, json={"choices": [{"message": {"content": "."}}]})

    p = _make_proxy()
    p._http.close()
    p._http = httpx.Client(base_url=p._cfg.endpoint, transport=httpx.MockTransport(handler))

    snap = p.health()
    assert snap.ok is True


def test_proxy_health_failure_carries_detail() -> None:

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="proxy down")

    p = _make_proxy()
    p._http.close()
    p._http = httpx.Client(base_url=p._cfg.endpoint, transport=httpx.MockTransport(handler))

    snap = p.health()
    assert snap.ok is False
    assert snap.detail is not None
    assert "503" in snap.detail


def test_proxy_mode_does_not_require_api_key() -> None:
    """Constructor succeeds without an API key when via=proxy."""
    cfg = _proxy_cfg()
    p = ClaudeProvider(cfg, api_key=None)
    assert p._sdk is None  # no SDK instantiated


def test_direct_mode_requires_api_key() -> None:
    """Constructor raises when via=direct and no key supplied."""
    cfg = ClaudeProviderConfig(
        via="direct",
        endpoint="https://api.anthropic.com",
        model="claude-opus-4-7",
        keychain=KeychainRef(service="anthropic-api-key", account="sanctum"),
        timeout_s=120,
        max_retries=2,
        max_tokens=4096,
    )

    with pytest.raises(ValueError, match="requires an API key"):
        ClaudeProvider(cfg, api_key=None)


def _start_claude_stub(
    responses: list[tuple[int, dict[str, object], dict[str, str]]],
    *,
    delay_s: float = 0.0,
    delay_event: threading.Event | None = None,
) -> tuple[ThreadingHTTPServer, str, list[str]]:
    """Local stand-in that replies with queued HTTP statuses and optional headers."""
    seen: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            idx = len(seen)
            seen.append(self.path)
            if delay_event is not None:
                delay_event.wait(timeout=5.0)
                return
            if delay_s > 0:
                time.sleep(delay_s)
            code, body, extra_headers = responses[min(idx, len(responses) - 1)]
            raw = json.dumps(body).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            for k, v in extra_headers.items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *_args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}", seen


_MODEL_OK: dict[str, object] = {
    "id": "claude-opus-4-7",
    "type": "model",
    "display_name": "Claude",
    "created_at": "2026-01-01T00:00:00Z",
}
_OVERLOADED: dict[str, object] = {
    "type": "error",
    "error": {"type": "overloaded_error", "message": "Overloaded"},
}


@pytest.mark.parametrize("status", [429, 503, 529])
def test_health_retries_once_after_busy_answer_ignoring_retry_after(
    status: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One busy status retries after 1s and ignores long retry-after headers."""
    sleeps: list[float] = []
    monkeypatch.setattr(claude.time, "sleep", sleeps.append)
    server, url, seen = _start_claude_stub(
        [(status, _OVERLOADED, {"Retry-After": "60"}), (200, _MODEL_OK, {})]
    )
    cfg = ClaudeProviderConfig(via="direct", endpoint=url, model="claude-opus-4-7")
    p = ClaudeProvider(cfg, api_key="sk-test-0123456789")
    try:
        t0 = time.monotonic()
        snap = p.health()
        assert snap.ok is True, snap.detail
        assert len(seen) == 2
        assert sleeps == [1.0]
        assert time.monotonic() - t0 < 2.0
    finally:
        p.close()
        server.shutdown()
        server.server_close()


def test_health_reports_claude_busy_after_two_busy_answers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two busy answers say Claude is busy without blaming the key or connection."""
    sleeps: list[float] = []
    monkeypatch.setattr(claude.time, "sleep", sleeps.append)
    server, url, seen = _start_claude_stub([(529, _OVERLOADED, {"Retry-After": "60"})])
    cfg = ClaudeProviderConfig(via="direct", endpoint=url, model="claude-opus-4-7")
    p = ClaudeProvider(cfg, api_key="sk-test-0123456789")
    try:
        snap = p.health()
        assert snap.ok is False
        assert len(seen) == 2
        assert sleeps == [1.0]
        assert snap.detail is not None
        low = snap.detail.lower()
        assert "claude" in low and "busy" in low and "529" in snap.detail
        assert "key" not in low and "connect" not in low
        assert is_key_problem(snap.detail) is False
        shown = onboard._why_not(
            "claude",
            snap.detail,
            {"via": "direct", "endpoint": "https://api.anthropic.com"},
            "sk-test-0123456789",
        )
        assert "Claude is busy at the moment" in shown
        assert "key" not in shown.lower()
        assert "no good answer" not in shown.lower()
    finally:
        p.close()
        server.shutdown()
        server.server_close()


def test_health_allows_slow_answer_and_does_not_retry_auth_or_silence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Connect limit is 5s, answer limit is 10s; auth errors and silence do not retry."""
    assert base.CONNECT_TIMEOUT_S == 5.0
    assert claude.HEALTH_TIMEOUT_S == 10.0

    # Answer slower than the connect limit succeeds inside the answer limit.
    monkeypatch.setattr(base, "CONNECT_TIMEOUT_S", 0.2)
    monkeypatch.setattr(claude, "HEALTH_TIMEOUT_S", 1.0)
    slow_srv, slow_url, slow_seen = _start_claude_stub([(200, _MODEL_OK, {})], delay_s=0.35)
    p_slow = ClaudeProvider(
        ClaudeProviderConfig(via="direct", endpoint=slow_url, model="claude-opus-4-7"),
        api_key="sk-test-0123456789",
    )
    try:
        snap = p_slow.health()
        assert snap.ok is True, snap.detail
        assert len(slow_seen) == 1
    finally:
        p_slow.close()
        slow_srv.shutdown()
        slow_srv.server_close()

    # Refused keys (401, 403) and a silent server ask once and never sleep.
    sleeps: list[float] = []
    monkeypatch.setattr(claude.time, "sleep", sleeps.append)
    auth_bodies = {
        401: {"type": "error", "error": {"type": "authentication_error", "message": "bad key"}},
        403: {"type": "error", "error": {"type": "permission_error", "message": "forbidden"}},
    }
    for code, body in auth_bodies.items():
        srv, url, seen = _start_claude_stub([(code, body, {})])
        p_auth = ClaudeProvider(
            ClaudeProviderConfig(via="direct", endpoint=url, model="claude-opus-4-7"),
            api_key="sk-test-0123456789",
        )
        try:
            snap = p_auth.health()
            assert snap.ok is False
            assert len(seen) == 1
            assert sleeps == []
            assert snap.detail is not None
            assert "busy" not in snap.detail.lower()
            if code == 401:
                assert is_key_problem(snap.detail) is True
        finally:
            p_auth.close()
            srv.shutdown()
            srv.server_close()

    monkeypatch.setattr(claude, "HEALTH_TIMEOUT_S", 0.3)
    stop = threading.Event()
    silent_srv, silent_url, silent_seen = _start_claude_stub(
        [(200, _MODEL_OK, {})], delay_event=stop
    )
    p_silent = ClaudeProvider(
        ClaudeProviderConfig(via="direct", endpoint=silent_url, model="claude-opus-4-7"),
        api_key="sk-test-0123456789",
    )
    try:
        snap = p_silent.health()
        assert snap.ok is False
        assert len(silent_seen) == 1
        assert sleeps == []
    finally:
        stop.set()
        p_silent.close()
        silent_srv.shutdown()
        silent_srv.server_close()


def test_chat_through_dead_tunnel_reports_no_connection_without_wrong_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A dead SOCKS tunnel fails on connect and never reports the 300s answer limit."""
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
    cfg = ClaudeProviderConfig(
        via="direct",
        endpoint="http://claude.example",
        model="claude-opus-4-7",
        timeout_s=300,
        max_retries=0,
    )
    p = ClaudeProvider(cfg, api_key="sk-test-0123456789")
    try:
        with pytest.raises(ConnectionError) as ei:
            list(p.chat([Message(role="user", content="hi")], ChatOpts(stream=True)))
        text = str(ei.value).lower()
        assert "could not connect" in text
        assert "300" not in text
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
