"""A SOCKS proxy in the shell, as `ssh -D` gives one. Without its small package, no model answered."""

from __future__ import annotations

import socketserver
import threading
from typing import TYPE_CHECKING

import httpx
import pytest

from sanctum_cli import config
from sanctum_cli.commands import tailnet
from sanctum_cli.providers.base import ChatOpts, Message, Provider
from sanctum_cli.providers.claude import ClaudeProvider
from sanctum_cli.providers.gemini import GeminiProvider

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

NAMES = ("all_proxy", "ALL_PROXY", "http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY")
MODELS = "http://models.example"


class _Socks(socketserver.StreamRequestHandler):
    """The greeting, the address, and then the answer of the web server behind it."""

    def handle(self) -> None:
        self.rfile.read(self.rfile.read(2)[1])
        self.wfile.write(b"\x05\x00")
        kind = self.rfile.read(4)[3]
        assert kind == 3, "the name goes to the proxy, not an address"
        host = self.rfile.read(self.rfile.read(1)[0]).decode()
        port = int.from_bytes(self.rfile.read(2), "big")
        self.server.asked.append((host, port))  # type: ignore[attr-defined]
        self.wfile.write(b"\x05\x00\x00\x01" + bytes(6))
        if port == 443:  # no certificate here
            return
        while self.rfile.readline().strip():
            pass
        self.wfile.write(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok")


@pytest.fixture
def asked(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[tuple[str, int]]]:
    """The addresses that the proxy of the shell was asked for."""
    server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), _Socks)
    server.asked = []  # type: ignore[attr-defined]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    for name in (*NAMES, "no_proxy", "NO_PROXY"):
        monkeypatch.delenv(name, raising=False)
    for name in ("all_proxy", "https_proxy"):
        monkeypatch.setenv(name, f"socks5h://127.0.0.1:{server.server_address[1]}")
    yield server.asked  # type: ignore[attr-defined]
    server.shutdown()
    server.server_close()


def test_a_call_goes_through_it(asked: list[tuple[str, int]]) -> None:
    assert httpx.get("http://feed.example/latest.json").text == "ok"
    assert asked == [("feed.example", 80)]


def test_tailscale_gets_its_call_through_it(asked: list[tuple[str, int]]) -> None:
    """urllib speaks HTTP to such a proxy, and `tailnet creds` then blamed the client ID."""
    assert tailnet._api_request("GET", "tailnet/-/devices", "a-token") == (0, "")
    assert tailnet._mint_oauth_token("id", "secret") is None
    assert asked == [("api.tailscale.com", 443)] * 2


def claude(via: str) -> Provider:
    cfg = config.ClaudeProvider(via=via, endpoint=MODELS, timeout_s=5, max_retries=0)
    return ClaudeProvider(cfg, "a-key")


def gemini(via: str) -> Provider:
    return GeminiProvider(config.GeminiProvider(via=via, endpoint=MODELS, timeout_s=5), "a-key")


@pytest.mark.parametrize("via", ["direct", "proxy"])
@pytest.mark.parametrize("make", [claude, gemini])
def test_a_model_gets_the_question_through_it(
    asked: list[tuple[str, int]], make: Callable[[str], Provider], via: str
) -> None:
    provider = make(via)
    with pytest.raises(Exception) as refused:  # "ok" is no answer of a model
        list(provider.chat([Message(role="user", content="hello")], ChatOpts(stream=False)))
    provider.close()
    assert "socks" not in str(refused.value).lower()
    assert set(asked) == {("models.example", 80)}
