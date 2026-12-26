"""A SOCKS proxy in the shell, as `ssh -D` gives one. Without its small package, no model answered."""

from __future__ import annotations

import contextlib
import gc
import socketserver
import threading
import time
from typing import TYPE_CHECKING

import httpx
import pytest

from sanctum_cli import config, hive_pulse, web
from sanctum_cli.commands import tailnet
from sanctum_cli.errors import NetworkError
from sanctum_cli.providers.base import ChatOpts, Message, Provider
from sanctum_cli.providers.claude import ClaudeProvider
from sanctum_cli.providers.gemini import GeminiProvider

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

FEED = "http://feed.example/latest.json"
MODELS = "http://models.example"


class _Socks(socketserver.StreamRequestHandler):
    """The greeting, the address, and then the answer of the web server behind it."""

    pause = 0.0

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
        time.sleep(self.pause)
        self.wfile.write(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok")


class _Slow(_Socks):
    pause = 0.6


class _Gone(socketserver.StreamRequestHandler):
    """`ssh -D` after its other end is gone: it takes the call, greets by itself, and says no more."""

    greets = True

    def handle(self) -> None:
        if self.greets:
            self.rfile.read(self.rfile.read(2)[1])
            self.wfile.write(b"\x05\x00")
        self.rfile.read()  # until the caller gives up


class _Mute(_Gone):
    greets = False


@contextlib.contextmanager
def proxy(
    monkeypatch: pytest.MonkeyPatch, talk: type[socketserver.BaseRequestHandler]
) -> Iterator[list[tuple[str, int]]]:
    """It stands in the shell. These are the addresses that it was asked for."""
    server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), talk)
    server.daemon_threads = True
    server.asked = []  # type: ignore[attr-defined]
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    for name in ("all_proxy", "https_proxy"):
        monkeypatch.setenv(name, f"socks5h://127.0.0.1:{server.server_address[1]}")
    yield server.asked  # type: ignore[attr-defined]
    server.shutdown()
    server.server_close()


@pytest.fixture
def asked(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[tuple[str, int]]]:
    with proxy(monkeypatch, _Socks) as addresses:
        yield addresses


def test_a_call_goes_through_it(asked: list[tuple[str, int]]) -> None:
    assert httpx.get(FEED, **web.way(FEED)).text == "ok"
    assert asked == [("feed.example", 80)]


def test_an_answer_may_take_longer_than_the_first_words(monkeypatch: pytest.MonkeyPatch) -> None:
    """A model thinks as long as it needs. The limit to connect is for the talk with the proxy."""
    with proxy(monkeypatch, _Slow):
        limits = httpx.Timeout(None, connect=0.2)
        assert httpx.get(FEED, timeout=limits, **web.way(FEED)).text == "ok"


def test_tailscale_gets_its_call_through_it(asked: list[tuple[str, int]]) -> None:
    """urllib speaks HTTP to such a proxy, and `tailnet creds` then blamed the client ID."""
    assert tailnet._api_request("GET", "tailnet/-/devices", "a-token") == (0, "")
    with pytest.raises(NetworkError):
        tailnet._mint_oauth_token("id", "secret")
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


def within(seconds: float, call: Callable[[], object]) -> object:
    """Its answer, or the kind of its error. It fails when neither comes in time."""
    said: list[object] = []

    def ask() -> None:
        try:
            said.append(call())
        except Exception as exc:
            said.append(type(exc))

    asks = threading.Thread(target=ask, daemon=True)
    asks.start()
    asks.join(seconds)
    gc.collect()  # httpcore leaves the closing of the connection to Python: now, not in another test
    assert said, "it waits for ever"
    return said[0]


@pytest.mark.filterwarnings("ignore:unclosed <socket")
@pytest.mark.parametrize("talk", [_Gone, _Mute])
def test_one_that_says_nothing_holds_no_call(
    talk: type[_Gone], monkeypatch: pytest.MonkeyPatch
) -> None:
    with proxy(monkeypatch, talk):
        kind = within(5, lambda: httpx.get(FEED, timeout=0.2, **web.way(FEED)))
    assert isinstance(kind, type) and issubclass(kind, httpx.TimeoutException)


@pytest.mark.filterwarnings("ignore:unclosed <socket")
def test_one_that_says_nothing_holds_no_command(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each command can ask for a newer version first, 1 time a day. After no answer it waits 1 hour."""
    monkeypatch.setenv(hive_pulse.ENV_HIVE_URL, "http://hive.example")
    monkeypatch.setattr(hive_pulse, "UPDATE_CHECK_TIMEOUT_S", 0.2)
    with proxy(monkeypatch, _Gone):
        assert within(5, hive_pulse.maybe_check_update) is None
    assert "last_update_check_iso" in hive_pulse.load_state()
