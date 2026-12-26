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
from sanctum_cli.providers import base
from sanctum_cli.providers import claude as claude_module
from sanctum_cli.providers import gemini as gemini_module
from sanctum_cli.providers.base import ChatOpts, Message, Provider

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

FEED = "http://feed.example/latest.json"
MODELS = "http://models.example"


class _Socks(socketserver.StreamRequestHandler):
    """The greeting, the address, and then the answer of the web server behind it."""

    login = ""
    pause = 0.0

    def handle(self) -> None:
        self.greet()
        self.talk()

    def greet(self) -> None:
        self.rfile.read(self.rfile.read(2)[1])
        self.wfile.write(b"\x05\x00")

    def talk(self) -> None:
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


class _Locked(_Socks):
    """This one wants a name and a password first."""

    login = "me:a-word@"

    def greet(self) -> None:
        self.rfile.read(self.rfile.read(2)[1])
        self.wfile.write(b"\x05\x02")
        self.rfile.read(1)
        said = [self.rfile.read(self.rfile.read(1)[0]).decode() for _ in range(2)]
        assert ":".join(said) + "@" == self.login
        self.wfile.write(b"\x01\x00")


class _Gone(_Socks):
    """`ssh -D` after its other end is gone: it takes the call, greets by itself, and says no more."""

    def talk(self) -> None:
        self.rfile.read()  # until the caller gives up


class _LockedGone(_Locked, _Gone):
    pass


class _Mute(_Gone):
    def greet(self) -> None:
        pass


class _HangsUp(_Socks):
    def handle(self) -> None:
        pass


class _Web(_Socks):
    """The shell says SOCKS, and there is an HTTP proxy."""

    def handle(self) -> None:
        self.rfile.read(3)
        self.wfile.write(b"HTTP/1.1 400 Bad Request\r\n\r\n")


BAD = [_Gone, _LockedGone, _Mute, _HangsUp, _Web]


@contextlib.contextmanager
def server(talk: type[_Socks]) -> Iterator[tuple[int, list[tuple[str, int]]]]:
    """Its port, and the addresses that it was asked for."""
    it = socketserver.ThreadingTCPServer(("127.0.0.1", 0), talk)
    it.daemon_threads = True
    it.asked = []  # type: ignore[attr-defined]
    threading.Thread(target=it.serve_forever, args=(0.01,), daemon=True).start()
    yield it.server_address[1], it.asked  # type: ignore[attr-defined]
    it.shutdown()
    it.server_close()


@contextlib.contextmanager
def proxy(monkeypatch: pytest.MonkeyPatch, talk: type[_Socks]) -> Iterator[list[tuple[str, int]]]:
    """It stands in the shell."""
    with server(talk) as (port, asked):
        for name in ("all_proxy", "https_proxy"):
            monkeypatch.setenv(name, f"socks5h://{talk.login}127.0.0.1:{port}")
        yield asked


@pytest.fixture(params=[_Socks, _Locked])
def asked(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> Iterator[list[tuple[str, int]]]:
    with proxy(monkeypatch, request.param) as addresses:
        yield addresses


def test_a_call_goes_through_it(asked: list[tuple[str, int]]) -> None:
    assert httpx.get(FEED, **web.way(FEED)).text == "ok"
    assert asked == [("feed.example", 80)]


def test_an_answer_may_take_longer_than_the_first_words(
    asked: list[tuple[str, int]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The limit to connect is for the talk with the proxy."""
    monkeypatch.setattr(_Socks, "pause", 0.6)
    limits = httpx.Timeout(None, connect=0.2)
    assert httpx.get(FEED, timeout=limits, **web.way(FEED)).text == "ok"


def test_tailscale_gets_its_call_through_it(asked: list[tuple[str, int]]) -> None:
    """urllib speaks HTTP to such a proxy, and `tailnet creds` then blamed the client ID."""
    assert tailnet._api_request("GET", "tailnet/-/devices", "a-token") == (0, "")
    with pytest.raises(NetworkError):
        tailnet._mint_oauth_token("id", "secret")
    assert asked == [("api.tailscale.com", 443)] * 2


def claude(via: str, url: str = MODELS) -> Provider:
    cfg = config.ClaudeProvider(via=via, endpoint=url, timeout_s=60, max_retries=0)
    return claude_module.ClaudeProvider(cfg, "a-key")


def gemini(via: str, url: str = MODELS) -> Provider:
    cfg = config.GeminiProvider(via=via, endpoint=url, timeout_s=60)
    return gemini_module.GeminiProvider(cfg, "a-key")


def chat(provider: Provider) -> None:
    with contextlib.closing(provider):
        list(provider.chat([Message(role="user", content="hello")], ChatOpts(stream=False)))


@pytest.mark.parametrize("via", ["direct", "proxy"])
@pytest.mark.parametrize("make", [claude, gemini])
def test_a_model_gets_the_question_through_it(
    asked: list[tuple[str, int]],
    make: Callable[[str], Provider],
    via: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """It thinks as long as it needs, also when the proxy has less time."""
    monkeypatch.setattr(_Socks, "pause", 0.6)
    monkeypatch.setattr(base, "CONNECT_TIMEOUT_S", 0.2)
    with pytest.raises(Exception) as refused:  # "ok" is no answer of a model
        chat(make(via))
    assert "socks" not in str(refused.value).lower() and not base.is_outage(refused.value)
    assert set(asked) == {("models.example", 80)}


def within(seconds: float, call: Callable[[], object]) -> object:
    """Its answer, or its error. It fails when neither comes in time."""
    said: list[object] = []

    def ask() -> None:
        try:
            said.append(call())
        except Exception as exc:
            said.append(exc)

    asks = threading.Thread(target=ask, daemon=True)
    asks.start()
    asks.join(seconds)
    gc.collect()  # httpcore leaves the closing of the connection to Python: now, not in another test
    assert said, "it waits for ever"
    return said[0]


@pytest.mark.filterwarnings("ignore:unclosed <socket")
@pytest.mark.parametrize("talk", BAD)
def test_a_bad_one_ends_the_call_with_an_error_that_we_know(
    talk: type[_Socks], monkeypatch: pytest.MonkeyPatch
) -> None:
    with proxy(monkeypatch, talk):
        error = within(5, lambda: httpx.get(FEED, timeout=0.2, **web.way(FEED)))
    assert isinstance(error, httpx.TransportError)


@pytest.mark.filterwarnings("ignore:unclosed <socket")
@pytest.mark.parametrize("make", [claude, gemini])
@pytest.mark.parametrize("talk", BAD)
def test_with_a_bad_one_the_next_model_gets_the_question(
    talk: type[_Socks], make: Callable[[str], Provider], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The SDKs gave its first words as much time as an answer."""
    monkeypatch.setattr(base, "CONNECT_TIMEOUT_S", 0.2)
    with proxy(monkeypatch, talk):
        error = within(5, lambda: chat(make("direct")))
    assert isinstance(error, Exception) and base.is_outage(error)


@pytest.mark.filterwarnings("ignore:unclosed <socket")
@pytest.mark.parametrize("make", [claude, gemini])
def test_a_company_that_says_nothing_holds_no_doctor(
    make: Callable[[str, str], Provider], monkeypatch: pytest.MonkeyPatch
) -> None:
    for module in (claude_module, gemini_module):
        monkeypatch.setattr(module, "HEALTH_TIMEOUT_S", 0.2)
    with server(_Mute) as (port, _):
        provider = make("direct", f"http://127.0.0.1:{port}")
        health = within(5, provider.health)
        provider.close()
    assert isinstance(health, base.HealthSnapshot) and not health.ok


@pytest.mark.filterwarnings("ignore:unclosed <socket")
def test_one_that_says_nothing_holds_no_command(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each command can ask for a newer version first, 1 time a day. After no answer it waits 1 hour."""
    monkeypatch.setenv(hive_pulse.ENV_HIVE_URL, "http://hive.example")
    monkeypatch.setattr(hive_pulse, "UPDATE_CHECK_TIMEOUT_S", 0.2)
    with proxy(monkeypatch, _Gone):
        assert within(5, hive_pulse.maybe_check_update) is None
    assert "last_update_check_iso" in hive_pulse.load_state()
