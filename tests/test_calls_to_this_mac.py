"""A proxy in the shell or in the settings of macOS gets no call to this Mac.

It looks for 127.0.0.1 on its own computer. So the services of this Mac looked dead with one."""

from __future__ import annotations

import ast
import contextlib
import http.server
import os
import threading
import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx
import pytest

import sanctum_cli
from sanctum_cli import bridge_client, config, pacts, service_user, web
from sanctum_cli.commands import (
    brainstorm,
    council,
    doctor,
    haus_cmd,
    holidays,
    proxy,
    screen_time,
    self_test,
)
from sanctum_cli.devices import firewalla, ha_green, orbi, sagemcom
from sanctum_cli.hive import swarm_coordinator, swarm_worker, tb5_autodock
from sanctum_cli.mesh import tracker
from sanctum_cli.net import system
from sanctum_cli.providers.base import ChatOpts, Message, Provider
from sanctum_cli.providers.claude import ClaudeProvider
from sanctum_cli.providers.gemini import GeminiProvider
from sanctum_cli.providers.mlx_local import MlxLocalProvider

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

INTERNET = "http://feed.example/latest.json"


class _Handler(http.server.BaseHTTPRequestHandler):
    def answer(self) -> None:
        self.server.asked.append(self.requestline)  # type: ignore[attr-defined]
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        self.send_response(200)
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"{}")

    do_GET = do_POST = do_CONNECT = answer  # noqa: N815

    def log_message(self, *args: object) -> None:
        return


@contextlib.contextmanager
def web_server() -> Iterator[tuple[str, list[str]]]:
    """Its address, and what it was asked."""
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler) as server:
        server.asked = []  # type: ignore[attr-defined]
        threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
        yield f"http://127.0.0.1:{server.server_address[1]}", server.asked  # type: ignore[attr-defined]
        server.shutdown()


@pytest.fixture(params=["shell", "macOS"])
def proxy_asked(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> Iterator[list[str]]:
    for name in list(os.environ):
        if name.lower().endswith("_proxy"):
            monkeypatch.delenv(name)
    with web_server() as (address, asked):
        if request.param == "shell":
            for name in ("http_proxy", "https_proxy", "all_proxy"):
                monkeypatch.setenv(name, address)
        else:
            both = {"http": address, "https": address}
            monkeypatch.setattr(urllib.request, "getproxies_macosx_sysconf", lambda: both)
            monkeypatch.setattr(urllib.request, "proxy_bypass_macosx_sysconf", lambda _host: False)
        yield asked


def chat(provider: Provider) -> None:
    with contextlib.closing(provider):
        list(provider.chat([Message(role="user", content="hello")], ChatOpts(stream=False)))


def claude(url: str, via: Any) -> Provider:
    cfg = config.ClaudeProvider(via=via, endpoint=url, timeout_s=5, max_retries=0)
    return ClaudeProvider(cfg, "a-key")


def gemini(url: str, via: Any) -> Provider:
    return GeminiProvider(config.GeminiProvider(via=via, endpoint=url, timeout_s=5), "a-key")


CALLS: dict[str, Callable[[str], object]] = {
    "claude": lambda url: chat(claude(url, "proxy")),
    "claude, SDK": lambda url: chat(claude(url, "direct")),
    "gemini": lambda url: chat(gemini(url, "proxy")),
    "gemini, SDK": lambda url: chat(gemini(url, "direct")),
    "own model": lambda url: chat(MlxLocalProvider(config.MlxLocalProvider(endpoint=url))),
    "council": lambda url: council._complete(council.SEATS["yoda"], [], system=""),
    "council, stream": lambda url: list(council._stream(council.SEATS["yoda"], [], system="")),
    "brainstorm": lambda url: brainstorm._probe_seat_health(url, True),
    "bridge": lambda url: bridge_client.BridgeClient(None, base_url=url)._client().get(url),  # type: ignore[arg-type]
    "doctor": doctor._http_ok,
    "self-test": self_test._http_ok,
    "self-test, proxy": lambda url: self_test.probe_proxyd(),
    "service user": service_user._http_status,
    "haus": haus_cmd._probe_http,
    "holidays": lambda url: holidays._fetch_live_entries(),
    "proxy": proxy._probe,
    "screen time": lambda url: screen_time.validate_firewalla_pairing(url, "a-token"),
    "firewall": lambda url: firewalla._fetch_bridge_json("/hosts", url=url, token="a-token"),
    "Home Assistant": lambda url: ha_green._fetch_api("/api/config", url=url, token="a-token"),
    "Orbi": orbi._default_orbi_get,
    "Bell hub": lambda url: sagemcom._default_sah_post(url, "{}"),
    "router": system.real_http,
    "pact": lambda url: pacts._call("POST", url, {}, {}),
    "swarm": lambda url: swarm_coordinator.HttpSwarmClient(url)._request("GET", "/health"),
    "worker": lambda url: swarm_worker.LocalMlxInferenceBackend(endpoint=url).complete(
        prompt="hello", system="", model="m", max_tokens=1, temperature=0
    ),
    "cluster": tb5_autodock.probe_cluster_endpoint,
    "tracker": lambda url: tracker.HttpTrackerTransport(url)._client.get(url),
}


@pytest.mark.parametrize("name", CALLS)
def test_the_service_gets_the_call_and_the_proxy_does_not(
    name: str, proxy_asked: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    with web_server() as (address, asked):
        for variable in ("SANCTUM_PROXYD_URL", holidays.ENV_SCREEN_TIME_URL):
            monkeypatch.setenv(variable, address)
        with contextlib.suppress(Exception):  # "{}" is not the answer that they want
            CALLS[name](address)
    assert asked and proxy_asked == []


def test_a_call_to_the_internet_still_goes_through_the_proxy(proxy_asked: list[str]) -> None:
    with httpx.Client(mounts=web.DIRECT) as client:
        assert client.get(INTERNET).text == "{}"
    assert httpx.get(INTERNET, trust_env=web.outside(INTERNET)).text == "{}"
    with web.urlopen(INTERNET, timeout=5) as answer:
        assert answer.read() == b"{}"
    assert proxy_asked == [f"GET {INTERNET} HTTP/1.1"] * 3


@pytest.mark.parametrize(
    ("url", "outside"),
    [
        ("http://127.0.0.1:4077/health", False),
        ("https://localhost:1337/v1", False),
        ("http://LocalHost/", False),
        ("http://[::1]:4040", False),
        ("http://homeassistant.local:8123", False),
        ("http://homeassistant.local.example", True),
        ("http://192.168.1.50:8123", True),
        ("https://api.example/v1?host=127.0.0.1", True),
        ("http://127.0.0.1.example", True),
        ("http://localhost@api.example", True),
        ("http://[", True),
        ("", True),
    ],
)
def test_what_is_outside(url: str, outside: bool, proxy_asked: list[str]) -> None:
    assert web.outside(url) is outside
    if url not in ("http://[", ""):
        with httpx.Client(mounts=web.DIRECT) as client:
            direct = client._transport_for_url(httpx.URL(url)) is client._transport
        assert direct is not outside


#: Their calls go only to the internet.
ONLY_INTERNET = {
    "apple_dev.py", "backends/b2.py", "backends/r2.py", "hive_pulse.py", "release_feed.py",
}
VERBS = ("Client", "get", "post", "put", "delete", "request", "stream")
HTTPX = {f"httpx.{verb}" for verb in VERBS}


def test_each_call_says_if_a_proxy_may_have_it() -> None:
    root = Path(sanctum_cli.__file__).parent
    silent = []
    for path in sorted(root.rglob("*.py")):
        name = path.relative_to(root).as_posix()
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call):
                continue
            called = ast.unparse(node.func)
            says = {word.arg for word in node.keywords} & {"mounts", "trust_env"}
            if called in HTTPX and not says and name not in ONLY_INTERNET:
                silent.append(f"{name}:{node.lineno} {called}")
            if called == "urllib.request.urlopen":
                silent.append(f"{name}:{node.lineno} {called}")
    assert [x for x in silent if not x.startswith(("net/system.py", "commands/ship.py"))] == []
