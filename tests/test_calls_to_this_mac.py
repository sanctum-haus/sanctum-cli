"""A proxy in the shell or in the settings of macOS gets no call to this Mac.

It looks for 127.0.0.1 on its own computer. So the services of this Mac looked dead with one."""

from __future__ import annotations

import ast
import contextlib
import datetime
import http.server
import ipaddress
import os
import re
import ssl
import threading
import time
import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import httpx
import httpx2
import pytest

import sanctum_cli
from sanctum_cli import (
    apple_dev,
    brain,
    bridge_client,
    config,
    hive_pulse,
    pacts,
    release_feed,
    service_user,
    web,
)
from sanctum_cli.commands import (
    brainstorm,
    council,
    doctor,
    dragon,
    haus_cmd,
    holidays,
    proxy,
    screen_time,
    self_test,
    ship,
    tailnet,
)
from sanctum_cli.devices import firewalla, ha_green, orbi, sagemcom
from sanctum_cli.devices.base import Creds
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
        self.send_response(302 if self.path == "/moved" else 200)
        self.send_header("Location", INTERNET)
        self.send_header("Content-Length", "2")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(b"{}")

    do_GET = do_HEAD = do_POST = do_DELETE = do_CONNECT = answer  # noqa: N815

    def log_message(self, *args: object) -> None:
        return


@contextlib.contextmanager
def web_server(certificate: Path | None = None) -> Iterator[tuple[str, list[str]]]:
    """Its address, and what it was asked."""
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler) as server:
        server.asked = []  # type: ignore[attr-defined]
        if certificate:
            context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            context.minimum_version = ssl.TLSVersion.TLSv1_2
            context.load_cert_chain(certificate)
            server.socket = context.wrap_socket(server.socket, server_side=True)
        threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
        kind = "https" if certificate else "http"
        yield f"{kind}://127.0.0.1:{server.server_address[1]}", server.asked  # type: ignore[attr-defined]
        server.shutdown()


@pytest.fixture(params=["shell", "macOS", "another kind"])
def proxy_asked(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> Iterator[list[str]]:
    """What the proxy was asked. httpx does not know each kind, and stops at the others."""
    with web_server() as (address, asked):
        if request.param == "macOS":
            both = {"http": address, "https": address}
            monkeypatch.setattr(urllib.request, "getproxies_macosx_sysconf", lambda: both)
            monkeypatch.setattr(urllib.request, "proxy_bypass_macosx_sysconf", lambda _host: False)
        else:
            if request.param == "another kind":
                address = address.replace("http", "socks4")
            for name in ("http_proxy", "https_proxy", "all_proxy"):
                monkeypatch.setenv(name, address)
        yield asked


def chat(provider: Provider) -> None:
    with contextlib.closing(provider):
        list(provider.chat([Message(role="user", content="hello")], ChatOpts(stream=False)))


def claude(url: str, via: Any) -> Provider:
    cfg = config.ClaudeProvider(via=via, endpoint=url, timeout_s=5, max_retries=0)
    return ClaudeProvider(cfg, "a-key")


def gemini(url: str, via: Any) -> Provider:
    return GeminiProvider(config.GeminiProvider(via=via, endpoint=url, timeout_s=5), "a-key")


def own_model(url: str) -> None:
    chat(MlxLocalProvider(config.MlxLocalProvider(endpoint=url)))


def router(url: str) -> object:
    """The real library behind it."""
    client = orbi._make_client(Creds("127.0.0.1", "admin", "pw", None))
    client.port = httpx.URL(url).port
    with patch("pynetgear.router.sleep"):  # between its tries
        return client.login()


def tailscale(url: str) -> object:
    with patch.object(tailnet, "_API", url):
        return tailnet._tailscale("GET", "devices", seconds=5)


def leave_the_hive() -> object:
    hive_pulse.save_state({"node_id": "0" * 32})
    return hive_pulse.leave_hive()


def beat() -> object:
    hive_pulse.save_state({"enabled": True})
    return hive_pulse.maybe_heartbeat()


def with_shell(variable: str, call: Callable[[], object]) -> Callable[[str], object]:
    """For a call that reads its address there."""

    def ask(url: str) -> object:
        with patch.dict(os.environ, {variable: url}):
            return call()

    return ask


PROXYD, HIVE = "SANCTUM_PROXYD_URL", hive_pulse.ENV_HIVE_URL
CALLS: dict[str, Callable[[str], object]] = {
    "Apple": lambda url: apple_dev.screen_time_apple_status(base_url=url),
    "Apple, pair": lambda url: apple_dev.screen_time_pair("phone", base_url=url),
    "Apple, push": lambda url: apple_dev.screen_time_push("phone", base_url=url),
    "claude": lambda url: chat(claude(url, "proxy")),
    "claude, SDK": lambda url: chat(claude(url, "direct")),
    "gemini": lambda url: chat(gemini(url, "proxy")),
    "gemini, SDK": lambda url: chat(gemini(url, "direct")),
    "own model": own_model,
    "own model, proxy": lambda url: with_shell(PROXYD, lambda: own_model(url))(url),
    "brain": with_shell(PROXYD, lambda: brain.ask(timeout_s=5)),
    "council": with_shell(PROXYD, lambda: council._complete(council.SEATS["yoda"], [], system="")),
    "council, stream": with_shell(
        PROXYD, lambda: list(council._stream(council.SEATS["yoda"], [], system=""))
    ),
    "brainstorm": lambda url: brainstorm._probe_seat_health(url, True),
    "bridge": lambda url: bridge_client.BridgeClient(None, base_url=url)._client().get(url),  # type: ignore[arg-type]
    "doctor": doctor._http_ok,
    "dragon": lambda url: dragon._dragon_health(int(url.rpartition(":")[2])),
    "self-test": self_test._http_ok,
    "self-test, proxy": with_shell(PROXYD, self_test.probe_proxyd),
    "service user": service_user._http_status,
    "ship": ship._docs_resolves,
    "haus": haus_cmd._probe_http,
    "haus, heartbeat": lambda url: haus_cmd.post_r2d2_heartbeat(port=int(url.rpartition(":")[2])),
    "hive": with_shell(HIVE, hive_pulse.fetch_hive_analytics),
    "hive, join": with_shell(HIVE, hive_pulse.join_hive),
    "hive, leave": with_shell(HIVE, leave_the_hive),
    "hive, heartbeat": with_shell(HIVE, beat),
    "hive, seal": with_shell(HIVE, lambda: hive_pulse.verify_seal_remote("a-code")),
    "hive, update": with_shell(HIVE, hive_pulse.maybe_check_update),
    "update feed": with_shell(HIVE, release_feed.read),
    "holidays": with_shell(holidays.ENV_SCREEN_TIME_URL, holidays._fetch_live_entries),
    "proxy": proxy._probe,
    "screen time": lambda url: screen_time.validate_firewalla_pairing(url, "a-token"),
    "firewall": lambda url: firewalla._fetch_bridge_json("/hosts", url=url, token="a-token"),
    "Home Assistant": lambda url: ha_green._fetch_api("/api/config", url=url, token="a-token"),
    "Orbi": router,
    "Orbi, banner": orbi._default_orbi_get,
    "Bell hub": lambda url: sagemcom._default_sah_post(url, "{}"),
    "router": system.real_http,
    "pact": lambda url: pacts._call("POST", url, {}, {}),
    "swarm": lambda url: swarm_coordinator.HttpSwarmClient(url)._request("GET", "/health"),
    "worker": lambda url: swarm_worker.LocalMlxInferenceBackend(endpoint=url).complete(
        prompt="hello", system="", model="m", max_tokens=1, temperature=0
    ),
    "cluster": tb5_autodock.probe_cluster_endpoint,
    "tracker": lambda url: tracker.HttpTrackerTransport(url)._client.get(url),
    "Tailscale": tailscale,
}


@pytest.mark.parametrize("name", CALLS)
def test_the_service_gets_the_call_and_the_proxy_does_not(name: str, proxy_asked: list[str]) -> None:
    # "{}" is not the answer that they want.
    with web_server() as (address, asked), contextlib.suppress(Exception):
        CALLS[name](address)
    assert asked and proxy_asked == []


@pytest.mark.parametrize("proxy_asked", ["shell", "macOS"], indirect=True)
def test_a_call_to_the_internet_still_goes_through_the_proxy(proxy_asked: list[str]) -> None:
    assert httpx.get(INTERNET, **web.way(INTERNET)).text == "{}"
    with web.urlopen(INTERNET, timeout=5) as answer:
        assert answer.read() == b"{}"
    assert proxy_asked == [f"GET {INTERNET} HTTP/1.1"] * 2


ASKS: list[Callable[[], object]] = [
    lambda: httpx.get(INTERNET, **web.way(INTERNET)),
    lambda: chat(claude(INTERNET, "direct")),
]


@pytest.mark.parametrize("ask", ASKS, ids=["httpx", "httpx2"])
@pytest.mark.parametrize(
    "shell",
    [
        {"no_proxy": "localhost,[::1]"},
        {"no_proxy": "::1/128,fe80::/10"},
        {"all_proxy": "socks4://127.0.0.1:9"},
        {"no_proxy": "::1/128", "http_proxy": "", "all_proxy": "HERE"},
    ],
)
def test_what_httpx_cannot_read_in_the_shell_stops_no_call(
    shell: dict[str, str], ask: Callable[[], object], monkeypatch: pytest.MonkeyPatch
) -> None:
    """urllib and curl can."""
    with web_server() as (address, asked):
        monkeypatch.setenv("http_proxy", address.removeprefix("http://"))
        for name, value in shell.items():
            monkeypatch.setenv(name, value.replace("HERE", address))
        with contextlib.suppress(TypeError, AttributeError):  # "{}" is no answer of a model
            ask()
    assert asked and all(INTERNET in line for line in asked)


def test_after_a_redirect_the_new_address_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    """A download can begin at an exception of the user and come from somewhere else."""
    monkeypatch.setattr(web, "this_mac", lambda _url: False)
    with web_server() as (start, _), web_server() as (address, asked):
        monkeypatch.setenv("http_proxy", address)
        monkeypatch.setenv("no_proxy", "127.0.0.1")
        url = f"{start}/moved"
        assert httpx.get(url, follow_redirects=True, **web.way(url)).text == "{}"
    assert asked == [f"GET {INTERNET} HTTP/1.1"]


@pytest.mark.parametrize("url", [INTERNET, "https://localhost:1337"])
def test_the_certificates_of_the_caller_count(url: str) -> None:
    theirs = ssl.create_default_context()
    assert web.way(url, theirs)["verify"] is theirs


ELSEWHERE = "http://192.0.2.7/"


@pytest.mark.parametrize(
    "check",
    [
        lambda: system._http_text(ELSEWHERE),
        lambda: system._one_stream_mbps(ELSEWHERE, time.monotonic() + 5),
        lambda: system.real_http(ELSEWHERE)[1],
        lambda: orbi._default_orbi_get(ELSEWHERE),
        lambda: sagemcom._default_sah_post(ELSEWHERE, "{}"),
    ],
    ids=["public address", "speed", "router", "Orbi", "Bell hub"],
)
def test_no_proxy_answers_for_this_network(
    check: Callable[[], object], proxy_asked: list[str]
) -> None:
    """It would give its own address and its own speed, and look for the router in its own network."""
    assert not check() and proxy_asked == []


@pytest.fixture(scope="module")
def certificate(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The key and the certificate of a server that only SSL_CERT_FILE knows."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec

    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(x509.oid.NameOID.COMMON_NAME, "a server of this Mac")])
    now, day = datetime.datetime.now(datetime.UTC), datetime.timedelta(days=1)
    here = x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address("127.0.0.1"))])
    known = x509.SubjectKeyIdentifier.from_public_key(key.public_key())
    made = (
        x509.CertificateBuilder(name, name, key.public_key(), x509.random_serial_number())
        .not_valid_before(now - day)
        .not_valid_after(now + day)
        .add_extension(here, critical=False)
        .add_extension(known, critical=False)
        .sign(key, hashes.SHA256())
    )
    pem = serialization.Encoding.PEM
    form = serialization.PrivateFormat.PKCS8
    file = tmp_path_factory.mktemp("own") / "server.pem"
    file.write_bytes(
        key.private_bytes(pem, form, serialization.NoEncryption()) + made.public_bytes(pem)
    )
    return file


@pytest.mark.parametrize("proxy_asked", ["shell"], indirect=True)
@pytest.mark.parametrize(
    "name",
    [
        "Apple", "claude", "claude, SDK", "gemini", "gemini, SDK", "own model", "bridge", "doctor",
        "haus", "holidays", "proxy", "screen time", "firewall", "Home Assistant", "pact", "swarm",
        "tracker", "update feed",
    ],
)  # fmt: skip
def test_a_certificate_that_the_shell_names_counts_here_too(
    name: str, certificate: Path, proxy_asked: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SSL_CERT_FILE", str(certificate))
    with web_server(certificate) as (address, asked), contextlib.suppress(Exception):
        CALLS[name](address)
    assert asked and proxy_asked == []


def test_a_certificate_that_is_gone_stops_no_call_without_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """httpx reads the file that the shell names when it makes a client, also for plain http."""
    monkeypatch.setenv("SSL_CERT_FILE", "/gone.pem")
    with web_server() as (address, asked):
        CALLS["service user"](address)
        CALLS["haus, heartbeat"](address)
        CALLS["proxy"](address)
    assert len(asked) == 3


def test_the_sdk_keeps_the_certificates_that_it_knows(
    certificate: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Those of the Keychain, for a server of this Mac too."""
    theirs = ssl.create_default_context(cafile=str(certificate))
    monkeypatch.setattr(httpx2, "create_ssl_context", lambda: theirs)
    with web_server(certificate) as (address, asked), contextlib.suppress(Exception):
        chat(claude(address, "direct"))
    assert asked


@pytest.mark.parametrize("name", ["Tailscale", "ship"])
def test_these_calls_get_the_certificates_of_python(
    name: str, certificate: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Homebrew adds those of a company to them. httpx has a list of its own."""
    theirs = ssl.create_default_context(cafile=str(certificate))
    monkeypatch.setattr(ssl, "create_default_context", lambda: theirs)
    with web_server(certificate) as (address, asked):
        CALLS[name](address)
    assert asked


@pytest.mark.parametrize(
    ("url", "outside"),
    [
        ("http://127.0.0.1:4077/health", False),
        ("http://127.0.0.2/", False),
        ("http://127.1:4077", False),
        ("http://0.0.0.0:4077", False),
        ("https://localhost:1337/v1", False),
        ("http://LocalHost/", False),
        ("http://localhost.:4077", False),
        ("http://app.localhost:3000", False),
        ("http://[::1]:4040", False),
        ("http://homeassistant.local:8123", False),
        ("http://homeassistant.local.:8123", False),
        ("http://169.254.10.1", False),
        ("http://[fe80::1]", False),
        ("http://homeassistant.local.example", True),
        ("http://local", True),
        ("http://192.168.1.50:8123", True),
        ("https://api.example/v1?host=127.0.0.1", True),
        ("http://127.0.0.1.example", True),
        ("http://localhost@api.example", True),
        ("http://[", True),
        ("", True),
    ],
)
def test_what_is_outside(url: str, outside: bool) -> None:
    assert web.outside(url) is outside
    assert web.way(url).get("trust_env", True) is outside
    assert web.way(url, direct=True)["trust_env"] is False


@pytest.mark.parametrize(
    ("url", "through"),
    [
        ("http://home.lan:8123/", False),
        ("http://192.168.1.50:8123/", False),
        ("http://printer/", False),
        ("http://api.example/", True),
        ("http://my.atlan/", True),
        ("http://10.1.2.3/", True),
    ],
)
@pytest.mark.parametrize(
    "exceptions",
    [
        ".lan, 192.168.1.50, printer",
        "*.LAN, 192.168.7.7/16, printer",
        "::1/128, *.lan, 192.168.1.0/24, 10.0.0.0/99, printer",  # httpx cannot read the first one
        ["*.lan", "192.168/16"],  # in the settings of macOS, where a name without a dot counts too
    ],
)
def test_an_exception_of_the_user_counts(
    exceptions: str | list[str], url: str, through: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    with web_server() as (address, asked):
        if isinstance(exceptions, str):
            monkeypatch.setenv("http_proxy", address)
            monkeypatch.setenv("no_proxy", exceptions)
        else:
            settings = {"exclude_simple": True, "exceptions": exceptions}
            monkeypatch.setattr(urllib.request, "_get_proxy_settings", lambda: settings)
            monkeypatch.setattr(
                urllib.request, "getproxies_macosx_sysconf", lambda: {"http": address}
            )
        with contextlib.suppress(httpx.TransportError):  # nobody is there
            httpx.get(url, timeout=1, **web.way(url))
        with contextlib.suppress(OSError):
            web.urlopen(url, timeout=1).close()
    assert asked == [f"GET {url} HTTP/1.1"] * (2 if through else 0)


def test_an_exception_without_a_proxy_changes_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    """httpx reads more than the proxy in the shell, for example a certificate."""
    settings = {"exclude_simple": True, "exceptions": ["*.lan"]}
    monkeypatch.setattr(urllib.request, "_get_proxy_settings", lambda: settings)
    assert web.way("http://home.lan") == {"verify": True}


HTTPX = {
    f"httpx.{verb}"
    for verb in (
        "Client", "AsyncClient", "delete", "get", "head", "options", "patch", "post", "put", "request", "stream"
    )
}  # fmt: skip
OTHERS = {"urlopen", "build_opener", "Session", "ClientSession", "Netgear", "Anthropic", "genai.Client"}
#: Each of these says by itself that a proxy gets nothing, or asks `web`.
KNOWN = {
    "commands/self_test.py", "control_plane.py", "devices/orbi.py", "net/system.py",
    "providers/claude.py", "providers/gemini.py", "web.py",
}  # fmt: skip
#: These go past a proxy to an address that can be another computer: the house's own, or the router.
DIRECT = {"brain.py", "devices/orbi.py", "devices/sagemcom.py", "providers/mlx_local.py"}


def says_which_way(call: ast.Call) -> bool:
    said = {word.arg: ast.unparse(word.value) for word in call.keywords if word.arg}
    whole = [ast.unparse(word.value) for word in call.keywords if word.arg is None]
    return said.get("trust_env") == "False" or any(x.startswith(("web.way(", "way(")) for x in whole)


def test_each_call_says_which_way_it_goes() -> None:
    root = Path(sanctum_cli.__file__).parent
    silent, others, direct = [], set(), set()
    for path in sorted(root.rglob("*.py")):
        name = path.relative_to(root).as_posix()
        decides = name == "web.py"
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom):
                assert node.module not in ("httpx", "requests", "urllib.request"), name
            if not isinstance(node, ast.Call):
                continue
            called = ast.unparse(node.func)
            if called in HTTPX and not says_which_way(node) and not decides:
                silent.append(f"{name}:{node.lineno} {called}")
            if called != "web.urlopen" and any(f".{called}".endswith(f".{x}") for x in OTHERS):
                others.add(name)
            if any(word.arg == "direct" for word in node.keywords) and not decides:
                direct.add(name)
    assert silent == []
    assert others == KNOWN
    assert direct == DIRECT


def test_each_call_asks_the_way_of_its_own_address() -> None:
    """The way of another address would give a call of this Mac to the proxy."""
    alone = set()
    for path in Path(sanctum_cli.__file__).parent.rglob("*.py"):
        for function in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(function, ast.FunctionDef):
                continue
            ways, words = [], []
            for call in ast.walk(function):
                if not isinstance(call, ast.Call):
                    continue
                if ast.unparse(call.func) in ("web.way", "way"):
                    ways.append(ast.unparse(call.args[0]))
                else:
                    given = [*call.args, *(word.value for word in call.keywords if word.arg)]
                    words += [ast.unparse(x) for x in given]
            for address in ways:
                own = re.compile(rf"(?<!\w){re.escape(address)}(?!\w)")
                if not any(own.search(x) and "way(" not in x for x in words):
                    alone.add(f"{path.name} {function.name}")
    # They give the client to other functions. `CALLS` has all 3.
    assert alone == {"bridge_client.py _client", "council.py _client", "tracker.py __init__"}
