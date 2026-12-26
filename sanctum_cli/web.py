"""Which calls may go through a proxy: the internet, never this Mac.

A proxy in the shell or in the settings of macOS looks for 127.0.0.1 on its own computer, so a call to
a service of this Mac would never arrive. A name that ends in ``.local`` is a device in the same network,
and macOS itself sends it past the proxy. httpx and urllib do not.
"""

from __future__ import annotations

import ipaddress
import socket
import ssl
import sys
import urllib.request
from functools import cache
from importlib import import_module
from typing import Any
from urllib.parse import urlsplit

#: The value of ``NO_PROXY`` for a program that cannot ask this module. The services of the suite take the
#: proxy from the settings of macOS, but not the exceptions that stand there. So here are this Mac, the
#: devices in the same network, and the private network of Tailscale.
NEVER_THROUGH_A_PROXY = ",".join(
    (
        "localhost,local,ts.net,127.0.0.0/8,::1",
        "10.0.0.0/8,172.16.0.0/12,192.168.0.0/16",  # ip-allow: the ranges for a network at home, no host
        "169.254.0.0/16,fe80::/10,fc00::/7",
        "100.64.0.0/10",  # ip-allow: the range of Tailscale, no host
    )
)


def _host(url: str) -> str:
    """Without the dot that a complete name can have at its end."""
    try:
        return (urlsplit(url).hostname or "").rstrip(".")
    except ValueError:  # nobody can read it, and the call itself says so
        return ""


def _number(host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    """The address when ``host`` is one, also a short one such as ``127.1``."""
    try:
        return ipaddress.ip_address(host)
    except ValueError:
        pass
    try:
        return ipaddress.IPv4Address(socket.inet_aton(host))
    except (OSError, ValueError):  # a name
        return None


def this_mac(url: str) -> bool:
    """Does ``url`` name this Mac itself?"""
    host = _host(url)
    number = _number(host)
    if number is None:
        return host == "localhost"
    return number.is_loopback or number.is_unspecified


def _in_range(entry: str, number: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    try:
        return number in ipaddress.ip_network(entry, strict=False)
    except ValueError:
        return False


def _an_exception(host: str) -> bool:
    """Does the user keep ``host`` from the proxy? httpx reads the names in ``NO_PROXY`` itself, and looks
    again after a redirect. It knows no range of addresses, no ``*.lan``, and no settings of macOS."""
    shell = urllib.request.getproxies_environment()
    if not shell:
        return bool(host and urllib.request.getproxies() and urllib.request.proxy_bypass(host))
    entries = [entry.strip().lower() for entry in shell.get("no", "").split(",")]
    number = _number(host)
    if number is None:
        return any(host.endswith(entry[1:]) for entry in entries if entry.startswith("*."))
    return any(_in_range(entry, number) for entry in entries if "/" in entry)


def outside(url: str) -> bool:
    """May a proxy have the call to ``url``?"""
    host = _host(url)
    number = _number(host)
    near = number.is_link_local if number else host.endswith((".local", ".localhost"))
    return not near and not this_mac(url) and not _an_exception(host)


class _Line:
    """The connection to a SOCKS proxy. The first ``answers`` have to come within ``limit``."""

    def __init__(self, stream: Any, limit: float | None, answers: int) -> None:
        self._stream, self._limit, self._answers = stream, limit, answers

    def read(self, max_bytes: int, timeout: float | None = None) -> Any:
        if self._answers:
            self._answers, timeout = self._answers - 1, self._limit
        return self._stream.read(max_bytes, timeout)

    def write(self, buffer: bytes, timeout: float | None = None) -> None:
        self._stream.write(buffer, self._limit if self._answers else timeout)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)


@cache
def _mind_the_socks_proxy(name: str) -> None:
    """`ssh -D` takes a call also when its other end is gone, and then says nothing. httpcore 1 waits for
    ever there, httpcore 2 as long as for an answer. So the first words get the limit to connect. When
    they go wrong, the error is one of socksio, and httpx does not know that one."""
    try:
        import socksio

        core: Any = import_module(name)
    except ImportError:  # a newer httpx can stand on something else
        return

    class Backend(core.SyncBackend):  # type: ignore[misc]
        answers = 2

        def connect_tcp(
            self, host: str, port: int, timeout: float | None = None, **rest: Any
        ) -> Any:
            stream = super().connect_tcp(host, port, timeout, **rest)
            return _Line(stream, timeout, self.answers)

    class SOCKSProxy(core.SOCKSProxy):  # type: ignore[misc]
        def __init__(self, *args: Any, **rest: Any) -> None:
            backend = Backend()
            backend.answers = 3 if rest.get("proxy_auth") else 2
            super().__init__(*args, **{"network_backend": backend, **rest})

        def handle_request(self, request: Any) -> Any:
            try:
                return super().handle_request(request)
            except socksio.SOCKSError as exc:
                raise core.ProxyError(f"The SOCKS proxy does not speak SOCKS: {exc}") from exc

    core.SOCKSProxy = SOCKSProxy


def _httpx_reads_the_shell() -> bool:
    """It stops at ``NO_PROXY=::1/128``, and at a proxy of a kind that it does not know."""
    if not urllib.request.getproxies():
        return True
    import httpx

    try:
        httpx.Client(verify=ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)).close()
    except (httpx.InvalidURL, ValueError):
        return False
    return True


def _proxy_for(url: str) -> str | None:
    """The one that urllib and curl take."""
    if urllib.request.proxy_bypass(_host(url)):
        return None
    known = urllib.request.getproxies()
    proxy = known.get(urlsplit(url).scheme) or known.get("all")
    return proxy if proxy is None or "://" in proxy else f"http://{proxy}"


def route(url: str, *, direct: bool = False) -> dict[str, Any]:
    """`way` without the certificates, for an SDK that has its own."""
    if direct or not outside(url):
        return {"trust_env": False}
    _mind_the_socks_proxy("httpcore")
    if "httpx2" in sys.modules:  # the SDKs of the companies ask with it
        _mind_the_socks_proxy("httpcore2")
    return {} if _httpx_reads_the_shell() else {"trust_env": False, "proxy": _proxy_for(url)}


def way(url: str, verify: ssl.SSLContext | bool = True, *, direct: bool = False) -> dict[str, Any]:
    """Each call with httpx takes ``**way(url)``. ``direct`` is for another computer that no proxy
    can reach, such as the router at home."""
    found = route(url, direct=direct)
    if found and url.lower().startswith("https:"):
        import httpx

        # Without trust_env, httpx forgets the certificates that the shell names. Here it reads them.
        verify = httpx.create_ssl_context(verify=verify)
    return {**found, "verify": verify}


def urlopen(
    request: urllib.request.Request | str,
    *,
    timeout: float,
    context: ssl.SSLContext | None = None,
) -> Any:
    """``urllib.request.urlopen`` with the same rule."""
    url = request if isinstance(request, str) else request.full_url
    handlers: list[urllib.request.BaseHandler] = []
    if not outside(url):
        handlers.append(urllib.request.ProxyHandler({}))
    if context is not None:
        handlers.append(urllib.request.HTTPSHandler(context=context))
    return urllib.request.build_opener(*handlers).open(request, timeout=timeout)
