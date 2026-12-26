"""Which calls may go through a proxy: the internet, never this Mac.

A proxy in the shell or in the settings of macOS looks for 127.0.0.1 on its own computer, so a call to
a service of this Mac would never arrive. A name that ends in ``.local`` is a device in the same network,
and macOS itself sends it past the proxy. httpx and urllib do not.
"""

from __future__ import annotations

import ipaddress
import socket
import urllib.request
from functools import cache, partial
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

if TYPE_CHECKING:
    import ssl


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


def _an_exception(host: str) -> bool:
    """Does the user keep ``host`` from the proxy? httpx reads ``NO_PROXY``, but not the list in the
    settings of macOS."""
    return bool(host and urllib.request.getproxies() and urllib.request.proxy_bypass(host))


def outside(url: str) -> bool:
    """May a proxy have the call to ``url``?"""
    host = _host(url)
    number = _number(host)
    near = number.is_link_local if number else host.endswith((".local", ".localhost"))
    return not near and not this_mac(url) and not _an_exception(host)


class _Stream:
    """A connection where a step without a time limit gets one. A step that names None keeps it."""

    def __init__(self, stream: Any, limit: float | None) -> None:
        self._stream = stream
        self.read = partial(stream.read, timeout=limit)
        self.write = partial(stream.write, timeout=limit)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)


@cache
def _limit_the_talk_with_a_socks_proxy() -> None:
    """httpcore 1 names no time limit in its first words to a SOCKS proxy. `ssh -D` takes a call also
    when its other end is gone, and then says nothing. So these words get the limit to connect."""
    try:
        import httpcore
    except ImportError:  # a newer httpx stands on httpcore 2, which names one
        return

    class Backend(httpcore.SyncBackend):
        def connect_tcp(
            self,
            host: str,
            port: int,
            timeout: float | None = None,
            local_address: str | None = None,
            socket_options: Any = None,
        ) -> Any:
            stream = super().connect_tcp(host, port, timeout, local_address, socket_options)
            return _Stream(stream, timeout)

    class SOCKSProxy(httpcore.SOCKSProxy):
        def __init__(self, *args: Any, **rest: Any) -> None:
            super().__init__(*args, **{"network_backend": Backend(), **rest})

    httpcore.SOCKSProxy = SOCKSProxy  # type: ignore[misc]


def way(url: str, verify: ssl.SSLContext | bool = True, *, direct: bool = False) -> dict[str, Any]:
    """Each call with httpx takes ``**way(url)``. ``direct`` is for another computer that no proxy
    can reach, such as the router at home."""
    if outside(url) and not direct:
        _limit_the_talk_with_a_socks_proxy()
        return {"verify": verify}
    if url.lower().startswith("https:"):
        import httpx

        # Without trust_env, httpx forgets the certificates that the shell names. Here it reads them.
        verify = httpx.create_ssl_context(verify=verify)
    return {"trust_env": False, "verify": verify}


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
