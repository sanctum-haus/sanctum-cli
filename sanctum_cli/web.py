"""Which calls may go through a proxy: the internet, never this Mac.

A proxy in the shell or in the settings of macOS looks for 127.0.0.1 on its own computer, so a call to
a service of this Mac would never arrive. A name that ends in ``.local`` is a device in the same network,
and macOS itself sends it past the proxy. httpx and urllib do not.
"""

from __future__ import annotations

import ipaddress
import socket
import urllib.request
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


def outside(url: str) -> bool:
    """May a proxy have the call to ``url``?"""
    host = _host(url)
    number = _number(host)
    near = number.is_link_local if number else host.endswith((".local", ".localhost"))
    return not near and not this_mac(url)


def way(url: str, verify: ssl.SSLContext | bool = True, *, direct: bool = False) -> dict[str, Any]:
    """Each call with httpx takes ``**way(url)``. ``direct`` is for another computer that no proxy
    can reach, such as the router at home."""
    if outside(url) and not direct:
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
