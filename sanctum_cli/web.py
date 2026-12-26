"""Which calls may go through a proxy: the internet, never this Mac.

A proxy in the shell or in the settings of macOS looks for 127.0.0.1 on its own computer, so a call to
a service of this Mac would never arrive. A name that ends in ``.local`` is a device in the same network,
and macOS itself sends it past the proxy. httpx and urllib do not.
"""

from __future__ import annotations

import urllib.request
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

if TYPE_CHECKING:
    import ssl

    import httpx

LOOPBACK = frozenset({"127.0.0.1", "::1", "localhost"})

#: For ``httpx.Client(mounts=...)``: an address that is not here goes the normal way.
DIRECT: dict[str, httpx.BaseTransport | None] = {
    "all://127.0.0.1": None,
    "all://[::1]": None,
    "all://localhost": None,
    "all://*.local": None,
}


def outside(url: str) -> bool:
    """May a proxy have the call to ``url``? For ``httpx.get(trust_env=...)`` and its sisters."""
    try:
        host = urlsplit(url).hostname or ""
    except ValueError:  # nobody can read it, and the call itself says so
        return True
    return host not in LOOPBACK and not host.endswith(".local")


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
