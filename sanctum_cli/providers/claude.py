"""ClaudeProvider — two flavours, one interface.

``via=proxy`` (default) talks to a program of the user with the OpenAI API.
Sanctum has no such program and starts none.

``via=direct`` uses the official Anthropic SDK against api.anthropic.com
and bills the API key in Keychain.

The interface (the ``Provider`` ABC) doesn't care which mode is active —
``chat()`` yields text chunks, ``health()`` returns a HealthSnapshot,
``cost()`` returns USD. ``via=proxy`` reports cost as zero, because only
the owner of that program knows its price.
"""

from __future__ import annotations

import json
import time
from decimal import Decimal
from typing import TYPE_CHECKING, Any, cast

import httpx

from sanctum_cli import web
from sanctum_cli.providers.base import (
    ENDED_EARLY,
    HEALTH_TIMEOUT_S,
    Capability,
    ChatOpts,
    HealthSnapshot,
    Message,
    Provider,
    Usage,
    connect_timeout,
    no_connection,
    without_the_key,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    from sanctum_cli.config import ClaudeProvider as ClaudeProviderConfig


# Prices of Claude Opus 5.6 per 1M tokens (USD).
INPUT_USD_PER_M = Decimal("4.00")
OUTPUT_USD_PER_M = Decimal("20.00")
HEALTH_RETRY_WAIT_S = 1.0


def _busy_status(exc: BaseException) -> int | None:
    """HTTP status when Anthropic is temporarily busy (429 or 5xx), else None."""
    status = getattr(exc, "status_code", None)
    if not isinstance(status, int):
        status = getattr(getattr(exc, "response", None), "status_code", None)
    if isinstance(status, int) and (status == 429 or 500 <= status < 600):
        return status
    return None


class ClaudeProvider(Provider):
    name = "claude"
    capabilities = Capability.CHAT | Capability.TOOLS | Capability.STREAMING | Capability.THINKING

    def __init__(self, cfg: ClaudeProviderConfig, api_key: str | None) -> None:
        self._cfg = cfg
        self._api_key = api_key
        self._attempt_started: float | None = None
        seconds, connect = float(cfg.timeout_s), connect_timeout(cfg.timeout_s)
        # Before the SDK: with an address that nobody can read, a client that is half there writes a
        # second error to the screen when Python throws it away.
        self._http = httpx.Client(
            base_url=cfg.endpoint,
            timeout=httpx.Timeout(seconds, connect=connect),
            event_hooks={"request": [self._note_attempt]},
            **web.way(cfg.endpoint),
        )
        if cfg.via == "direct":
            import httpx2  # the SDK asks with it, and it also knows the certificates of the Keychain
            from anthropic import Anthropic, DefaultHttpxClient, Timeout

            if not api_key:
                msg = "via=direct requires an API key from Keychain"
                raise ValueError(msg)
            self._sdk: Any = Anthropic(
                api_key=api_key,
                base_url=cfg.endpoint,
                timeout=Timeout(seconds, connect=connect),
                max_retries=cfg.max_retries,
                http_client=DefaultHttpxClient(
                    event_hooks={"request": [self._note_attempt]},
                    **web.way(cfg.endpoint, httpx2.create_ssl_context()),
                ),
            )
        else:
            self._sdk = None

    def _note_attempt(self, _request: Any) -> None:
        """Record when an HTTP attempt starts so connect timeouts stay distinct from read limits."""
        self._attempt_started = time.monotonic()

    # ─── chat ──────────────────────────────────────────────────────

    def chat(self, messages: list[Message], opts: ChatOpts) -> Iterator[str]:
        if self._cfg.via == "direct":
            yield from self._chat_direct(messages, opts)
        else:
            yield from self._chat_proxy(messages, opts)

    # Direct API path — full anthropic SDK with streaming
    def _split_system(self, messages: list[Message]) -> tuple[str, list[Message]]:
        system_parts = [m.content for m in messages if m.role == "system"]
        chat_msgs = [m for m in messages if m.role != "system"]
        return "\n\n".join(system_parts), chat_msgs

    def _chat_direct(self, messages: list[Message], opts: ChatOpts) -> Iterator[str]:
        system, chat_msgs = self._split_system(messages)
        anth_msgs = cast("Any", [{"role": m.role, "content": m.content} for m in chat_msgs])
        max_tokens = opts.max_tokens or self._cfg.max_tokens
        extra: dict[str, Any] = {}
        if system:
            extra["system"] = system
        if opts.temperature is not None:
            extra["temperature"] = opts.temperature

        self._attempt_started = None
        started = time.monotonic()
        got_chunk = False
        try:
            if opts.stream:
                with self._sdk.messages.stream(
                    model=self._cfg.model,
                    messages=anth_msgs,
                    max_tokens=max_tokens,
                    **extra,
                ) as stream:
                    for chunk in stream.text_stream:
                        got_chunk = True
                        yield chunk
                    self.stop_reason = stream.get_final_message().stop_reason
                return

            response = self._sdk.messages.create(
                model=self._cfg.model,
                messages=anth_msgs,
                max_tokens=max_tokens,
                timeout=self._sdk.timeout,  # else the SDK refuses a long answer when it is its own default
                **extra,
            )
        except Exception as exc:
            elapsed = time.monotonic() - (self._attempt_started or started)
            if not got_chunk and (
                err := no_connection(
                    exc, "Claude", elapsed=elapsed, timeout_s=float(self._cfg.timeout_s)
                )
            ):
                raise err from exc
            raise
        self.stop_reason = response.stop_reason
        for block in response.content:
            if block.type == "text":
                yield block.text

    # Proxy path — OpenAI-compat HTTP, a program of the user
    def _chat_proxy(self, messages: list[Message], opts: ChatOpts) -> Iterator[str]:
        body: dict[str, Any] = {
            "model": self._cfg.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": False,  # not every proxy can stream — yield once
            "max_tokens": opts.max_tokens or self._cfg.max_tokens,
        }
        if opts.temperature is not None:
            body["temperature"] = opts.temperature
        self._attempt_started = None
        started = time.monotonic()
        try:
            response = self._http.post("/v1/chat/completions", json=body)
        except Exception as exc:
            elapsed = time.monotonic() - (self._attempt_started or started)
            if err := no_connection(
                exc, "Claude", elapsed=elapsed, timeout_s=float(self._cfg.timeout_s)
            ):
                raise err from exc
            raise
        response.raise_for_status()
        data = response.json()
        choices = data.get("choices") or []
        if not choices:
            return
        self.stop_reason = ENDED_EARLY.get(choices[0].get("finish_reason"))
        content = choices[0].get("message", {}).get("content", "")
        if content:
            yield content

    # ─── health ────────────────────────────────────────────────────

    def health(self) -> HealthSnapshot:
        if self._cfg.via == "proxy":
            return self._health_proxy()
        return self._health_direct()

    def _health_proxy(self) -> HealthSnapshot:
        # Prefer a cheap GET /v1/models: it returns instantly without spending a
        # model inference on every health check. Fall back to a one-token chat for
        # proxies that lack it.
        self._attempt_started = None
        started = time.monotonic()
        try:
            t0 = time.perf_counter_ns()
            r = self._http.get(
                "/v1/models",
                timeout=httpx.Timeout(
                    HEALTH_TIMEOUT_S, connect=connect_timeout(HEALTH_TIMEOUT_S)
                ),
            )
            latency_ms = (time.perf_counter_ns() - t0) // 1_000_000
            if r.status_code == 200:
                return HealthSnapshot(
                    ok=True, latency_ms=int(latency_ms), quota_remaining=None, detail=None
                )
            if r.status_code != 404:
                return HealthSnapshot(
                    ok=False,
                    latency_ms=int(latency_ms),
                    quota_remaining=None,
                    detail=f"proxy /v1/models returned HTTP {r.status_code}",
                )
            # 404 → proxy has no /v1/models; fall through to the chat probe.
        except Exception as exc:
            elapsed = time.monotonic() - (self._attempt_started or started)
            err = no_connection(exc, "Claude", elapsed=elapsed, timeout_s=HEALTH_TIMEOUT_S)
            return HealthSnapshot(
                ok=False,
                latency_ms=None,
                quota_remaining=None,
                detail=str(err) if err else str(exc)[:160],
            )

        # Fallback: a one-token chat completion. Slower (may load the routed
        # model), so allow more headroom than the /v1/models probe.
        fallback_timeout = max(HEALTH_TIMEOUT_S, 20.0)
        self._attempt_started = None
        started = time.monotonic()
        try:
            t0 = time.perf_counter_ns()
            r = self._http.post(
                "/v1/chat/completions",
                json={
                    "model": self._cfg.model,
                    "messages": [{"role": "user", "content": "."}],
                    "max_tokens": 1,
                },
                timeout=httpx.Timeout(
                    fallback_timeout, connect=connect_timeout(fallback_timeout)
                ),
            )
            latency_ms = (time.perf_counter_ns() - t0) // 1_000_000
            if r.status_code == 200:
                return HealthSnapshot(
                    ok=True, latency_ms=int(latency_ms), quota_remaining=None, detail=None
                )
            return HealthSnapshot(
                ok=False,
                latency_ms=int(latency_ms),
                quota_remaining=None,
                detail=f"proxy returned HTTP {r.status_code}",
            )
        except Exception as exc:
            elapsed = time.monotonic() - (self._attempt_started or started)
            err = no_connection(exc, "Claude", elapsed=elapsed, timeout_s=fallback_timeout)
            return HealthSnapshot(
                ok=False,
                latency_ms=None,
                quota_remaining=None,
                detail=str(err) if err else str(exc)[:160],
            )

    def _health_direct(self) -> HealthSnapshot:
        """Ask for the model that ``chat`` uses: a good key is not enough when that one is gone."""
        from anthropic import NotFoundError, Timeout

        # Manual 1-second retry on 429/5xx: SDK retries obey retry-after and can wait a minute.
        sdk = self._sdk.with_options(
            timeout=Timeout(HEALTH_TIMEOUT_S, connect=connect_timeout(HEALTH_TIMEOUT_S)),
            max_retries=0,
        )
        for attempt in range(2):
            self._attempt_started = None
            started = time.monotonic()
            try:
                t0 = time.perf_counter_ns()
                model = sdk.models.retrieve(self._cfg.model)
                latency_ms = (time.perf_counter_ns() - t0) // 1_000_000
                retired = getattr(model, "lifecycle", None) == "retired"
                return HealthSnapshot(
                    ok=not retired,
                    latency_ms=int(latency_ms),
                    quota_remaining=None,
                    detail=f"Anthropic retired the model {self._cfg.model}" if retired else None,
                )
            except NotFoundError:
                return HealthSnapshot(
                    ok=False,
                    latency_ms=None,
                    quota_remaining=None,
                    detail=f"Anthropic has no model {self._cfg.model}",
                )
            except Exception as exc:
                status = _busy_status(exc)
                if status is not None:
                    if attempt == 0:
                        time.sleep(HEALTH_RETRY_WAIT_S)
                        continue
                    return HealthSnapshot(
                        ok=False,
                        latency_ms=None,
                        quota_remaining=None,
                        detail=f"Claude is busy at the moment (HTTP {status})",
                    )
                elapsed = time.monotonic() - (self._attempt_started or started)
                err = no_connection(exc, "Claude", elapsed=elapsed, timeout_s=HEALTH_TIMEOUT_S)
                detail = str(err) if err else without_the_key(str(exc), self._api_key)[:160]
                return HealthSnapshot(
                    ok=False,
                    latency_ms=None,
                    quota_remaining=None,
                    detail=detail,
                )
        raise AssertionError("unreachable")  # pragma: no cover

    # ─── cost ──────────────────────────────────────────────────────

    def cost(self, usage: Usage) -> Decimal:
        if self._cfg.via == "proxy":
            # Only the owner of that program knows its price.
            return Decimal(0)
        return (
            Decimal(usage.tokens_in) * INPUT_USD_PER_M
            + Decimal(usage.tokens_out) * OUTPUT_USD_PER_M
        ) / Decimal(1_000_000)


# Re-export for tests that imported the constants
__all__ = ["HEALTH_TIMEOUT_S", "INPUT_USD_PER_M", "OUTPUT_USD_PER_M", "ClaudeProvider"]


# Reference to keep linters from removing the json import once we add streaming
_ = json
