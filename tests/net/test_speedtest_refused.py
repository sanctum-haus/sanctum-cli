"""The server of the speed test refuses: the user reads what it said."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import TYPE_CHECKING

import pytest
from typer.testing import CliRunner

from sanctum_cli.commands import net
from sanctum_cli.net import system

if TYPE_CHECKING:
    from collections.abc import Iterator

said = [429]


class _Refuses(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        self.send_response(said[0])
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, *_args: object) -> None:
        pass


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Refuses)
    threading.Thread(target=httpd.serve_forever, args=(0.05,), daemon=True).start()
    monkeypatch.setattr(system, "_DOWN_URL", f"http://127.0.0.1:{httpd.server_port}/?bytes={{n}}")
    monkeypatch.setattr(system, "_ookla_download_mbps", lambda: None)
    monkeypatch.setattr(system, "real_runner", lambda _tag: "")
    yield
    httpd.shutdown()
    httpd.server_close()


@pytest.mark.parametrize(
    ("status", "words"),
    [
        (429, "limits tests from this address"),
        (403, "limits tests from this address"),
        (503, "answered with"),
    ],
)
def test_the_user_reads_what_the_server_said(server: None, status: int, words: str) -> None:
    said[0] = status
    shown = CliRunner().invoke(net.net_app, ["speedtest"], env={"COLUMNS": "200"})
    text = " ".join(shown.output.split())
    assert shown.exit_code == 0, text
    assert words in text
    assert f"HTTP {status}" in text
    assert "did not answer" not in text
    assert "got no answer" not in text


def test_the_status_is_in_the_json_too(server: None) -> None:
    said[0] = 429
    shown = CliRunner().invoke(net.net_app, ["speedtest", "--json"])
    assert json.loads(shown.output)["http_status"] == 429
