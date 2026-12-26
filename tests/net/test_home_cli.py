"""``sanctum net home`` when no check could run: no all-clear, and nothing is changed."""

from __future__ import annotations

import json
import subprocess
from typing import TYPE_CHECKING

import pytest
from typer.testing import CliRunner

from sanctum_cli.cli import app
from sanctum_cli.commands import home_net
from sanctum_cli.net.home import InternetPath, MssGuard, Overall, build_home_report
from tests.net.test_home import _ok_inputs

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

RULE = "-A FORWARD -p tcp -m tcp --tcp-flags SYN,RST SYN -j TCPMSS --set-mss 1400"


@pytest.fixture
def _nothing_measured(monkeypatch: pytest.MonkeyPatch) -> None:
    report = build_home_report(internet=None, wan=None, mss=None, armor=None, hub=None)
    monkeypatch.setattr(home_net, "collect_report", lambda: report)
    monkeypatch.setattr(home_net, "_ssh_fw", lambda *_a, **_k: pytest.fail("ssh without a measurement"))


@pytest.mark.usefixtures("_nothing_measured")
def test_status_does_not_say_green() -> None:
    result = CliRunner().invoke(app, ["net", "home"])
    assert result.exit_code == 0, result.output
    assert "UNKNOWN" in result.output
    assert "GREEN" not in result.output


@pytest.mark.usefixtures("_nothing_measured")
def test_improve_says_that_it_changed_nothing() -> None:
    result = CliRunner().invoke(app, ["net", "home", "improve"])
    assert result.exit_code == 1, result.output
    assert "Nothing was changed" in " ".join(result.output.split())
    assert "looks good" not in result.output


@pytest.mark.parametrize(
    ("code", "said", "measured"),
    [
        (0, f"TABLE=yes\n{RULE}\n1\nSCRIPT=yes\n", (True, True)),
        (0, "TABLE=yes\n0\nSCRIPT=no\n", (False, False)),
        (0, "SCRIPT=no\n", (None, None)),
        (124, "timed out", None),
        (127, "no firewalla ssh key", None),
        (255, "ssh: connect to host example.com port 22: Connection refused", None),
        (255, "Permission denied (publickey).", None),
    ],
)
def test_a_firewalla_that_does_not_answer_is_not_measured(
    monkeypatch: pytest.MonkeyPatch,
    code: int,
    said: str,
    measured: tuple[bool | None, bool | None] | None,
) -> None:
    """ssh ends with 255 when the box is off or refuses the key. That was "no guard" before."""
    monkeypatch.setattr(home_net, "_ssh_fw", lambda *_a, **_k: (code, said))
    guard = home_net.probe_mss()
    assert (guard and (guard.mss_ok, guard.probing_ok)) == measured


@pytest.fixture
def box(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[..., None]:
    """A Firewalla: what goes to it runs in a shell of this Mac that finds only stand-ins."""
    programs = tmp_path / "programs"
    programs.mkdir()
    for name in ("grep", "head"):
        (programs / name).symlink_to(f"/usr/bin/{name}")

    def ssh(remote: str, *, timeout: int = 12) -> tuple[int, str]:
        done = subprocess.run(
            ["/bin/sh", "-c", remote],
            env={"PATH": str(programs)},
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout,
        )
        return done.returncode, done.stdout + done.stderr

    def has(**scripts: str) -> None:
        for name, script in scripts.items():
            (programs / name).write_text(f"#!/bin/sh\n{script}\n", encoding="utf-8")
            (programs / name).chmod(0o755)

    monkeypatch.setattr(home_net, "_ssh_fw", ssh)
    monkeypatch.setattr(home_net, "_ARMOR_VERIFY", tmp_path / "no-armor-script")
    return has


@pytest.mark.parametrize(
    ("sudo", "mss_ok"),
    [
        (f"echo '{RULE}'", True),
        ("echo '*mangle'", False),
        ("echo 'sudo: a password is required' >&2; exit 1", None),
    ],
)
def test_a_table_that_nobody_may_read_is_not_a_missing_guard(
    box: Callable[..., None], sudo: str, mss_ok: bool | None
) -> None:
    """The user on the box may not use ``sudo``. That was "no guard" too, and `improve` "repaired" it."""
    box(sudo=sudo, sysctl="echo 1")
    guard = home_net.probe_mss()
    assert guard
    assert (guard.mss_ok, guard.probing_ok) == (mss_ok, True)
    report = build_home_report(**_ok_inputs(mss=guard))
    assert report.overall is {True: Overall.GREEN, None: Overall.UNKNOWN}.get(mss_ok, report.overall)


@pytest.mark.parametrize(
    ("ip", "overall"),
    [
        ("echo 'default via 203.0.113.1 dev eth0'", Overall.GREEN),
        ("echo '0.0.0.0/1 dev tun0'", Overall.DEGRADED),
        ("echo 'unreachable 128.0.0.0/1 dev lo'", Overall.DEGRADED),
        ("echo '10.0.0.0/16 dev br0 scope link'; echo '10.0.0.0/12 dev br1'", Overall.GREEN),
        (  # the wrong route stands after 3 good ones
            "for n in 1 2 3; do echo \"10.0.0.0/16 dev br$n\"; done; echo '0.0.0.0/1 dev eth0'",
            Overall.DEGRADED,
        ),
        ("exit 1", Overall.UNKNOWN),
    ],
)
def test_without_the_armor_script_the_routes_of_the_box_count(
    box: Callable[..., None], ip: str, overall: Overall
) -> None:
    """The script is not in the download, so with a Firewalla nobody ever saw GREEN."""
    box(ip=ip)
    assert build_home_report(**_ok_inputs(armor=home_net.probe_armor())).overall is overall


@pytest.mark.parametrize("by_the_script", [True, False])
@pytest.mark.parametrize(
    ("of_the_box", "kind", "overall"),
    [
        ("203.0.113.9", "public_eth", Overall.GREEN),
        ("172.32.0.1", "public_eth", Overall.GREEN),  # the private ones are 172.16 to 172.31
        ("10.0.0.7", "private", Overall.ATTENTION),
        ("172.31.0.7", "private", Overall.ATTENTION),
        ("100.64.0.9", "private", Overall.ATTENTION),  # ip-allow: an example of a carrier's range
        ("169.254.3.3", "private", Overall.ATTENTION),
        ("", "unknown", Overall.UNKNOWN),
    ],
)
def test_the_public_address_of_the_home_is_not_the_one_of_the_box(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    box: Callable[..., None],
    of_the_box: str,
    kind: str,
    overall: Overall,
    by_the_script: bool,
) -> None:
    """Behind 2 routers, or behind the one of a carrier, the home has a public address too."""
    if by_the_script:
        script = tmp_path / "singlenat-verify.sh"
        script.write_text("#!/bin/sh\n", encoding="utf-8")
        said = json.dumps({"wan_if": "", "fw_wan_ip": of_the_box, "pub_ip": "203.0.113.9"})
        monkeypatch.setattr(home_net, "_ARMOR_VERIFY", script)
        monkeypatch.setattr(
            home_net.subprocess, "run", lambda *a, **_k: subprocess.CompletedProcess(a, 1, said, "")
        )
    else:
        lines = "2: eth0: <UP>" + (f"\n    inet {of_the_box}/24 scope global eth0" if of_the_box else "")
        box(ip=f'case "$*" in *eth0) echo "{lines}";; esac', curl="echo 203.0.113.9")
    wan = home_net.probe_wan()
    assert wan
    assert wan.kind == kind
    assert build_home_report(**_ok_inputs(wan=wan)).overall is overall


@pytest.mark.parametrize(
    ("said", "done"),
    [
        (f"{RULE}\n1\nIMPROVE_DONE\n", True),
        ("sudo: a password is required\n0\nIMPROVE_DONE\n", False),
        (f"{RULE}\nsudo: a password is required\n0\nIMPROVE_DONE\n", False),  # only 1 of the 2 changes
    ],
)
def test_improve_does_not_say_done_when_the_box_refused(
    monkeypatch: pytest.MonkeyPatch, said: str, done: bool
) -> None:
    report = build_home_report(**_ok_inputs(mss=MssGuard(False, False, "MSS1400=no")))
    monkeypatch.setattr(home_net, "collect_report", lambda: report)
    monkeypatch.setattr(home_net, "_ssh_fw", lambda *_a, **_k: (0, said))
    monkeypatch.setattr(home_net, "probe_internet", lambda: InternetPath(True, True, "ok"))
    result = CliRunner().invoke(app, ["net", "home", "improve"])
    assert result.exit_code == (0 if done else 1), result.output
    assert ("improve failed" in result.output) is not done
    assert ("re-asserted" in result.output) is done
