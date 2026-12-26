"""The services of the suite ask each other, and the devices in the same network, without a proxy.

They are programs in Rust. They take the proxy from the settings of macOS, but the exceptions only from
``NO_PROXY``. So the job of each service has to name them.
"""

from __future__ import annotations

import errno
import ipaddress
import plistlib
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import pytest
from typer.testing import CliRunner

from sanctum_cli import service_user, web
from sanctum_cli.cli import app
from sanctum_cli.commands import haus_cmd

ASK_OTHERS = [
    f"haus.sanctum.{name}"
    for name in (
        "memory-vault", "proxyd", "force-flow", "msg-bus", "chitti", "thalamus", "triage", "watchdog", "castellan", "chi"
    )
]
CHI = "haus.sanctum.chi"


def _direct(url: str) -> bool:
    """Reads the list as the library of the services does: ranges, and names with all that ends in them."""
    host, entries = urlsplit(url).hostname or "", web.NEVER_THROUGH_A_PROXY.split(",")
    try:
        number = ipaddress.ip_address(host)
    except ValueError:
        return any(host == entry or host.endswith(f".{entry}") for entry in entries)
    return any(number in ipaddress.ip_network(entry) for entry in entries if "/" in entry or ":" in entry)


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:5002/analyze",
        "http://localhost:4077/health",
        "https://[::1]:1337/v1/models",
        "http://homeassistant.local:8123/api/",
        "http://192.168.1.50:8123/api/",  # ip-allow: an example of a home
        "http://10.1.2.3:8123/api/",  # ip-allow: an example of a home
        "http://172.20.0.5:8123/api/",  # ip-allow: an example of a home
        "http://169.254.7.7/",
        "http://[fe80::7]/",
        "http://[fd12::7]/",
        "https://mini.example.ts.net:4040/health",
        "https://100.64.0.5:4040/health",  # ip-allow: an example of a private network
    ],
)
def test_this_mac_and_its_network_are_asked_directly(url: str) -> None:
    assert _direct(url)


@pytest.mark.parametrize(
    "url",
    [
        "https://api.anthropic.com/v1/messages",
        "https://local.example/",
        "https://mylocal/",
        "https://ts.net.example/",
        "http://172.32.0.1/",
        "http://192.169.0.1/",
        "http://100.128.0.1/",
        "http://11.0.0.1/",
        "http://[2001:db8::1]/",
    ],
)
def test_the_internet_goes_through_the_proxy(url: str) -> None:
    assert not _direct(url)


def _specs(home: Path) -> list[dict[str, Any]]:
    return haus_cmd.build_launchagent_specs(
        home=home, model_dir=home, adapter_dir=None, ram_gb=64, coder_model_dir=home, sanctum_bin="/usr/local/bin/sanctum"
    )


def test_an_install_names_the_exceptions(tmp_path: Path) -> None:
    """Not in the 2 jobs that start the CLI: with such a variable, Python no longer sees the proxy of macOS."""
    env = {spec["Label"]: spec["EnvironmentVariables"] for spec in _specs(tmp_path)}
    assert set(env) == {label for label, _ in haus_cmd.CORE_LAUNCHAGENTS}
    assert [label for label in env if env[label].get("NO_PROXY") == web.NEVER_THROUGH_A_PROXY] == ASK_OTHERS
    for label in set(env) - set(ASK_OTHERS):
        assert not [name for name in env[label] if name.lower().endswith("_proxy")]
    assert all(env[label]["HOME"] == str(tmp_path) for label in env)


def test_the_services_of_the_service_user_have_them_too(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    system = tmp_path / "LaunchDaemons"
    system.mkdir()
    monkeypatch.setattr(service_user, "DAEMON_DIR", system)
    monkeypatch.setattr(service_user, "_run", lambda *_a, **_k: None)
    service_user._install_plists(tmp_path)
    files = [*system.glob("*.plist"), *service_user.materialize_assets(tmp_path).glob("*.plist")]
    assert len(files) == 6
    for path in files:
        env = plistlib.loads(path.read_bytes())["EnvironmentVariables"]
        assert (env["NO_PROXY"], env["HOME"]) == (web.NEVER_THROUGH_A_PROXY, str(tmp_path))


class Mac:
    """The suite as an older version installed it."""

    def __init__(self) -> None:
        self.agents = Path.home() / "Library" / "LaunchAgents"
        self.agents.mkdir(parents=True)
        self.runs = {label for label, _ in haus_cmd.CORE_LAUNCHAGENTS}
        self.loaded: list[str] = []
        for spec in _specs(Path.home()):
            spec["EnvironmentVariables"].pop("NO_PROXY", None)
            self.write(spec["Label"], plistlib.dumps(spec))

    def write(self, label: str, content: bytes) -> None:
        (self.agents / f"{label}.plist").write_bytes(content)

    def files(self) -> dict[str, bytes]:
        return {path.stem: path.read_bytes() for path in self.agents.iterdir()}

    def env(self, label: str) -> dict[str, str]:
        found: dict[str, str] = plistlib.loads(self.files()[label])["EnvironmentVariables"]
        return found

    def load_job(self, path: Path, label: str) -> bool:
        assert self.env(label)["NO_PROXY"] == web.NEVER_THROUGH_A_PROXY, "first the file, then launchd"
        self.loaded.append(label)
        return True


@pytest.fixture
def mac(monkeypatch: pytest.MonkeyPatch) -> Mac:
    made = Mac()
    monkeypatch.setattr(
        haus_cmd, "_launchctl", lambda *args: 0 if args[-1].rpartition("/")[2] in made.runs else 113
    )
    monkeypatch.setattr(haus_cmd, "load_job", made.load_job)
    return made


def test_an_older_install_gets_them_too(mac: Mac) -> None:
    before = mac.files()
    assert haus_cmd.let_services_ask_directly() == ASK_OTHERS
    assert mac.loaded == ASK_OTHERS

    after = mac.files()
    assert [label for label in before if after[label] != before[label]] == sorted(ASK_OTHERS, key=list(before).index)
    for label in ASK_OTHERS:
        old, new = plistlib.loads(before[label]), plistlib.loads(after[label])
        assert new["EnvironmentVariables"].pop("NO_PROXY") == web.NEVER_THROUGH_A_PROXY
        assert new == old, "nothing else changed"

    times = [path.stat().st_mtime_ns for path in mac.agents.iterdir()]
    assert haus_cmd.let_services_ask_directly() == []
    assert (mac.loaded, mac.files()) == (ASK_OTHERS, after)
    assert [path.stat().st_mtime_ns for path in mac.agents.iterdir()] == times, "the second time, it does not write"


def test_a_stopped_service_stays_stopped(mac: Mac) -> None:
    mac.runs.discard(CHI)
    assert haus_cmd.let_services_ask_directly() == ASK_OTHERS[:-1]
    assert CHI not in mac.loaded
    assert "NO_PROXY" in mac.env(CHI)


def test_a_job_that_macos_refuses_does_not_count(mac: Mac, monkeypatch: pytest.MonkeyPatch) -> None:
    """The next heartbeat brings a lost service back."""
    monkeypatch.setattr(haus_cmd, "load_job", lambda _path, label: label != CHI and mac.load_job(_path, label))
    assert haus_cmd.let_services_ask_directly() == ASK_OTHERS[:-1]


@pytest.mark.parametrize("name", ["NO_PROXY", "no_proxy"])
def test_the_exceptions_of_the_user_stay(mac: Mac, name: str) -> None:
    spec = plistlib.loads(mac.files()[CHI])
    spec["EnvironmentVariables"][name] = "nas.example"
    mac.write(CHI, plistlib.dumps(spec))
    before = mac.files()[CHI]
    assert haus_cmd.let_services_ask_directly() == ASK_OTHERS[:-1]
    assert mac.files()[CHI] == before


@pytest.mark.parametrize(
    "content",
    [
        b"",
        b"not a plist",
        b"<?xml version='1.0'?><!-- a -- b --><plist><dict/></plist>",
        plistlib.dumps(["a", "list"]),
        plistlib.dumps({"Label": CHI}),
        plistlib.dumps({"Label": CHI, "ProgramArguments": [], "EnvironmentVariables": {}}),
        plistlib.dumps({"Label": CHI, "ProgramArguments": ["/bin/chi"], "EnvironmentVariables": "PATH"}),
        None,
    ],
)
def test_a_job_that_nobody_can_read_is_left_alone(mac: Mac, content: bytes | None) -> None:
    if content is None:
        (mac.agents / f"{CHI}.plist").unlink()
    else:
        mac.write(CHI, content)
    assert haus_cmd.let_services_ask_directly() == ASK_OTHERS[:-1]
    assert mac.files().get(CHI) == content


def test_a_full_disk_leaves_every_job_as_it_is(mac: Mac, monkeypatch: pytest.MonkeyPatch) -> None:
    def full(self: Path, _data: bytes) -> int:
        self.open("wb").close()
        raise OSError(errno.ENOSPC, "No space left on device")

    before = mac.files()
    monkeypatch.setattr(Path, "write_bytes", full)
    assert haus_cmd.let_services_ask_directly() == []
    assert mac.loaded == []
    now = mac.files()
    assert {label: now[label] for label in before} == before


@pytest.mark.parametrize("house", ["is_operator_haus", "is_fleet_satellite_or_pinned"])
def test_a_house_looks_after_its_own_jobs(mac: Mac, house: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(haus_cmd, house, lambda: True)
    before = mac.files()
    assert haus_cmd.let_services_ask_directly() == []
    assert (mac.files(), mac.loaded) == (before, [])


@pytest.mark.parametrize(
    ("words", "does"),
    [
        (["update", "--after-brew", "--skip-self-test"], True),
        (["update", "--dry-run"], False),
        (["haus", "heartbeat"], True),  # each day, also after a plain `brew upgrade`
    ],
)
def test_an_older_install_gets_them_by_itself(
    words: list[str], does: bool, mac: Mac, monkeypatch: pytest.MonkeyPatch
) -> None:
    def suite(**_k: object) -> tuple[bool, str]:
        assert mac.loaded == (ASK_OTHERS if does else []), "first, so they answer before the self-test"
        return True, "nothing new"

    monkeypatch.setattr(haus_cmd, "is_rust_suite_installed", lambda: True)
    monkeypatch.setattr(haus_cmd, "update_rust_suite_if_needed", suite)
    monkeypatch.setattr(haus_cmd, "post_r2d2_heartbeat", lambda: True)
    monkeypatch.setattr(haus_cmd.upkeep, "run", lambda *_a, **_k: [])
    said = []
    for _ in range(2):
        res = CliRunner().invoke(app, words)
        assert res.exit_code == 0, res.output
        said.append("10 services started again" in res.output)
    assert mac.loaded == (ASK_OTHERS if does else [])
    assert said == [does and words[0] == "update", False]
