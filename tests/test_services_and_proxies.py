"""The services of the suite ask each other, and the devices in the same network, without a proxy.

They are programs in Rust. They take the proxy from the settings of macOS, but the exceptions only from
``NO_PROXY``. So the job of each service has to name them.
"""

from __future__ import annotations

import errno
import ipaddress
import os
import plistlib
import stat
import subprocess
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import pytest
from typer.testing import CliRunner

from sanctum_cli import service_user, upkeep, web
from sanctum_cli.cli import app
from sanctum_cli.commands import agent, haus_cmd
from tests.test_lost_services import Launchd, heartbeat, next_day

ASK_OTHERS = [
    f"haus.sanctum.{name}"
    for name in (
        "memory-vault", "proxyd", "force-flow", "msg-bus", "chitti", "thalamus", "triage", "watchdog", "castellan", "chi"
    )
]
CHI = "haus.sanctum.chi"
PROXY = "haus.sanctum.proxyd"
R2 = "haus.sanctum.r2d2"
EXCLUDED = (
    "haus.sanctum.presidio",
    "haus.sanctum.mlx",
    "haus.sanctum.mlx-coder",
    "haus.sanctum.endocrine-gland",
    R2,
)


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
        b"<?xml version='1.0'?><plist version='1.0'><dict><key>a</key></dict></plist>",
        b"<?xml version='1.0'?><plist version='1.0'><dict><key>a</key><integer></integer></dict></plist>",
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
    real_fdopen = os.fdopen

    class FullDisk:
        def __init__(self, fh: Any) -> None:
            self._fh = fh

        def __enter__(self) -> FullDisk:
            return self

        def __exit__(self, *_a: object) -> None:
            self._fh.close()

        def write(self, _data: bytes) -> int:
            raise OSError(errno.ENOSPC, "No space left on device")

    before = mac.files()
    monkeypatch.setattr(haus_cmd.os, "fdopen", lambda fd, mode: FullDisk(real_fdopen(fd, mode)))
    assert haus_cmd.let_services_ask_directly() == []
    assert mac.loaded == []
    assert mac.files() == before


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
    monkeypatch.setattr(haus_cmd.upkeep, "show_on_screen", lambda *_a, **_k: None)
    said = []
    for _ in range(2):
        res = CliRunner().invoke(app, words)
        assert res.exit_code == 0, res.output
        said.append("10 services started again" in res.output)
    assert mac.loaded == (ASK_OTHERS if does else [])
    assert said == [does and words[0] == "update", False]


@pytest.fixture
def older_mac(monkeypatch: pytest.MonkeyPatch) -> tuple[Launchd, list[str]]:
    """An older install with all 15 services running and no NO_PROXY in their job files."""
    state = Launchd()
    state.agents.mkdir(parents=True)
    bin_dir = Path.home() / ".sanctum" / "bin"
    bin_dir.mkdir(parents=True)
    (bin_dir / "sanctum-mlx").touch()
    haus_cmd.save_rust_state({"release_tag": "rust-v1.0.12"})
    for spec in _specs(Path.home()):
        spec["EnvironmentVariables"].pop("NO_PROXY", None)
        (state.agents / f"{spec['Label']}.plist").write_bytes(plistlib.dumps(spec))
        state.has.add(spec["Label"])
    messages: list[str] = []
    monkeypatch.setattr(haus_cmd, "_launchctl", state)
    monkeypatch.setattr(haus_cmd, "JOB_END_WAIT_S", 0)
    monkeypatch.setattr(haus_cmd, "post_r2d2_heartbeat", lambda: True)
    monkeypatch.setattr(haus_cmd, "probe_core_services", dict)
    monkeypatch.setattr(agent, "PLIST_LOCATIONS", [state.agents])
    monkeypatch.setattr(upkeep, "show_on_screen", messages.append)
    return state, messages


def test_heartbeat_runs_proxy_migration_only_in_daily_care(
    older_mac: tuple[Launchd, list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    state, _messages = older_mac
    assert heartbeat()[0] == 0
    assert set(state.started) == set(ASK_OTHERS)
    state.started.clear()

    chi_path = state.agents / f"{CHI}.plist"
    spec = plistlib.loads(chi_path.read_bytes())
    spec["EnvironmentVariables"].pop("NO_PROXY")
    chi_path.write_bytes(plistlib.dumps(spec))
    calls = 0
    real = haus_cmd.let_services_ask_directly

    def spy() -> list[str]:
        nonlocal calls
        calls += 1
        return real()

    monkeypatch.setattr(haus_cmd, "let_services_ask_directly", spy)
    assert heartbeat()[0] == 0
    assert calls == 0
    assert "NO_PROXY" not in plistlib.loads(chi_path.read_bytes())["EnvironmentVariables"]

    next_day()
    assert heartbeat()[0] == 0
    assert calls == 1
    assert (
        plistlib.loads(chi_path.read_bytes())["EnvironmentVariables"]["NO_PROXY"]
        == web.NEVER_THROUGH_A_PROXY
    )


def test_daily_care_retries_and_reports_a_refused_job(
    older_mac: tuple[Launchd, list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    state, messages = older_mac
    refusals = 2  # load_job tries bootstrap twice before giving up

    def transient(verb: str, *rest: str) -> int:
        nonlocal refusals
        if verb == "bootstrap" and Path(rest[-1]).stem == PROXY and refusals > 0:
            refusals -= 1
            return 5
        return state(verb, *rest)

    monkeypatch.setattr(haus_cmd, "_launchctl", transient)
    assert haus_cmd._care_for_services() == ""
    assert refusals == 0
    assert PROXY in state.has
    assert PROXY in state.started
    assert (
        plistlib.loads((state.agents / f"{PROXY}.plist").read_bytes())["EnvironmentVariables"][
            "NO_PROXY"
        ]
        == web.NEVER_THROUGH_A_PROXY
    )

    monkeypatch.setattr(haus_cmd, "_launchctl", state)
    chi_path = state.agents / f"{CHI}.plist"
    spec = plistlib.loads(chi_path.read_bytes())
    spec["EnvironmentVariables"].pop("NO_PROXY")
    chi_path.write_bytes(plistlib.dumps(spec))
    state.refuses.add(CHI)
    code, output = heartbeat()
    said = f"macOS did not start {CHI}. Run `sanctum haus start`."
    assert code == 1
    assert said in output
    assert messages == [said]
    assert CHI not in state.has

    state.refuses.clear()
    assert heartbeat()[0] == 0
    assert CHI in state.has


def test_selection_uses_label_even_with_wrapper(mac: Mac) -> None:
    for label in EXCLUDED:
        spec = plistlib.loads(mac.files()[label])
        spec["ProgramArguments"] = ["/usr/bin/nice", "-n", "10", *spec["ProgramArguments"]]
        mac.write(label, plistlib.dumps(spec))
    for label, args in (
        (CHI, ["/usr/bin/nice", "-n", "10", "/usr/local/bin/sanctum-chi"]),
        (PROXY, ["/bin/sh", "-c", "/usr/local/bin/sanctum"]),
    ):
        spec = plistlib.loads(mac.files()[label])
        spec["ProgramArguments"] = args
        mac.write(label, plistlib.dumps(spec))
    excluded_before = {label: mac.files()[label] for label in EXCLUDED}

    assert haus_cmd.let_services_ask_directly() == ASK_OTHERS
    assert mac.loaded == ASK_OTHERS
    assert {label: mac.files()[label] for label in EXCLUDED} == excluded_before
    fresh_env = {spec["Label"]: spec["EnvironmentVariables"] for spec in _specs(Path.home())}
    assert {label: mac.env(label) for label in fresh_env} == fresh_env


def test_permissions_stay_regardless_of_umask(mac: Mac) -> None:
    proxy_file = mac.agents / f"{PROXY}.plist"
    chi_file = mac.agents / f"{CHI}.plist"
    proxy_file.chmod(0o600)
    chi_file.chmod(0o644)
    old_umask = os.umask(0o002)
    try:
        assert haus_cmd.let_services_ask_directly() == ASK_OTHERS
    finally:
        os.umask(old_umask)
    assert stat.S_IMODE(proxy_file.stat().st_mode) == 0o600
    assert stat.S_IMODE(chi_file.stat().st_mode) == 0o644

    spec = plistlib.loads(chi_file.read_bytes())
    spec["EnvironmentVariables"].pop("NO_PROXY")
    chi_file.write_bytes(plistlib.dumps(spec))
    chi_file.chmod(0o644)
    old_umask = os.umask(0o077)
    try:
        assert haus_cmd.let_services_ask_directly() == [CHI]
    finally:
        os.umask(old_umask)
    assert stat.S_IMODE(chi_file.stat().st_mode) == 0o644


def test_symlink_stays_a_link_and_target_changes(mac: Mac, tmp_path: Path) -> None:
    link = mac.agents / f"{CHI}.plist"
    real = tmp_path / "dotfiles" / f"{CHI}.plist"
    real.parent.mkdir()
    link.replace(real)
    real.chmod(0o600)
    link.symlink_to(real)

    assert haus_cmd.let_services_ask_directly() == ASK_OTHERS
    assert link.is_symlink()
    assert link.resolve() == real.resolve()
    assert (
        plistlib.loads(real.read_bytes())["EnvironmentVariables"]["NO_PROXY"]
        == web.NEVER_THROUGH_A_PROXY
    )
    assert stat.S_IMODE(real.stat().st_mode) == 0o600


def test_user_stopped_service_is_not_reloaded_while_ending(mac: Mac) -> None:
    agent.save_stopped({CHI})
    assert haus_cmd.let_services_ask_directly() == ASK_OTHERS[:-1]
    assert CHI not in mac.loaded
    assert mac.env(CHI)["NO_PROXY"] == web.NEVER_THROUGH_A_PROXY


@pytest.mark.parametrize(
    "content",
    [
        b"<?xml version='1.0'?><plist version='1.0'><dict><key>a</key><date>x</date></dict></plist>",
        b"bplist00" + b"\0" * 40,
        plistlib.dumps(
            {
                "Label": CHI,
                "ProgramArguments": ["/bin/chi"],
                "EnvironmentVariables": {"A": "\x1b[0m"},
            },
            fmt=plistlib.FMT_BINARY,
        ),
        (
            b"<?xml version='1.0'?><plist version='1.0'><dict>"
            b"<key>Label</key><string>haus.sanctum.chi</string>"
            b"<key>ProgramArguments</key><array><string>/bin/chi</string></array>"
            b"<key>EnvironmentVariables</key><dict><key>A</key><string>1</string></dict>"
            b"<key>Huge</key><integer>999999999999999999999999999999</integer>"
            b"</dict></plist>"
        ),
    ],
)
def test_unreadable_or_unwritable_plist_is_skipped(mac: Mac, content: bytes) -> None:
    mac.write(CHI, content)
    assert haus_cmd.let_services_ask_directly() == ASK_OTHERS[:-1]
    assert mac.files()[CHI] == content
    assert not list(mac.agents.glob("*.plist.new"))


@pytest.mark.parametrize("kind", ["bad_date", "control_char", "bad_env", "bad_args", "no_label"])
def test_refresh_force_flow_leaves_bad_plist_alone(
    mac: Mac, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    ff = "haus.sanctum.force-flow"
    bin_dir = Path.home() / ".sanctum" / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    (bin_dir / "sanctum-mlx").touch()
    ff_bin = bin_dir / "sanctum-force-flow"
    ff_bin.touch()
    haus_cmd.save_rust_state({"release_tag": "rust-v1.0.12"})
    monkeypatch.setattr(
        haus_cmd,
        "_force_flow_ha_env",
        lambda: {"FORCE_FLOW_HA_URL": "http://127.0.0.1:8123"},
    )
    payloads: dict[str, bytes] = {
        "bad_date": (
            b"<?xml version='1.0'?><plist version='1.0'><dict>"
            b"<key>a</key><date>x</date></dict></plist>"
        ),
        "control_char": plistlib.dumps(
            {
                "Label": ff,
                "ProgramArguments": [str(ff_bin)],
                "EnvironmentVariables": {"A": "\x1b[0m"},
            },
            fmt=plistlib.FMT_BINARY,
        ),
        "bad_env": plistlib.dumps(
            {"Label": ff, "ProgramArguments": [str(ff_bin)], "EnvironmentVariables": "PATH"}
        ),
        "bad_args": plistlib.dumps(
            {"Label": ff, "ProgramArguments": 123, "EnvironmentVariables": {}}
        ),
        "no_label": plistlib.dumps({"ProgramArguments": [str(ff_bin)], "EnvironmentVariables": {}}),
    }
    content = payloads[kind]
    mac.write(ff, content)
    assert haus_cmd.refresh_force_flow_agent() is False
    assert mac.files()[ff] == content
    assert ff not in mac.loaded
    assert not list(mac.agents.glob("*.plist.new"))


def test_failed_write_leaves_no_new_file(mac: Mac, monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse_replace(self: Path, _target: Path) -> Path:
        raise OSError(errno.EPERM, "Operation not permitted")

    before = mac.files()
    monkeypatch.setattr(Path, "replace", refuse_replace)
    assert haus_cmd.let_services_ask_directly() == []
    assert mac.loaded == []
    assert not list(mac.agents.glob("*.plist.new"))
    assert mac.files() == before


@pytest.mark.parametrize(
    ("launchd_env", "prefix"),
    [
        (
            {"NO_PROXY": "corp.example, localhost, 192.168.0.0/16"},  # ip-allow: an example
            ["corp.example", "localhost", "192.168.0.0/16"],  # ip-allow: an example
        ),
        (
            {"no_proxy": "nas.example,corp.example"},
            ["nas.example", "corp.example"],
        ),
        (
            {
                "NO_PROXY": "corp.example, nas.example",
                "no_proxy": "nas.example, local, other.example",
            },
            ["corp.example", "nas.example", "local", "other.example"],
        ),
    ],
)
def test_launchd_no_proxy_is_merged_for_new_and_older_installs(
    mac: Mac,
    monkeypatch: pytest.MonkeyPatch,
    launchd_env: dict[str, str],
    prefix: list[str],
) -> None:
    def fake_run(cmd: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
        assert cmd[:2] == ["launchctl", "getenv"], cmd
        val = launchd_env.get(cmd[2], "")
        return subprocess.CompletedProcess(cmd, 0, f"{val}\n" if val else "", "")

    monkeypatch.setattr(haus_cmd.subprocess, "run", fake_run)
    loaded: list[str] = []
    monkeypatch.setattr(haus_cmd, "load_job", lambda _p, label: loaded.append(label) or True)

    expected_entries = list(prefix)
    for entry in web.NEVER_THROUGH_A_PROXY.split(","):
        if entry.lower() not in {item.lower() for item in expected_entries}:
            expected_entries.append(entry)
    expected = ",".join(expected_entries)

    fresh_env = {spec["Label"]: spec["EnvironmentVariables"] for spec in _specs(Path.home())}
    for label in ASK_OTHERS:
        assert fresh_env[label]["NO_PROXY"] == expected
    for label in EXCLUDED:
        assert not [name for name in fresh_env[label] if name.lower().endswith("_proxy")]

    chi_spec = plistlib.loads(mac.files()[CHI])
    chi_spec["EnvironmentVariables"]["NO_PROXY"] = "only-mine.example"
    mac.write(CHI, plistlib.dumps(chi_spec))
    chi_before = mac.files()[CHI]

    assert haus_cmd.let_services_ask_directly() == ASK_OTHERS[:-1]
    assert loaded == ASK_OTHERS[:-1]
    for label in ASK_OTHERS[:-1]:
        assert mac.env(label)["NO_PROXY"] == expected
        assert mac.env(label) == fresh_env[label]
    assert mac.files()[CHI] == chi_before
