"""create_desktop_shortcut.py - step 3 can't hang any more (v38.1 fix).

The Windows parts (IShellLinkW from Python, WScript.Shell in PowerShell) were checked under Wine and
with PowerShell 7; these tests cover what runs on any OS: the PowerShell text, the time limit, the
fallback order and what is reported."""
import os
import re
import sys
import time

import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

import create_desktop_shortcut as s  # noqa: E402

TRICKY = ["C:\\Users\\Śyam Kumar\\OneDrive - Apollo's Lab\\Desktop\\Plantar Analysis.lnk",
          '"C:\\x y\\PlantarAnalysis.pyw"', "it's ‘quoted’ “twice”", "a + b", "tab\there", "emoji 🙂 end\\", "",
          "$env:PATH `n $(1+1) @{}", "€ ä 中文 हिन्दी"]


def _evaluate(expr):
    """What PowerShell makes of an expression from _ps_string: '...' runs and [char]0x.... joined by +."""
    assert expr.startswith("(") and expr.endswith(")")
    body, units, pos = expr[1:-1], [], 0
    token = re.compile(r"'((?:[^']|'')*)'|\[char\]0x([0-9A-F]{4})")
    while True:
        m = token.match(body, pos)
        assert m, body[pos:]
        if m.group(2):
            units.append(int(m.group(2), 16))
        else:
            units.extend(ord(c) for c in m.group(1).replace("''", "'"))     # quoted runs are plain ASCII
        pos = m.end()
        if pos == len(body):
            break
        assert body.startswith(" + ", pos)
        pos += 3
    return b"".join(u.to_bytes(2, "little") for u in units).decode("utf-16-le", "surrogatepass")


@pytest.mark.parametrize("text", TRICKY)
def test_powershell_text_is_plain_ascii_and_exact(text):
    expr = s._ps_string(text)
    assert all(32 <= ord(c) < 127 for c in expr) and '"' not in expr
    assert expr.startswith("(''")                      # '' first: + joins strings, never adds char codes
    assert _evaluate(expr) == text


def test_powershell_script_has_no_double_quotes():
    spec = {"lnk": TRICKY[0], "target": "C:\\Python\\pythonw.exe", "arguments": TRICKY[1], "workdir": "C:\\x y",
            "icon": "C:\\x y\\assets\\app.ico", "description": s.DESCRIPTION}
    script = s.powershell_script(spec)
    assert '"' not in script and all(32 <= ord(c) < 127 for c in script)
    assert "-EncodedCommand" not in s._powershell_command(spec)
    assert s.OK_MARK in script and "exit 1" in script


def _python(code):
    return [sys.executable, "-c", code]


def _patch(monkeypatch, shell, powershell, limits=(2.0, 2.0)):
    monkeypatch.setattr(s, "_shell_command", shell)
    monkeypatch.setattr(s, "_powershell_command", powershell)
    monkeypatch.setattr(s, "SHORTCUT_TIMEOUTS", {s.SHELL: limits[0], s.POWERSHELL: limits[1]})
    monkeypatch.setattr(s, "NOTE_AFTER", 0.5)


def test_a_way_that_never_answers_is_stopped_and_skipped_afterwards(monkeypatch, tmp_path):
    pid_file = tmp_path / "pid"
    hang = _python(f"import os, time, pathlib; pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid())); "
                   "time.sleep(60)")
    _patch(monkeypatch, lambda spec: hang, lambda spec: _python(f"print({s.OK_MARK!r})"))
    stuck = set()
    t = time.monotonic()
    assert s.make_shortcut(str(tmp_path / "a.lnk"), "t", "", "w", "i", stuck=stuck) == s.POWERSHELL
    assert 2.0 <= time.monotonic() - t < 8.0
    assert stuck == {s.SHELL}
    with pytest.raises(ProcessLookupError):           # it was ended, not left running in the background
        os.kill(int(pid_file.read_text()), 0)
    t = time.monotonic()                               # the next shortcut doesn't wait for it again
    assert s.make_shortcut(str(tmp_path / "b.lnk"), "t", "", "w", "i", stuck=stuck) == s.POWERSHELL
    assert time.monotonic() - t < 2.0


def test_create_shortcuts_keeps_going_and_reports(monkeypatch, tmp_path):
    desktop, programs = tmp_path / "Desktop", tmp_path / "Programs"
    desktop.mkdir(), programs.mkdir()
    monkeypatch.setattr(s, "special_folder", lambda name: str({"Desktop": desktop, "Programs": programs}[name]))
    fail = _python("print('Access is denied'); raise SystemExit(5)")
    ok = _python(f"print({s.OK_MARK!r})")
    _patch(monkeypatch, lambda spec: fail if spec["lnk"].startswith(str(desktop)) else ok, lambda spec: fail)
    lines = []
    made = s.create_shortcuts(target="t", arguments="", workdir="w", icon="i", report=lines.append)
    assert made == [str(programs / "Plantar Pose Analysis.lnk")]     # a new name: the old app's shortcut stays
    assert len(lines) == 1 and "Desktop" in lines[0] and "Access is denied" in lines[0]

    _patch(monkeypatch, lambda spec: fail, lambda spec: _python("pass"))     # PowerShell ran but saved nothing
    lines.clear()
    with pytest.raises(OSError) as e:
        s.create_shortcuts(target="t", arguments="", workdir="w", icon="i", report=lines.append)
    assert len(lines) == 2 and "ended without saving it" in str(e.value)


def test_missing_program_is_a_reason_not_a_crash(monkeypatch, tmp_path):
    _patch(monkeypatch, lambda spec: [str(tmp_path / "no-such-python")], lambda spec: [str(tmp_path / "no-pwsh")])
    with pytest.raises(OSError) as e:
        s.make_shortcut(str(tmp_path / "a.lnk"), "t", "", "w", "i")
    assert s.SHELL in str(e.value) and s.POWERSHELL in str(e.value)
