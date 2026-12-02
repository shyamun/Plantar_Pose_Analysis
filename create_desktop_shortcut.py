"""
create_desktop_shortcut.py - one-time setup on Windows (Plantar Pose Analysis)

Run this ONCE with the same Python you use for this project in VS Code
(open this file in VS Code and press Run - or double-click
"Create Desktop Shortcut.bat"). It will

  1. install any missing packages from requirements.txt for that Python
  2. prepare the colour lookup tables, so the first start is fast
  3. make sure the OpenPose BODY_25 model file is in models/body_25 (about 105 MB): copied from a
     Gait Pose Studio folder on this PC when there is one, otherwise downloaded (a broken download resumes)
  4. put a "Plantar Pose Analysis" shortcut on your Desktop and in the Start menu

It is a separate app: the "Plantar Analysis" shortcut of the older app (and its settings and data
folder) is not touched - both can be installed side by side.

The shortcut starts the app with pythonw.exe (no black console window)
straight from this folder, so any change you make to the code in VS Code
is used the next time you open the app. Run the script again after moving
the project folder; it simply replaces the shortcuts.

How step 3 writes a shortcut (v38.1 fix - it used to wait for ever when
PowerShell never answered, e.g. held by an antivirus check):
  * first with the Windows shell's own shortcut object (IShellLink, the one
    Explorer uses) called from Python - no PowerShell involved,
  * if that fails, with PowerShell's WScript.Shell (the old way),
each in a separate, hidden process with a time limit. Whatever happens, the
script finishes and asks "Start it now?"; if no shortcut could be made it
prints the line to paste into Desktop > New > Shortcut.
"""

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
try:
    from app_info import APP_NAME, DATA_DIR_NAME, LAUNCHER as _LAUNCHER_NAME
except ImportError:                                   # app_info.py missing: the same values
    APP_NAME, DATA_DIR_NAME, _LAUNCHER_NAME = "Plantar Pose Analysis", "PlantarPoseAnalysis", "PlantarPoseAnalysis.pyw"
DESCRIPTION = "Plantar Pose Analysis - pressure mat + camera capture, OpenPose pose analysis and reports"
LAUNCHER = os.path.join(HERE, _LAUNCHER_NAME)
ICON = os.path.join(HERE, "assets", "app.ico")

# import name -> pip package (the list main.py checks at start-up, + imageio-ffmpeg: v38.10 ffmpeg for
# Settings -> Data Processing -> Delete 1st 5 seconds - the app starts without it, only that button needs it)
REQUIRED = (("PySide6", "PySide6"), ("numpy", "numpy"), ("cv2", "opencv-python"),
            ("matplotlib", "matplotlib"), ("scipy", "scipy"), ("pandas", "pandas"),
            ("openpyxl", "openpyxl"), ("PIL", "pillow"), ("serial", "pyserial"),
            ("reportlab", "reportlab"), ("imageio_ffmpeg", "imageio-ffmpeg"),
            # 1.1: the Predictor and Google Drive (main.py refuses to start without scikit-learn / joblib)
            ("sklearn", "scikit-learn"), ("joblib", "joblib"),
            ("google.auth", "google-auth"), ("google_auth_oauthlib", "google-auth-oauthlib"))

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# Ways to write a .lnk, tried in this order, and how long each may take. Both normally need
# well under 2 s (PowerShell's first start on a slow PC: up to ~15 s).
SHELL, POWERSHELL = "Windows shell", "PowerShell"
SHORTCUT_TIMEOUTS = {SHELL: 30.0, POWERSHELL: 45.0}
NOTE_AFTER = 8.0               # s - then say that we are still waiting
WARMUP_TIMEOUT = 600.0         # s - step 2 normally takes a few seconds
OK_MARK = "PLANTAR-SHORTCUT-OK"   # printed by a helper process when the .lnk was saved
HELPER_FLAG = "--write-shortcut"

# COM ids of the shell's shortcut object (ShObjIdl_core.h / ObjIdl.h)
CLSID_SHELL_LINK = "{00021401-0000-0000-C000-000000000046}"
IID_ISHELL_LINK_W = "{000214F9-0000-0000-C000-000000000046}"
IID_IPERSIST_FILE = "{0000010B-0000-0000-C000-000000000046}"
# vtable slots: IUnknown 0-2, IShellLinkW 3-20, IPersistFile (IPersist 3) 4-8
QUERY_INTERFACE, RELEASE = 0, 2
SET_DESCRIPTION, SET_WORKING_DIRECTORY, SET_ARGUMENTS = 7, 9, 11
SET_SHOW_CMD, SET_ICON_LOCATION, SET_PATH = 15, 17, 20
PERSIST_SAVE = 6
CLSCTX_INPROC_SERVER = 1
SW_SHOWNORMAL = 1


def say(text=""):
    try:
        print(text, flush=True)
    except UnicodeEncodeError:      # output redirected to a file / pipe with a code page (e.g. a non-English path)
        encoding = getattr(sys.stdout, "encoding", None) or "ascii"
        print(str(text).encode(encoding, "replace").decode(encoding), flush=True)


def pythonw_path(python_exe=None):
    """pythonw.exe next to python.exe (works for normal installs and venvs)."""
    exe = python_exe or sys.executable
    candidate = os.path.join(os.path.dirname(exe), "pythonw.exe")
    return candidate if os.path.isfile(candidate) else exe


def missing_packages():
    missing = []
    for module, package in REQUIRED:
        try:
            if importlib.util.find_spec(module) is None:
                missing.append(package)
        except (ImportError, ValueError):
            missing.append(package)
    return missing


def special_folder(name):
    """Real Desktop / Start-menu folder (also when the Desktop is redirected to OneDrive)."""
    csidl = {"Desktop": 0x0010, "Programs": 0x0002}[name]     # CSIDL_DESKTOPDIRECTORY / CSIDL_PROGRAMS
    try:
        import ctypes
        buf = ctypes.create_unicode_buffer(1024)
        if ctypes.windll.shell32.SHGetFolderPathW(None, csidl, None, 0, buf) == 0 and os.path.isdir(buf.value):
            return buf.value
    except Exception:
        pass
    fallback = {"Desktop": os.path.join(os.path.expanduser("~"), "Desktop"),
                "Programs": os.path.join(os.environ.get("APPDATA", ""), "Microsoft", "Windows", "Start Menu",
                                         "Programs")}
    path = fallback.get(name)
    return path if path and os.path.isdir(path) else None


# ---------------------------------------------------------------------------------------------
# running a helper process with a time limit
# ---------------------------------------------------------------------------------------------

def _kill_tree(proc):
    """End `proc` and everything it started (a venv's python.exe starts the real one as a child)."""
    if sys.platform == "win32":
        try:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], stdin=subprocess.DEVNULL,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=NO_WINDOW,
                           timeout=20)
        except (OSError, subprocess.SubprocessError):
            pass
    try:
        proc.kill()
    except OSError:
        pass
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass


def run_limited(command, timeout, note=None, note_after=NOTE_AFTER):
    """Run `command` hidden, with stdin from NUL and its output in a temporary file (no pipe can keep us
    waiting). Gives up after `timeout` seconds and kills the process tree.
    Returns (finished, exit_code, output); exit_code is None when it was stopped."""
    with tempfile.TemporaryFile() as out:
        proc = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                creationflags=NO_WINDOW)
        start = time.monotonic()
        noted = False
        try:
            while True:
                try:
                    code = proc.wait(timeout=0.25)
                    finished = True
                    break
                except subprocess.TimeoutExpired:
                    elapsed = time.monotonic() - start
                    if note and not noted and elapsed >= note_after:
                        say(note)
                        noted = True
                    if elapsed >= timeout:
                        _kill_tree(proc)
                        code, finished = None, False
                        break
        except KeyboardInterrupt:
            _kill_tree(proc)
            raise
        out.seek(0)
        output = out.read().decode("utf-8", "replace").strip()
    return finished, code, output


def _last_line(text):
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    return lines[-1] if lines else ""


# ---------------------------------------------------------------------------------------------
# way 1: the shell's IShellLink object, called from a helper Python process (no PowerShell)
# ---------------------------------------------------------------------------------------------

def write_link_here(spec):
    """Save the .lnk described by `spec` with IShellLinkW + IPersistFile in THIS process.
    Called inside the helper process (python create_desktop_shortcut.py --write-shortcut <json>)."""
    import ctypes
    import uuid
    from ctypes import wintypes

    class GUID(ctypes.Structure):
        _fields_ = [("Data1", wintypes.DWORD), ("Data2", wintypes.WORD), ("Data3", wintypes.WORD),
                    ("Data4", ctypes.c_ubyte * 8)]

    def guid(text):
        return GUID.from_buffer_copy(uuid.UUID(text).bytes_le)   # bytes_le = the GUID struct's memory layout

    def method(obj, slot, restype, *argtypes):
        vtable = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
        return ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)(vtable[slot])

    hresult = ctypes.HRESULT          # as a result type it raises OSError for a failed HRESULT
    ole32 = ctypes.OleDLL("ole32")
    ole32.CoInitialize.argtypes = [ctypes.c_void_p]
    ole32.CoCreateInstance.argtypes = [ctypes.POINTER(GUID), ctypes.c_void_p, wintypes.DWORD,
                                       ctypes.POINTER(GUID), ctypes.POINTER(ctypes.c_void_p)]
    uninitialize = ctypes.WinDLL("ole32").CoUninitialize
    uninitialize.restype = None

    ole32.CoInitialize(None)
    link, persist = ctypes.c_void_p(), ctypes.c_void_p()
    try:
        clsid, iid_link, iid_persist = guid(CLSID_SHELL_LINK), guid(IID_ISHELL_LINK_W), guid(IID_IPERSIST_FILE)
        ole32.CoCreateInstance(ctypes.byref(clsid), None, CLSCTX_INPROC_SERVER, ctypes.byref(iid_link),
                               ctypes.byref(link))
        text = wintypes.LPCWSTR
        method(link, SET_PATH, hresult, text)(link, spec["target"])
        method(link, SET_ARGUMENTS, hresult, text)(link, spec["arguments"])
        method(link, SET_WORKING_DIRECTORY, hresult, text)(link, spec["workdir"])
        method(link, SET_DESCRIPTION, hresult, text)(link, spec["description"])
        method(link, SET_ICON_LOCATION, hresult, text, ctypes.c_int)(link, spec["icon"], 0)
        method(link, SET_SHOW_CMD, hresult, ctypes.c_int)(link, SW_SHOWNORMAL)
        method(link, QUERY_INTERFACE, hresult, ctypes.POINTER(GUID), ctypes.POINTER(ctypes.c_void_p))(
            link, ctypes.byref(iid_persist), ctypes.byref(persist))
        method(persist, PERSIST_SAVE, hresult, text, wintypes.BOOL)(persist, spec["lnk"], True)
    finally:
        for obj in (persist, link):
            if obj.value:
                method(obj, RELEASE, ctypes.c_ulong)(obj)
        uninitialize()


def _helper_main(payload):
    """Entry point of the helper process. Prints OK_MARK when the shortcut was saved."""
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    try:
        write_link_here(json.loads(payload))
    except Exception as e:  # noqa: BLE001 - reported to the parent
        print(f"{type(e).__name__}: {e}", flush=True)
        return 1
    print(OK_MARK, flush=True)
    return 0


def _shell_command(spec):
    # -I: only the standard library, nothing from this folder or PYTHON* variables
    return [sys.executable, "-I", os.path.abspath(__file__), HELPER_FLAG, json.dumps(spec)]


# ---------------------------------------------------------------------------------------------
# way 2: PowerShell + WScript.Shell (what v37 / v38 did, now with a time limit)
# ---------------------------------------------------------------------------------------------

def _ps_string(text):
    """A PowerShell expression for `text` that is plain ASCII without double quotes: runs of ordinary
    characters in '...' (' doubled), every other character as [char]0x.... Nothing in between (command
    line quoting, code pages) can change it. Starts with '' so + joins strings instead of adding numbers."""
    parts, run = ["''"], []

    def flush():
        if run:
            parts.append("'" + "".join(run).replace("'", "''") + "'")
            run.clear()

    for ch in str(text):
        if 32 <= ord(ch) < 127 and ch != '"':
            run.append(ch)
            continue
        flush()
        data = ch.encode("utf-16-le", "surrogatepass")
        for i in range(0, len(data), 2):
            parts.append("[char]0x%04X" % int.from_bytes(data[i:i + 2], "little"))
    flush()
    return "(" + " + ".join(parts) + ")"


def powershell_script(spec):
    return " ".join([
        "$ErrorActionPreference = 'Stop';",
        "try {",
        "$ws = New-Object -ComObject WScript.Shell;",
        f"$s = $ws.CreateShortcut({_ps_string(spec['lnk'])});",
        f"$s.TargetPath = {_ps_string(spec['target'])};",
        f"$s.Arguments = {_ps_string(spec['arguments'])};",
        f"$s.WorkingDirectory = {_ps_string(spec['workdir'])};",
        f"$s.IconLocation = {_ps_string(spec['icon'] + ',0')};",
        f"$s.Description = {_ps_string(spec['description'])};",
        "$s.WindowStyle = 1;",
        "$s.Save();",
        f"Write-Output '{OK_MARK}'; exit 0",
        "} catch { Write-Output ('ERROR: ' + $_.Exception.Message); exit 1 }",
    ])


def _powershell_exe():
    root = os.environ.get("SystemRoot") or os.environ.get("windir") or r"C:\Windows"
    path = os.path.join(root, "System32", "WindowsPowerShell", "v1.0", "powershell.exe")
    return path if os.path.isfile(path) else "powershell"


def _powershell_command(spec):
    # a plain script on the command line (no -EncodedCommand - antivirus programs distrust it)
    return [_powershell_exe(), "-NoLogo", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
            "-Command", powershell_script(spec)]


# ---------------------------------------------------------------------------------------------

def make_shortcut(lnk_path, target, arguments, workdir, icon, description=DESCRIPTION, stuck=None):
    """Write one .lnk; returns the way that worked, raises OSError (with the reasons) when none did.
    `stuck` collects the ways that did not answer in time, so the next shortcut skips them."""
    spec = {"lnk": lnk_path, "target": target, "arguments": arguments, "workdir": workdir, "icon": icon,
            "description": description}
    stuck = set() if stuck is None else stuck
    problems = []
    for way, build in ((SHELL, _shell_command), (POWERSHELL, _powershell_command)):
        if way in stuck:
            continue
        limit = SHORTCUT_TIMEOUTS[way]
        note = (f"          ... still waiting ({way}) - an antivirus check can take a while;"
                f" giving up after {limit:.0f} s")
        try:
            finished, code, output = run_limited(build(spec), limit, note=note, note_after=NOTE_AFTER)
        except OSError as e:
            problems.append(f"{way}: {e}")
            continue
        if finished and code == 0 and OK_MARK in output:
            return way
        if not finished:
            stuck.add(way)
            problems.append(f"{way}: no answer within {limit:.0f} s")
        else:
            detail = _last_line(output) or ("ended without saving it" if code == 0 else f"exit code {code}")
            problems.append(f"{way}: {detail}")
    raise OSError("; ".join(problems) or "skipped - Windows did not answer for the shortcut before either")


def create_shortcuts(target=None, arguments=None, workdir=None, icon=None, report=say):
    """Desktop + Start-menu shortcuts. Defaults: pythonw.exe "<this folder>\\PlantarPoseAnalysis.pyw".
    Returns the .lnk files made; raises OSError only when not even one could be made."""
    target = target or pythonw_path()
    arguments = arguments if arguments is not None else f'"{LAUNCHER}"'
    workdir = workdir or HERE
    icon = icon or ICON
    made, problems, stuck = [], [], set()
    for folder_name, label in (("Desktop", "Desktop"), ("Programs", "Start menu")):
        folder = special_folder(folder_name)
        try:
            if not folder:
                raise OSError("folder not found")
            lnk = os.path.join(folder, f"{APP_NAME}.lnk")
            make_shortcut(lnk, target, arguments, workdir, icon, stuck=stuck)
        except OSError as e:
            problems.append(f"{label}: {e}")
            if report:
                report(f"          {label} shortcut not made ({e})")
            continue
        made.append(lnk)
    if not made:
        raise OSError("; ".join(problems) or "no Desktop / Start-menu folder")
    return made


def install_requirements(step="Step 1/4"):
    missing = missing_packages()
    if not missing:
        say(f"{step}  All required packages are already installed.")
        return
    say(f"{step}  Installing the missing packages: " + ", ".join(missing))
    say("          (PySide6 is a large download - this can take a few minutes)")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--disable-pip-version-check",
                           "-r", os.path.join(HERE, "requirements.txt")])


def prepare_tables(python_exe=None, step="Step 2/4"):
    say(f"{step}  Preparing the colour lookup tables (a few seconds, only once)…")
    cache = os.path.join(os.environ.get("LOCALAPPDATA") or os.path.expanduser("~"), DATA_DIR_NAME, "cache")
    code = ("import sys; sys.path.insert(0, %r); from core import pressure; "
            "pressure.set_cache_dir(%r); pressure.warm_up()") % (HERE, cache)
    try:
        subprocess.run([python_exe or sys.executable, "-c", code], stdin=subprocess.DEVNULL, check=True,
                       timeout=WARMUP_TIMEOUT)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError):
        say("          (skipped - the app builds them in the background on its first start instead)")


def fetch_pose_model(step="Step 3/4"):
    """The OpenPose BODY_25 model (pose/models.py - standard library only). Never stops the setup: without the
    model the app works and Pose Analysis offers "Get the model"."""
    try:
        from pose import models as PM
    except Exception as e:                             # pose/ missing or broken: say so, go on
        say(f"{step}  OpenPose model: skipped ({e})")
        return False
    if PM.models_present("BODY_25"):
        say(f"{step}  OpenPose model: already in {PM.model_dir('BODY_25')}")
        return True
    say(f"{step}  OpenPose model (about {PM.SIZE_MB['BODY_25']} MB, only once)…")
    try:
        ok = PM.ensure_models("BODY_25", progress=PM._console_progress, log=lambda m: say("          " + m))
    except KeyboardInterrupt:
        ok = False
        say("          stopped with Ctrl+C")
    except Exception as e:
        ok = False
        say(f"          failed: {e}")
    if ok:
        say("          ready.")
    else:
        say("          The model could not be fetched now - the app still works; Pose Analysis → Get the model "
            "tries again later, or:")
        for line in PM.manual_help("BODY_25").splitlines():
            say("          " + line)
    return ok


def _offer_to_start():
    try:
        if input("Start it now? [Y/n] ").strip().lower() in ("", "y", "yes"):
            subprocess.Popen([pythonw_path(), LAUNCHER], cwd=HERE)
    except (EOFError, KeyboardInterrupt):
        pass


def main():
    if sys.platform != "win32":
        say("This setup script creates Windows shortcuts. On this system start the app with:  python main.py")
        return 0
    say(f"{APP_NAME} - desktop setup")
    say(f"  Python : {sys.executable}")
    say(f"  Folder : {HERE}")
    say()
    try:
        install_requirements()
        prepare_tables()
    except subprocess.CalledProcessError as e:
        say()
        say(f"Something went wrong (exit code {e.returncode}). Scroll up for the error message.")
        return 1
    fetch_pose_model()
    say("Step 4/4  Creating the shortcuts…")
    stopped = ""
    try:
        made = create_shortcuts()
    except OSError:
        made = []                       # create_shortcuts() has said why, line by line
    except KeyboardInterrupt:
        made, stopped = [], " (stopped with Ctrl+C)"
    say()
    if made:
        for lnk in made:
            say(f"  created  {lnk}")
        say()
        if os.path.dirname(made[0]) == special_folder("Desktop"):
            say(f"Done! Double-click '{APP_NAME}' on your Desktop to start the app.")
            say("Tip: to pin it to the taskbar, right-click the Desktop icon > Show more options > Pin to taskbar.")
        else:
            say(f"Done! Start '{APP_NAME}' from the Start menu (there is no Desktop icon, see above).")
    else:
        say(f"Could not create the shortcuts automatically{stopped}. The app itself is ready.")
        say("To make the shortcut by hand: right-click the Desktop > New > Shortcut,")
        say(f"paste this line as the location, press Next, type {APP_NAME} as the name and press Finish:")
        say()
        say(f'    "{pythonw_path()}" "{LAUNCHER}"')
        say()
    _offer_to_start()
    return 0 if made else 1


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == HELPER_FLAG:
        sys.exit(_helper_main(sys.argv[2]))
    sys.exit(main())
