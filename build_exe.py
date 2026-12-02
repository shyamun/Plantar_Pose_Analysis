"""
build_exe.py - build a stand-alone PlantarPoseAnalysis.exe (optional)

You only need this for a PC WITHOUT Python (e.g. the lab computer), or if
you prefer a real .exe. On your own PC the Desktop shortcut made by
create_desktop_shortcut.py is simpler: it always runs your latest code.

    python build_exe.py                  build + Desktop/Start-menu shortcut
    python build_exe.py --no-shortcut    build only

Result: dist\\PlantarPoseAnalysis\\PlantarPoseAnalysis.exe  (keep the whole
dist\\PlantarPoseAnalysis folder together - copy the FOLDER to another PC).
Your current settings.json / report_settings.json and the OpenPose model
folder (models\\body_25, about 105 MB) are copied next to the .exe.
Takes 2-5 minutes; rebuild after you change the code.
"""

import argparse
import importlib.util
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SPEC = os.path.join(HERE, "PlantarPoseAnalysis.spec")
NAME = "PlantarPoseAnalysis"


def say(text=""):
    print(text, flush=True)


def _folder_size_mb(folder):
    total = 0
    for root, _dirs, files in os.walk(folder):
        for f in files:
            path = os.path.join(root, f)
            try:
                if not os.path.islink(path):
                    total += os.path.getsize(path)
            except OSError:
                pass
    return total / (1024 * 1024)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build the stand-alone Plantar Pose Analysis app")
    parser.add_argument("--no-shortcut", action="store_true", help="don't create Desktop/Start-menu shortcuts")
    parser.add_argument("--dist", default=os.path.join(HERE, "dist"), help="output folder (default: dist)")
    parser.add_argument("--work", default=os.path.join(HERE, "build"), help="temporary build folder")
    args = parser.parse_args(argv)

    import create_desktop_shortcut as setup

    say(f"{setup.APP_NAME} - building the stand-alone app")
    say(f"  Python : {sys.executable}")
    say()

    # 1. packages the app needs + PyInstaller itself
    setup.install_requirements(step="Step 1/3")
    setup.fetch_pose_model(step="          ")
    if importlib.util.find_spec("PyInstaller") is None:
        say("          Installing PyInstaller (build tool)…")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--disable-pip-version-check",
                               "pyinstaller>=6.0"])

    # 2. build
    say("Step 2/3  Building with PyInstaller (2-5 minutes)…")
    subprocess.check_call([sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean",
                           "--distpath", args.dist, "--workpath", args.work, SPEC], cwd=HERE)
    app_dir = os.path.join(args.dist, NAME)
    exe = os.path.join(app_dir, NAME + (".exe" if sys.platform == "win32" else ""))
    if not os.path.isfile(exe):
        say(f"Build finished but {exe} was not found - see the messages above.")
        return 1

    # keep the user's settings (data folder, COM port, theme, report options)
    for name in ("settings.json", "report_settings.json"):
        src = os.path.join(HERE, name)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(app_dir, name))
    # the OpenPose model files: pose/models.py looks for them in <folder of the .exe>/models
    models = os.path.join(HERE, "models")
    if os.path.isdir(models):
        shutil.copytree(models, os.path.join(app_dir, "models"), dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("*.part", "*.tmp"))
    # 1.1: the developer's Google OAuth client (config\google_oauth_client.json) - core/cloud_storage.py looks
    # for it in <folder of the .exe>/config
    config = os.path.join(HERE, "config")
    if os.path.isdir(config):
        shutil.copytree(config, os.path.join(app_dir, "config"), dirs_exist_ok=True)

    # 3. first-start tables + shortcuts
    setup.prepare_tables(step="Step 3/3")
    made = []
    if sys.platform == "win32" and not args.no_shortcut:
        try:
            made = setup.create_shortcuts(target=exe, arguments="", workdir=app_dir, icon=exe)
        except (OSError, subprocess.CalledProcessError) as e:
            say(f"          (could not create the shortcuts: {e} - right-click the .exe > Send to > Desktop)")

    say()
    say(f"Done:  {exe}")
    say(f"       folder size {_folder_size_mb(app_dir):.0f} MB - copy the whole '{NAME}' folder, not only the .exe")
    for lnk in made:
        say(f"       shortcut  {lnk}")
    return 0


if __name__ == "__main__":
    try:
        code = main()
    except subprocess.CalledProcessError as e:
        say()
        say(f"Build failed (exit code {e.returncode}). Scroll up for the error message.")
        code = 1
    sys.exit(code)
