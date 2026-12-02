"""
pose/models.py - where the OpenPose model files are, and how to get them when they are missing.

    models/body_25/pose_deploy.prototxt            (in this app's folder)
    models/body_25/pose_iter_584000.caffemodel     about 105 MB

ensure_models() makes sure both files are there, in this order:
    1. already in models/<model>/                         nothing to do
    2. a copy somewhere on this PC (an older Gait Pose Studio folder next to this app, in Downloads,
       on the Desktop or in Documents)                    copied, no internet needed
    3. downloaded (resumes a broken download)

Only the standard library is imported here, so "Create Desktop Shortcut.bat" can run it before any
package is installed.

    python -m pose.models            BODY_25 (the default)
    python -m pose.models COCO       the 18-joint model
"""
import glob
import os
import shutil
import sys
import time
import urllib.error
import urllib.request

_GH = "https://raw.githubusercontent.com/CMU-Perceptual-Computing-Lab/openpose/master/models/pose/"
_HF = "https://huggingface.co/camenduru/openpose/resolve/main/models/pose/"
_CMU = "http://posefs1.perception.cs.cmu.edu/OpenPose/models/pose/"

FILES = {
    "BODY_25": {
        "pose_deploy.prototxt": {
            "min_size": 20_000,
            "urls": [_GH + "body_25/pose_deploy.prototxt", _HF + "body_25/pose_deploy.prototxt"],
        },
        "pose_iter_584000.caffemodel": {
            "min_size": 95_000_000,        # the real file is about 105 MB
            "urls": [_HF + "body_25/pose_iter_584000.caffemodel", _CMU + "body_25/pose_iter_584000.caffemodel"],
        },
    },
    "COCO": {
        "pose_deploy_linevec.prototxt": {
            "min_size": 20_000,
            "urls": [_GH + "coco/pose_deploy_linevec.prototxt", _HF + "coco/pose_deploy_linevec.prototxt"],
        },
        "pose_iter_440000.caffemodel": {
            "min_size": 200_000_000,       # the real file is about 209 MB
            "urls": [_HF + "coco/pose_iter_440000.caffemodel", _CMU + "coco/pose_iter_440000.caffemodel"],
        },
    },
}
SIZE_MB = {"BODY_25": 105, "COCO": 209}


def app_dir():
    if getattr(sys, "frozen", False):
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def models_root():
    return os.path.join(app_dir(), "models")


def model_dir(model, root=None):
    return os.path.join(root or models_root(), model.lower())


def _complete(folder, model):
    for name, info in FILES[model].items():
        p = os.path.join(folder, name)
        try:
            if not os.path.isfile(p) or os.path.getsize(p) < info["min_size"]:
                return False
        except OSError:
            return False
    return True


def models_present(model="BODY_25", root=None):
    return _complete(model_dir(model, root), model)


def missing_files(model="BODY_25", root=None):
    folder = model_dir(model, root)
    out = []
    for name, info in FILES[model].items():
        p = os.path.join(folder, name)
        try:
            ok = os.path.isfile(p) and os.path.getsize(p) >= info["min_size"]
        except OSError:
            ok = False
        if not ok:
            out.append(name)
    return out


# ------------------------------------------------------------------ a copy that is already on this PC
def _search_roots():
    here = app_dir()
    home = os.path.expanduser("~")
    roots = [os.path.dirname(here), os.path.dirname(os.path.dirname(here))]
    for name in ("Downloads", "Desktop", "Documents"):
        roots.append(os.path.join(home, name))
        roots.append(os.path.join(home, "OneDrive", name))
    seen, out = set(), []
    for r in roots:
        key = os.path.normcase(os.path.abspath(r))
        if r and key not in seen and os.path.isdir(r):
            seen.add(key)
            out.append(r)
    return out


def find_existing(model="BODY_25", exclude=None):
    """Folder of a complete copy of the model elsewhere on this PC (e.g. an older Gait Pose Studio), or None.
    Looks at most three folders deep, so it stays quick."""
    sub = os.path.join("models", model.lower())
    skip = os.path.normcase(os.path.abspath(exclude or model_dir(model)))
    for root in _search_roots():
        for depth in range(0, 4):
            pattern = os.path.join(root, *(["*"] * depth), sub)
            try:
                hits = sorted(glob.glob(pattern))
            except OSError:
                hits = []
            for folder in hits:
                if os.path.normcase(os.path.abspath(folder)) != skip and _complete(folder, model):
                    return folder
    return None


def copy_existing(model="BODY_25", root=None, log=print):
    """Copy the model from another folder on this PC. Returns True when the files are in place afterwards."""
    dest = model_dir(model, root)
    source = find_existing(model, exclude=dest)
    if not source:
        return False
    os.makedirs(dest, exist_ok=True)
    log("Found the %s model in %s - copying it." % (model, source))
    try:
        for name in FILES[model]:
            target = os.path.join(dest, name)
            if not (os.path.isfile(target) and os.path.getsize(target) >= FILES[model][name]["min_size"]):
                shutil.copy2(os.path.join(source, name), target + ".part")
                os.replace(target + ".part", target)
    except OSError as exc:
        log("  could not copy it: %s" % exc)
        return False
    return _complete(dest, model)


# ------------------------------------------------------------------ download
def _download(url, dest, progress=None, label=""):
    """Download url to dest, resuming a partial download if one is there."""
    part = dest + ".part"
    have = os.path.getsize(part) if os.path.isfile(part) else 0
    req = urllib.request.Request(url, headers={"User-Agent": "PlantarPoseAnalysis/1.0"})
    if have:
        req.add_header("Range", "bytes=%d-" % have)
    with urllib.request.urlopen(req, timeout=60) as resp:
        if have and resp.status != 206:                     # server ignored the resume request
            have = 0
        length = resp.headers.get("Content-Length")
        total = have + int(length) if length else 0
        last = 0.0
        with open(part, "ab" if have else "wb") as f:
            done = have
            while True:
                chunk = resp.read(1 << 18)
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
                now = time.time()
                if progress and (now - last > 0.2 or done == total):
                    last = now
                    progress(label, done, total)
    if total and os.path.getsize(part) < total:
        raise IOError("Download stopped early")
    os.replace(part, dest)


def ensure_models(model="BODY_25", root=None, progress=None, log=print, allow_copy=True, allow_download=True):
    """Make sure both files of the model exist. Returns True when they do."""
    folder = model_dir(model, root)
    if _complete(folder, model):
        return True
    os.makedirs(folder, exist_ok=True)
    if allow_copy and copy_existing(model, root, log):
        return True
    if not allow_download:
        return False
    for name, info in FILES[model].items():
        dest = os.path.join(folder, name)
        if os.path.isfile(dest) and os.path.getsize(dest) >= info["min_size"]:
            continue
        ok = False
        for url in info["urls"]:
            for _attempt in range(3):                       # resume after a dropped connection
                try:
                    log("Downloading %s from %s" % (name, url.split("/")[2]))
                    _download(url, dest, progress, name)
                    if os.path.getsize(dest) < info["min_size"]:
                        os.remove(dest)
                        raise IOError("File is smaller than expected")
                    ok = True
                    break
                except urllib.error.HTTPError as exc:
                    log("  failed: HTTP %s" % exc.code)
                    if exc.code == 416 and os.path.isfile(dest + ".part"):
                        os.remove(dest + ".part")           # stale partial file, start over
                        continue
                    break                                   # this address will not work, try the next
                except Exception as exc:
                    log("  failed: %s" % exc)
                    time.sleep(2)
            if ok:
                break
        if not ok:
            log("Could not download " + name)
            return False
    return _complete(folder, model)


def manual_help(model="BODY_25", root=None):
    """Text that says where to put which file by hand."""
    lines = ["Put these files in:", "    " + model_dir(model, root)]
    for name, info in FILES[model].items():
        lines.append("    %s" % name)
        lines.append("        %s" % info["urls"][0])
    return "\n".join(lines)


def _console_progress(label, done, total):
    if total:
        sys.stdout.write("\r          %s  %5.1f%%  (%d / %d MB)   " % (label[:28], 100.0 * done / total, done >> 20, total >> 20))
    else:
        sys.stdout.write("\r          %s  %d MB   " % (label[:28], done >> 20))
    sys.stdout.flush()
    if total and done >= total:
        sys.stdout.write("\n")


if __name__ == "__main__":
    which = (sys.argv[1] if len(sys.argv) > 1 else "BODY_25").upper()
    if which not in FILES:
        print("Unknown model. Use BODY_25 or COCO.")
        sys.exit(2)
    good = ensure_models(which, progress=_console_progress)
    print("Model files are ready in: " + model_dir(which) if good else
          "\nThe model could not be copied or downloaded.\n" + manual_help(which))
    sys.exit(0 if good else 1)
